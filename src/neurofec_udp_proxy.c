/*
 * neurofec_udp_proxy.c — Pure-C, Zero-Float, Drop-In Transparent SRTP/UDP
 * Streaming-FEC Proxy for Unmodified Google Chrome / libwebrtc.
 *
 * Protocol Leverage (Zero Decryption, Zero Chrome Patch, Zero SDP Hacks):
 *   - RFC 7983 demux on byte[0]: STUN [0..3], DTLS [20..63] -> immediate uncoded passthrough.
 *   - RFC 5761 RTCP-mux on byte[1]&0x7F in [64..95] (SRTCP) -> immediate uncoded passthrough.
 *   - RFC 3711 SRTP media packets keep their 12-byte RTP header in authenticated plaintext:
 *     we read exact frame boundaries (Marker bit + RTP timestamp change) without touching a
 *     single encrypted payload byte or breaking SRTP authentication.
 *   - Systematic SRTP packets are forwarded immediately on TX (0 wait), entered into a
 *     causal sliding-window Cauchy GF(256) ring, and protected with paced repair symbols
 *     governed by our 20.0 KB (20,476 B) zero-float INT8 recurrent neural controller.
 *   - On RX, in-order packets pass through immediately (0 wait, ~2 us p50). Out-of-order
 *     packets behind an active erasure gap wait up to a bounded repair-hold window (22, 48
 *     or 65 ms for a 1, 2 or 3 frame span; 0 ms when uncoded or parity is 0) so GF(256) repairs fill gaps IN ORDER
 *     before Chrome RX fires unnecessary NACK/RTX storms or GCC loss backoff.
 *
 * Unified Modes (--mode):
 *   uncoded | static20 | static35 | heuristic | neurofec | ablation_no_h | ablation_fixed
 */

#define _POSIX_C_SOURCE 200809L

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "gf256_streaming.h"
#include "neurofec_common.h"
#include "neurofec_infer.h"

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

/* ------------------------------------------------------------------------- */
/* Wire Framing Constants (outer payload <= 1386 B -> 0 IPv4 fragmentation)  */
/* ------------------------------------------------------------------------- */

#define NF_WIRE_MAGIC        0x4E46U /* "NF" */
#define NF_PKT_PASSTHROUGH   0U
#define NF_PKT_MEDIA         1U
#define NF_PKT_PARITY        2U
#define NF_PKT_FEEDBACK      3U

#define NF_HDR_PASS_LEN      4U
#define NF_HDR_MEDIA_LEN     16U
#define NF_HDR_PARITY_LEN    24U
#define NF_PKT_FB_LEN        44U

#define NF_MAX_UDP_BUF       2048U
#define NF_MAX_WIN_PKTS      96U     /* strictly < GF256_RING_SIZE (128) */
#define NF_FRAME_HIST        16U
#define NF_PARITY_Q_CAP      24U
#define NF_PARITY_STALE_US   90000ULL
#define NF_DEDUP_SIZE        1024U
#define NF_DEDUP_MASK        (NF_DEDUP_SIZE - 1U)
#define NF_LAT_HIST_CAP      4096U
#define NF_TRACE_CAP         2048U

/* Bounded RX in-order repair-hold deadlines (0 ms when uncoded/0%-parity) */
#define NF_HOLD_SPAN1_US     22000ULL /* W=1 frame  -> 22 ms */
#define NF_HOLD_SPAN2_US     48000ULL /* W=2 frames -> 48 ms */
#define NF_HOLD_SPAN3_US     65000ULL /* W=3 frames -> 65 ms (no cascade stall) */
#define NF_HOLD_UNCODED_US       0ULL /* strictly 0 ms when uncoded or parity=0 */
#define NF_HOLD_MAX_SPAN     48U
#define NF_LOSS_REORDER_LAG   4U      /* 4-pkt reorder guard before counting pre-repair loss */

/* Shared hard safety guardrails (identical for heuristic & neurofec) */
#define NF_PARITY_CAP_Q8     154U     /* max 60.2% parity ratio */
#define NF_FB_BLACKOUT_MS    800U
#define NF_FB_BLACKOUT_CAP   38U      /* <= 14.8% during reverse-link blackout */

enum nf_role { ROLE_TX = 0, ROLE_RX = 1 };

enum nf_mode {
    MODE_UNCODED = 0,
    MODE_STATIC20,
    MODE_STATIC35,
    MODE_HEURISTIC,
    MODE_NEUROFEC,
    MODE_ABLATION_NO_H,
    MODE_ABLATION_FIXED
};

static volatile sig_atomic_t g_stop = 0;

static void on_signal(int sig)
{
    (void)sig;
    g_stop = 1;
}

/* ------------------------------------------------------------------------- */
/* Integer Time, Endianness, CRC32                                           */
/* ------------------------------------------------------------------------- */

static inline uint64_t now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000ULL);
}

static inline void put_be16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v >> 8);
    p[1] = (uint8_t)(v & 0xFFU);
}

static inline void put_be32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)((v >> 16) & 0xFFU);
    p[2] = (uint8_t)((v >> 8) & 0xFFU);
    p[3] = (uint8_t)(v & 0xFFU);
}

static inline uint16_t get_be16(const uint8_t *p)
{
    return (uint16_t)(((uint16_t)p[0] << 8) | p[1]);
}

static inline uint32_t get_be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  | (uint32_t)p[3];
}

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#define NF_LITTLE_ENDIAN 1
#else
#define NF_LITTLE_ENDIAN 0
#endif

#if defined(__ARM_FEATURE_CRC32) && NF_LITTLE_ENDIAN
/* Hardware IEEE 802.3 CRC32 needs no lookup table. */
#elif NF_LITTLE_ENDIAN
static uint32_t g_crc_tbl[8][256];
#else
static uint32_t g_crc_tbl[256];
#endif

static void crc32_init(void)
{
#if defined(__ARM_FEATURE_CRC32) && NF_LITTLE_ENDIAN
    /* Nothing to initialize for hardware CRC32. */
#elif NF_LITTLE_ENDIAN
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int j = 0; j < 8; j++)
            c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
        g_crc_tbl[0][i] = c;
    }
    for (int t = 1; t < 8; t++) {
        for (uint32_t i = 0; i < 256; i++)
            g_crc_tbl[t][i] = (g_crc_tbl[t - 1][i] >> 8) ^ g_crc_tbl[0][g_crc_tbl[t - 1][i] & 0xFFU];
    }
#else
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int j = 0; j < 8; j++)
            c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
        g_crc_tbl[i] = c;
    }
#endif
}

static uint32_t crc32_calc(const uint8_t *data, size_t len)
{
    uint32_t c = 0xFFFFFFFFU;
#if defined(__ARM_FEATURE_CRC32) && NF_LITTLE_ENDIAN
    while (len >= 8U) {
        uint64_t v;
        memcpy(&v, data, 8U);
        c = __crc32d(c, v);
        data += 8U;
        len -= 8U;
    }
    if (len >= 4U) {
        uint32_t v;
        memcpy(&v, data, 4U);
        c = __crc32w(c, v);
        data += 4U;
        len -= 4U;
    }
    if (len >= 2U) {
        uint16_t v;
        memcpy(&v, data, 2U);
        c = __crc32h(c, v);
        data += 2U;
        len -= 2U;
    }
    if (len)
        c = __crc32b(c, *data);
#elif NF_LITTLE_ENDIAN
    while (len >= 8U) {
        uint32_t lo, hi;
        memcpy(&lo, data, 4U);
        memcpy(&hi, data + 4U, 4U);
        lo ^= c;
        c = g_crc_tbl[7][lo & 0xFFU] ^
            g_crc_tbl[6][(lo >> 8) & 0xFFU] ^
            g_crc_tbl[5][(lo >> 16) & 0xFFU] ^
            g_crc_tbl[4][(lo >> 24) & 0xFFU] ^
            g_crc_tbl[3][hi & 0xFFU] ^
            g_crc_tbl[2][(hi >> 8) & 0xFFU] ^
            g_crc_tbl[1][(hi >> 16) & 0xFFU] ^
            g_crc_tbl[0][(hi >> 24) & 0xFFU];
        data += 8U;
        len -= 8U;
    }
    while (len--)
        c = g_crc_tbl[0][(c ^ *data++) & 0xFFU] ^ (c >> 8);
#else
    for (size_t i = 0; i < len; i++)
        c = g_crc_tbl[(c ^ data[i]) & 0xFFU] ^ (c >> 8);
#endif
    return c ^ 0xFFFFFFFFU;
}

static inline int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi)
{
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

/* ------------------------------------------------------------------------- */
/* RFC 7983 / RFC 5761 / RFC 3711 Zero-Decryption Classifier                 */
/* ------------------------------------------------------------------------- */

static int classify_srtp_media(const uint8_t *buf, size_t len,
                               uint32_t *out_ssrc, uint32_t *out_rtp_ts,
                               uint16_t *out_rtp_seq, int *out_marker)
{
    if (len < 12U) return 0;
    /* RFC 7983: RTP/RTCP version == 2 (byte[0] in [128..191]) */
    if ((buf[0] & 0xC0U) != 0x80U) return 0;
    /* RFC 5761: SRTCP payload types 64..95 (byte[1]&0x7F in 64..95) -> passthrough */
    uint8_t pt = buf[1] & 0x7FU;
    if (pt >= 64U && pt <= 95U) return 0;
    if (out_marker)  *out_marker  = (buf[1] & 0x80U) ? 1 : 0;
    if (out_rtp_seq) *out_rtp_seq = get_be16(&buf[2]);
    if (out_rtp_ts)  *out_rtp_ts  = get_be32(&buf[4]);
    if (out_ssrc)    *out_ssrc    = get_be32(&buf[8]);
    return 1;
}

/* ------------------------------------------------------------------------- */
/* Socket Helpers                                                            */
/* ------------------------------------------------------------------------- */

static int parse_addr(const char *str, struct sockaddr_in *out)
{
    char ip[64];
    const char *colon = strchr(str, ':');
    if (!colon) return -1;
    size_t iplen = (size_t)(colon - str);
    if (iplen == 0 || iplen >= sizeof(ip)) return -1;
    memcpy(ip, str, iplen);
    ip[iplen] = '\0';
    int port = atoi(colon + 1);
    if (port <= 0 || port > 65535) return -1;

    memset(out, 0, sizeof(*out));
    out->sin_family = AF_INET;
    out->sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, ip, &out->sin_addr) != 1) return -1;
    return 0;
}

static int make_udp_socket(const struct sockaddr_in *bind_addr)
{
    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    int rbuf = 4 * 1024 * 1024;
    int sbuf = 4 * 1024 * 1024;
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rbuf, sizeof(rbuf));
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sbuf, sizeof(sbuf));
    int fl = fcntl(fd, F_GETFL, 0);
    if (fl >= 0) fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    if (bind(fd, (const struct sockaddr *)bind_addr, sizeof(*bind_addr)) < 0) {
        close(fd);
        return -1;
    }
    return fd;
}

/* ------------------------------------------------------------------------- */
/* Latency Histogram & Trace Snapshot                                        */
/* ------------------------------------------------------------------------- */

struct lat_tracker {
    uint32_t samples[NF_LAT_HIST_CAP];
    uint32_t count;
    uint32_t write_idx;
};

static void lat_record(struct lat_tracker *lt, uint32_t us)
{
    lt->samples[lt->write_idx % NF_LAT_HIST_CAP] = us;
    lt->write_idx++;
    if (lt->count < NF_LAT_HIST_CAP) lt->count++;
}

static int cmp_u32(const void *a, const void *b)
{
    uint32_t va = *(const uint32_t *)a;
    uint32_t vb = *(const uint32_t *)b;
    return (va > vb) - (va < vb);
}

static void lat_percentiles(const struct lat_tracker *lt, uint32_t *p50, uint32_t *p99)
{
    if (lt->count == 0) {
        *p50 = 0;
        *p99 = 0;
        return;
    }
    uint32_t tmp[NF_LAT_HIST_CAP];
    memcpy(tmp, lt->samples, lt->count * sizeof(uint32_t));
    qsort(tmp, lt->count, sizeof(uint32_t), cmp_u32);
    *p50 = tmp[(lt->count * 50U) / 100U];
    uint32_t i99 = (lt->count * 99U) / 100U;
    if (i99 >= lt->count) i99 = lt->count - 1U;
    *p99 = tmp[i99];
}

struct trace_point {
    uint32_t t_ms;
    uint16_t parity_q8;
    uint8_t  span_w;
    uint16_t rtt_ms;
    uint16_t qdelay_ms;
    uint16_t pre_loss_pm;
    uint16_t max_burst;
    int16_t  deliv_def_pct;
    uint16_t offered_kbps;
    uint16_t deliv_kbps;
    uint32_t recovered_cum;
};

/* ------------------------------------------------------------------------- */
/* TX State (Zero-Float Control Path + Paced GF(256) Parity Queue)           */
/* ------------------------------------------------------------------------- */

struct frame_rec {
    uint32_t frame_id;
    uint32_t start_seq;
    uint32_t end_seq;
    uint32_t bytes;
    uint16_t pkts;
    uint64_t done_us;
};

struct queued_parity {
    uint64_t send_at_us;
    uint64_t created_us;
    uint32_t win_end;
    uint16_t wire_len;
    uint8_t  wire_pkt[NF_HDR_PARITY_LEN + GF256_SYM_BYTES];
};

struct tx_state {
    enum nf_mode mode;
    int          has_weights;
    struct neurofec_weights weights;
    int8_t       h_state[NEUROFEC_H_DIM];
    int          override_parity_pct;
    int          override_span;

    struct gf256_encoder enc;
    uint32_t next_media_seq;

    /* Frame boundary tracking (from plaintext RTP header) */
    int      primary_ssrc_set;
    uint32_t primary_ssrc;
    uint32_t cur_rtp_ts;
    uint32_t cur_frame_id;
    uint32_t cur_frame_start_seq;
    uint32_t cur_frame_bytes;
    uint16_t cur_frame_pkts;
    uint64_t cur_frame_start_us;
    uint32_t mean_frame_bytes;

    struct frame_rec frames[NF_FRAME_HIST];
    uint32_t frame_count;

    /* Paced parity FIFO */
    struct queued_parity pq[NF_PARITY_Q_CAP];
    uint32_t pq_head;
    uint32_t pq_tail;
    int32_t  parity_byte_credit;

    /* Sender-visible telemetry (100% integer, updated ONLY from RX feedback) */
    uint64_t last_fb_rx_us;
    uint32_t fb_received;
    uint32_t rtt_us;
    uint32_t rtt_var_us;
    uint32_t qdelay_us;
    uint32_t qdelay_slow_us;
    uint32_t loss_fast_pm;    /* permille 0..1000 (reorder-free true pre-repair loss) */
    uint32_t loss_slow_pm;    /* permille 0..1000 */
    uint32_t last_burst;
    uint32_t burst_ewma_q8;   /* Q8 packets */
    uint32_t unrec_pm;        /* permille 0..1000 */
    uint32_t recov_ratio_q7;  /* 0..127 */
    uint32_t rx_deliv_kbps;
    uint32_t rx_highest_seq;
    uint32_t rx_recovered_cum;

    /* Total offered coded WAN rate estimator (media + parity + headers -> apples-to-apples with rx_deliv_kbps) */
    uint64_t rate_win_start_us;
    uint64_t rate_win_wire_bytes;
    uint32_t offered_kbps;

    /* Controller state */
    uint16_t cur_parity_q8;
    uint8_t  cur_span_w;
    uint64_t parity_q8_sum;
    uint64_t span_w_sum;
    uint64_t ctrl_steps;
    uint64_t infer_us_sum;
    uint64_t infer_count;

    /* Exact byte & packet accounting */
    uint64_t media_orig_pkts;
    uint64_t media_orig_bytes;
    uint64_t media_hdr_bytes;
    uint64_t parity_pkts;
    uint64_t parity_payload_bytes;
    uint64_t parity_hdr_bytes;
    uint64_t pass_fwd_pkts;
    uint64_t pass_fwd_bytes;
    uint64_t pass_fwd_hdr_bytes;
    uint64_t pass_rev_pkts;
    uint64_t pass_rev_bytes;
    uint64_t oversize_bypass_pkts;
    uint64_t stale_parity_dropped;
    uint64_t fb_rx_bytes;

    struct lat_tracker lat;
    struct trace_point trace[NF_TRACE_CAP];
    uint32_t trace_len;
    uint64_t start_us;
    uint64_t last_trace_us;
};

static int load_weights(const char *path, struct neurofec_weights *w)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    size_t n = fread(w, 1, sizeof(*w), fp);
    fclose(fp);
    if (n != sizeof(*w)) return -1;
    if (w->magic != NEUROFEC_MAGIC || w->version != NEUROFEC_VERSION) return -1;
    return 0;
}

static inline void tx_account_offered_wire(struct tx_state *tx, uint64_t wire_bytes, uint64_t now)
{
    tx->rate_win_wire_bytes += wire_bytes;
    if (now - tx->rate_win_start_us >= 200000ULL) {
        uint64_t dt = now - tx->rate_win_start_us;
        uint32_t inst_kbps = (uint32_t)((tx->rate_win_wire_bytes * 8000ULL) / dt);
        tx->offered_kbps = (tx->offered_kbps == 0U)
                               ? inst_kbps
                               : ((tx->offered_kbps * 3U + inst_kbps) >> 2);
        tx->rate_win_start_us = now;
        tx->rate_win_wire_bytes = 0;
    }
}

static void tx_build_features(const struct tx_state *tx, uint64_t now,
                              uint16_t frame_pkts, uint32_t frame_bytes,
                              int8_t x[NEUROFEC_X_DIM])
{
    uint32_t qd_ms = tx->qdelay_us / 1000U;
    uint32_t qd_slow_ms = tx->qdelay_slow_us / 1000U;
    uint32_t rtt_ms = tx->rtt_us / 1000U;
    uint32_t rtt_var_ms = tx->rtt_var_us / 1000U;
    uint32_t fb_age_ms = (tx->last_fb_rx_us > 0 && now > tx->last_fb_rx_us)
                             ? (uint32_t)((now - tx->last_fb_rx_us) / 1000ULL)
                             : 0U;

    int32_t off_k = (int32_t)(tx->offered_kbps > 200U ? tx->offered_kbps : 200U);
    int32_t del_k = (int32_t)tx->rx_deliv_kbps;
    int32_t deliv_def = (tx->fb_received > 0)
                            ? clamp_i32(((off_k - del_k) * 100) / off_k, -128, 127)
                            : 0;

    int32_t mean_fb = (int32_t)(tx->mean_frame_bytes > 100U ? tx->mean_frame_bytes : 100U);
    int32_t fb_ratio = clamp_i32(((int32_t)frame_bytes * 64) / mean_fb - 64, -64, 127);

    x[0]  = (int8_t)clamp_i32((int32_t)(tx->loss_fast_pm / 3U), 0, 127);
    x[1]  = (int8_t)clamp_i32((int32_t)(tx->loss_slow_pm / 3U), 0, 127);
    x[2]  = (int8_t)clamp_i32((int32_t)(tx->last_burst * 8U), 0, 127);
    x[3]  = (int8_t)clamp_i32((int32_t)(tx->burst_ewma_q8 >> 5), 0, 127);
    x[4]  = (int8_t)clamp_i32((int32_t)qd_ms, 0, 127);
    x[5]  = (int8_t)clamp_i32((int32_t)qd_ms - (int32_t)qd_slow_ms, -128, 127);
    x[6]  = (int8_t)clamp_i32((int32_t)(rtt_ms / 2U), 0, 127);
    x[7]  = (int8_t)clamp_i32((int32_t)(rtt_var_ms * 2U), 0, 127);
    x[8]  = (int8_t)deliv_def;
    x[9]  = (int8_t)clamp_i32((int32_t)(tx->unrec_pm * 2U), 0, 127);
    x[10] = (int8_t)clamp_i32((int32_t)tx->recov_ratio_q7, 0, 127);
    x[11] = (int8_t)clamp_i32((int32_t)(frame_pkts * 4U), 0, 127);
    x[12] = (int8_t)fb_ratio;
    x[13] = (int8_t)clamp_i32((int32_t)(tx->cur_parity_q8 >> 1), 0, 127);
    x[14] = (int8_t)clamp_i32((int32_t)(fb_age_ms / 8U), 0, 127);
    x[15] = (int8_t)clamp_i32((int32_t)(tx->offered_kbps / 40U), 0, 127);
}

/* Strong tuned heuristic baseline using exact same sender-visible telemetry & guardrails */
static void tx_decide_heuristic(const struct tx_state *tx, uint64_t now,
                                uint16_t *out_pq8, uint8_t *out_span)
{
    uint32_t qd_ms = tx->qdelay_us / 1000U;
    uint32_t qd_slow_ms = tx->qdelay_slow_us / 1000U;
    uint32_t fb_age_ms = (tx->last_fb_rx_us > 0 && now > tx->last_fb_rx_us)
                             ? (uint32_t)((now - tx->last_fb_rx_us) / 1000ULL)
                             : 0U;

    int32_t off_k = (int32_t)(tx->offered_kbps > 200U ? tx->offered_kbps : 200U);
    int32_t del_k = (int32_t)tx->rx_deliv_kbps;
    int32_t deliv_def = (tx->fb_received > 0) ? (((off_k - del_k) * 100) / off_k) : 0;

    /* Clean link: 0% parity */
    if (tx->fb_received == 0 || (tx->loss_fast_pm < 4U && tx->loss_slow_pm < 4U && tx->last_burst == 0U)) {
        *out_pq8 = 0U;
        *out_span = 1U;
        return;
    }

    /* Congestion detection: elevated queueing delay OR delivery deficit without wireless bursts */
    int congested = 0;
    if (qd_ms >= 35U || ((int32_t)qd_ms - (int32_t)qd_slow_ms >= 20) || deliv_def >= 18) {
        congested = 1;
    }
    if (congested && tx->loss_fast_pm < 30U && tx->last_burst <= 2U) {
        *out_pq8 = 0U;
        *out_span = 1U;
        return;
    }

    /* Tuned proportional loss + burst margin + closed-loop unrecovered boost */
    uint32_t loss_eff = tx->loss_fast_pm > tx->loss_slow_pm ? tx->loss_fast_pm : tx->loss_slow_pm;
    /* Q8 parity = 2.0 * loss + 0.05 * burst_ewma + 1.5 * unrec */
    uint32_t pq8 = (loss_eff * 512U) / 1000U + ((tx->burst_ewma_q8 * 13U) >> 8) + (tx->unrec_pm * 384U) / 1000U;
    if (congested) {
        pq8 = (pq8 * 3U) / 8U;
        if (pq8 > 32U) pq8 = 32U;
    }

    if (pq8 > NF_PARITY_CAP_Q8) pq8 = NF_PARITY_CAP_Q8;
    if (fb_age_ms > NF_FB_BLACKOUT_MS && pq8 > NF_FB_BLACKOUT_CAP)
        pq8 = NF_FB_BLACKOUT_CAP;

    uint8_t span = 1U;
    uint32_t b_pkt = tx->burst_ewma_q8 >> 8;
    if (b_pkt >= 3U || tx->last_burst >= 4U) span = 3U;
    else if (b_pkt >= 2U || tx->last_burst >= 2U || loss_eff >= 25U) span = 2U;

    *out_pq8 = (uint16_t)pq8;
    *out_span = span;
}

static void tx_decide_control(struct tx_state *tx, uint64_t now,
                              uint16_t frame_pkts, uint32_t frame_bytes)
{
    uint16_t pq8 = 0U;
    uint8_t span = 1U;

    switch (tx->mode) {
    case MODE_UNCODED:
        pq8 = 0U;
        span = 1U;
        break;
    case MODE_STATIC20:
        pq8 = (tx->override_parity_pct >= 0) ? (uint16_t)((tx->override_parity_pct * 256) / 100) : 51U;
        span = (tx->override_span >= 1 && tx->override_span <= 3) ? (uint8_t)tx->override_span : 2U;
        break;
    case MODE_STATIC35:
        pq8 = (tx->override_parity_pct >= 0) ? (uint16_t)((tx->override_parity_pct * 256) / 100) : 90U;
        span = (tx->override_span >= 1 && tx->override_span <= 3) ? (uint8_t)tx->override_span : 3U;
        break;
    case MODE_HEURISTIC:
        tx_decide_heuristic(tx, now, &pq8, &span);
        break;
    case MODE_NEUROFEC:
    case MODE_ABLATION_NO_H:
    case MODE_ABLATION_FIXED: {
        if (!tx->has_weights) {
            tx_decide_heuristic(tx, now, &pq8, &span);
            break;
        }
        int8_t x[NEUROFEC_X_DIM];
        int8_t h_next[NEUROFEC_H_DIM];
        int8_t out_raw[NEUROFEC_OUT_DIM];
        uint16_t trim_q8 = 256U;

        tx_build_features(tx, now, frame_pkts, frame_bytes, x);
        if (tx->mode == MODE_ABLATION_NO_H)
            memset(tx->h_state, 0, sizeof(tx->h_state));

        uint64_t t0 = now_us();
        neurofec_infer_step(&tx->weights, x, tx->h_state, h_next,
                            &pq8, &trim_q8, &span, out_raw);
        uint64_t t1 = now_us();
        tx->infer_us_sum += (t1 - t0);
        tx->infer_count++;

        if (tx->mode != MODE_ABLATION_NO_H)
            memcpy(tx->h_state, h_next, sizeof(tx->h_state));

        if (tx->mode == MODE_ABLATION_FIXED) {
            int pct = tx->override_parity_pct >= 0 ? tx->override_parity_pct : 18;
            pq8 = (uint16_t)((pct * 256) / 100);
            span = (tx->override_span >= 1 && tx->override_span <= 3) ? (uint8_t)tx->override_span : 2U;
        } else {
            if (pq8 > NF_PARITY_CAP_Q8) pq8 = NF_PARITY_CAP_Q8;
            if (span < 1U) span = 1U;
            if (span > 3U) span = 3U;
            uint32_t fb_age_ms = (tx->last_fb_rx_us > 0 && now > tx->last_fb_rx_us)
                                     ? (uint32_t)((now - tx->last_fb_rx_us) / 1000ULL)
                                     : 0U;
            if (fb_age_ms > NF_FB_BLACKOUT_MS && pq8 > NF_FB_BLACKOUT_CAP)
                pq8 = NF_FB_BLACKOUT_CAP;
        }
        break;
    }
    }

    tx->cur_parity_q8 = pq8;
    tx->cur_span_w = span;
    tx->parity_q8_sum += pq8;
    tx->span_w_sum += span;
    tx->ctrl_steps++;
}

static void tx_finalize_frame(struct tx_state *tx, uint64_t now)
{
    if (tx->cur_frame_pkts == 0) return;

    uint32_t f_start = tx->cur_frame_start_seq;
    uint32_t f_end = tx->next_media_seq - 1U;
    uint32_t f_bytes = tx->cur_frame_bytes;
    uint16_t f_pkts = tx->cur_frame_pkts;

    if (tx->mean_frame_bytes == 0)
        tx->mean_frame_bytes = f_bytes;
    else
        tx->mean_frame_bytes = (tx->mean_frame_bytes * 7U + f_bytes) >> 3;

    struct frame_rec *fr = &tx->frames[tx->frame_count % NF_FRAME_HIST];
    fr->frame_id = tx->cur_frame_id;
    fr->start_seq = f_start;
    fr->end_seq = f_end;
    fr->bytes = f_bytes;
    fr->pkts = f_pkts;
    fr->done_us = now;
    tx->frame_count++;

    tx_decide_control(tx, now, f_pkts, f_bytes);

    if (tx->cur_parity_q8 > 0U) {
        uint32_t back = (tx->cur_span_w > 1U) ? (uint32_t)(tx->cur_span_w - 1U) : 0U;
        if (back >= tx->frame_count) back = tx->frame_count - 1U;
        if (back >= NF_FRAME_HIST) back = NF_FRAME_HIST - 1U;
        uint32_t oldest_idx = (tx->frame_count - 1U - back) % NF_FRAME_HIST;
        uint32_t win_start = tx->frames[oldest_idx].start_seq;
        uint32_t win_end = f_end;

        /* Prune already-delivered/expired packets reported by RX to prevent window poisoning */
        if (tx->fb_received > 0 && tx->rx_highest_seq > win_start && tx->rx_highest_seq <= win_end)
            win_start = tx->rx_highest_seq;

        if (win_end >= win_start && (win_end - win_start + 1U) > NF_MAX_WIN_PKTS)
            win_start = win_end - NF_MAX_WIN_PKTS + 1U;

        int32_t add_bytes = (int32_t)(((uint64_t)f_bytes * (uint64_t)tx->cur_parity_q8) >> 8);
        tx->parity_byte_credit += add_bytes;
        int32_t max_credit = (int32_t)(f_bytes > 12000U ? f_bytes : 12000U);
        if (tx->parity_byte_credit > max_credit)
            tx->parity_byte_credit = max_credit;

        uint8_t sym_buf[GF256_SYM_BYTES];
        uint32_t emitted = 0;
        uint32_t max_emit = 12U;

        int32_t approx_sym = (f_pkts > 0) ? (int32_t)(f_bytes / f_pkts) : 1000;
        if (approx_sym < 300) approx_sym = 300;
        uint32_t planned = 0;
        if (tx->parity_byte_credit >= approx_sym)
            planned = (uint32_t)(tx->parity_byte_credit / approx_sym);
        if (planned > max_emit) planned = max_emit;

        /* Pace across 14 ms: interleaves past short bursts while arriving inside RX hold */
        uint64_t pace_step_us = (planned > 1U) ? (14000ULL / planned) : 0ULL;

        while (emitted < max_emit) {
            uint32_t q_used = tx->pq_tail - tx->pq_head;
            if (q_used >= NF_PARITY_Q_CAP) {
                tx->stale_parity_dropped++;
                break;
            }
            if (tx->parity_byte_credit < approx_sym)
                break;

            /* Hybrid anchor: when emitting >=2 parities with span>=2, parity #0 covers
             * strictly the current frame [f_start..f_end] (immune to prior-frame burst poisoning
             * + instant 1-pkt rescue), while parities 1..K cover the pruned sliding window */
            uint32_t p_ws = (emitted == 0U && planned >= 2U && tx->cur_span_w >= 2U) ? f_start : win_start;
            uint32_t p_we = win_end;

            uint32_t pseq = 0;
            uint16_t sym_len = 0;
            if (gf256_enc_make_parity(&tx->enc, p_ws, p_we, &pseq, sym_buf, &sym_len) != 0)
                break;

            int32_t actual_cost = (int32_t)sym_len;
            if (actual_cost < 128) actual_cost = 128;
            tx->parity_byte_credit -= actual_cost;

            struct queued_parity *qp = &tx->pq[tx->pq_tail % NF_PARITY_Q_CAP];
            tx->pq_tail++;
            qp->created_us = now;
            qp->send_at_us = now + (uint64_t)emitted * pace_step_us;
            qp->win_end = p_we;
            qp->wire_len = (uint16_t)(NF_HDR_PARITY_LEN + sym_len);

            put_be16(&qp->wire_pkt[0], NF_WIRE_MAGIC);
            qp->wire_pkt[2] = NF_PKT_PARITY;
            qp->wire_pkt[3] = tx->cur_span_w;
            put_be32(&qp->wire_pkt[4], pseq);
            put_be32(&qp->wire_pkt[8], p_ws);
            put_be32(&qp->wire_pkt[12], p_we);
            put_be32(&qp->wire_pkt[16], (uint32_t)(now & 0xFFFFFFFFULL));
            uint32_t crc = crc32_calc(sym_buf, sym_len);
            put_be32(&qp->wire_pkt[20], crc);
            memcpy(&qp->wire_pkt[NF_HDR_PARITY_LEN], sym_buf, sym_len);
            emitted++;
        }
    } else {
        /* When parity == 0% (clean or congestion), cancel any queued parity immediately */
        tx->parity_byte_credit = 0;
        if (tx->pq_head < tx->pq_tail) {
            tx->stale_parity_dropped += (tx->pq_tail - tx->pq_head);
            tx->pq_head = tx->pq_tail;
        }
    }

    tx->cur_frame_id++;
    tx->cur_frame_pkts = 0;
    tx->cur_frame_bytes = 0;
    tx->cur_frame_start_seq = tx->next_media_seq;
    tx->cur_frame_start_us = now;

    if (now - tx->last_trace_us >= 200000ULL && tx->trace_len < NF_TRACE_CAP) {
        tx->last_trace_us = now;
        struct trace_point *tp = &tx->trace[tx->trace_len++];
        tp->t_ms = (uint32_t)((now - tx->start_us) / 1000ULL);
        tp->parity_q8 = tx->cur_parity_q8;
        tp->span_w = tx->cur_span_w;
        tp->rtt_ms = (uint16_t)(tx->rtt_us / 1000U);
        tp->qdelay_ms = (uint16_t)(tx->qdelay_us / 1000U);
        tp->pre_loss_pm = (uint16_t)tx->loss_fast_pm;
        tp->max_burst = (uint16_t)tx->last_burst;
        int32_t off_k = (int32_t)(tx->offered_kbps > 200U ? tx->offered_kbps : 200U);
        tp->deliv_def_pct = (int16_t)clamp_i32(((off_k - (int32_t)tx->rx_deliv_kbps) * 100) / off_k, -200, 200);
        tp->offered_kbps = (uint16_t)tx->offered_kbps;
        tp->deliv_kbps = (uint16_t)tx->rx_deliv_kbps;
        tp->recovered_cum = tx->rx_recovered_cum;
    }
}

static void tx_handle_feedback(struct tx_state *tx, const uint8_t *buf, size_t len, uint64_t now)
{
    if (len < NF_PKT_FB_LEN) return;
    tx->fb_rx_bytes += len;
    tx->fb_received++;
    tx->last_fb_rx_us = now;

    uint32_t echo_ts = get_be32(&buf[4]);
    uint32_t hold_us = get_be32(&buf[8]);
    uint32_t qd_us   = get_be32(&buf[12]);
    uint32_t pre_rx  = get_be32(&buf[16]);
    uint32_t pre_lst = get_be32(&buf[20]);
    uint16_t max_b   = get_be16(&buf[24]);
    uint16_t recov   = get_be16(&buf[26]);
    uint16_t unrec   = get_be16(&buf[28]);
    uint32_t deliv_k = get_be32(&buf[30]);
    uint32_t hi_seq  = get_be32(&buf[34]);

    uint32_t now_lo = (uint32_t)(now & 0xFFFFFFFFULL);
    uint32_t raw_diff = now_lo - echo_ts;
    if (echo_ts != 0U && raw_diff > hold_us && (raw_diff - hold_us) < 2000000U) {
        uint32_t sample_rtt = raw_diff - hold_us;
        if (tx->rtt_us == 0U) {
            tx->rtt_us = sample_rtt;
            tx->rtt_var_us = 0U;
        } else {
            uint32_t err = (sample_rtt > tx->rtt_us) ? (sample_rtt - tx->rtt_us) : (tx->rtt_us - sample_rtt);
            tx->rtt_var_us = (tx->rtt_var_us * 3U + err) >> 2;
            tx->rtt_us = (tx->rtt_us * 7U + sample_rtt) >> 3;
        }
    }

    tx->qdelay_us = (tx->qdelay_us == 0U) ? qd_us : ((tx->qdelay_us * 3U + qd_us) >> 2);
    tx->qdelay_slow_us = (tx->qdelay_slow_us == 0U) ? qd_us : ((tx->qdelay_slow_us * 15U + qd_us) >> 4);

    uint32_t total = pre_rx + pre_lst;
    if (total > 0U) {
        uint32_t inst_pm = (pre_lst * 1000U) / total;
        tx->loss_fast_pm = (tx->loss_fast_pm * 3U + inst_pm * 5U) >> 3;
        tx->loss_slow_pm = (tx->loss_slow_pm * 15U + inst_pm) >> 4;
        uint32_t u_pm = ((uint32_t)unrec * 1000U) / total;
        tx->unrec_pm = (tx->unrec_pm * 3U + u_pm * 5U) >> 3;
    } else {
        tx->loss_fast_pm = (tx->loss_fast_pm * 7U) >> 3;
        tx->unrec_pm = (tx->unrec_pm * 7U) >> 3;
    }

    tx->last_burst = max_b;
    uint32_t b_q8 = (uint32_t)max_b << 8;
    tx->burst_ewma_q8 = (tx->burst_ewma_q8 * 7U + b_q8) >> 3;

    if (pre_lst > 0U) {
        uint32_t rr = ((uint32_t)recov * 127U) / pre_lst;
        if (rr > 127U) rr = 127U;
        tx->recov_ratio_q7 = (tx->recov_ratio_q7 * 3U + rr) >> 2;
    } else {
        tx->recov_ratio_q7 = 127U;
    }

    tx->rx_deliv_kbps = (tx->rx_deliv_kbps == 0U) ? deliv_k : ((tx->rx_deliv_kbps * 3U + deliv_k) >> 2);
    tx->rx_highest_seq = hi_seq;
    tx->rx_recovered_cum += recov;
}

static void tx_drain_parity_queue(struct tx_state *tx, int wan_fd,
                                  const struct sockaddr_in *wan_peer, uint64_t now)
{
    while (tx->pq_head < tx->pq_tail) {
        struct queued_parity *qp = &tx->pq[tx->pq_head % NF_PARITY_Q_CAP];
        if (now > qp->created_us + NF_PARITY_STALE_US) {
            tx->pq_head++;
            tx->stale_parity_dropped++;
            continue;
        }
        if (now < qp->send_at_us)
            break;
        put_be32(&qp->wire_pkt[16], (uint32_t)(now & 0xFFFFFFFFULL));
        ssize_t sent = sendto(wan_fd, qp->wire_pkt, qp->wire_len, 0,
                              (const struct sockaddr *)wan_peer, sizeof(*wan_peer));
        if (sent > 0) {
            tx->parity_pkts++;
            tx->parity_hdr_bytes += NF_HDR_PARITY_LEN;
            tx->parity_payload_bytes += (uint64_t)(qp->wire_len - NF_HDR_PARITY_LEN);
            tx_account_offered_wire(tx, (uint64_t)qp->wire_len, now);
        }
        tx->pq_head++;
    }
}

/* ------------------------------------------------------------------------- */
/* RX State (Zero-Wait In-Order + Bounded Repair-Hold + GF(256) Recovery)    */
/* ------------------------------------------------------------------------- */

struct hold_slot {
    uint32_t seq_p1; /* seq + 1, 0 = empty */
    uint16_t len;
    uint64_t arrive_us;
    uint8_t  data[GF256_MAX_PAYLOAD];
};

struct rx_state {
    struct gf256_decoder dec;

    /* Exact tracking rings (stores seq+1, 0=empty) */
    uint32_t seen_orig[NF_DEDUP_SIZE];
    uint32_t delivered[NF_DEDUP_SIZE];
    struct hold_slot hold[NF_DEDUP_SIZE];

    int      seq_inited;
    uint32_t highest_orig_seq;
    uint32_t highest_solver_seq;
    uint32_t deliver_cursor;     /* next in-order seq to send to Chrome RX */
    uint32_t loss_eval_cursor;   /* lagging 6-pkt cursor for reorder-free pre-repair loss */
    uint64_t gap_start_us;       /* nonzero iff deliver_cursor is missing while >deliver_cursor arrived */
    uint64_t last_parity_rx_us;  /* tracks whether TX is actively sending parity */
    uint8_t  last_parity_span;   /* W in {1,2,3} from TX parity header */

    /* Rolling feedback state */
    uint64_t last_fb_sent_us;
    uint32_t fb_seq;
    uint32_t last_media_tx_ts;
    uint64_t last_media_rx_us;

    /* Two-bucket sliding 10-second min OWD tracker (handles LEO handovers cleanly) */
    int      owd_inited;
    int32_t  owd_min_cur;
    int32_t  owd_min_prev;
    uint64_t owd_bucket_start_us;
    uint32_t cur_qdelay_us;

    /* Reorder-free windowed counters sent to TX every 20 ms */
    uint32_t win_pre_rx;
    uint32_t win_pre_lost;
    uint32_t win_max_burst;
    uint32_t cur_loss_run;
    uint32_t win_recovered;
    uint32_t win_unrecovered;

    /* Delivery rate estimator (rolling 200ms over all coded WAN bytes) */
    uint64_t deliv_win_start_us;
    uint64_t deliv_win_bytes;
    uint32_t deliv_kbps;

    /* Cumulative accounting */
    uint64_t media_orig_rx_pkts;
    uint64_t media_orig_rx_bytes;
    uint64_t parity_rx_pkts;
    uint64_t parity_rx_bytes;
    uint64_t gf256_recovered_pkts;
    uint64_t gf256_recovered_bytes;
    uint64_t dup_suppressed_pkts;
    uint64_t unrecovered_pkts;
    uint64_t corrupt_crc_pkts;
    uint64_t pass_fwd_pkts;
    uint64_t pass_fwd_bytes;
    uint64_t pass_rev_pkts;
    uint64_t pass_rev_bytes;
    uint64_t fb_sent_pkts;
    uint64_t fb_sent_bytes;

    struct lat_tracker lat;
};

static void rx_update_owd(struct rx_state *rx, uint32_t tx_ts_lo, uint64_t now)
{
    uint32_t rx_lo = (uint32_t)(now & 0xFFFFFFFFULL);
    int32_t diff = (int32_t)(rx_lo - tx_ts_lo);
    if (!rx->owd_inited) {
        rx->owd_inited = 1;
        rx->owd_min_cur = diff;
        rx->owd_min_prev = diff;
        rx->owd_bucket_start_us = now;
        rx->cur_qdelay_us = 0U;
        return;
    }
    if (now - rx->owd_bucket_start_us >= 5000000ULL) {
        rx->owd_min_prev = rx->owd_min_cur;
        rx->owd_min_cur = diff;
        rx->owd_bucket_start_us = now;
    } else if (diff - rx->owd_min_cur < 0) {
        rx->owd_min_cur = diff;
    }
    int32_t min_owd = ((rx->owd_min_cur - rx->owd_min_prev) < 0) ? rx->owd_min_cur : rx->owd_min_prev;
    int32_t rel = diff - min_owd;
    if (rel < 0) rel = 0;
    if (rel > 2000000) rel = 2000000;
    rx->cur_qdelay_us = (uint32_t)rel;
}

static void rx_advance_loss_eval(struct rx_state *rx)
{
    if (!rx->seq_inited || rx->highest_orig_seq <= NF_LOSS_REORDER_LAG)
        return;
    uint32_t cutoff = rx->highest_orig_seq - NF_LOSS_REORDER_LAG;
    while (rx->loss_eval_cursor <= cutoff) {
        uint32_t s = rx->loss_eval_cursor++;
        if (rx->seen_orig[s & NF_DEDUP_MASK] == s + 1U) {
            rx->win_pre_rx++;
            rx->cur_loss_run = 0U;
        } else {
            rx->win_pre_lost++;
            rx->cur_loss_run++;
            if (rx->cur_loss_run > rx->win_max_burst)
                rx->win_max_burst = rx->cur_loss_run;
        }
    }
}

static void rx_hold_insert(struct rx_state *rx, uint32_t seq, const uint8_t *payload,
                           uint16_t len, uint64_t now)
{
    struct hold_slot *hs = &rx->hold[seq & NF_DEDUP_MASK];
    if (hs->seq_p1 == seq + 1U) return;
    hs->seq_p1 = seq + 1U;
    hs->len = len;
    hs->arrive_us = now;
    if (len > 0) memcpy(hs->data, payload, len);
}

static void rx_flush_inorder(struct rx_state *rx, int local_fd,
                             const struct sockaddr_in *local_peer, int has_peer,
                             uint64_t now)
{
    if (!rx->seq_inited) return;

    uint64_t hold_limit = NF_HOLD_UNCODED_US;
    if (rx->last_parity_rx_us > 0 && now - rx->last_parity_rx_us < 300000ULL) {
        if (rx->last_parity_span <= 1U)      hold_limit = NF_HOLD_SPAN1_US;
        else if (rx->last_parity_span == 2U) hold_limit = NF_HOLD_SPAN2_US;
        else                                 hold_limit = NF_HOLD_SPAN3_US;
    }

    for (;;) {
        /* 1. Immediately flush all consecutive ready packets starting at deliver_cursor */
        while (rx->deliver_cursor <= rx->highest_solver_seq) {
            uint32_t s = rx->deliver_cursor;
            struct hold_slot *hs = &rx->hold[s & NF_DEDUP_MASK];
            if (hs->seq_p1 != s + 1U)
                break;
            if (rx->delivered[s & NF_DEDUP_MASK] != s + 1U) {
                rx->delivered[s & NF_DEDUP_MASK] = s + 1U;
                if (has_peer) {
                    sendto(local_fd, hs->data, hs->len, 0,
                           (const struct sockaddr *)local_peer, sizeof(*local_peer));
                }
            }
            hs->seq_p1 = 0U;
            rx->deliver_cursor++;
            rx->gap_start_us = 0ULL;
        }

        /* 2. If caught up, nothing waiting -> done */
        if (rx->deliver_cursor > rx->highest_solver_seq) {
            rx->gap_start_us = 0ULL;
            break;
        }

        /* 3. Find earliest waiting packet strictly after deliver_cursor to measure true gap age */
        uint32_t next_ready = rx->deliver_cursor + 1U;
        uint32_t scan_lim = rx->highest_solver_seq;
        if (scan_lim > rx->deliver_cursor + NF_HOLD_MAX_SPAN)
            scan_lim = rx->deliver_cursor + NF_HOLD_MAX_SPAN;
        uint64_t earliest_wait_us = 0ULL;
        while (next_ready <= scan_lim) {
            struct hold_slot *hs = &rx->hold[next_ready & NF_DEDUP_MASK];
            if (hs->seq_p1 == next_ready + 1U) {
                earliest_wait_us = hs->arrive_us;
                break;
            }
            next_ready++;
        }
        if (earliest_wait_us == 0ULL) {
            /* No packet is actually buffered behind deliver_cursor yet (tail loss only) */
            if (rx->gap_start_us == 0ULL) rx->gap_start_us = now;
            if (now - rx->gap_start_us < hold_limit) break;
            earliest_wait_us = rx->gap_start_us;
        } else {
            rx->gap_start_us = earliest_wait_us;
        }

        uint32_t span = rx->highest_solver_seq - rx->deliver_cursor;
        if ((now >= earliest_wait_us && (now - earliest_wait_us >= hold_limit)) || (span >= NF_HOLD_MAX_SPAN)) {
            /* Deadline expired: skip ENTIRE contiguous unrecovered gap in ONE shot (zero cascade stall) */
            while (rx->deliver_cursor <= rx->highest_solver_seq) {
                uint32_t s = rx->deliver_cursor;
                if (rx->hold[s & NF_DEDUP_MASK].seq_p1 == s + 1U)
                    break;
                if (rx->delivered[s & NF_DEDUP_MASK] != s + 1U) {
                    rx->unrecovered_pkts++;
                    rx->win_unrecovered++;
                }
                rx->deliver_cursor++;
            }
            rx->gap_start_us = 0ULL;
            continue;
        }
        break;
    }
}

static void rx_harvest_recovered(struct rx_state *rx, int local_fd,
                                 const struct sockaddr_in *local_peer, int has_peer,
                                 uint32_t active_start, uint32_t active_end, uint64_t now)
{
    uint8_t out_buf[GF256_MAX_PAYLOAD];
    uint16_t out_len = 0;

    for (uint32_t seq = active_start; seq <= active_end; seq++) {
        if (rx->delivered[seq & NF_DEDUP_MASK] == seq + 1U)
            continue;
        if (rx->hold[seq & NF_DEDUP_MASK].seq_p1 == seq + 1U)
            continue;
        if (!gf256_dec_get_media(&rx->dec, seq, out_buf, &out_len))
            continue;
        if (out_len < 12U || out_len > GF256_MAX_PAYLOAD || (out_buf[0] & 0xC0U) != 0x80U)
            continue;

        rx->gf256_recovered_pkts++;
        rx->gf256_recovered_bytes += out_len;
        rx->win_recovered++;
        if (seq < rx->deliver_cursor) {
            /* Late GF(256) recovery after hold timeout: still deliver immediately once */
            rx->delivered[seq & NF_DEDUP_MASK] = seq + 1U;
            if (has_peer) {
                sendto(local_fd, out_buf, out_len, 0,
                       (const struct sockaddr *)local_peer, sizeof(*local_peer));
            }
        } else {
            rx_hold_insert(rx, seq, out_buf, out_len, now);
        }
    }
}

static void rx_maybe_send_feedback(struct rx_state *rx, int wan_fd,
                                   const struct sockaddr_in *wan_peer, uint64_t now)
{
    if (!rx->seq_inited || now - rx->last_fb_sent_us < 20000ULL)
        return;
    rx->last_fb_sent_us = now;

    uint8_t fb[NF_PKT_FB_LEN];
    memset(fb, 0, sizeof(fb));
    put_be16(&fb[0], NF_WIRE_MAGIC);
    fb[2] = NF_PKT_FEEDBACK;
    fb[3] = 0U;

    uint32_t hold_us = (rx->last_media_rx_us > 0 && now >= rx->last_media_rx_us)
                           ? (uint32_t)(now - rx->last_media_rx_us)
                           : 0U;
    put_be32(&fb[4], rx->last_media_tx_ts);
    put_be32(&fb[8], hold_us);
    put_be32(&fb[12], rx->cur_qdelay_us);
    put_be32(&fb[16], rx->win_pre_rx);
    put_be32(&fb[20], rx->win_pre_lost);
    put_be16(&fb[24], (uint16_t)(rx->win_max_burst > 65535U ? 65535U : rx->win_max_burst));
    put_be16(&fb[26], (uint16_t)(rx->win_recovered > 65535U ? 65535U : rx->win_recovered));
    put_be16(&fb[28], (uint16_t)(rx->win_unrecovered > 65535U ? 65535U : rx->win_unrecovered));
    put_be32(&fb[30], rx->deliv_kbps);
    /* Send deliver_cursor so TX prunes already-delivered/expired packets from its sliding window */
    put_be32(&fb[34], rx->deliver_cursor);
    put_be32(&fb[38], rx->fb_seq++);

    ssize_t sent = sendto(wan_fd, fb, sizeof(fb), 0,
                          (const struct sockaddr *)wan_peer, sizeof(*wan_peer));
    if (sent > 0) {
        rx->fb_sent_pkts++;
        rx->fb_sent_bytes += sizeof(fb);
    }

    rx->win_pre_rx = 0U;
    rx->win_pre_lost = 0U;
    rx->win_max_burst = 0U;
    rx->win_recovered = 0U;
    rx->win_unrecovered = 0U;
}

/* ------------------------------------------------------------------------- */
/* JSON Stats Writer                                                         */
/* ------------------------------------------------------------------------- */

static void write_tx_stats_json(const char *path, const struct tx_state *tx)
{
    if (!path || !path[0]) return;
    FILE *fp = fopen(path, "w");
    if (!fp) return;
    uint32_t p50 = 0, p99 = 0;
    lat_percentiles(&tx->lat, &p50, &p99);

    uint64_t total_fwd_wire = tx->media_orig_bytes + tx->media_hdr_bytes +
                              tx->parity_payload_bytes + tx->parity_hdr_bytes +
                              tx->pass_fwd_bytes + tx->pass_fwd_hdr_bytes;
    double mean_pq = (tx->ctrl_steps > 0)
                         ? (100.0 * (double)tx->parity_q8_sum / (256.0 * (double)tx->ctrl_steps))
                         : 0.0;
    double mean_sw = (tx->ctrl_steps > 0)
                         ? ((double)tx->span_w_sum / (double)tx->ctrl_steps)
                         : 1.0;
    double infer_us = (tx->infer_count > 0)
                          ? ((double)tx->infer_us_sum / (double)tx->infer_count)
                          : 0.0;

    fprintf(fp, "{\n");
    fprintf(fp, "  \"role\": \"tx\",\n");
    fprintf(fp, "  \"media_orig_pkts\": %llu,\n", (unsigned long long)tx->media_orig_pkts);
    fprintf(fp, "  \"media_orig_bytes\": %llu,\n", (unsigned long long)tx->media_orig_bytes);
    fprintf(fp, "  \"media_hdr_bytes\": %llu,\n", (unsigned long long)tx->media_hdr_bytes);
    fprintf(fp, "  \"parity_pkts\": %llu,\n", (unsigned long long)tx->parity_pkts);
    fprintf(fp, "  \"parity_payload_bytes\": %llu,\n", (unsigned long long)tx->parity_payload_bytes);
    fprintf(fp, "  \"parity_hdr_bytes\": %llu,\n", (unsigned long long)tx->parity_hdr_bytes);
    fprintf(fp, "  \"passthrough_fwd_pkts\": %llu,\n", (unsigned long long)tx->pass_fwd_pkts);
    fprintf(fp, "  \"passthrough_fwd_bytes\": %llu,\n", (unsigned long long)tx->pass_fwd_bytes);
    fprintf(fp, "  \"passthrough_fwd_hdr_bytes\": %llu,\n", (unsigned long long)tx->pass_fwd_hdr_bytes);
    fprintf(fp, "  \"passthrough_rev_pkts\": %llu,\n", (unsigned long long)tx->pass_rev_pkts);
    fprintf(fp, "  \"passthrough_rev_bytes\": %llu,\n", (unsigned long long)tx->pass_rev_bytes);
    fprintf(fp, "  \"total_fwd_wire_bytes\": %llu,\n", (unsigned long long)total_fwd_wire);
    fprintf(fp, "  \"fb_rx_pkts\": %u,\n", tx->fb_received);
    fprintf(fp, "  \"fb_rx_bytes\": %llu,\n", (unsigned long long)tx->fb_rx_bytes);
    fprintf(fp, "  \"oversize_bypass_pkts\": %llu,\n", (unsigned long long)tx->oversize_bypass_pkts);
    fprintf(fp, "  \"stale_parity_dropped\": %llu,\n", (unsigned long long)tx->stale_parity_dropped);
    fprintf(fp, "  \"ctrl_steps\": %llu,\n", (unsigned long long)tx->ctrl_steps);
    fprintf(fp, "  \"mean_parity_pct\": %.3f,\n", mean_pq);
    fprintf(fp, "  \"mean_span_w\": %.3f,\n", mean_sw);
    fprintf(fp, "  \"infer_count\": %llu,\n", (unsigned long long)tx->infer_count);
    fprintf(fp, "  \"infer_us_mean\": %.3f,\n", infer_us);
    fprintf(fp, "  \"proc_lat_us_p50\": %u,\n", p50);
    fprintf(fp, "  \"proc_lat_us_p99\": %u,\n", p99);
    fprintf(fp, "  \"trace\": [\n");
    for (uint32_t i = 0; i < tx->trace_len; i++) {
        const struct trace_point *tp = &tx->trace[i];
        fprintf(fp,
                "    {\"t_ms\":%u,\"parity_pct\":%.1f,\"span\":%u,\"rtt_ms\":%u,"
                "\"qdelay_ms\":%u,\"pre_loss_pct\":%.1f,\"burst\":%u,"
                "\"deliv_def_pct\":%d,\"off_kbps\":%u,\"deliv_kbps\":%u,\"recov\":%u}%s\n",
                tp->t_ms, 100.0 * (double)tp->parity_q8 / 256.0, tp->span_w,
                tp->rtt_ms, tp->qdelay_ms, (double)tp->pre_loss_pm / 10.0,
                tp->max_burst, tp->deliv_def_pct, tp->offered_kbps,
                tp->deliv_kbps, tp->recovered_cum,
                (i + 1U < tx->trace_len) ? "," : "");
    }
    fprintf(fp, "  ]\n}\n");
    fclose(fp);
}

static void write_rx_stats_json(const char *path, const struct rx_state *rx)
{
    if (!path || !path[0]) return;
    FILE *fp = fopen(path, "w");
    if (!fp) return;
    uint32_t p50 = 0, p99 = 0;
    lat_percentiles(&rx->lat, &p50, &p99);

    fprintf(fp, "{\n");
    fprintf(fp, "  \"role\": \"rx\",\n");
    fprintf(fp, "  \"media_orig_rx_pkts\": %llu,\n", (unsigned long long)rx->media_orig_rx_pkts);
    fprintf(fp, "  \"media_orig_rx_bytes\": %llu,\n", (unsigned long long)rx->media_orig_rx_bytes);
    fprintf(fp, "  \"parity_rx_pkts\": %llu,\n", (unsigned long long)rx->parity_rx_pkts);
    fprintf(fp, "  \"parity_rx_bytes\": %llu,\n", (unsigned long long)rx->parity_rx_bytes);
    fprintf(fp, "  \"gf256_recovered_pkts\": %llu,\n", (unsigned long long)rx->gf256_recovered_pkts);
    fprintf(fp, "  \"gf256_recovered_bytes\": %llu,\n", (unsigned long long)rx->gf256_recovered_bytes);
    fprintf(fp, "  \"dup_suppressed_pkts\": %llu,\n", (unsigned long long)rx->dup_suppressed_pkts);
    fprintf(fp, "  \"unrecovered_pkts\": %llu,\n", (unsigned long long)rx->unrecovered_pkts);
    fprintf(fp, "  \"corrupt_crc_pkts\": %llu,\n", (unsigned long long)rx->corrupt_crc_pkts);
    fprintf(fp, "  \"passthrough_fwd_pkts\": %llu,\n", (unsigned long long)rx->pass_fwd_pkts);
    fprintf(fp, "  \"passthrough_fwd_bytes\": %llu,\n", (unsigned long long)rx->pass_fwd_bytes);
    fprintf(fp, "  \"passthrough_rev_pkts\": %llu,\n", (unsigned long long)rx->pass_rev_pkts);
    fprintf(fp, "  \"passthrough_rev_bytes\": %llu,\n", (unsigned long long)rx->pass_rev_bytes);
    fprintf(fp, "  \"fb_sent_pkts\": %llu,\n", (unsigned long long)rx->fb_sent_pkts);
    fprintf(fp, "  \"fb_sent_bytes\": %llu,\n", (unsigned long long)rx->fb_sent_bytes);
    fprintf(fp, "  \"proc_lat_us_p50\": %u,\n", p50);
    fprintf(fp, "  \"proc_lat_us_p99\": %u\n", p99);
    fprintf(fp, "}\n");
    fclose(fp);
}

/* ------------------------------------------------------------------------- */
/* Event Loops (TX & RX)                                                     */
/* ------------------------------------------------------------------------- */

static int run_tx(int local_fd, int wan_fd, const struct sockaddr_in *wan_peer,
                  struct tx_state *tx, const char *stats_out)
{
    struct sockaddr_in local_peer;
    int has_local_peer = 0;
    uint8_t rxbuf[NF_MAX_UDP_BUF];
    uint8_t txbuf[NF_MAX_UDP_BUF];

    tx->start_us = now_us();
    tx->rate_win_start_us = tx->start_us;
    tx->last_trace_us = tx->start_us;

    struct pollfd pfds[2];
    pfds[0].fd = local_fd;
    pfds[0].events = POLLIN;
    pfds[1].fd = wan_fd;
    pfds[1].events = POLLIN;

    while (!g_stop) {
        int timeout_ms = (tx->pq_head < tx->pq_tail) ? 1 : 5;
        int rc = poll(pfds, 2, timeout_ms);
        uint64_t now = now_us();

        if (rc > 0 && (pfds[0].revents & POLLIN)) {
            for (;;) {
                struct sockaddr_in src;
                socklen_t slen = sizeof(src);
                ssize_t n = recvfrom(local_fd, rxbuf, sizeof(rxbuf), 0,
                                     (struct sockaddr *)&src, &slen);
                if (n < 0) {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    break;
                }
                uint64_t t_in = now_us();
                local_peer = src;
                has_local_peer = 1;

                uint32_t ssrc = 0, rtp_ts = 0;
                uint16_t rtp_seq = 0;
                int marker = 0;
                int is_media = classify_srtp_media(rxbuf, (size_t)n, &ssrc, &rtp_ts, &rtp_seq, &marker);

                if (!is_media || (size_t)n > GF256_MAX_PAYLOAD) {
                    if (is_media && (size_t)n > GF256_MAX_PAYLOAD)
                        tx->oversize_bypass_pkts++;
                    put_be16(&txbuf[0], NF_WIRE_MAGIC);
                    txbuf[2] = NF_PKT_PASSTHROUGH;
                    txbuf[3] = 0U;
                    memcpy(&txbuf[NF_HDR_PASS_LEN], rxbuf, (size_t)n);
                    sendto(wan_fd, txbuf, NF_HDR_PASS_LEN + (size_t)n, 0,
                           (const struct sockaddr *)wan_peer, sizeof(*wan_peer));
                    tx->pass_fwd_pkts++;
                    tx->pass_fwd_bytes += (uint64_t)n;
                    tx->pass_fwd_hdr_bytes += NF_HDR_PASS_LEN;
                    lat_record(&tx->lat, (uint32_t)(now_us() - t_in));
                    continue;
                }

                if (!tx->primary_ssrc_set && n >= 100) {
                    tx->primary_ssrc_set = 1;
                    tx->primary_ssrc = ssrc;
                    tx->cur_rtp_ts = rtp_ts;
                }
                if (tx->cur_frame_pkts > 0 && ssrc == tx->primary_ssrc && rtp_ts != tx->cur_rtp_ts) {
                    tx_finalize_frame(tx, t_in);
                    tx->cur_rtp_ts = rtp_ts;
                }
                if (tx->cur_frame_pkts == 0) {
                    tx->cur_frame_start_seq = tx->next_media_seq;
                    tx->cur_frame_start_us = t_in;
                }

                uint32_t seq = tx->next_media_seq++;
                size_t wire_len = NF_HDR_MEDIA_LEN + (size_t)n;
                put_be16(&txbuf[0], NF_WIRE_MAGIC);
                txbuf[2] = NF_PKT_MEDIA;
                txbuf[3] = (uint8_t)(marker ? 1U : 0U);
                put_be32(&txbuf[4], seq);
                put_be32(&txbuf[8], tx->cur_frame_id);
                put_be32(&txbuf[12], (uint32_t)(t_in & 0xFFFFFFFFULL));
                memcpy(&txbuf[NF_HDR_MEDIA_LEN], rxbuf, (size_t)n);

                sendto(wan_fd, txbuf, wire_len, 0,
                       (const struct sockaddr *)wan_peer, sizeof(*wan_peer));

                gf256_enc_add_media(&tx->enc, seq, rxbuf, (uint16_t)n);

                tx->media_orig_pkts++;
                tx->media_orig_bytes += (uint64_t)n;
                tx->media_hdr_bytes += NF_HDR_MEDIA_LEN;
                tx->cur_frame_pkts++;
                tx->cur_frame_bytes += (uint32_t)n;
                tx_account_offered_wire(tx, wire_len, t_in);

                if ((marker && ssrc == tx->primary_ssrc) || tx->cur_frame_pkts >= 24U) {
                    tx_finalize_frame(tx, t_in);
                }

                lat_record(&tx->lat, (uint32_t)(now_us() - t_in));
            }
        }

        if (rc > 0 && (pfds[1].revents & POLLIN)) {
            for (;;) {
                ssize_t n = recvfrom(wan_fd, rxbuf, sizeof(rxbuf), 0, NULL, NULL);
                if (n < 0) {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    break;
                }
                if (n < (ssize_t)NF_HDR_PASS_LEN || get_be16(&rxbuf[0]) != NF_WIRE_MAGIC)
                    continue;
                uint8_t ptype = rxbuf[2];
                if (ptype == NF_PKT_PASSTHROUGH) {
                    size_t plen = (size_t)n - NF_HDR_PASS_LEN;
                    tx->pass_rev_pkts++;
                    tx->pass_rev_bytes += plen;
                    if (has_local_peer) {
                        sendto(local_fd, &rxbuf[NF_HDR_PASS_LEN], plen, 0,
                               (const struct sockaddr *)&local_peer, sizeof(local_peer));
                    }
                } else if (ptype == NF_PKT_FEEDBACK) {
                    tx_handle_feedback(tx, rxbuf, (size_t)n, now_us());
                }
            }
        }

        now = now_us();
        if (tx->cur_frame_pkts > 0 && (now - tx->cur_frame_start_us >= 25000ULL)) {
            tx_finalize_frame(tx, now);
        }
        tx_drain_parity_queue(tx, wan_fd, wan_peer, now);
    }

    write_tx_stats_json(stats_out, tx);
    return 0;
}

static int run_rx(int local_fd, int wan_fd, const struct sockaddr_in *wan_peer,
                  struct rx_state *rx, const char *stats_out)
{
    struct sockaddr_in local_peer;
    int has_local_peer = 0;
    uint8_t rxbuf[NF_MAX_UDP_BUF];
    uint8_t txbuf[NF_MAX_UDP_BUF];

    uint64_t t0 = now_us();
    rx->last_fb_sent_us = t0;
    rx->deliv_win_start_us = t0;

    struct pollfd pfds[2];
    pfds[0].fd = wan_fd;
    pfds[0].events = POLLIN;
    pfds[1].fd = local_fd;
    pfds[1].events = POLLIN;

    while (!g_stop) {
        int timeout_ms = (rx->gap_start_us != 0ULL) ? 1 : 4;
        int rc = poll(pfds, 2, timeout_ms);

        /* Reverse path (Chrome RX -> Chrome TX: STUN/DTLS/SRTCP) gets immediate priority */
        if (rc > 0 && (pfds[1].revents & POLLIN)) {
            for (;;) {
                struct sockaddr_in src;
                socklen_t slen = sizeof(src);
                ssize_t n = recvfrom(local_fd, rxbuf, sizeof(rxbuf), 0,
                                     (struct sockaddr *)&src, &slen);
                if (n < 0) {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    break;
                }
                local_peer = src;
                has_local_peer = 1;

                put_be16(&txbuf[0], NF_WIRE_MAGIC);
                txbuf[2] = NF_PKT_PASSTHROUGH;
                txbuf[3] = 0U;
                memcpy(&txbuf[NF_HDR_PASS_LEN], rxbuf, (size_t)n);
                sendto(wan_fd, txbuf, NF_HDR_PASS_LEN + (size_t)n, 0,
                       (const struct sockaddr *)wan_peer, sizeof(*wan_peer));
                rx->pass_rev_pkts++;
                rx->pass_rev_bytes += (uint64_t)n;
            }
        }

        /* Forward path (WAN -> RX proxy -> Chrome RX) */
        if (rc > 0 && (pfds[0].revents & POLLIN)) {
            for (;;) {
                ssize_t n = recvfrom(wan_fd, rxbuf, sizeof(rxbuf), 0, NULL, NULL);
                if (n < 0) {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    break;
                }
                uint64_t t_in = now_us();
                if (n < (ssize_t)NF_HDR_PASS_LEN || get_be16(&rxbuf[0]) != NF_WIRE_MAGIC)
                    continue;

                uint8_t ptype = rxbuf[2];
                if (ptype == NF_PKT_PASSTHROUGH) {
                    size_t plen = (size_t)n - NF_HDR_PASS_LEN;
                    rx->pass_fwd_pkts++;
                    rx->pass_fwd_bytes += plen;
                    if (has_local_peer) {
                        sendto(local_fd, &rxbuf[NF_HDR_PASS_LEN], plen, 0,
                               (const struct sockaddr *)&local_peer, sizeof(local_peer));
                    }
                    lat_record(&rx->lat, (uint32_t)(now_us() - t_in));
                    continue;
                }

                rx->deliv_win_bytes += (uint64_t)n;
                if (t_in - rx->deliv_win_start_us >= 200000ULL) {
                    uint64_t dt = t_in - rx->deliv_win_start_us;
                    uint32_t inst_k = (uint32_t)((rx->deliv_win_bytes * 8000ULL) / dt);
                    rx->deliv_kbps = (rx->deliv_kbps == 0U) ? inst_k : ((rx->deliv_kbps * 3U + inst_k) >> 2);
                    rx->deliv_win_start_us = t_in;
                    rx->deliv_win_bytes = 0;
                }

                if (ptype == NF_PKT_MEDIA) {
                    if ((size_t)n <= NF_HDR_MEDIA_LEN) continue;
                    uint32_t seq = get_be32(&rxbuf[4]);
                    uint32_t tx_ts = get_be32(&rxbuf[12]);
                    size_t plen = (size_t)n - NF_HDR_MEDIA_LEN;
                    if (plen > GF256_MAX_PAYLOAD) continue;

                    rx->media_orig_rx_pkts++;
                    rx->media_orig_rx_bytes += plen;
                    rx->last_media_tx_ts = tx_ts;
                    rx->last_media_rx_us = t_in;
                    rx_update_owd(rx, tx_ts, t_in);

                    if (!rx->seq_inited) {
                        rx->seq_inited = 1;
                        rx->highest_orig_seq = seq;
                        rx->highest_solver_seq = seq;
                        rx->deliver_cursor = seq;
                        rx->loss_eval_cursor = seq;
                    } else {
                        if (seq > rx->highest_orig_seq) rx->highest_orig_seq = seq;
                        if (seq > rx->highest_solver_seq) rx->highest_solver_seq = seq;
                    }
                    rx->seen_orig[seq & NF_DEDUP_MASK] = seq + 1U;
                    rx_advance_loss_eval(rx);

                    /* Insert into GF(256) decoder */
                    gf256_dec_add_media(&rx->dec, seq, &rxbuf[NF_HDR_MEDIA_LEN], (uint16_t)plen);

                    if (rx->delivered[seq & NF_DEDUP_MASK] == seq + 1U) {
                        rx->dup_suppressed_pkts++;
                    } else if (seq < rx->deliver_cursor) {
                        /* Late original packet arrived after hold timeout: deliver immediately once */
                        rx->delivered[seq & NF_DEDUP_MASK] = seq + 1U;
                        if (has_local_peer) {
                            sendto(local_fd, &rxbuf[NF_HDR_MEDIA_LEN], plen, 0,
                                   (const struct sockaddr *)&local_peer, sizeof(local_peer));
                        }
                    } else {
                        rx_hold_insert(rx, seq, &rxbuf[NF_HDR_MEDIA_LEN], (uint16_t)plen, t_in);
                    }

                    /* Solve any pending holes & flush in order */
                    if (rx->deliver_cursor <= rx->highest_solver_seq) {
                        uint32_t a_end = rx->highest_solver_seq;
                        uint32_t a_start = (a_end >= NF_MAX_WIN_PKTS) ? (a_end - NF_MAX_WIN_PKTS + 1U) : 0U;
                        if (gf256_dec_solve(&rx->dec, a_start, a_end) > 0) {
                            rx_harvest_recovered(rx, local_fd, &local_peer, has_local_peer, a_start, a_end, t_in);
                        }
                    }
                    rx_flush_inorder(rx, local_fd, &local_peer, has_local_peer, t_in);
                    lat_record(&rx->lat, (uint32_t)(now_us() - t_in));
                } else if (ptype == NF_PKT_PARITY) {
                    if ((size_t)n <= NF_HDR_PARITY_LEN) continue;
                    uint32_t pseq = get_be32(&rxbuf[4]);
                    uint32_t win_start = get_be32(&rxbuf[8]);
                    uint32_t win_end = get_be32(&rxbuf[12]);
                    uint32_t rx_crc = get_be32(&rxbuf[20]);
                    size_t slen = (size_t)n - NF_HDR_PARITY_LEN;
                    if (slen < 2U || slen > GF256_SYM_BYTES) continue;

                    if (crc32_calc(&rxbuf[NF_HDR_PARITY_LEN], slen) != rx_crc) {
                        rx->corrupt_crc_pkts++;
                        continue;
                    }

                    rx->parity_rx_pkts++;
                    rx->parity_rx_bytes += slen;
                    rx->last_parity_rx_us = t_in;
                    rx->last_parity_span = rxbuf[3];

                    if (!rx->seq_inited) {
                        rx->seq_inited = 1;
                        rx->highest_orig_seq = win_start;
                        rx->highest_solver_seq = win_end;
                        rx->deliver_cursor = win_start;
                        rx->loss_eval_cursor = win_start;
                    } else if (win_end > rx->highest_solver_seq && (win_end - rx->highest_solver_seq) < 128U) {
                        rx->highest_solver_seq = win_end;
                    }

                    gf256_dec_add_parity(&rx->dec, pseq, win_start, win_end,
                                         &rxbuf[NF_HDR_PARITY_LEN], (uint16_t)slen);

                    uint32_t a_end = rx->highest_solver_seq;
                    if (win_end > a_end && (win_end - a_end) < 128U) a_end = win_end;
                    uint32_t a_start = (a_end >= NF_MAX_WIN_PKTS) ? (a_end - NF_MAX_WIN_PKTS + 1U) : 0U;

                    if (gf256_dec_solve(&rx->dec, a_start, a_end) > 0) {
                        rx_harvest_recovered(rx, local_fd, &local_peer, has_local_peer, a_start, a_end, t_in);
                    }
                    rx_flush_inorder(rx, local_fd, &local_peer, has_local_peer, t_in);
                    lat_record(&rx->lat, (uint32_t)(now_us() - t_in));
                }
            }
        }

        uint64_t now = now_us();
        rx_flush_inorder(rx, local_fd, &local_peer, has_local_peer, now);
        rx_maybe_send_feedback(rx, wan_fd, wan_peer, now);
    }

    write_rx_stats_json(stats_out, rx);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* CLI Entry Point                                                           */
/* ------------------------------------------------------------------------- */

static enum nf_mode parse_mode(const char *s)
{
    if (strcmp(s, "uncoded") == 0)        return MODE_UNCODED;
    if (strcmp(s, "static20") == 0)       return MODE_STATIC20;
    if (strcmp(s, "static35") == 0)       return MODE_STATIC35;
    if (strcmp(s, "heuristic") == 0)      return MODE_HEURISTIC;
    if (strcmp(s, "neurofec") == 0)       return MODE_NEUROFEC;
    if (strcmp(s, "ablation_no_h") == 0)  return MODE_ABLATION_NO_H;
    if (strcmp(s, "ablation_fixed") == 0) return MODE_ABLATION_FIXED;
    fprintf(stderr, "Unknown --mode '%s'\n", s);
    exit(2);
}

int main(int argc, char **argv)
{
    enum nf_role role = ROLE_TX;
    enum nf_mode mode = MODE_UNCODED;
    const char *local_bind_str = NULL;
    const char *wan_bind_str = NULL;
    const char *wan_peer_str = NULL;
    const char *weights_path = NULL;
    const char *stats_out = NULL;
    int override_parity_pct = -1;
    int override_span = -1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--role") == 0 && i + 1 < argc) {
            role = (strcmp(argv[++i], "rx") == 0) ? ROLE_RX : ROLE_TX;
        } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            mode = parse_mode(argv[++i]);
        } else if (strcmp(argv[i], "--local-bind") == 0 && i + 1 < argc) {
            local_bind_str = argv[++i];
        } else if (strcmp(argv[i], "--wan-bind") == 0 && i + 1 < argc) {
            wan_bind_str = argv[++i];
        } else if (strcmp(argv[i], "--wan-peer") == 0 && i + 1 < argc) {
            wan_peer_str = argv[++i];
        } else if (strcmp(argv[i], "--weights") == 0 && i + 1 < argc) {
            weights_path = argv[++i];
        } else if (strcmp(argv[i], "--stats-out") == 0 && i + 1 < argc) {
            stats_out = argv[++i];
        } else if (strcmp(argv[i], "--parity-pct") == 0 && i + 1 < argc) {
            override_parity_pct = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--span") == 0 && i + 1 < argc) {
            override_span = atoi(argv[++i]);
        }
    }

    if (!local_bind_str || !wan_bind_str || !wan_peer_str) {
        fprintf(stderr,
                "Usage: %s --role tx|rx --mode uncoded|static20|static35|heuristic|neurofec|ablation_no_h|ablation_fixed "
                "--local-bind IP:PORT --wan-bind IP:PORT --wan-peer IP:PORT [--weights FILE] [--stats-out FILE]\n",
                argv[0]);
        return 2;
    }

    struct sockaddr_in local_bind, wan_bind, wan_peer;
    if (parse_addr(local_bind_str, &local_bind) != 0 ||
        parse_addr(wan_bind_str, &wan_bind) != 0 ||
        parse_addr(wan_peer_str, &wan_peer) != 0) {
        fprintf(stderr, "Invalid IP:PORT address argument\n");
        return 2;
    }

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    crc32_init();
    gf256_init_tables();

    int local_fd = make_udp_socket(&local_bind);
    int wan_fd = make_udp_socket(&wan_bind);
    if (local_fd < 0 || wan_fd < 0) {
        perror("socket/bind");
        return 1;
    }

    int rc = 0;
    if (role == ROLE_TX) {
        struct tx_state *tx = calloc(1, sizeof(*tx));
        if (!tx) return 1;
        tx->mode = mode;
        tx->override_parity_pct = override_parity_pct;
        tx->override_span = override_span;
        gf256_enc_init(&tx->enc);
        if (weights_path) {
            if (load_weights(weights_path, &tx->weights) != 0) {
                fprintf(stderr, "Failed to load valid 20,476-byte NeuroFEC weights: %s\n", weights_path);
                free(tx);
                return 1;
            }
            tx->has_weights = 1;
        }
        rc = run_tx(local_fd, wan_fd, &wan_peer, tx, stats_out);
        free(tx);
    } else {
        struct rx_state *rx = calloc(1, sizeof(*rx));
        if (!rx) return 1;
        gf256_dec_init(&rx->dec);
        rc = run_rx(local_fd, wan_fd, &wan_peer, rx, stats_out);
        free(rx);
    }

    close(local_fd);
    close(wan_fd);
    return rc;
}
