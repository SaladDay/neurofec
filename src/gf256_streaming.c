#include "gf256_streaming.h"

#include <string.h>

static uint8_t g_gf_exp[512];
static uint8_t g_gf_log[256];
static uint8_t g_gf_inv[256];
static uint8_t g_gf_mul_tbl[256][256];
static int     g_gf_inited = 0;

void gf256_init_tables(void)
{
    if (g_gf_inited)
        return;

    uint32_t x = 1;
    for (int i = 0; i < 255; i++) {
        g_gf_exp[i] = (uint8_t)x;
        g_gf_exp[i + 255] = (uint8_t)x;
        g_gf_log[x] = (uint8_t)i;
        x <<= 1;
        if (x & 0x100U)
            x ^= 0x11DU;
    }
    g_gf_exp[510] = g_gf_exp[0];
    g_gf_exp[511] = g_gf_exp[1];
    g_gf_log[0] = 0;

    g_gf_inv[0] = 0;
    for (int a = 1; a < 256; a++)
        g_gf_inv[a] = g_gf_exp[255 - g_gf_log[a]];

    for (int a = 0; a < 256; a++) {
        g_gf_mul_tbl[a][0] = 0;
        g_gf_mul_tbl[0][a] = 0;
    }
    for (int a = 1; a < 256; a++) {
        int la = g_gf_log[a];
        for (int b = 1; b < 256; b++) {
            g_gf_mul_tbl[a][b] = g_gf_exp[la + g_gf_log[b]];
        }
    }
    g_gf_inited = 1;
}

static inline uint8_t gf_mul(uint8_t a, uint8_t b)
{
    return g_gf_mul_tbl[a][b];
}

static inline uint8_t gf_cauchy(uint32_t parity_seq, uint32_t media_seq)
{
    uint8_t xr = (uint8_t)(128U + (parity_seq & 127U));
    uint8_t yc = (uint8_t)(media_seq & 127U);
    return g_gf_inv[(uint8_t)(xr ^ yc)];
}

static void gf_mul_add_vec(uint8_t *dst, const uint8_t *src, uint8_t coeff, size_t n)
{
    if (coeff == 0U)
        return;
    if (coeff == 1U) {
        for (size_t i = 0; i < n; i++)
            dst[i] ^= src[i];
        return;
    }
    const uint8_t *row = g_gf_mul_tbl[coeff];
    for (size_t i = 0; i < n; i++)
        dst[i] ^= row[src[i]];
}

static void gf_scale_vec(uint8_t *dst, uint8_t coeff, size_t n)
{
    if (coeff == 1U)
        return;
    if (coeff == 0U) {
        memset(dst, 0, n);
        return;
    }
    const uint8_t *row = g_gf_mul_tbl[coeff];
    for (size_t i = 0; i < n; i++)
        dst[i] = row[dst[i]];
}

void gf256_enc_init(struct gf256_encoder *enc)
{
    gf256_init_tables();
    memset(enc, 0, sizeof(*enc));
}

void gf256_enc_add_media(struct gf256_encoder *enc, uint32_t media_seq,
                         const uint8_t *payload, uint16_t len)
{
    if (len > GF256_MAX_PAYLOAD)
        len = GF256_MAX_PAYLOAD;
    struct gf256_media_slot *s = &enc->ring[media_seq & GF256_RING_MASK];
    s->seq = media_seq;
    s->payload_len = len;
    s->present = 1;
    s->sym[0] = (uint8_t)(len >> 8);
    s->sym[1] = (uint8_t)(len & 0xFFU);
    if (len > 0)
        memcpy(&s->sym[2], payload, len);
    if ((size_t)len + 2U < GF256_SYM_BYTES)
        memset(&s->sym[2 + len], 0, GF256_SYM_BYTES - (2U + len));
}

int gf256_enc_make_parity(struct gf256_encoder *enc,
                          uint32_t win_start, uint32_t win_end,
                          uint32_t *out_parity_seq,
                          uint8_t *out_sym, uint16_t *out_len)
{
    if (win_end < win_start || (win_end - win_start + 1U) > GF256_RING_SIZE)
        return -1;

    uint16_t max_len = 0;
    int count = 0;
    for (uint32_t seq = win_start; seq <= win_end; seq++) {
        const struct gf256_media_slot *s = &enc->ring[seq & GF256_RING_MASK];
        if (s->present && s->seq == seq) {
            uint16_t slen = (uint16_t)(s->payload_len + 2U);
            if (slen > max_len)
                max_len = slen;
            count++;
        }
    }
    if (count == 0 || max_len < 2U)
        return -1;

    uint32_t pseq = enc->next_parity_seq++;
    memset(out_sym, 0, max_len);

    for (uint32_t seq = win_start; seq <= win_end; seq++) {
        const struct gf256_media_slot *s = &enc->ring[seq & GF256_RING_MASK];
        if (!s->present || s->seq != seq)
            continue;
        uint8_t c = gf_cauchy(pseq, seq);
        gf_mul_add_vec(out_sym, s->sym, c, (size_t)(s->payload_len + 2U));
    }

    *out_parity_seq = pseq;
    *out_len = max_len;
    return 0;
}

void gf256_dec_init(struct gf256_decoder *dec)
{
    gf256_init_tables();
    memset(dec, 0, sizeof(*dec));
}

void gf256_dec_add_media(struct gf256_decoder *dec, uint32_t media_seq,
                         const uint8_t *payload, uint16_t len)
{
    if (len > GF256_MAX_PAYLOAD)
        len = GF256_MAX_PAYLOAD;
    struct gf256_media_slot *s = &dec->ring[media_seq & GF256_RING_MASK];
    if (s->present && s->seq == media_seq)
        return;
    s->seq = media_seq;
    s->payload_len = len;
    s->present = 1;
    s->sym[0] = (uint8_t)(len >> 8);
    s->sym[1] = (uint8_t)(len & 0xFFU);
    if (len > 0)
        memcpy(&s->sym[2], payload, len);
    if ((size_t)len + 2U < GF256_SYM_BYTES)
        memset(&s->sym[2 + len], 0, GF256_SYM_BYTES - (2U + len));
}

void gf256_dec_add_parity(struct gf256_decoder *dec,
                          uint32_t parity_seq,
                          uint32_t win_start, uint32_t win_end,
                          const uint8_t *sym, uint16_t sym_len)
{
    if (sym_len < 2U || sym_len > GF256_SYM_BYTES)
        return;
    struct gf256_parity_slot *p = &dec->parities[dec->parity_write_idx % GF256_MAX_PARITY];
    dec->parity_write_idx++;
    p->parity_seq = parity_seq;
    p->win_start = win_start;
    p->win_end = win_end;
    p->max_sym_len = sym_len;
    p->valid = 1;
    memcpy(p->sym, sym, sym_len);
    if (sym_len < GF256_SYM_BYTES)
        memset(&p->sym[sym_len], 0, GF256_SYM_BYTES - sym_len);
}

int gf256_dec_solve(struct gf256_decoder *dec,
                    uint32_t active_start, uint32_t active_end)
{
    if (active_end < active_start || (active_end - active_start + 1U) > GF256_RING_SIZE)
        return 0;

    /* 1. Collect all missing media sequences inside [active_start, active_end] */
    uint32_t missing[GF256_RING_SIZE];
    int n_miss = 0;
    for (uint32_t seq = active_start; seq <= active_end; seq++) {
        const struct gf256_media_slot *s = &dec->ring[seq & GF256_RING_MASK];
        if (!s->present || s->seq != seq)
            missing[n_miss++] = seq;
    }
    if (n_miss == 0)
        return 0;

    /* 2. Build linear system A * x = rhs from usable parities */
    static uint8_t A[GF256_MAX_PARITY][GF256_RING_SIZE];
    static uint8_t rhs[GF256_MAX_PARITY][GF256_SYM_BYTES];
    int n_rows = 0;
    uint16_t max_sym_len = 2U;

    for (uint32_t pi = 0; pi < GF256_MAX_PARITY; pi++) {
        const struct gf256_parity_slot *p = &dec->parities[pi];
        if (!p->valid)
            continue;
        /* Ignore parities whose window lies completely outside [active_start, active_end] */
        if (p->win_end < active_start || p->win_start > active_end)
            continue;

        /* Check if parity touches any missing packet outside [active_start, active_end] */
        int usable = 1;
        int touches_active_miss = 0;
        for (uint32_t seq = p->win_start; seq <= p->win_end; seq++) {
            const struct gf256_media_slot *s = &dec->ring[seq & GF256_RING_MASK];
            int have = (s->present && s->seq == seq);
            if (!have) {
                if (seq < active_start || seq > active_end) {
                    usable = 0;
                    break;
                }
                touches_active_miss = 1;
            }
        }
        if (!usable || !touches_active_miss)
            continue;

        /* Construct row: start from parity sym, XOR out all known media packets in window */
        memset(A[n_rows], 0, (size_t)n_miss);
        memcpy(rhs[n_rows], p->sym, p->max_sym_len);
        if (p->max_sym_len < GF256_SYM_BYTES)
            memset(&rhs[n_rows][p->max_sym_len], 0, GF256_SYM_BYTES - p->max_sym_len);
        if (p->max_sym_len > max_sym_len)
            max_sym_len = p->max_sym_len;

        int m_idx = 0;
        for (uint32_t seq = p->win_start; seq <= p->win_end; seq++) {
            uint8_t c = gf_cauchy(p->parity_seq, seq);
            const struct gf256_media_slot *s = &dec->ring[seq & GF256_RING_MASK];
            if (s->present && s->seq == seq) {
                size_t slen = (size_t)s->payload_len + 2U;
                if (slen > max_sym_len)
                    max_sym_len = (uint16_t)slen;
                gf_mul_add_vec(rhs[n_rows], s->sym, c, slen);
            } else {
                while (m_idx < n_miss && missing[m_idx] < seq)
                    m_idx++;
                if (m_idx < n_miss && missing[m_idx] == seq)
                    A[n_rows][m_idx] = c;
            }
        }
        n_rows++;
    }

    if (n_rows == 0)
        return 0;

    /* 3. Gauss-Jordan RREF over GF(256) (recovers full OR partially solvable sub-windows) */
    int pivot_row = 0;
    for (int col = 0; col < n_miss && pivot_row < n_rows; col++) {
        int sel = -1;
        for (int r = pivot_row; r < n_rows; r++) {
            if (A[r][col] != 0U) {
                sel = r;
                break;
            }
        }
        if (sel < 0)
            continue;

        if (sel != pivot_row) {
            for (int j = 0; j < n_miss; j++) {
                uint8_t tmp = A[pivot_row][j];
                A[pivot_row][j] = A[sel][j];
                A[sel][j] = tmp;
            }
            for (uint16_t b = 0; b < max_sym_len; b++) {
                uint8_t tmp = rhs[pivot_row][b];
                rhs[pivot_row][b] = rhs[sel][b];
                rhs[sel][b] = tmp;
            }
        }

        uint8_t inv_piv = g_gf_inv[A[pivot_row][col]];
        if (inv_piv != 1U) {
            for (int j = col; j < n_miss; j++)
                A[pivot_row][j] = gf_mul(A[pivot_row][j], inv_piv);
            gf_scale_vec(rhs[pivot_row], inv_piv, max_sym_len);
        }

        for (int r = 0; r < n_rows; r++) {
            if (r == pivot_row)
                continue;
            uint8_t factor = A[r][col];
            if (factor == 0U)
                continue;
            for (int j = col; j < n_miss; j++)
                A[r][j] ^= gf_mul(factor, A[pivot_row][j]);
            gf_mul_add_vec(rhs[r], rhs[pivot_row], factor, max_sym_len);
        }
        pivot_row++;
    }

    /* 4. Any row with exactly ONE non-zero entry solves that missing packet byte-for-byte */
    int recovered = 0;
    for (int r = 0; r < n_rows; r++) {
        int nz_col = -1;
        int nz_cnt = 0;
        for (int c = 0; c < n_miss; c++) {
            if (A[r][c] != 0U) {
                nz_col = c;
                nz_cnt++;
                if (nz_cnt > 1)
                    break;
            }
        }
        if (nz_cnt == 1 && nz_col >= 0) {
            if (A[r][nz_col] != 1U) {
                uint8_t inv = g_gf_inv[A[r][nz_col]];
                gf_scale_vec(rhs[r], inv, max_sym_len);
            }
            uint16_t orig_len = (uint16_t)(((uint16_t)rhs[r][0] << 8) | rhs[r][1]);
            if (orig_len <= GF256_MAX_PAYLOAD) {
                gf256_dec_add_media(dec, missing[nz_col], &rhs[r][2], orig_len);
                recovered++;
            }
        }
    }

    return recovered;
}

int gf256_dec_get_media(const struct gf256_decoder *dec, uint32_t media_seq,
                        uint8_t *out_payload, uint16_t *out_len)
{
    const struct gf256_media_slot *s = &dec->ring[media_seq & GF256_RING_MASK];
    if (!s->present || s->seq != media_seq)
        return 0;
    *out_len = s->payload_len;
    if (s->payload_len > 0 && out_payload)
        memcpy(out_payload, &s->sym[2], s->payload_len);
    return 1;
}
