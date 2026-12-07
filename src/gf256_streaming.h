#ifndef GF256_STREAMING_H
#define GF256_STREAMING_H

/*
 * GF(256) Causal Sliding-Window MDS Streaming Code (Cauchy Reed-Solomon).
 * Primitive polynomial: x^8 + x^4 + x^3 + x^2 + 1 (0x11D).
 *
 * Supports both:
 *   - Block FlexFEC (W = 1 frame, window covers current frame only)
 *   - Causal Sliding-Window Streaming FEC (W in {2, 3} frames)
 *
 * Every square submatrix of the Cauchy matrix C[r][c] = inv(x_r ^ y_c) with
 * x_r = 128 + (parity_seq & 127), y_c = (media_seq & 127) is guaranteed
 * nonsingular over GF(256), achieving optimal MDS erasure recovery.
 *
 * Decoder uses bit-exact incremental peeling + unit-propagation cascade +
 * symbolic-first RREF + 4-bit split-table SIMD (NEON / AVX2 / SSSE3).
 */

#include <stddef.h>
#include <stdint.h>

#define GF256_MAX_PAYLOAD 1360U
#define GF256_SYM_BYTES   (GF256_MAX_PAYLOAD + 2U) /* 2-byte big-endian orig_len prefix + payload */
#define GF256_RING_SIZE   128U                     /* must be power of 2 <= 128 */
#define GF256_RING_MASK   (GF256_RING_SIZE - 1U)
#define GF256_MAX_PARITY  96U                      /* active parity equations in decoder */

struct gf256_media_slot {
    uint32_t seq;
    uint16_t payload_len;
    uint8_t  present;
    uint8_t  sym[GF256_SYM_BYTES] __attribute__((aligned(32))); /* [len_hi, len_lo, payload...] */
};

struct gf256_parity_slot {
    uint32_t parity_seq;
    uint32_t win_start; /* inclusive media seq */
    uint32_t win_end;   /* inclusive media seq */
    uint64_t unk_lo;    /* unknown offsets 0..63  relative to win_start */
    uint64_t unk_hi;    /* unknown offsets 64..127 relative to win_start */
    uint16_t max_sym_len;
    uint8_t  unk_cnt;
    uint8_t  valid;
    uint8_t  sym[GF256_SYM_BYTES] __attribute__((aligned(32)));
};

struct gf256_encoder {
    struct gf256_media_slot ring[GF256_RING_SIZE];
    uint32_t next_parity_seq;
};

struct gf256_decoder {
    struct gf256_media_slot  ring[GF256_RING_SIZE];
    struct gf256_parity_slot parities[GF256_MAX_PARITY];
    uint64_t active_mask[2]; /* bit i set iff parities[i].valid */
    uint64_t unit_mask[2];   /* bit i set iff parities[i].valid && unk_cnt == 1 */
    uint32_t parity_write_idx;
};

void gf256_init_tables(void);

void gf256_enc_init(struct gf256_encoder *enc);
void gf256_enc_add_media(struct gf256_encoder *enc, uint32_t media_seq,
                         const uint8_t *payload, uint16_t len);

/*
 * Generate one Cauchy GF(256) parity symbol covering media_seq in [win_start, win_end].
 * Writes parity symbol length (<= GF256_SYM_BYTES) to *out_len and assigns *out_parity_seq.
 * Returns 0 on success, -1 on empty/invalid window.
 */
int gf256_enc_make_parity(struct gf256_encoder *enc,
                          uint32_t win_start, uint32_t win_end,
                          uint32_t *out_parity_seq,
                          uint8_t *out_sym, uint16_t *out_len);

void gf256_dec_init(struct gf256_decoder *dec);
void gf256_dec_add_media(struct gf256_decoder *dec, uint32_t media_seq,
                         const uint8_t *payload, uint16_t len);
void gf256_dec_add_parity(struct gf256_decoder *dec,
                          uint32_t parity_seq,
                          uint32_t win_start, uint32_t win_end,
                          const uint8_t *sym, uint16_t sym_len);

/*
 * Attempt exact MDS recovery over GF(256) for any missing media packets in
 * [active_start, active_end]. Newly recovered packets are inserted directly
 * into dec->ring[].
 * Returns number of newly recovered media packets (>= 0).
 */
int gf256_dec_solve(struct gf256_decoder *dec,
                    uint32_t active_start, uint32_t active_end);

/* Retrieve media packet payload if present/recovered. Returns 1 if found, 0 otherwise. */
int gf256_dec_get_media(const struct gf256_decoder *dec, uint32_t media_seq,
                        uint8_t *out_payload, uint16_t *out_len);

#endif /* GF256_STREAMING_H */
