#ifndef NEUROFEC_INFER_H
#define NEUROFEC_INFER_H

/*
 * Shared bit-exact fixed-point INT8 recurrent forward pass for NeuroFEC.
 * Zero floating-point operations, 0-LSB bit-identical to ml/fixed_point.py.
 */

#include "neurofec_common.h"

static inline int8_t nf_clamp_relu_i8(int32_t v)
{
    v &= ~(v >> 31);
    int32_t d = v - 127;
    return (int8_t)(127 + (d & (d >> 31)));
}

static inline int8_t nf_clamp_s8(int32_t v)
{
    int32_t lo = v + 128;
    v = -128 + (lo & ~(lo >> 31));
    int32_t hi = v - 127;
    return (int8_t)(127 + (hi & (hi >> 31)));
}

static inline void neurofec_infer_step(
    const struct neurofec_weights *w,
    const int8_t x[NEUROFEC_X_DIM],
    const int8_t h_prev[NEUROFEC_H_DIM],
    int8_t h_next[NEUROFEC_H_DIM],
    uint16_t *parity_q8_out,
    uint16_t *trim_q8_out,
    uint8_t  *span_w_out,
    int8_t    out_raw[NEUROFEC_OUT_DIM])
{
    int8_t  in[NEUROFEC_IN_DIM];
    uint8_t a1[NEUROFEC_L1_DIM];
    uint8_t a2[NEUROFEC_L2_DIM];

    for (int i = 0; i < NEUROFEC_X_DIM; i++)
        in[i] = x[i];
    for (int i = 0; i < NEUROFEC_H_DIM; i++)
        in[NEUROFEC_X_DIM + i] = h_prev[i];

    const uint32_t s1 = w->shift1 & 15U;
    const uint32_t s2 = w->shift2 & 15U;
    const uint32_t s3 = w->shift3 & 15U;

    /* Layer 1: 48 -> 112 */
    for (int i = 0; i < NEUROFEC_L1_DIM; i++) {
        const int8_t *row = &w->w1[i * NEUROFEC_IN_DIM];
        int32_t acc = w->b1[i];
        for (int j = 0; j < NEUROFEC_IN_DIM; j++)
            acc += (int32_t)row[j] * (int32_t)in[j];
        a1[i] = (uint8_t)nf_clamp_relu_i8(acc >> s1);
    }

    /* Leaky recurrent hidden state update (0 extra weight bytes) */
    if (w->flags & NEUROFEC_FLAG_FOURBAND_ARCH) {
        /* 4-band multi-timescale alphas packed in _reserved[0] (8 neurons/band) + rounded >>8 update */
        uint32_t packed = w->_reserved[0];
        int32_t bands[4];
        bands[0] = (int32_t)(packed & 0xFFU);
        bands[1] = (int32_t)((packed >> 8) & 0xFFU);
        bands[2] = (int32_t)((packed >> 16) & 0xFFU);
        bands[3] = (int32_t)((packed >> 24) & 0xFFU);
        for (int b = 0; b < 4; b++) {
            if (bands[b] <= 0) bands[b] = (int32_t)w->h_alpha_q8;
        }
        for (int k = 0; k < NEUROFEC_H_DIM; k++) {
            int32_t a = bands[k >> 3];
            int32_t ia = 256 - a;
            int32_t blended = (ia * (int32_t)h_prev[k] + a * (int32_t)a1[k] + 128) >> 8;
            h_next[k] = nf_clamp_relu_i8(blended);
        }
    } else {
        const int32_t alpha_fast = (int32_t)w->h_alpha_q8;
        const int32_t inv_fast = 256 - alpha_fast;
        const int32_t alpha_slow = (w->flags & NEUROFEC_FLAG_MULTISCALE_H)
                                       ? ((alpha_fast >> 2) > 0 ? (alpha_fast >> 2) : 1)
                                       : alpha_fast;
        const int32_t inv_slow = 256 - alpha_slow;
        for (int k = 0; k < NEUROFEC_H_DIM; k++) {
            int32_t a = (k < (NEUROFEC_H_DIM / 2)) ? alpha_fast : alpha_slow;
            int32_t ia = (k < (NEUROFEC_H_DIM / 2)) ? inv_fast : inv_slow;
            int32_t blended = (ia * (int32_t)h_prev[k] + a * (int32_t)a1[k]) >> 8;
            h_next[k] = nf_clamp_relu_i8(blended);
        }
    }

    /* Layer 2: 112 -> 112 (4-band arch adds branchless residual skip a1[i] >> 1 to eliminate dead L2 neurons) */
    const int l2_skip = (w->flags & NEUROFEC_FLAG_FOURBAND_ARCH) ? 1 : 0;
    for (int i = 0; i < NEUROFEC_L2_DIM; i++) {
        const int8_t *row = &w->w2[i * NEUROFEC_L1_DIM];
        int32_t acc = w->b2[i];
        for (int j = 0; j < NEUROFEC_L1_DIM; j++)
            acc += (int32_t)row[j] * (int32_t)a1[j];
        int32_t pre = (acc >> s2) + (l2_skip ? ((int32_t)a1[i] >> 1) : 0);
        a2[i] = (uint8_t)nf_clamp_relu_i8(pre);
    }

    /* Layer 3: 112 -> 3 */
    for (int i = 0; i < NEUROFEC_OUT_DIM; i++) {
        const int8_t *row = &w->w3[i * NEUROFEC_L2_DIM];
        int32_t acc = w->b3[i];
        for (int j = 0; j < NEUROFEC_L2_DIM; j++)
            acc += (int32_t)row[j] * (int32_t)a2[j];
        out_raw[i] = nf_clamp_s8(acc >> s3);
    }

    uint32_t idx0 = (uint32_t)((int32_t)out_raw[0] + 128) & 255U;
    uint32_t idx1 = (uint32_t)((int32_t)out_raw[1] + 128) & 255U;
    uint32_t idx2 = (uint32_t)((int32_t)out_raw[2] + 128) & 255U;

    *parity_q8_out = w->parity_lut[idx0];
    *trim_q8_out   = w->trim_lut[idx1];
    *span_w_out    = w->span_lut[idx2];
}

#endif /* NEUROFEC_INFER_H */
