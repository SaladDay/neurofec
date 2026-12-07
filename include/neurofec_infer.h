#ifndef NEUROFEC_INFER_H
#define NEUROFEC_INFER_H

/*
 * Shared bit-exact fixed-point INT8 recurrent forward pass for NeuroFEC.
 * Zero floating-point operations, 0-LSB bit-identical to ml/fixed_point.py.
 *
 * SIMD fast paths:
 *   - ARM64 NEON + DotProd (__ARM_NEON && __ARM_FEATURE_DOTPROD):
 *       4-row tiled vdotq_s32 with 8 independent accumulators, register-resident
 *       in[48] & a1[112], and fused L2->L3 accumulation.
 *   - x86-64 AVX2 (__AVX2__):
 *       exact int16-widened L1 (zero overflow for -128*-128) and zero-saturation
 *       maddubs_epi16 + madd_epi16 for L2/L3 (a1, a2 in [0, 127]).
 *   - Portable scalar fallback otherwise.
 */

#include "neurofec_common.h"

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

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

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)

static inline int32x4_t nf_l1_4rows_neon(
    const int8_t *w1_base, const int32_t *b1_base,
    int8x16_t in0, int8x16_t in1, int8x16_t in2,
    int32x4_t neg_s1, int32x4_t zero, int32x4_t vmax)
{
    const int8_t *r0 = w1_base;
    const int8_t *r1 = w1_base + 48;
    const int8_t *r2 = w1_base + 96;
    const int8_t *r3 = w1_base + 144;

    int32x4_t acc0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(r0), in0);
    int32x4_t acc1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(r1), in0);
    int32x4_t acc2 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(r2), in0);
    int32x4_t acc3 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(r3), in0);

    int32x4_t bcc0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(r0 + 16), in1);
    int32x4_t bcc1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(r1 + 16), in1);
    int32x4_t bcc2 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(r2 + 16), in1);
    int32x4_t bcc3 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(r3 + 16), in1);

    acc0 = vdotq_s32(acc0, vld1q_s8(r0 + 32), in2);
    acc1 = vdotq_s32(acc1, vld1q_s8(r1 + 32), in2);
    acc2 = vdotq_s32(acc2, vld1q_s8(r2 + 32), in2);
    acc3 = vdotq_s32(acc3, vld1q_s8(r3 + 32), in2);

    acc0 = vaddq_s32(acc0, bcc0);
    acc1 = vaddq_s32(acc1, bcc1);
    acc2 = vaddq_s32(acc2, bcc2);
    acc3 = vaddq_s32(acc3, bcc3);

    int32x4_t p01 = vpaddq_s32(acc0, acc1);
    int32x4_t p23 = vpaddq_s32(acc2, acc3);
    int32x4_t sum = vaddq_s32(vpaddq_s32(p01, p23), vld1q_s32(b1_base));
    sum = vshlq_s32(sum, neg_s1);
    return vminq_s32(vmax, vmaxq_s32(zero, sum));
}

static inline int8x16_t nf_pack4_i32_to_i8(
    int32x4_t v0, int32x4_t v1, int32x4_t v2, int32x4_t v3)
{
    int16x8_t lo = vcombine_s16(vmovn_s32(v0), vmovn_s32(v1));
    int16x8_t hi = vcombine_s16(vmovn_s32(v2), vmovn_s32(v3));
    return vcombine_s8(vmovn_s16(lo), vmovn_s16(hi));
}

static inline int32x4_t nf_l2_4rows_neon(
    const int8_t *w2_base, const int32_t *b2_base,
    int8x16_t a0, int8x16_t a1, int8x16_t a2, int8x16_t a3,
    int8x16_t a4, int8x16_t a5, int8x16_t a6,
    int32x4_t neg_s2)
{
    const int8_t *r0 = w2_base;
    const int8_t *r1 = w2_base + 112;
    const int8_t *r2 = w2_base + 224;
    const int8_t *r3 = w2_base + 336;

    /* 2 accumulators per row (8 independent accumulators) to hide SDOT latency */
    int32x4_t acc0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(r0), a0);
    int32x4_t acc1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(r1), a0);
    int32x4_t acc2 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(r2), a0);
    int32x4_t acc3 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(r3), a0);

    int32x4_t bcc0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(r0 + 16), a1);
    int32x4_t bcc1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(r1 + 16), a1);
    int32x4_t bcc2 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(r2 + 16), a1);
    int32x4_t bcc3 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(r3 + 16), a1);

    acc0 = vdotq_s32(acc0, vld1q_s8(r0 + 32), a2);
    acc1 = vdotq_s32(acc1, vld1q_s8(r1 + 32), a2);
    acc2 = vdotq_s32(acc2, vld1q_s8(r2 + 32), a2);
    acc3 = vdotq_s32(acc3, vld1q_s8(r3 + 32), a2);

    bcc0 = vdotq_s32(bcc0, vld1q_s8(r0 + 48), a3);
    bcc1 = vdotq_s32(bcc1, vld1q_s8(r1 + 48), a3);
    bcc2 = vdotq_s32(bcc2, vld1q_s8(r2 + 48), a3);
    bcc3 = vdotq_s32(bcc3, vld1q_s8(r3 + 48), a3);

    acc0 = vdotq_s32(acc0, vld1q_s8(r0 + 64), a4);
    acc1 = vdotq_s32(acc1, vld1q_s8(r1 + 64), a4);
    acc2 = vdotq_s32(acc2, vld1q_s8(r2 + 64), a4);
    acc3 = vdotq_s32(acc3, vld1q_s8(r3 + 64), a4);

    bcc0 = vdotq_s32(bcc0, vld1q_s8(r0 + 80), a5);
    bcc1 = vdotq_s32(bcc1, vld1q_s8(r1 + 80), a5);
    bcc2 = vdotq_s32(bcc2, vld1q_s8(r2 + 80), a5);
    bcc3 = vdotq_s32(bcc3, vld1q_s8(r3 + 80), a5);

    acc0 = vdotq_s32(acc0, vld1q_s8(r0 + 96), a6);
    acc1 = vdotq_s32(acc1, vld1q_s8(r1 + 96), a6);
    acc2 = vdotq_s32(acc2, vld1q_s8(r2 + 96), a6);
    acc3 = vdotq_s32(acc3, vld1q_s8(r3 + 96), a6);

    acc0 = vaddq_s32(acc0, bcc0);
    acc1 = vaddq_s32(acc1, bcc1);
    acc2 = vaddq_s32(acc2, bcc2);
    acc3 = vaddq_s32(acc3, bcc3);

    int32x4_t p01 = vpaddq_s32(acc0, acc1);
    int32x4_t p23 = vpaddq_s32(acc2, acc3);
    int32x4_t sum = vaddq_s32(vpaddq_s32(p01, p23), vld1q_s32(b2_base));
    return vshlq_s32(sum, neg_s2);
}

static inline int8x8_t nf_blend8_neon(int8x8_t hp, int8x8_t a1v, int32_t alpha, int32_t round_bias)
{
    int16x8_t hp16 = vmovl_s8(hp);
    int16x8_t a116 = vmovl_s8(a1v);
    int32_t ia = 256 - alpha;
    int32x4_t lo = vdupq_n_s32(round_bias);
    int32x4_t hi = vdupq_n_s32(round_bias);
    lo = vmlal_n_s16(lo, vget_low_s16(hp16), (int16_t)ia);
    lo = vmlal_n_s16(lo, vget_low_s16(a116), (int16_t)alpha);
    hi = vmlal_n_s16(hi, vget_high_s16(hp16), (int16_t)ia);
    hi = vmlal_n_s16(hi, vget_high_s16(a116), (int16_t)alpha);
    int32x4_t zero = vdupq_n_s32(0);
    int32x4_t vmax = vdupq_n_s32(127);
    lo = vminq_s32(vmax, vmaxq_s32(zero, vshrq_n_s32(lo, 8)));
    hi = vminq_s32(vmax, vmaxq_s32(zero, vshrq_n_s32(hi, 8)));
    return vmovn_s16(vcombine_s16(vmovn_s32(lo), vmovn_s32(hi)));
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
    const int8x16_t in0 = vld1q_s8(x);
    const int8x16_t in1 = vld1q_s8(h_prev);
    const int8x16_t in2 = vld1q_s8(h_prev + 16);

    const uint32_t s1 = w->shift1 & 15U;
    const uint32_t s2 = w->shift2 & 15U;
    const uint32_t s3 = w->shift3 & 15U;
    const int32x4_t neg_s1 = vdupq_n_s32(-(int32_t)s1);
    const int32x4_t neg_s2 = vdupq_n_s32(-(int32_t)s2);
    const int32x4_t zero = vdupq_n_s32(0);
    const int32x4_t vmax = vdupq_n_s32(127);

    /* Layer 1: 48 -> 112, kept resident in 7 NEON registers */
    int8x16_t a1v[7];
    for (int g = 0; g < 7; g++) {
        int i = g * 16;
        int32x4_t q0 = nf_l1_4rows_neon(&w->w1[(i + 0)  * 48], &w->b1[i + 0],  in0, in1, in2, neg_s1, zero, vmax);
        int32x4_t q1 = nf_l1_4rows_neon(&w->w1[(i + 4)  * 48], &w->b1[i + 4],  in0, in1, in2, neg_s1, zero, vmax);
        int32x4_t q2 = nf_l1_4rows_neon(&w->w1[(i + 8)  * 48], &w->b1[i + 8],  in0, in1, in2, neg_s1, zero, vmax);
        int32x4_t q3 = nf_l1_4rows_neon(&w->w1[(i + 12) * 48], &w->b1[i + 12], in0, in1, in2, neg_s1, zero, vmax);
        a1v[g] = nf_pack4_i32_to_i8(q0, q1, q2, q3);
    }

    /* Leaky recurrent hidden state update (0 extra weight bytes) */
    if (w->flags & NEUROFEC_FLAG_FOURBAND_ARCH) {
        uint32_t packed = w->_reserved[0];
        int32_t b0 = (int32_t)(packed & 0xFFU);
        int32_t b1 = (int32_t)((packed >> 8) & 0xFFU);
        int32_t b2 = (int32_t)((packed >> 16) & 0xFFU);
        int32_t b3 = (int32_t)((packed >> 24) & 0xFFU);
        int32_t def_a = (int32_t)w->h_alpha_q8;
        if (b0 <= 0) b0 = def_a;
        if (b1 <= 0) b1 = def_a;
        if (b2 <= 0) b2 = def_a;
        if (b3 <= 0) b3 = def_a;
        vst1_s8(h_next + 0,  nf_blend8_neon(vget_low_s8(in1),  vget_low_s8(a1v[0]),  b0, 128));
        vst1_s8(h_next + 8,  nf_blend8_neon(vget_high_s8(in1), vget_high_s8(a1v[0]), b1, 128));
        vst1_s8(h_next + 16, nf_blend8_neon(vget_low_s8(in2),  vget_low_s8(a1v[1]),  b2, 128));
        vst1_s8(h_next + 24, nf_blend8_neon(vget_high_s8(in2), vget_high_s8(a1v[1]), b3, 128));
    } else {
        const int32_t alpha_fast = (int32_t)w->h_alpha_q8;
        const int32_t alpha_slow = (w->flags & NEUROFEC_FLAG_MULTISCALE_H)
                                       ? ((alpha_fast >> 2) > 0 ? (alpha_fast >> 2) : 1)
                                       : alpha_fast;
        vst1_s8(h_next + 0,  nf_blend8_neon(vget_low_s8(in1),  vget_low_s8(a1v[0]),  alpha_fast, 0));
        vst1_s8(h_next + 8,  nf_blend8_neon(vget_high_s8(in1), vget_high_s8(a1v[0]), alpha_fast, 0));
        vst1_s8(h_next + 16, nf_blend8_neon(vget_low_s8(in2),  vget_low_s8(a1v[1]),  alpha_slow, 0));
        vst1_s8(h_next + 24, nf_blend8_neon(vget_high_s8(in2), vget_high_s8(a1v[1]), alpha_slow, 0));
    }

    /* Layer 2 (112 -> 112) fused directly with Layer 3 (112 -> 3) */
    const int l2_skip = (w->flags & NEUROFEC_FLAG_FOURBAND_ARCH) ? 1 : 0;
    const int8x16_t a0 = a1v[0], a1 = a1v[1], a2 = a1v[2], a3 = a1v[3];
    const int8x16_t a4 = a1v[4], a5 = a1v[5], a6 = a1v[6];
    const int8_t *w3_r0 = &w->w3[0];
    const int8_t *w3_r1 = &w->w3[112];
    const int8_t *w3_r2 = &w->w3[224];
    int32x4_t o0 = vdupq_n_s32(0), o1 = vdupq_n_s32(0), o2 = vdupq_n_s32(0);

    for (int g = 0; g < 7; g++) {
        int i = g * 16;
        int32x4_t q0 = nf_l2_4rows_neon(&w->w2[(i + 0)  * 112], &w->b2[i + 0],  a0, a1, a2, a3, a4, a5, a6, neg_s2);
        int32x4_t q1 = nf_l2_4rows_neon(&w->w2[(i + 4)  * 112], &w->b2[i + 4],  a0, a1, a2, a3, a4, a5, a6, neg_s2);
        int32x4_t q2 = nf_l2_4rows_neon(&w->w2[(i + 8)  * 112], &w->b2[i + 8],  a0, a1, a2, a3, a4, a5, a6, neg_s2);
        int32x4_t q3 = nf_l2_4rows_neon(&w->w2[(i + 12) * 112], &w->b2[i + 12], a0, a1, a2, a3, a4, a5, a6, neg_s2);
        if (l2_skip) {
            int8x16_t sk = vshrq_n_s8(a1v[g], 1);
            int16x8_t sk_lo = vmovl_s8(vget_low_s8(sk));
            int16x8_t sk_hi = vmovl_s8(vget_high_s8(sk));
            q0 = vaddq_s32(q0, vmovl_s16(vget_low_s16(sk_lo)));
            q1 = vaddq_s32(q1, vmovl_s16(vget_high_s16(sk_lo)));
            q2 = vaddq_s32(q2, vmovl_s16(vget_low_s16(sk_hi)));
            q3 = vaddq_s32(q3, vmovl_s16(vget_high_s16(sk_hi)));
        }
        q0 = vminq_s32(vmax, vmaxq_s32(zero, q0));
        q1 = vminq_s32(vmax, vmaxq_s32(zero, q1));
        q2 = vminq_s32(vmax, vmaxq_s32(zero, q2));
        q3 = vminq_s32(vmax, vmaxq_s32(zero, q3));
        int8x16_t a2g = nf_pack4_i32_to_i8(q0, q1, q2, q3);
        o0 = vdotq_s32(o0, vld1q_s8(w3_r0 + i), a2g);
        o1 = vdotq_s32(o1, vld1q_s8(w3_r1 + i), a2g);
        o2 = vdotq_s32(o2, vld1q_s8(w3_r2 + i), a2g);
    }

    int32_t acc0 = w->b3[0] + vaddvq_s32(o0);
    int32_t acc1 = w->b3[1] + vaddvq_s32(o1);
    int32_t acc2 = w->b3[2] + vaddvq_s32(o2);
    out_raw[0] = nf_clamp_s8(acc0 >> s3);
    out_raw[1] = nf_clamp_s8(acc1 >> s3);
    out_raw[2] = nf_clamp_s8(acc2 >> s3);

    uint32_t idx0 = (uint32_t)((int32_t)out_raw[0] + 128) & 255U;
    uint32_t idx1 = (uint32_t)((int32_t)out_raw[1] + 128) & 255U;
    uint32_t idx2 = (uint32_t)((int32_t)out_raw[2] + 128) & 255U;

    *parity_q8_out = w->parity_lut[idx0];
    *trim_q8_out   = w->trim_lut[idx1];
    *span_w_out    = w->span_lut[idx2];
}

#elif defined(__AVX2__)

static inline int32_t nf_hsum_epi32_avx2(__m256i v)
{
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

static inline int32_t nf_dot112_u8s8_avx2(const uint8_t *a, const int8_t *row, __m256i ones16)
{
    /* a[j] in [0, 127], row[j] in [-128, 127]: pairwise product sum fits in [-32512, 32258] (exact int16!) */
    __m256i p0 = _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(a + 0)),
                                      _mm256_loadu_si256((const __m256i *)(row + 0)));
    __m256i p1 = _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(a + 32)),
                                      _mm256_loadu_si256((const __m256i *)(row + 32)));
    __m256i p2 = _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(a + 64)),
                                      _mm256_loadu_si256((const __m256i *)(row + 64)));
    __m256i acc = _mm256_add_epi32(_mm256_madd_epi16(p0, ones16),
                                   _mm256_madd_epi16(p1, ones16));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p2, ones16));

    __m128i p3 = _mm_maddubs_epi16(_mm_loadu_si128((const __m128i *)(a + 96)),
                                   _mm_loadu_si128((const __m128i *)(row + 96)));
    __m128i s3 = _mm_madd_epi16(p3, _mm_set1_epi16(1));
    __m128i sum128 = _mm_add_epi32(_mm_add_epi32(_mm256_castsi256_si128(acc),
                                                 _mm256_extracti128_si256(acc, 1)),
                                   s3);
    sum128 = _mm_hadd_epi32(sum128, sum128);
    sum128 = _mm_hadd_epi32(sum128, sum128);
    return _mm_cvtsi128_si32(sum128);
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
    uint8_t a1[NEUROFEC_L1_DIM] __attribute__((aligned(32)));
    uint8_t a2[NEUROFEC_L2_DIM] __attribute__((aligned(32)));

    const __m256i in0_16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)x));
    const __m256i in1_16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)h_prev));
    const __m256i in2_16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(h_prev + 16)));
    const __m256i ones16 = _mm256_set1_epi16(1);

    const uint32_t s1 = w->shift1 & 15U;
    const uint32_t s2 = w->shift2 & 15U;
    const uint32_t s3 = w->shift3 & 15U;

    /* Layer 1: 48 -> 112 (exact int16 widening avoids -128*-128 int16 saturation) */
    for (int i = 0; i < NEUROFEC_L1_DIM; i++) {
        const int8_t *row = &w->w1[i * NEUROFEC_IN_DIM];
        __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(row + 0)));
        __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(row + 16)));
        __m256i w2 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(row + 32)));
        __m256i acc = _mm256_add_epi32(_mm256_madd_epi16(w0, in0_16),
                                       _mm256_madd_epi16(w1, in1_16));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(w2, in2_16));
        int32_t sum = w->b1[i] + nf_hsum_epi32_avx2(acc);
        a1[i] = (uint8_t)nf_clamp_relu_i8(sum >> s1);
    }

    /* Leaky recurrent hidden state update */
    if (w->flags & NEUROFEC_FLAG_FOURBAND_ARCH) {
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

    /* Layer 2: 112 -> 112 */
    const int l2_skip = (w->flags & NEUROFEC_FLAG_FOURBAND_ARCH) ? 1 : 0;
    for (int i = 0; i < NEUROFEC_L2_DIM; i++) {
        int32_t acc = w->b2[i] + nf_dot112_u8s8_avx2(a1, &w->w2[i * NEUROFEC_L1_DIM], ones16);
        int32_t pre = (acc >> s2) + (l2_skip ? ((int32_t)a1[i] >> 1) : 0);
        a2[i] = (uint8_t)nf_clamp_relu_i8(pre);
    }

    /* Layer 3: 112 -> 3 */
    for (int i = 0; i < NEUROFEC_OUT_DIM; i++) {
        int32_t acc = w->b3[i] + nf_dot112_u8s8_avx2(a2, &w->w3[i * NEUROFEC_L2_DIM], ones16);
        out_raw[i] = nf_clamp_s8(acc >> s3);
    }

    uint32_t idx0 = (uint32_t)((int32_t)out_raw[0] + 128) & 255U;
    uint32_t idx1 = (uint32_t)((int32_t)out_raw[1] + 128) & 255U;
    uint32_t idx2 = (uint32_t)((int32_t)out_raw[2] + 128) & 255U;

    *parity_q8_out = w->parity_lut[idx0];
    *trim_q8_out   = w->trim_lut[idx1];
    *span_w_out    = w->span_lut[idx2];
}

#else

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

#endif

#endif /* NEUROFEC_INFER_H */
