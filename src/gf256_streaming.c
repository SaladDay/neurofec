#include "gf256_streaming.h"

#include <string.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__) || defined(__SSSE3__)
#include <immintrin.h>
#endif

static uint8_t g_gf_exp[512];
static uint8_t g_gf_log[256];
static uint8_t g_gf_inv[256];
static uint8_t g_gf_mul_tbl[256][256];
static uint8_t g_gf_lo[256][16] __attribute__((aligned(32)));
static uint8_t g_gf_hi[256][16] __attribute__((aligned(32)));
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
        for (int b = 1; b < 256; b++)
            g_gf_mul_tbl[a][b] = g_gf_exp[la + g_gf_log[b]];
    }
    for (int a = 0; a < 256; a++) {
        for (int n = 0; n < 16; n++) {
            g_gf_lo[a][n] = g_gf_mul_tbl[a][n];
            g_gf_hi[a][n] = g_gf_mul_tbl[a][n << 4];
        }
    }
    g_gf_inited = 1;
}

static inline uint8_t gf_cauchy(uint32_t parity_seq, uint32_t media_seq)
{
    uint8_t xr = (uint8_t)(128U + (parity_seq & 127U));
    uint8_t yc = (uint8_t)(media_seq & 127U);
    return g_gf_inv[(uint8_t)(xr ^ yc)];
}

static inline void mask_set(uint64_t m[2], uint32_t idx)
{
    m[idx >> 6] |= (1ULL << (idx & 63U));
}

static inline void mask_clr(uint64_t m[2], uint32_t idx)
{
    m[idx >> 6] &= ~(1ULL << (idx & 63U));
}

/* ------------------------------------------------------------------------- */
/* 4-bit Split-Table SIMD GF(256) Kernels (NEON / AVX2 / SSSE3 / Scalar)     */
/* ------------------------------------------------------------------------- */

static void gf_mul_add_vec(uint8_t * restrict dst, const uint8_t * restrict src,
                           uint8_t coeff, size_t n)
{
    if (coeff == 0U || n == 0U)
        return;
    size_t i = 0;
    if (coeff == 1U) {
#if defined(__ARM_NEON)
        for (; i + 64 <= n; i += 64) {
            vst1q_u8(dst + i,      veorq_u8(vld1q_u8(dst + i),      vld1q_u8(src + i)));
            vst1q_u8(dst + i + 16, veorq_u8(vld1q_u8(dst + i + 16), vld1q_u8(src + i + 16)));
            vst1q_u8(dst + i + 32, veorq_u8(vld1q_u8(dst + i + 32), vld1q_u8(src + i + 32)));
            vst1q_u8(dst + i + 48, veorq_u8(vld1q_u8(dst + i + 48), vld1q_u8(src + i + 48)));
        }
        for (; i + 16 <= n; i += 16)
            vst1q_u8(dst + i, veorq_u8(vld1q_u8(dst + i), vld1q_u8(src + i)));
#elif defined(__AVX2__)
        for (; i + 32 <= n; i += 32) {
            __m256i d = _mm256_loadu_si256((const __m256i *)(dst + i));
            __m256i s = _mm256_loadu_si256((const __m256i *)(src + i));
            _mm256_storeu_si256((__m256i *)(dst + i), _mm256_xor_si256(d, s));
        }
#elif defined(__SSSE3__)
        for (; i + 16 <= n; i += 16) {
            __m128i d = _mm_loadu_si128((const __m128i *)(dst + i));
            __m128i s = _mm_loadu_si128((const __m128i *)(src + i));
            _mm_storeu_si128((__m128i *)(dst + i), _mm_xor_si128(d, s));
        }
#endif
        for (; i < n; i++)
            dst[i] ^= src[i];
        return;
    }

#if defined(__ARM_NEON)
    const uint8x16_t lo_t = vld1q_u8(g_gf_lo[coeff]);
    const uint8x16_t hi_t = vld1q_u8(g_gf_hi[coeff]);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    for (; i + 64 <= n; i += 64) {
        uint8x16_t s0 = vld1q_u8(src + i);
        uint8x16_t s1 = vld1q_u8(src + i + 16);
        uint8x16_t s2 = vld1q_u8(src + i + 32);
        uint8x16_t s3 = vld1q_u8(src + i + 48);
        uint8x16_t d0 = vld1q_u8(dst + i);
        uint8x16_t d1 = vld1q_u8(dst + i + 16);
        uint8x16_t d2 = vld1q_u8(dst + i + 32);
        uint8x16_t d3 = vld1q_u8(dst + i + 48);
        d0 = veorq_u8(d0, veorq_u8(vqtbl1q_u8(lo_t, vandq_u8(s0, mask)), vqtbl1q_u8(hi_t, vshrq_n_u8(s0, 4))));
        d1 = veorq_u8(d1, veorq_u8(vqtbl1q_u8(lo_t, vandq_u8(s1, mask)), vqtbl1q_u8(hi_t, vshrq_n_u8(s1, 4))));
        d2 = veorq_u8(d2, veorq_u8(vqtbl1q_u8(lo_t, vandq_u8(s2, mask)), vqtbl1q_u8(hi_t, vshrq_n_u8(s2, 4))));
        d3 = veorq_u8(d3, veorq_u8(vqtbl1q_u8(lo_t, vandq_u8(s3, mask)), vqtbl1q_u8(hi_t, vshrq_n_u8(s3, 4))));
        vst1q_u8(dst + i,      d0);
        vst1q_u8(dst + i + 16, d1);
        vst1q_u8(dst + i + 32, d2);
        vst1q_u8(dst + i + 48, d3);
    }
    for (; i + 16 <= n; i += 16) {
        uint8x16_t s0 = vld1q_u8(src + i);
        uint8x16_t d0 = vld1q_u8(dst + i);
        d0 = veorq_u8(d0, veorq_u8(vqtbl1q_u8(lo_t, vandq_u8(s0, mask)), vqtbl1q_u8(hi_t, vshrq_n_u8(s0, 4))));
        vst1q_u8(dst + i, d0);
    }
#elif defined(__AVX2__)
    const __m256i lo_t = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)g_gf_lo[coeff]));
    const __m256i hi_t = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)g_gf_hi[coeff]));
    const __m256i mask = _mm256_set1_epi8(0x0F);
    for (; i + 32 <= n; i += 32) {
        __m256i sv = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i dv = _mm256_loadu_si256((const __m256i *)(dst + i));
        __m256i lo = _mm256_and_si256(sv, mask);
        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(sv, 4), mask);
        __m256i pr = _mm256_xor_si256(_mm256_shuffle_epi8(lo_t, lo), _mm256_shuffle_epi8(hi_t, hi));
        _mm256_storeu_si256((__m256i *)(dst + i), _mm256_xor_si256(dv, pr));
    }
#elif defined(__SSSE3__)
    const __m128i lo_t = _mm_load_si128((const __m128i *)g_gf_lo[coeff]);
    const __m128i hi_t = _mm_load_si128((const __m128i *)g_gf_hi[coeff]);
    const __m128i mask = _mm_set1_epi8(0x0F);
    for (; i + 16 <= n; i += 16) {
        __m128i sv = _mm_loadu_si128((const __m128i *)(src + i));
        __m128i dv = _mm_loadu_si128((const __m128i *)(dst + i));
        __m128i lo = _mm_and_si128(sv, mask);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(sv, 4), mask);
        __m128i pr = _mm_xor_si128(_mm_shuffle_epi8(lo_t, lo), _mm_shuffle_epi8(hi_t, hi));
        _mm_storeu_si128((__m128i *)(dst + i), _mm_xor_si128(dv, pr));
    }
#endif
    const uint8_t *row = g_gf_mul_tbl[coeff];
    for (; i < n; i++)
        dst[i] ^= row[src[i]];
}

static void gf_scale_copy_vec(uint8_t * restrict dst, const uint8_t * restrict src,
                              uint8_t coeff, size_t n)
{
    if (coeff == 1U) {
        memcpy(dst, src, n);
        return;
    }
    size_t i = 0;
#if defined(__ARM_NEON)
    const uint8x16_t lo_t = vld1q_u8(g_gf_lo[coeff]);
    const uint8x16_t hi_t = vld1q_u8(g_gf_hi[coeff]);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    for (; i + 64 <= n; i += 64) {
        uint8x16_t s0 = vld1q_u8(src + i);
        uint8x16_t s1 = vld1q_u8(src + i + 16);
        uint8x16_t s2 = vld1q_u8(src + i + 32);
        uint8x16_t s3 = vld1q_u8(src + i + 48);
        vst1q_u8(dst + i,      veorq_u8(vqtbl1q_u8(lo_t, vandq_u8(s0, mask)), vqtbl1q_u8(hi_t, vshrq_n_u8(s0, 4))));
        vst1q_u8(dst + i + 16, veorq_u8(vqtbl1q_u8(lo_t, vandq_u8(s1, mask)), vqtbl1q_u8(hi_t, vshrq_n_u8(s1, 4))));
        vst1q_u8(dst + i + 32, veorq_u8(vqtbl1q_u8(lo_t, vandq_u8(s2, mask)), vqtbl1q_u8(hi_t, vshrq_n_u8(s2, 4))));
        vst1q_u8(dst + i + 48, veorq_u8(vqtbl1q_u8(lo_t, vandq_u8(s3, mask)), vqtbl1q_u8(hi_t, vshrq_n_u8(s3, 4))));
    }
    for (; i + 16 <= n; i += 16) {
        uint8x16_t s0 = vld1q_u8(src + i);
        vst1q_u8(dst + i, veorq_u8(vqtbl1q_u8(lo_t, vandq_u8(s0, mask)), vqtbl1q_u8(hi_t, vshrq_n_u8(s0, 4))));
    }
#elif defined(__AVX2__)
    const __m256i lo_t = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)g_gf_lo[coeff]));
    const __m256i hi_t = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)g_gf_hi[coeff]));
    const __m256i mask = _mm256_set1_epi8(0x0F);
    for (; i + 32 <= n; i += 32) {
        __m256i sv = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i lo = _mm256_and_si256(sv, mask);
        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(sv, 4), mask);
        _mm256_storeu_si256((__m256i *)(dst + i),
                            _mm256_xor_si256(_mm256_shuffle_epi8(lo_t, lo), _mm256_shuffle_epi8(hi_t, hi)));
    }
#elif defined(__SSSE3__)
    const __m128i lo_t = _mm_load_si128((const __m128i *)g_gf_lo[coeff]);
    const __m128i hi_t = _mm_load_si128((const __m128i *)g_gf_hi[coeff]);
    const __m128i mask = _mm_set1_epi8(0x0F);
    for (; i + 16 <= n; i += 16) {
        __m128i sv = _mm_loadu_si128((const __m128i *)(src + i));
        __m128i lo = _mm_and_si128(sv, mask);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(sv, 4), mask);
        _mm_storeu_si128((__m128i *)(dst + i),
                         _mm_xor_si128(_mm_shuffle_epi8(lo_t, lo), _mm_shuffle_epi8(hi_t, hi)));
    }
#endif
    const uint8_t *row = g_gf_mul_tbl[coeff];
    for (; i < n; i++)
        dst[i] = row[src[i]];
}

#if defined(__ARM_NEON) || defined(__AVX2__)
/* Fuse 4 sources into 1 destination: dst ^= c0*s0 ^ c1*s1 ^ c2*s2 ^ c3*s3 */
static void gf_mul_add4_src(uint8_t * restrict dst,
                            const uint8_t *s0, uint8_t c0,
                            const uint8_t *s1, uint8_t c1,
                            const uint8_t *s2, uint8_t c2,
                            const uint8_t *s3, uint8_t c3,
                            size_t n)
{
    size_t i = 0;
#if defined(__ARM_NEON)
    const uint8x16_t lo0 = vld1q_u8(g_gf_lo[c0]), hi0 = vld1q_u8(g_gf_hi[c0]);
    const uint8x16_t lo1 = vld1q_u8(g_gf_lo[c1]), hi1 = vld1q_u8(g_gf_hi[c1]);
    const uint8x16_t lo2 = vld1q_u8(g_gf_lo[c2]), hi2 = vld1q_u8(g_gf_hi[c2]);
    const uint8x16_t lo3 = vld1q_u8(g_gf_lo[c3]), hi3 = vld1q_u8(g_gf_hi[c3]);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    for (; i + 16 <= n; i += 16) {
        uint8x16_t v0 = vld1q_u8(s0 + i);
        uint8x16_t v1 = vld1q_u8(s1 + i);
        uint8x16_t v2 = vld1q_u8(s2 + i);
        uint8x16_t v3 = vld1q_u8(s3 + i);
        uint8x16_t acc = vld1q_u8(dst + i);
        acc = veorq_u8(acc, veorq_u8(vqtbl1q_u8(lo0, vandq_u8(v0, mask)), vqtbl1q_u8(hi0, vshrq_n_u8(v0, 4))));
        acc = veorq_u8(acc, veorq_u8(vqtbl1q_u8(lo1, vandq_u8(v1, mask)), vqtbl1q_u8(hi1, vshrq_n_u8(v1, 4))));
        acc = veorq_u8(acc, veorq_u8(vqtbl1q_u8(lo2, vandq_u8(v2, mask)), vqtbl1q_u8(hi2, vshrq_n_u8(v2, 4))));
        acc = veorq_u8(acc, veorq_u8(vqtbl1q_u8(lo3, vandq_u8(v3, mask)), vqtbl1q_u8(hi3, vshrq_n_u8(v3, 4))));
        vst1q_u8(dst + i, acc);
    }
#elif defined(__AVX2__)
    const __m256i lo0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)g_gf_lo[c0]));
    const __m256i hi0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)g_gf_hi[c0]));
    const __m256i lo1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)g_gf_lo[c1]));
    const __m256i hi1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)g_gf_hi[c1]));
    const __m256i lo2 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)g_gf_lo[c2]));
    const __m256i hi2 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)g_gf_hi[c2]));
    const __m256i lo3 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)g_gf_lo[c3]));
    const __m256i hi3 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)g_gf_hi[c3]));
    const __m256i mask = _mm256_set1_epi8(0x0F);
    for (; i + 32 <= n; i += 32) {
        __m256i acc = _mm256_loadu_si256((const __m256i *)(dst + i));
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(s0 + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(s1 + i));
        __m256i v2 = _mm256_loadu_si256((const __m256i *)(s2 + i));
        __m256i v3 = _mm256_loadu_si256((const __m256i *)(s3 + i));
        acc = _mm256_xor_si256(acc, _mm256_xor_si256(_mm256_shuffle_epi8(lo0, _mm256_and_si256(v0, mask)),
                                                     _mm256_shuffle_epi8(hi0, _mm256_and_si256(_mm256_srli_epi16(v0, 4), mask))));
        acc = _mm256_xor_si256(acc, _mm256_xor_si256(_mm256_shuffle_epi8(lo1, _mm256_and_si256(v1, mask)),
                                                     _mm256_shuffle_epi8(hi1, _mm256_and_si256(_mm256_srli_epi16(v1, 4), mask))));
        acc = _mm256_xor_si256(acc, _mm256_xor_si256(_mm256_shuffle_epi8(lo2, _mm256_and_si256(v2, mask)),
                                                     _mm256_shuffle_epi8(hi2, _mm256_and_si256(_mm256_srli_epi16(v2, 4), mask))));
        acc = _mm256_xor_si256(acc, _mm256_xor_si256(_mm256_shuffle_epi8(lo3, _mm256_and_si256(v3, mask)),
                                                     _mm256_shuffle_epi8(hi3, _mm256_and_si256(_mm256_srli_epi16(v3, 4), mask))));
        _mm256_storeu_si256((__m256i *)(dst + i), acc);
    }
#endif
    const uint8_t *r0 = g_gf_mul_tbl[c0], *r1 = g_gf_mul_tbl[c1];
    const uint8_t *r2 = g_gf_mul_tbl[c2], *r3 = g_gf_mul_tbl[c3];
    for (; i < n; i++)
        dst[i] ^= r0[s0[i]] ^ r1[s1[i]] ^ r2[s2[i]] ^ r3[s3[i]];
}

/* Broadcast 1 source into 4 destinations: d_k ^= c_k * src */
static void gf_mul_add4_dst(uint8_t *d0, uint8_t c0,
                            uint8_t *d1, uint8_t c1,
                            uint8_t *d2, uint8_t c2,
                            uint8_t *d3, uint8_t c3,
                            const uint8_t * restrict src, size_t n)
{
    size_t i = 0;
#if defined(__ARM_NEON)
    const uint8x16_t lo0 = vld1q_u8(g_gf_lo[c0]), hi0 = vld1q_u8(g_gf_hi[c0]);
    const uint8x16_t lo1 = vld1q_u8(g_gf_lo[c1]), hi1 = vld1q_u8(g_gf_hi[c1]);
    const uint8x16_t lo2 = vld1q_u8(g_gf_lo[c2]), hi2 = vld1q_u8(g_gf_hi[c2]);
    const uint8x16_t lo3 = vld1q_u8(g_gf_lo[c3]), hi3 = vld1q_u8(g_gf_hi[c3]);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    for (; i + 16 <= n; i += 16) {
        uint8x16_t sv = vld1q_u8(src + i);
        uint8x16_t slo = vandq_u8(sv, mask);
        uint8x16_t shi = vshrq_n_u8(sv, 4);
        vst1q_u8(d0 + i, veorq_u8(vld1q_u8(d0 + i), veorq_u8(vqtbl1q_u8(lo0, slo), vqtbl1q_u8(hi0, shi))));
        vst1q_u8(d1 + i, veorq_u8(vld1q_u8(d1 + i), veorq_u8(vqtbl1q_u8(lo1, slo), vqtbl1q_u8(hi1, shi))));
        vst1q_u8(d2 + i, veorq_u8(vld1q_u8(d2 + i), veorq_u8(vqtbl1q_u8(lo2, slo), vqtbl1q_u8(hi2, shi))));
        vst1q_u8(d3 + i, veorq_u8(vld1q_u8(d3 + i), veorq_u8(vqtbl1q_u8(lo3, slo), vqtbl1q_u8(hi3, shi))));
    }
#elif defined(__AVX2__)
    const __m256i lo0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)g_gf_lo[c0]));
    const __m256i hi0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)g_gf_hi[c0]));
    const __m256i lo1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)g_gf_lo[c1]));
    const __m256i hi1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)g_gf_hi[c1]));
    const __m256i lo2 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)g_gf_lo[c2]));
    const __m256i hi2 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)g_gf_hi[c2]));
    const __m256i lo3 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)g_gf_lo[c3]));
    const __m256i hi3 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)g_gf_hi[c3]));
    const __m256i mask = _mm256_set1_epi8(0x0F);
    for (; i + 32 <= n; i += 32) {
        __m256i sv  = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i slo = _mm256_and_si256(sv, mask);
        __m256i shi = _mm256_and_si256(_mm256_srli_epi16(sv, 4), mask);
        _mm256_storeu_si256((__m256i *)(d0 + i), _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(d0 + i)),
            _mm256_xor_si256(_mm256_shuffle_epi8(lo0, slo), _mm256_shuffle_epi8(hi0, shi))));
        _mm256_storeu_si256((__m256i *)(d1 + i), _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(d1 + i)),
            _mm256_xor_si256(_mm256_shuffle_epi8(lo1, slo), _mm256_shuffle_epi8(hi1, shi))));
        _mm256_storeu_si256((__m256i *)(d2 + i), _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(d2 + i)),
            _mm256_xor_si256(_mm256_shuffle_epi8(lo2, slo), _mm256_shuffle_epi8(hi2, shi))));
        _mm256_storeu_si256((__m256i *)(d3 + i), _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(d3 + i)),
            _mm256_xor_si256(_mm256_shuffle_epi8(lo3, slo), _mm256_shuffle_epi8(hi3, shi))));
    }
#endif
    const uint8_t *r0 = g_gf_mul_tbl[c0], *r1 = g_gf_mul_tbl[c1];
    const uint8_t *r2 = g_gf_mul_tbl[c2], *r3 = g_gf_mul_tbl[c3];
    for (; i < n; i++) {
        uint8_t s = src[i];
        d0[i] ^= r0[s];
        d1[i] ^= r1[s];
        d2[i] ^= r2[s];
        d3[i] ^= r3[s];
    }
}
#endif

/* ------------------------------------------------------------------------- */
/* Encoder                                                                   */
/* ------------------------------------------------------------------------- */

void gf256_enc_init(struct gf256_encoder *enc)
{
    gf256_init_tables();
    for (uint32_t i = 0; i < GF256_RING_SIZE; i++)
        enc->ring[i].present = 0;
    enc->next_parity_seq = 0;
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
}

int gf256_enc_make_parity(struct gf256_encoder *enc,
                          uint32_t win_start, uint32_t win_end,
                          uint32_t *out_parity_seq,
                          uint8_t *out_sym, uint16_t *out_len)
{
    if (win_end < win_start || (win_end - win_start + 1U) > GF256_RING_SIZE)
        return -1;

    const uint8_t *srcs[GF256_RING_SIZE];
    uint16_t slens[GF256_RING_SIZE];
    uint8_t coeffs[GF256_RING_SIZE];
    uint16_t max_len = 0;
    int count = 0;
    uint32_t pseq = enc->next_parity_seq;

    for (uint32_t seq = win_start; seq <= win_end; seq++) {
        const struct gf256_media_slot *s = &enc->ring[seq & GF256_RING_MASK];
        if (s->present && s->seq == seq) {
            uint16_t slen = (uint16_t)(s->payload_len + 2U);
            if (slen > max_len)
                max_len = slen;
            srcs[count] = s->sym;
            slens[count] = slen;
            coeffs[count] = gf_cauchy(pseq, seq);
            count++;
        }
    }
    if (count == 0 || max_len < 2U)
        return -1;

    enc->next_parity_seq = pseq + 1U;
    memset(out_sym, 0, max_len);

    int k = 0;
#if defined(__ARM_NEON) || defined(__AVX2__)
    for (; k + 4 <= count; k += 4) {
        size_t min_len = slens[k];
        if (slens[k + 1] < min_len) min_len = slens[k + 1];
        if (slens[k + 2] < min_len) min_len = slens[k + 2];
        if (slens[k + 3] < min_len) min_len = slens[k + 3];
        gf_mul_add4_src(out_sym,
                        srcs[k],     coeffs[k],
                        srcs[k + 1], coeffs[k + 1],
                        srcs[k + 2], coeffs[k + 2],
                        srcs[k + 3], coeffs[k + 3],
                        min_len);
        for (int j = 0; j < 4; j++) {
            if (slens[k + j] > min_len) {
                gf_mul_add_vec(out_sym + min_len, srcs[k + j] + min_len,
                               coeffs[k + j], slens[k + j] - min_len);
            }
        }
    }
#endif
    for (; k < count; k++)
        gf_mul_add_vec(out_sym, srcs[k], coeffs[k], slens[k]);

    *out_parity_seq = pseq;
    *out_len = max_len;
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Decoder (Incremental Peeling + Unit Cascade + Symbolic-First RREF)        */
/* ------------------------------------------------------------------------- */

void gf256_dec_init(struct gf256_decoder *dec)
{
    gf256_init_tables();
    for (uint32_t i = 0; i < GF256_RING_SIZE; i++)
        dec->ring[i].present = 0;
    for (uint32_t i = 0; i < GF256_MAX_PARITY; i++)
        dec->parities[i].valid = 0;
    dec->active_mask[0] = 0ULL;
    dec->active_mask[1] = 0ULL;
    dec->unit_mask[0]   = 0ULL;
    dec->unit_mask[1]   = 0ULL;
    dec->parity_write_idx = 0U;
}

static inline void dec_peel_media_into_parities(struct gf256_decoder *dec,
                                                uint32_t media_seq,
                                                const uint8_t *sym, uint16_t slen)
{
    for (int w = 0; w < 2; w++) {
        uint64_t m = dec->active_mask[w];
        while (m) {
            uint32_t bit = (uint32_t)__builtin_ctzll(m);
            m &= m - 1ULL;
            uint32_t pi = (uint32_t)(w * 64) + bit;
            struct gf256_parity_slot *p = &dec->parities[pi];
            if (media_seq < p->win_start || media_seq > p->win_end)
                continue;
            uint32_t off = media_seq - p->win_start;
            if (off < 64U) {
                uint64_t b = 1ULL << off;
                if (!(p->unk_lo & b))
                    continue;
                p->unk_lo &= ~b;
            } else if (off < 128U) {
                uint64_t b = 1ULL << (off - 64U);
                if (!(p->unk_hi & b))
                    continue;
                p->unk_hi &= ~b;
            } else {
                continue;
            }
            if (slen > p->max_sym_len) {
                memset(&p->sym[p->max_sym_len], 0, slen - p->max_sym_len);
                p->max_sym_len = slen;
            }
            gf_mul_add_vec(p->sym, sym, gf_cauchy(p->parity_seq, media_seq), slen);
            p->unk_cnt--;
            if (p->unk_cnt == 0U) {
                p->valid = 0;
                mask_clr(dec->active_mask, pi);
                mask_clr(dec->unit_mask, pi);
            } else if (p->unk_cnt == 1U) {
                mask_set(dec->unit_mask, pi);
            }
        }
    }
}

static void dec_insert_media(struct gf256_decoder *dec, uint32_t media_seq,
                             const uint8_t *payload, uint16_t len, int from_wire)
{
    if (len > GF256_MAX_PAYLOAD)
        len = GF256_MAX_PAYLOAD;
    struct gf256_media_slot *s = &dec->ring[media_seq & GF256_RING_MASK];
    if (s->present && s->seq == media_seq)
        return;
    /* Ignore packets arriving >= 128 seqs late so they cannot evict a newer packet
     * still needed by active parities; such late packets are already outside the
     * proxy's active solve window [highest - 95, highest]. */
    if (from_wire && s->present && (int32_t)(s->seq - media_seq) > 0)
        return;
    s->seq = media_seq;
    s->payload_len = len;
    s->present = 1;
    s->sym[0] = (uint8_t)(len >> 8);
    s->sym[1] = (uint8_t)(len & 0xFFU);
    if (len > 0)
        memcpy(&s->sym[2], payload, len);

    if (dec->active_mask[0] | dec->active_mask[1])
        dec_peel_media_into_parities(dec, media_seq, s->sym, (uint16_t)(len + 2U));
}

void gf256_dec_add_media(struct gf256_decoder *dec, uint32_t media_seq,
                         const uint8_t *payload, uint16_t len)
{
    dec_insert_media(dec, media_seq, payload, len, 1);
}

void gf256_dec_add_parity(struct gf256_decoder *dec,
                          uint32_t parity_seq,
                          uint32_t win_start, uint32_t win_end,
                          const uint8_t *sym, uint16_t sym_len)
{
    if (sym_len < 2U || sym_len > GF256_SYM_BYTES || win_end < win_start ||
        (win_end - win_start + 1U) > GF256_RING_SIZE)
        return;

    /* Avoid duplicate parity_seq among active parities */
    for (int w = 0; w < 2; w++) {
        uint64_t m = dec->active_mask[w];
        while (m) {
            uint32_t bit = (uint32_t)__builtin_ctzll(m);
            m &= m - 1ULL;
            uint32_t pi = (uint32_t)(w * 64) + bit;
            if (dec->parities[pi].parity_seq == parity_seq)
                return;
        }
    }

    const uint8_t *ksrcs[GF256_RING_SIZE];
    uint16_t klens[GF256_RING_SIZE];
    uint8_t kcoeffs[GF256_RING_SIZE];
    int kcnt = 0;
    uint16_t max_len = sym_len;
    uint64_t ulo = 0ULL, uhi = 0ULL;
    uint8_t ucnt = 0U;

    for (uint32_t seq = win_start; seq <= win_end; seq++) {
        const struct gf256_media_slot *s = &dec->ring[seq & GF256_RING_MASK];
        if (s->present && s->seq == seq) {
            uint16_t slen = (uint16_t)(s->payload_len + 2U);
            if (slen > max_len)
                max_len = slen;
            ksrcs[kcnt] = s->sym;
            klens[kcnt] = slen;
            kcoeffs[kcnt] = gf_cauchy(parity_seq, seq);
            kcnt++;
        } else {
            uint32_t off = seq - win_start;
            if (off < 64U)
                ulo |= (1ULL << off);
            else
                uhi |= (1ULL << (off - 64U));
            ucnt++;
        }
    }

    /* Window already complete -> retire immediately with zero payload math */
    if (ucnt == 0U)
        return;

    uint32_t slot = dec->parity_write_idx % GF256_MAX_PARITY;
    dec->parity_write_idx++;
    struct gf256_parity_slot *p = &dec->parities[slot];
    mask_clr(dec->active_mask, slot);
    mask_clr(dec->unit_mask, slot);

    p->parity_seq = parity_seq;
    p->win_start = win_start;
    p->win_end = win_end;
    p->max_sym_len = max_len;
    p->unk_lo = ulo;
    p->unk_hi = uhi;
    p->unk_cnt = ucnt;
    p->valid = 1;
    memcpy(p->sym, sym, sym_len);
    if (max_len > sym_len)
        memset(&p->sym[sym_len], 0, max_len - sym_len);

    int k = 0;
#if defined(__ARM_NEON) || defined(__AVX2__)
    for (; k + 4 <= kcnt; k += 4) {
        size_t min_len = klens[k];
        if (klens[k + 1] < min_len) min_len = klens[k + 1];
        if (klens[k + 2] < min_len) min_len = klens[k + 2];
        if (klens[k + 3] < min_len) min_len = klens[k + 3];
        gf_mul_add4_src(p->sym,
                        ksrcs[k],     kcoeffs[k],
                        ksrcs[k + 1], kcoeffs[k + 1],
                        ksrcs[k + 2], kcoeffs[k + 2],
                        ksrcs[k + 3], kcoeffs[k + 3],
                        min_len);
        for (int j = 0; j < 4; j++) {
            if (klens[k + j] > min_len) {
                gf_mul_add_vec(p->sym + min_len, ksrcs[k + j] + min_len,
                               kcoeffs[k + j], klens[k + j] - min_len);
            }
        }
    }
#endif
    for (; k < kcnt; k++)
        gf_mul_add_vec(p->sym, ksrcs[k], kcoeffs[k], klens[k]);

    mask_set(dec->active_mask, slot);
    if (ucnt == 1U)
        mask_set(dec->unit_mask, slot);
}

static inline int parity_all_unknowns_in_active(const struct gf256_parity_slot *p,
                                                uint32_t active_start, uint32_t active_end)
{
    if (p->win_start >= active_start && p->win_end <= active_end)
        return 1;
    uint32_t first_off = p->unk_lo ? (uint32_t)__builtin_ctzll(p->unk_lo)
                                   : (64U + (uint32_t)__builtin_ctzll(p->unk_hi));
    uint32_t last_off  = p->unk_hi ? (127U - (uint32_t)__builtin_clzll(p->unk_hi))
                                   : (63U - (uint32_t)__builtin_clzll(p->unk_lo));
    return (p->win_start + first_off >= active_start) &&
           (p->win_start + last_off <= active_end);
}

int gf256_dec_solve(struct gf256_decoder *dec,
                    uint32_t active_start, uint32_t active_end)
{
    /* O(1) instant exit on clean / already-solved links */
    if ((dec->active_mask[0] | dec->active_mask[1]) == 0ULL)
        return 0;
    if (active_end < active_start)
        return 0;
    if ((active_end - active_start + 1U) > GF256_RING_SIZE)
        active_start = active_end - GF256_RING_SIZE + 1U;

    int total_recovered = 0;

    for (;;) {
        int iter_recovered = 0;

        /* Stage A: Unit peeling cascade (unk_cnt == 1 -> single SIMD scale, no GJ!) */
        while (dec->unit_mask[0] | dec->unit_mask[1]) {
            int found = 0;
            for (int w = 0; w < 2; w++) {
                uint64_t m = dec->unit_mask[w];
                while (m) {
                    uint32_t bit = (uint32_t)__builtin_ctzll(m);
                    m &= m - 1ULL;
                    uint32_t pi = (uint32_t)(w * 64) + bit;
                    struct gf256_parity_slot *p = &dec->parities[pi];
                    if (!p->valid || p->unk_cnt != 1U) {
                        mask_clr(dec->unit_mask, pi);
                        continue;
                    }
                    uint32_t off = p->unk_lo ? (uint32_t)__builtin_ctzll(p->unk_lo)
                                             : (64U + (uint32_t)__builtin_ctzll(p->unk_hi));
                    uint32_t miss_seq = p->win_start + off;
                    if (miss_seq < active_start || miss_seq > active_end)
                        continue;

                    uint8_t inv_c = g_gf_inv[gf_cauchy(p->parity_seq, miss_seq)];
                    static uint8_t tmp[GF256_SYM_BYTES] __attribute__((aligned(32)));
                    gf_scale_copy_vec(tmp, p->sym, inv_c, p->max_sym_len);

                    p->valid = 0;
                    p->unk_cnt = 0;
                    mask_clr(dec->active_mask, pi);
                    mask_clr(dec->unit_mask, pi);

                    uint16_t orig_len = (uint16_t)(((uint16_t)tmp[0] << 8) | tmp[1]);
                    if (orig_len <= GF256_MAX_PAYLOAD) {
                        /* Zero-pad tail bytes past max_sym_len to match zero-padded rhs semantics */
                        if ((uint32_t)orig_len + 2U > p->max_sym_len)
                            memset(tmp + p->max_sym_len, 0, (size_t)orig_len + 2U - p->max_sym_len);
                        dec_insert_media(dec, miss_seq, &tmp[2], orig_len, 0);
                        iter_recovered++;
                    }
                    found = 1;
                    break;
                }
                if (found)
                    break;
            }
            if (!found)
                break;
        }

        total_recovered += iter_recovered;
        if ((dec->active_mask[0] | dec->active_mask[1]) == 0ULL)
            return total_recovered;

        /* Stage B: Symbolic-first Gauss-Jordan ONLY on remaining unk_cnt >= 2 parities */
        uint32_t used_pi[GF256_MAX_PARITY];
        int n_rows = 0;
        uint16_t max_sym_len = 0;
        uint64_t union_lo = 0ULL, union_hi = 0ULL;

        for (int w = 0; w < 2; w++) {
            uint64_t m = dec->active_mask[w];
            while (m) {
                uint32_t bit = (uint32_t)__builtin_ctzll(m);
                m &= m - 1ULL;
                uint32_t pi = (uint32_t)(w * 64) + bit;
                const struct gf256_parity_slot *p = &dec->parities[pi];
                if (!p->valid || p->unk_cnt < 2U)
                    continue;
                if (!parity_all_unknowns_in_active(p, active_start, active_end))
                    continue;
                used_pi[n_rows++] = pi;
                if (p->max_sym_len > max_sym_len)
                    max_sym_len = p->max_sym_len;

                uint64_t u = p->unk_lo;
                while (u) {
                    uint32_t off = (uint32_t)__builtin_ctzll(u);
                    u &= u - 1ULL;
                    uint32_t rel = (p->win_start + off) - active_start;
                    if (rel < 64U)
                        union_lo |= (1ULL << rel);
                    else
                        union_hi |= (1ULL << (rel - 64U));
                }
                u = p->unk_hi;
                while (u) {
                    uint32_t off = 64U + (uint32_t)__builtin_ctzll(u);
                    u &= u - 1ULL;
                    uint32_t rel = (p->win_start + off) - active_start;
                    if (rel < 64U)
                        union_lo |= (1ULL << rel);
                    else
                        union_hi |= (1ULL << (rel - 64U));
                }
            }
        }

        if (n_rows < 2)
            return total_recovered;

        uint32_t missing[GF256_RING_SIZE];
        int8_t rel_to_col[GF256_RING_SIZE];
        int n_miss = 0;
        uint64_t u = union_lo;
        while (u) {
            uint32_t rel = (uint32_t)__builtin_ctzll(u);
            u &= u - 1ULL;
            rel_to_col[rel] = (int8_t)n_miss;
            missing[n_miss++] = active_start + rel;
        }
        u = union_hi;
        while (u) {
            uint32_t rel = 64U + (uint32_t)__builtin_ctzll(u);
            u &= u - 1ULL;
            rel_to_col[rel] = (int8_t)n_miss;
            missing[n_miss++] = active_start + rel;
        }

        static uint8_t A[GF256_MAX_PARITY][GF256_RING_SIZE];
        static uint8_t T[GF256_MAX_PARITY][GF256_MAX_PARITY];
        for (int r = 0; r < n_rows; r++) {
            const struct gf256_parity_slot *p = &dec->parities[used_pi[r]];
            memset(A[r], 0, (size_t)n_miss);
            memset(T[r], 0, (size_t)n_rows);
            T[r][r] = 1U;
            uint64_t ml = p->unk_lo;
            while (ml) {
                uint32_t off = (uint32_t)__builtin_ctzll(ml);
                ml &= ml - 1ULL;
                uint32_t seq = p->win_start + off;
                A[r][rel_to_col[seq - active_start]] = gf_cauchy(p->parity_seq, seq);
            }
            uint64_t mh = p->unk_hi;
            while (mh) {
                uint32_t off = 64U + (uint32_t)__builtin_ctzll(mh);
                mh &= mh - 1ULL;
                uint32_t seq = p->win_start + off;
                A[r][rel_to_col[seq - active_start]] = gf_cauchy(p->parity_seq, seq);
            }
        }

        /* Symbolic-only RREF on tiny byte matrix (A | T) */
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
                for (int j = col; j < n_miss; j++) {
                    uint8_t tmp = A[pivot_row][j];
                    A[pivot_row][j] = A[sel][j];
                    A[sel][j] = tmp;
                }
                for (int j = 0; j < n_rows; j++) {
                    uint8_t tmp = T[pivot_row][j];
                    T[pivot_row][j] = T[sel][j];
                    T[sel][j] = tmp;
                }
            }

            uint8_t inv_piv = g_gf_inv[A[pivot_row][col]];
            if (inv_piv != 1U) {
                const uint8_t *mr = g_gf_mul_tbl[inv_piv];
                for (int j = col; j < n_miss; j++)
                    A[pivot_row][j] = mr[A[pivot_row][j]];
                for (int j = 0; j < n_rows; j++)
                    T[pivot_row][j] = mr[T[pivot_row][j]];
            }

            for (int r = 0; r < n_rows; r++) {
                if (r == pivot_row)
                    continue;
                uint8_t factor = A[r][col];
                if (factor == 0U)
                    continue;
                const uint8_t *mr = g_gf_mul_tbl[factor];
                for (int j = col; j < n_miss; j++)
                    A[r][j] ^= mr[A[pivot_row][j]];
                for (int j = 0; j < n_rows; j++)
                    T[r][j] ^= mr[T[pivot_row][j]];
            }
            pivot_row++;
        }

        /* Check solvable rows BEFORE touching any 1362-byte payloads */
        int solve_row[GF256_MAX_PARITY];
        int solve_col[GF256_MAX_PARITY];
        int n_solve = 0;
        for (int r = 0; r < pivot_row; r++) {
            int nz_col = -1, nz_cnt = 0;
            for (int c = 0; c < n_miss; c++) {
                if (A[r][c] != 0U) {
                    nz_col = c;
                    if (++nz_cnt > 1)
                        break;
                }
            }
            if (nz_cnt == 1 && nz_col >= 0) {
                if (A[r][nz_col] != 1U) {
                    const uint8_t *mr = g_gf_mul_tbl[g_gf_inv[A[r][nz_col]]];
                    for (int j = 0; j < n_rows; j++)
                        T[r][j] = mr[T[r][j]];
                }
                solve_row[n_solve] = r;
                solve_col[n_solve] = nz_col;
                n_solve++;
            }
        }

        if (n_solve == 0)
            return total_recovered;

        /* Reconstruct solvable packets from ALREADY-PEELED p->sym vectors */
        static uint8_t out_buf[GF256_MAX_PARITY][GF256_SYM_BYTES] __attribute__((aligned(32)));
        for (int s = 0; s < n_solve; s++)
            memset(out_buf[s], 0, max_sym_len);

        for (int r = 0; r < n_rows; r++) {
            const struct gf256_parity_slot *p = &dec->parities[used_pi[r]];
            size_t plen = p->max_sym_len;
            int s = 0;
#if defined(__ARM_NEON) || defined(__AVX2__)
            for (; s + 4 <= n_solve; s += 4) {
                uint8_t c0 = T[solve_row[s]][r];
                uint8_t c1 = T[solve_row[s + 1]][r];
                uint8_t c2 = T[solve_row[s + 2]][r];
                uint8_t c3 = T[solve_row[s + 3]][r];
                if ((c0 | c1 | c2 | c3) == 0U)
                    continue;
                gf_mul_add4_dst(out_buf[s], c0, out_buf[s + 1], c1,
                                out_buf[s + 2], c2, out_buf[s + 3], c3,
                                p->sym, plen);
            }
#endif
            for (; s < n_solve; s++) {
                uint8_t c = T[solve_row[s]][r];
                if (c)
                    gf_mul_add_vec(out_buf[s], p->sym, c, plen);
            }
        }

        int stage_b_rec = 0;
        for (int s = 0; s < n_solve; s++) {
            uint16_t orig_len = (uint16_t)(((uint16_t)out_buf[s][0] << 8) | out_buf[s][1]);
            if (orig_len <= GF256_MAX_PAYLOAD) {
                /* Zero-pad tail bytes past max_sym_len to match zero-padded rhs semantics */
                if ((uint32_t)orig_len + 2U > max_sym_len)
                    memset(out_buf[s] + max_sym_len, 0, (size_t)orig_len + 2U - max_sym_len);
                dec_insert_media(dec, missing[solve_col[s]], &out_buf[s][2], orig_len, 0);
                stage_b_rec++;
            }
        }
        total_recovered += stage_b_rec;
        if (stage_b_rec == 0)
            return total_recovered;
    }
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
