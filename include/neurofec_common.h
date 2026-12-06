#ifndef NEUROFEC_COMMON_H
#define NEUROFEC_COMMON_H

/*
 * NeuroFEC: 20,476-byte integer-only INT8 recurrent controller for streaming FEC
 * in real-time video (WebRTC / RTP).
 *
 * Architecture (0 floats, branchless INT8/INT32 arithmetic):
 *   Input:   x[16] (real-time telemetry) || h[32] (recurrent hidden state) = 48
 *   Layer 1: 48  -> 112 (INT8xINT8 + INT32 bias, arithmetic right shift, clamp [0, 127])
 *   Hidden:  h_next[0..31] = ((256 - alpha) * h[k] + alpha * a1[k]) >> 8
 *   Layer 2: 112 -> 112 (INT8xINT8 + INT32 bias, arithmetic right shift, clamp [0, 127])
 *   Layer 3: 112 -> 3   (INT8xINT8 + INT32 bias, arithmetic right shift, clamp [-128, 127])
 *   Outputs via 256-entry LUTs:
 *     out[0] + 128 -> parity_lut[0..255] -> parity_ratio_q8 (0..154 = 0.00x..0.60x)
 *     out[1] + 128 -> trim_lut[0..255]   -> media_trim_q8 (64..256 = 0.25x..1.00x) or mult_q8 (128..320)
 *     out[2] + 128 -> span_lut[0..255]   -> spread_span_w   (1, 2, or 3 frames)
 *
 * Exact struct neurofec_weights size: 20,476 bytes (20.0 KB).
 */

#include <stdint.h>

#define NEUROFEC_MAGIC   0x4E464543U /* "NFEC" */
#define NEUROFEC_VERSION 1U

#define NEUROFEC_X_DIM   16
#define NEUROFEC_H_DIM   32
#define NEUROFEC_IN_DIM  (NEUROFEC_X_DIM + NEUROFEC_H_DIM) /* 48 */
#define NEUROFEC_L1_DIM  112
#define NEUROFEC_L2_DIM  112
#define NEUROFEC_OUT_DIM 3

#define NEUROFEC_PARITY_MIN_Q8 0U
#define NEUROFEC_PARITY_MAX_Q8 256U /* upper bound of the parity range */
#define NEUROFEC_TRIM_MIN_Q8   64U  /*  0.25x */
#define NEUROFEC_TRIM_MAX_Q8   256U /*  1.00x */

/* flags bit1: trim_lut outputs multiplicative rate step mult_q8 in [128..320] (0.50x..1.25x/frame)
 * flags bit2: multi-timescale recurrent hidden state (h[0..15] fast alpha, h[16..31] slow alpha>>2)
 * flags bit3: decouple single-frame IDR downward trims from steady-state P-frame prev_tq8 integrator
 * flags bit4: 4-band architecture — 4-band rounded hidden alphas packed in _reserved[0] + L2 residual skip (0 extra bytes) */
#define NEUROFEC_FLAG_MULT_TRIM     2U
#define NEUROFEC_FLAG_MULTISCALE_H  4U
#define NEUROFEC_FLAG_IDR_DECOUPLED 8U
#define NEUROFEC_FLAG_FOURBAND_ARCH      16U

struct neurofec_weights {
    uint32_t magic;
    uint32_t version;
    uint32_t generation;
    uint32_t flags;

    uint8_t  shift1;
    uint8_t  shift2;
    uint8_t  shift3;
    uint8_t  h_alpha_q8;
    uint32_t _reserved[3];

    int8_t   w1[NEUROFEC_L1_DIM * NEUROFEC_IN_DIM];  /*  5,376 B */
    int32_t  b1[NEUROFEC_L1_DIM];                    /*    448 B */
    int8_t   w2[NEUROFEC_L2_DIM * NEUROFEC_L1_DIM];  /* 12,544 B */
    int32_t  b2[NEUROFEC_L2_DIM];                    /*    448 B */
    int8_t   w3[NEUROFEC_OUT_DIM * NEUROFEC_L2_DIM]; /*    336 B */
    int32_t  b3[NEUROFEC_OUT_DIM];                   /*     12 B */

    uint16_t parity_lut[256];                        /*    512 B */
    uint16_t trim_lut[256];                          /*    512 B */
    uint8_t  span_lut[256];                          /*    256 B */
};

/*
 * Exact size check:
 *   header = 32 B
 *   L1     = 5376 + 448 = 5824 B
 *   L2     = 12544 + 448 = 12992 B
 *   L3     = 336 + 12 = 348 B
 *   LUTs   = 512 + 512 + 256 = 1280 B
 *   Total  = 20,476 bytes (20.0 KB exact)
 */
_Static_assert(sizeof(struct neurofec_weights) == 20476,
               "struct neurofec_weights must be exactly 20,476 bytes (20.0 KB)");

#endif /* NEUROFEC_COMMON_H */
