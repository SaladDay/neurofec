/*
 * Bit-exact C-to-Python 0-LSB Parity Verifier + Latency & GF(256) Codec Benchmark.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../include/neurofec_common.h"
#include "../include/neurofec_infer.h"
#include "gf256_streaming.h"

struct parity_vector {
    int8_t   x[NEUROFEC_X_DIM];
    int8_t   h_in[NEUROFEC_H_DIM];
    int8_t   h_exp[NEUROFEC_H_DIM];
    int8_t   out_raw_exp[NEUROFEC_OUT_DIM];
    uint8_t  pad0;
    uint16_t parity_q8_exp;
    uint16_t trim_q8_exp;
    uint8_t  span_exp;
    uint8_t  pad1[3];
};

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int test_gf256_streaming(void)
{
    static struct gf256_encoder enc;
    static struct gf256_decoder dec;
    gf256_enc_init(&enc);
    gf256_dec_init(&dec);

    /* Simulate 3 frames (10, 12, 10 packets = 32 media packets), variable H.264 sizes */
    uint8_t orig[32][GF256_MAX_PAYLOAD];
    uint16_t lens[32];
    for (int s = 0; s < 32; s++) {
        lens[s] = (uint16_t)(300 + ((s * 97) % 850));
        for (int b = 0; b < lens[s]; b++)
            orig[s][b] = (uint8_t)((s * 31 + b * 17 + 7) & 0xFF);
        gf256_enc_add_media(&enc, (uint32_t)s, orig[s], lens[s]);
    }

    /* Frame 0: seq 0..9, 2 parity packets covering [0..9]
     * Frame 1: seq 10..21, 5 parity packets covering [0..21]
     * Frame 2: seq 22..31, 5 parity packets covering [0..31]
     * Total parity = 12 across 3 frames
     * Now wipe out an ENTIRE 10-packet contiguous burst across Frame 0 & 1 (seq 4..13) */
    uint32_t pseq = 0;
    uint8_t psym[GF256_SYM_BYTES];
    uint16_t plen = 0;

    for (uint32_t s = 0; s < 32; s++) {
        if (s >= 4 && s <= 13)
            continue; /* 10-packet contiguous wireless burst drop */
        gf256_dec_add_media(&dec, s, orig[s], lens[s]);
    }

    /* Frame 0 parity (2 pkts, 1 survives) */
    for (int i = 0; i < 2; i++) {
        if (gf256_enc_make_parity(&enc, 0, 9, &pseq, psym, &plen) != 0)
            return -1;
        if (i == 0)
            gf256_dec_add_parity(&dec, pseq, 0, 9, psym, plen);
    }
    /* Frame 1 parity (5 pkts, 4 survive) */
    for (int i = 0; i < 5; i++) {
        if (gf256_enc_make_parity(&enc, 0, 21, &pseq, psym, &plen) != 0)
            return -1;
        if (i != 2)
            gf256_dec_add_parity(&dec, pseq, 0, 21, psym, plen);
    }
    /* Frame 2 parity (5 pkts, all 5 survive -> total 10 surviving parities == 10 burst drops) */
    for (int i = 0; i < 5; i++) {
        if (gf256_enc_make_parity(&enc, 0, 31, &pseq, psym, &plen) != 0)
            return -1;
        gf256_dec_add_parity(&dec, pseq, 0, 31, psym, plen);
    }

    int rec = gf256_dec_solve(&dec, 0, 31);
    if (rec != 10) {
        fprintf(stderr, "GF256 FAIL: expected 10 recovered packets, got %d\n", rec);
        return -1;
    }

    uint8_t check[GF256_MAX_PAYLOAD];
    uint16_t clen = 0;
    for (uint32_t s = 0; s < 32; s++) {
        if (!gf256_dec_get_media(&dec, s, check, &clen) || clen != lens[s] ||
            memcmp(check, orig[s], lens[s]) != 0) {
            fprintf(stderr, "GF256 FAIL: byte mismatch on recovered seq=%u\n", s);
            return -1;
        }
    }

    /* Benchmark GF(256) encode + 10-packet burst decode speed */
    uint64_t t0 = now_ns();
    const int N_BENCH = 500;
    for (int it = 0; it < N_BENCH; it++) {
        gf256_dec_init(&dec);
        for (uint32_t s = 0; s < 32; s++) {
            if (s >= 4 && s <= 13)
                continue;
            gf256_dec_add_media(&dec, s, orig[s], lens[s]);
        }
        for (int i = 0; i < 10; i++) {
            gf256_enc_make_parity(&enc, 0, 31, &pseq, psym, &plen);
            gf256_dec_add_parity(&dec, pseq, 0, 31, psym, plen);
        }
        gf256_dec_solve(&dec, 0, 31);
    }
    uint64_t dt = now_ns() - t0;
    double us_per_burst = (double)dt / (double)N_BENCH / 1000.0;
    printf("GF(256) Streaming Codec: PASS (10/10 contiguous burst pkts recovered byte-exact, %.1f us/10-pkt-burst)\n",
           us_per_burst);
    return 0;
}

int main(int argc, char **argv)
{
    if (test_gf256_streaming() != 0)
        return 1;

    if (argc < 3) {
        printf("Usage: %s <weights.bin> <parity_vectors.bin>\n", argv[0]);
        return 0;
    }

    FILE *fw = fopen(argv[1], "rb");
    if (!fw) {
        perror("fopen weights");
        return 1;
    }
    struct neurofec_weights w;
    if (fread(&w, 1, sizeof(w), fw) != sizeof(w)) {
        fprintf(stderr, "Invalid weight file size (expected %zu)\n", sizeof(w));
        fclose(fw);
        return 1;
    }
    fclose(fw);

    if (w.magic != NEUROFEC_MAGIC || w.version != NEUROFEC_VERSION) {
        fprintf(stderr, "Bad magic/version: 0x%08x v%u\n", w.magic, w.version);
        return 1;
    }

    FILE *fv = fopen(argv[2], "rb");
    if (!fv) {
        perror("fopen vectors");
        return 1;
    }
    uint32_t nvec = 0;
    if (fread(&nvec, sizeof(nvec), 1, fv) != 1) {
        fprintf(stderr, "Failed reading vector count\n");
        fclose(fv);
        return 1;
    }

    int pass = 0;
    for (uint32_t i = 0; i < nvec; i++) {
        struct parity_vector v;
        if (fread(&v, sizeof(v), 1, fv) != 1) {
            fprintf(stderr, "Short read on vector %u\n", i);
            fclose(fv);
            return 1;
        }
        int8_t h_next[NEUROFEC_H_DIM];
        int8_t out_raw[NEUROFEC_OUT_DIM];
        uint16_t pq8 = 0, tq8 = 0;
        uint8_t sw = 0;
        neurofec_infer_step(&w, v.x, v.h_in, h_next, &pq8, &tq8, &sw, out_raw);

        int ok = (memcmp(h_next, v.h_exp, NEUROFEC_H_DIM) == 0) &&
                 (memcmp(out_raw, v.out_raw_exp, NEUROFEC_OUT_DIM) == 0) &&
                 (pq8 == v.parity_q8_exp) &&
                 (tq8 == v.trim_q8_exp) &&
                 (sw == v.span_exp);
        if (!ok) {
            fprintf(stderr, "PARITY MISMATCH at vector %u: pq8=%u/%u tq8=%u/%u sw=%u/%u\n",
                    i, pq8, v.parity_q8_exp, tq8, v.trim_q8_exp, sw, v.span_exp);
            fclose(fv);
            return 1;
        }
        pass++;
    }
    fclose(fv);

    /* Benchmark pure-C single-core INT8 inference speed */
    int8_t x[NEUROFEC_X_DIM] = {12, 4, 3, 8, 15, 10, 4, 24, 32, 6, 40, 96, 30, -30, 64, 5};
    int8_t h[NEUROFEC_H_DIM];
    memset(h, 0, sizeof(h));
    int8_t out_raw[NEUROFEC_OUT_DIM];
    uint16_t pq8 = 0, tq8 = 0;
    uint8_t sw = 0;
    volatile uint32_t sink = 0;

    const int ITERS = 200000;
    uint64_t t0 = now_ns();
    for (int i = 0; i < ITERS; i++) {
        x[0] = (int8_t)((i & 63) - 32);
        neurofec_infer_step(&w, x, h, h, &pq8, &tq8, &sw, out_raw);
        sink += pq8 + tq8 + sw;
    }
    uint64_t dt = now_ns() - t0;
    double us_per_frame = (double)dt / (double)ITERS / 1000.0;

    printf("C-to-Python Bit-Exact Parity: %d/%u PASS (0-LSB exact) | Weight size: %zu bytes (%.1f KB)\n",
           pass, nvec, sizeof(w), (double)sizeof(w) / 1024.0);
    printf("Pure-C Single-Core INT8 Inference: %.2f us/frame (%.0f frames/sec, sink=%u)\n",
           us_per_frame, 1e6 / us_per_frame, sink);
    return 0;
}
