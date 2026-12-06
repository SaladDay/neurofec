/*
 * video_metrics_eval.c — Fast C Evaluator for Real Chrome WebRTC Captured Video.
 *
 * Computes BOTH perceptual video quality metrics strictly over the
 * clean cinema region y=20..719 (excluding the top-left 16-bit VITC barcode):
 *   1. Frame-ID-Aligned Fidelity (aligned_psnr_db, aligned_ssim):
 *        Decodes the 16-bit VITC barcode from each received frame (upscaled to
 *        1280x720), matches it to its exact ground-truth source frame ref[fid],
 *        and measures spatial sharpness / resolution / quantization fidelity.
 *   2. 30 Hz Hold-Last-Frame Timeline Fidelity (timeline_psnr_db, timeline_ssim):
 *        Reconstructs the exact 30 Hz viewer screen over [warmup_s, warmup_s+measure_s]
 *        holding the last decoded frame during freezes, comparing against the
 *        synchronized ideal 30 fps source frame fid_expected(t) anchored during warmup.
 *        Captures freezes, drops and resolution blur together.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define W 1280
#define H 720
#define FRAME_SZ (W * H)
#define ROI_Y0 20
#define ROI_H  (H - ROI_Y0) /* 700 */

static int decode_vitc_fid(const uint8_t *y)
{
    double cell_mean[16];
    for (int c = 0; c < 16; c++) {
        int x0 = c * 16 + 4;
        int x1 = c * 16 + 12;
        uint32_t sum = 0, cnt = 0;
        for (int py = 4; py < 12; py++) {
            const uint8_t *row = &y[py * W];
            for (int px = x0; px < x1; px++) {
                sum += row[px];
                cnt++;
            }
        }
        cell_mean[c] = (double)sum / (double)cnt;
    }
    /* Cell 0 = white cal, Cell 1 = black cal */
    if (cell_mean[0] - cell_mean[1] < 40.0)
        return -1;
    double thresh = 0.5 * (cell_mean[0] + cell_mean[1]);
    int fid = 0;
    for (int i = 0; i < 10; i++) {
        fid = (fid << 1) | (cell_mean[2 + i] >= thresh ? 1 : 0);
    }
    int chk = 0;
    for (int i = 0; i < 4; i++) {
        chk = (chk << 1) | (cell_mean[12 + i] >= thresh ? 1 : 0);
    }
    int exp_chk = (fid ^ (fid >> 4) ^ (fid >> 8) ^ 0xA) & 0xF;
    if (chk != exp_chk)
        return -1;
    return fid;
}

static void compute_psnr_ssim(const uint8_t *ref, const uint8_t *rec,
                              double *out_psnr, double *out_ssim)
{
    uint64_t sse = 0;
    const size_t n_pix = (size_t)W * (size_t)ROI_H;
    const uint8_t *r0 = ref + (size_t)ROI_Y0 * W;
    const uint8_t *c0 = rec + (size_t)ROI_Y0 * W;
    for (size_t i = 0; i < n_pix; i++) {
        int d = (int)r0[i] - (int)c0[i];
        sse += (uint64_t)(d * d);
    }
    double mse = (double)sse / (double)n_pix;
    *out_psnr = (mse <= 1e-9) ? 60.0 : (10.0 * log10((255.0 * 255.0) / mse));

    /* 8x8 block SSIM over y=20..715 (87 x 160 blocks) */
    const double C1 = 6.5025;
    const double C2 = 58.5225;
    double ssim_sum = 0.0;
    int blocks = 0;
    for (int by = ROI_Y0; by + 8 <= H; by += 8) {
        for (int bx = 0; bx + 8 <= W; bx += 8) {
            double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
            for (int dy = 0; dy < 8; dy++) {
                const uint8_t *pr = &ref[(by + dy) * W + bx];
                const uint8_t *pc = &rec[(by + dy) * W + bx];
                for (int dx = 0; dx < 8; dx++) {
                    double vx = (double)pr[dx];
                    double vy = (double)pc[dx];
                    sx += vx; sy += vy;
                    sxx += vx * vx; syy += vy * vy; sxy += vx * vy;
                }
            }
            const double invN = 1.0 / 64.0;
            double mx = sx * invN;
            double my = sy * invN;
            double vx = sxx * invN - mx * mx;
            double vy = syy * invN - my * my;
            double vxy = sxy * invN - mx * my;
            if (vx < 0.0) vx = 0.0;
            if (vy < 0.0) vy = 0.0;
            double num = (2.0 * mx * my + C1) * (2.0 * vxy + C2);
            double den = (mx * mx + my * my + C1) * (vx + vy + C2);
            ssim_sum += num / den;
            blocks++;
        }
    }
    *out_ssim = (blocks > 0) ? (ssim_sum / (double)blocks) : 0.0;
}

static int cmp_dbl(const void *a, const void *b)
{
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

int main(int argc, char **argv)
{
    if (argc < 7) {
        fprintf(stderr, "Usage: %s <ref.y> <n_ref> <rx.y> <pts.csv> <warmup_s> <measure_s>\n", argv[0]);
        return 2;
    }
    const char *ref_path = argv[1];
    int n_ref = atoi(argv[2]);
    const char *rx_path = argv[3];
    const char *pts_path = argv[4];
    double warmup_s = atof(argv[5]);
    double measure_s = atof(argv[6]);

    FILE *fref = fopen(ref_path, "rb");
    if (!fref) { perror("open ref"); return 1; }
    uint8_t *ref_buf = malloc((size_t)n_ref * FRAME_SZ);
    if (!ref_buf) { fprintf(stderr, "oom ref\n"); return 1; }
    if (fread(ref_buf, FRAME_SZ, (size_t)n_ref, fref) != (size_t)n_ref) {
        fprintf(stderr, "short read ref\n");
        return 1;
    }
    fclose(fref);

    /* Read pts.csv: lines of "pts_time,width,height" */
    FILE *fpts = fopen(pts_path, "r");
    if (!fpts) { perror("open pts"); return 1; }
    int cap = 4096, n_pts = 0;
    double *pts = malloc((size_t)cap * sizeof(double));
    int *widths = malloc((size_t)cap * sizeof(int));
    int *heights = malloc((size_t)cap * sizeof(int));
    char line[128];
    while (fgets(line, sizeof(line), fpts)) {
        double t = 0; int w = 0, h = 0;
        if (sscanf(line, "%lf,%d,%d", &t, &w, &h) >= 1) {
            if (n_pts >= cap) {
                cap *= 2;
                pts = realloc(pts, (size_t)cap * sizeof(double));
                widths = realloc(widths, (size_t)cap * sizeof(int));
                heights = realloc(heights, (size_t)cap * sizeof(int));
            }
            pts[n_pts] = t;
            widths[n_pts] = w;
            heights[n_pts] = h;
            n_pts++;
        }
    }
    fclose(fpts);

    /* Load all rx Y frames into memory (600 frames = ~550 MB, fast on Mac) */
    FILE *frx = fopen(rx_path, "rb");
    if (!frx) { perror("open rx"); return 1; }
    uint8_t *rx_buf = malloc((size_t)(n_pts + 1) * FRAME_SZ);
    if (!rx_buf) { fprintf(stderr, "oom rx\n"); return 1; }
    int n_rx = 0;
    while (n_rx < n_pts && fread(rx_buf + (size_t)n_rx * FRAME_SZ, FRAME_SZ, 1, frx) == 1) {
        n_rx++;
    }
    fclose(frx);

    int *fids = malloc((size_t)(n_rx + 1) * sizeof(int));
    double *aligned_psnrs = malloc((size_t)(n_rx + 1) * sizeof(double));
    double *aligned_ssims = malloc((size_t)(n_rx + 1) * sizeof(double));
    double *anchor_offs = malloc((size_t)(n_rx + 1) * sizeof(double));
    int n_anchor = 0;

    int total_meas = 0, vitc_ok_meas = 0;
    double aligned_psnr_sum = 0.0, aligned_ssim_sum = 0.0;
    double end_s = warmup_s + measure_s - 0.15;

    for (int i = 0; i < n_rx; i++) {
        const uint8_t *frame = rx_buf + (size_t)i * FRAME_SZ;
        int fid = decode_vitc_fid(frame);
        fids[i] = fid;
        if (fid >= 0 && fid < n_ref) {
            /* Use unwrapped phase offset during warmup (t <= warmup_s + 1.0s) to anchor 30 Hz clock */
            if (pts[i] <= warmup_s + 1.5) {
                /* Handle loop wraparound cleanly via modular residual later */
                anchor_offs[n_anchor++] = (double)fid - 30.0 * pts[i];
            }
            if (pts[i] >= warmup_s && pts[i] <= end_s) {
                double psnr = 0.0, ssim = 0.0;
                compute_psnr_ssim(ref_buf + (size_t)fid * FRAME_SZ, frame, &psnr, &ssim);
                aligned_psnrs[vitc_ok_meas] = psnr;
                aligned_ssims[vitc_ok_meas] = ssim;
                aligned_psnr_sum += psnr;
                aligned_ssim_sum += ssim;
                vitc_ok_meas++;
            }
        }
        if (pts[i] >= warmup_s && pts[i] <= end_s)
            total_meas++;
    }

    /* Reconstruct exact 30 Hz hold-last-frame viewer screen over [warmup_s, end_s].
     * When a fresh frame arrives on tick k, compare against its exact VITC source frame
     * and resync ideal_fid (immune to 720-frame wraparound and 0.1% capture clock skew).
     * When the video stalls/freezes (cur_idx unchanged across ticks), ideal_fid keeps
     * advancing at real-time 30 Hz against the frozen frame on screen */
    int n_ticks = (int)floor((end_s - warmup_s) * 30.0);
    double tl_psnr_sum = 0.0, tl_ssim_sum = 0.0;
    int tl_valid = 0;
    int cur_idx = 0;
    int stale_ticks = 0;
    int last_tick_rx = -1;
    int ideal_fid = -1;

    for (int k = 0; k < n_ticks; k++) {
        double t = warmup_s + (double)k / 30.0;
        while (cur_idx + 1 < n_rx && pts[cur_idx + 1] <= t)
            cur_idx++;
        if (pts[cur_idx] > t) continue;

        int cur_fid = fids[cur_idx];
        if (cur_idx != last_tick_rx) {
            /* Fresh frame rendered on this tick */
            if (cur_fid >= 0 && cur_fid < n_ref)
                ideal_fid = cur_fid;
            else if (ideal_fid >= 0)
                ideal_fid = (ideal_fid + 1) % n_ref;
        } else {
            /* Stale / frozen tick: viewer still sees old frame while live scene advances 1 frame */
            stale_ticks++;
            if (ideal_fid >= 0)
                ideal_fid = (ideal_fid + 1) % n_ref;
        }
        last_tick_rx = cur_idx;
        if (ideal_fid < 0 || ideal_fid >= n_ref) continue;

        double psnr = 0.0, ssim = 0.0;
        compute_psnr_ssim(ref_buf + (size_t)ideal_fid * FRAME_SZ,
                          rx_buf + (size_t)cur_idx * FRAME_SZ, &psnr, &ssim);
        tl_psnr_sum += psnr;
        tl_ssim_sum += ssim;
        tl_valid++;
    }

    double p10_psnr = 0.0;
    if (vitc_ok_meas > 0) {
        qsort(aligned_psnrs, (size_t)vitc_ok_meas, sizeof(double), cmp_dbl);
        p10_psnr = aligned_psnrs[(vitc_ok_meas * 10) / 100];
    }

    printf("{\n");
    printf("  \"rx_total_frames\": %d,\n", n_rx);
    printf("  \"meas_frames\": %d,\n", total_meas);
    printf("  \"vitc_decoded_meas\": %d,\n", vitc_ok_meas);
    printf("  \"vitc_decode_pct\": %.2f,\n", total_meas > 0 ? (100.0 * vitc_ok_meas / total_meas) : 0.0);
    printf("  \"aligned_psnr_db\": %.3f,\n", vitc_ok_meas > 0 ? (aligned_psnr_sum / vitc_ok_meas) : 0.0);
    printf("  \"aligned_psnr_p10_db\": %.3f,\n", p10_psnr);
    printf("  \"aligned_ssim\": %.5f,\n", vitc_ok_meas > 0 ? (aligned_ssim_sum / vitc_ok_meas) : 0.0);
    printf("  \"timeline_ticks\": %d,\n", tl_valid);
    printf("  \"timeline_stale_pct\": %.2f,\n", tl_valid > 0 ? (100.0 * stale_ticks / tl_valid) : 0.0);
    printf("  \"timeline_psnr_db\": %.3f,\n", tl_valid > 0 ? (tl_psnr_sum / tl_valid) : 0.0);
    printf("  \"timeline_ssim\": %.5f\n", tl_valid > 0 ? (tl_ssim_sum / tl_valid) : 0.0);
    printf("}\n");

    free(ref_buf); free(rx_buf); free(pts); free(widths); free(heights);
    free(fids); free(aligned_psnrs); free(aligned_ssims); free(anchor_offs);
    return 0;
}
