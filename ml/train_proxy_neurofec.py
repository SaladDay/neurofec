#/usr/bin/env python3
"""
Proxy-Native 20.0 KB (20,476 B) Zero-Float INT8 Recurrent Neural Controller Trainer
for `neurofec_udp_proxy` (Unmodified Google Chrome 153 / libwebrtc).

Exact 1-to-1 Feature & Architecture Contract:
  - 16-dim sender-visible integer features x[0..15] bit-matched to `tx_build_features()`
    in src/neurofec_udp_proxy.c (0 oracle, 0 future leakage, genuine RTT-delayed feedback).
  - Architecture: 48 (x[16] || h[32]) -> 112 -> 112 -> 3, FLAG_FOURBAND_ARCH (4-band
    multi-timescale recurrent hidden alphas + branchless L2 skip a1>>1), exact 20,476 B.
  - Environment: vectorized GPU closed loop (Chrome GCC + Linux TBF + hybrid Cauchy
    GF(256)), batch-size parallel links across 8 training regimes.
  - Stage 1: supervised warm start (--warmstart-steps) on a loss-proportional parity schedule.
  - Stage 2: quantization-aware PPO with truncated BPTT.
  - Stage 3: integer CRN evolution strategies on the exact INT8 forward pass; the exported
    weights are checked against src/parity_check.c (1000 vectors, 0-LSB).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fixed_point import (
    FLAG_FOURBAND_ARCH,
    H_DIM,
    IN_DIM,
    L1_DIM,
    L2_DIM,
    OUT_DIM,
    X_DIM,
    NeuroFECWeightPack,
    default_luts,
    generate_parity_suite,
    pack_h_alphas,
)


# ---------------------------------------------------------------------------
# Proxy-Native LUTs (exact 0% deadzone on [0..51], fine 0..60% range)
# ---------------------------------------------------------------------------

def proxy_luts() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    parity_lut = np.zeros(256, dtype=np.uint16)
    trim_lut = np.full(256, 256, dtype=np.uint16)
    span_lut = np.ones(256, dtype=np.uint8)

    # idx 0..51   -> EXACT 0 parity (clean fiber & no-loss congestion fade deadzone)
    # idx 52..255 -> smooth 0..154 Q8 (0.0% .. 60.16% matching NF_PARITY_CAP_Q8 = 154)
    for idx in range(256):
        if idx <= 51:
            parity_lut[idx] = 0
        else:
            parity_lut[idx] = int(round((idx - 51) * 154.0 / (255 - 51)))
        if idx < 85:
            span_lut[idx] = 1
        elif idx < 170:
            span_lut[idx] = 2
        else:
            span_lut[idx] = 3
    return parity_lut, trim_lut, span_lut


# ---------------------------------------------------------------------------
# Vectorized Closed-Loop Chrome GCC + Linux TBF + Hybrid GF(256) Proxy Sim
# ---------------------------------------------------------------------------

REGIME_CLEAN_FIBER = 0
REGIME_CLEAN_NEAR_CAP = 1
REGIME_FADE_NOLOSS = 2
REGIME_COMPETING_TCP = 3
REGIME_CROSS_OCEAN = 4
REGIME_WIFI_STORM = 5
REGIME_FADE_MIXED = 6
REGIME_REVERSE_LOSS = 7
NUM_REGIMES = 8

REGIME_NAMES = [
    "clean_fiber",
    "clean_near_cap",
    "fade_noloss",
    "competing_tcp",
    "cross_ocean",
    "wifi_storm",
    "fade_mixed",
    "reverse_loss",
]


class ProxyChromeEnv:
    """
    Batched 30 Hz (33.3 ms/step) closed-loop simulator matching real Chrome 153
    + Linux 5.15 tc tbf/netem + src/neurofec_udp_proxy.c telemetry bit-for-bit.
    """

    def __init__(self, batch_size: int, device: torch.device, horizon: int = 240):
        self.B = batch_size
        self.device = device
        self.horizon = horizon
        self.max_delay_slots = 10  # feedback delay clamped to 9 slots (300 ms)

    def reset(self, seed: int | None = None, eval_mode: bool = False) -> torch.Tensor:
        g = None
        if seed is not None:
            g = torch.Generator(device=self.device)
            g.manual_seed(seed)

        B, dev = self.B, self.device
        # Balanced regime assignment
        if eval_mode:
            self.regime = torch.arange(B, device=dev) % NUM_REGIMES
        else:
            probs = torch.tensor([0.14, 0.11, 0.15, 0.10, 0.20, 0.12, 0.10, 0.08], device=dev)
            self.regime = torch.multinomial(probs, B, replacement=True, generator=g)

        def u(lo: float, hi: float) -> torch.Tensor:
            return lo + (hi - lo) * torch.rand(B, device=dev, generator=g)

        # Base physical parameters per regime (randomized within realistic range for generalization)
        self.base_cap_kbps = torch.full((B,), 6000.0, device=dev)
        self.fade_cap_kbps = torch.full((B,), 6000.0, device=dev)
        self.fade_start = torch.full((B,), 999, dtype=torch.long, device=dev)
        self.fade_end = torch.full((B,), 999, dtype=torch.long, device=dev)
        self.base_rtt_ms = torch.full((B,), 60.0, device=dev)
        self.buf_bytes = torch.full((B,), 140000.0, device=dev)
        self.ge_p = torch.zeros(B, device=dev)     # good->bad prob per pkt
        self.ge_r = torch.ones(B, device=dev)      # bad->good prob per pkt (mean burst = 1/r)
        self.storm_p = torch.zeros(B, device=dev)
        self.storm_r = torch.ones(B, device=dev)
        self.rev_loss = torch.zeros(B, device=dev)
        self.tcp_phase = u(0.0, 6.283)
        self.tcp_period = u(28.0, 65.0)
        self.tcp_share = u(0.35, 0.65)

        m = self.regime == REGIME_CLEAN_FIBER
        self.base_cap_kbps[m] = u(15000.0, 50000.0)[m]
        self.fade_cap_kbps[m] = self.base_cap_kbps[m]
        self.base_rtt_ms[m] = u(16.0, 55.0)[m]
        self.buf_bytes[m] = u(180000.0, 300000.0)[m]

        m = self.regime == REGIME_CLEAN_NEAR_CAP
        self.base_cap_kbps[m] = u(2300.0, 3600.0)[m]
        self.fade_cap_kbps[m] = self.base_cap_kbps[m]
        self.base_rtt_ms[m] = u(25.0, 80.0)[m]
        self.buf_bytes[m] = u(42000.0, 75000.0)[m]

        m = self.regime == REGIME_FADE_NOLOSS
        self.base_cap_kbps[m] = u(4500.0, 7000.0)[m]
        self.fade_cap_kbps[m] = u(1200.0, 2100.0)[m]
        self.fade_start[m] = torch.randint(45, 90, (B,), device=dev, generator=g)[m]
        self.fade_end[m] = self.fade_start[m] + torch.randint(60, 120, (B,), device=dev, generator=g)[m]
        self.base_rtt_ms[m] = u(35.0, 95.0)[m]
        self.buf_bytes[m] = u(35000.0, 60000.0)[m]

        m = self.regime == REGIME_COMPETING_TCP
        self.base_cap_kbps[m] = u(4500.0, 7500.0)[m]
        self.fade_cap_kbps[m] = self.base_cap_kbps[m]
        self.base_rtt_ms[m] = u(35.0, 85.0)[m]
        self.buf_bytes[m] = u(65000.0, 110000.0)[m]

        m = self.regime == REGIME_CROSS_OCEAN
        self.base_cap_kbps[m] = u(4800.0, 9000.0)[m]
        self.fade_cap_kbps[m] = self.base_cap_kbps[m]
        self.base_rtt_ms[m] = u(110.0, 260.0)[m]
        self.buf_bytes[m] = u(140000.0, 220000.0)[m]
        self.ge_p[m] = u(0.015, 0.042)[m]
        self.ge_r[m] = u(0.18, 0.34)[m]

        m = self.regime == REGIME_WIFI_STORM
        self.base_cap_kbps[m] = u(4800.0, 9000.0)[m]
        self.fade_cap_kbps[m] = self.base_cap_kbps[m]
        self.base_rtt_ms[m] = u(30.0, 115.0)[m]
        self.buf_bytes[m] = u(120000.0, 180000.0)[m]
        self.ge_p[m] = u(0.005, 0.014)[m]
        self.ge_r[m] = u(0.28, 0.45)[m]
        self.storm_p[m] = u(0.025, 0.050)[m]
        self.storm_r[m] = u(0.18, 0.30)[m]
        self.fade_start[m] = torch.randint(45, 85, (B,), device=dev, generator=g)[m]
        self.fade_end[m] = self.fade_start[m] + torch.randint(65, 115, (B,), device=dev, generator=g)[m]

        m = self.regime == REGIME_FADE_MIXED
        self.base_cap_kbps[m] = u(4800.0, 7000.0)[m]
        self.fade_cap_kbps[m] = u(1600.0, 2500.0)[m]
        self.fade_start[m] = torch.randint(45, 85, (B,), device=dev, generator=g)[m]
        self.fade_end[m] = self.fade_start[m] + torch.randint(65, 110, (B,), device=dev, generator=g)[m]
        self.base_rtt_ms[m] = u(55.0, 145.0)[m]
        self.buf_bytes[m] = u(48000.0, 78000.0)[m]
        self.ge_p[m] = u(0.008, 0.022)[m]
        self.ge_r[m] = u(0.24, 0.40)[m]

        m = self.regime == REGIME_REVERSE_LOSS
        self.base_cap_kbps[m] = u(5000.0, 10000.0)[m]
        self.fade_cap_kbps[m] = self.base_cap_kbps[m]
        self.base_rtt_ms[m] = u(50.0, 140.0)[m]
        self.buf_bytes[m] = u(120000.0, 180000.0)[m]
        self.ge_p[m] = torch.where(u(0.0, 1.0) < 0.5, torch.zeros_like(self.ge_p), u(0.010, 0.024))[m]
        self.ge_r[m] = u(0.25, 0.40)[m]
        self.rev_loss[m] = u(0.12, 0.35)[m]

        # Dynamic state
        self.t = 0
        self.queue_bytes = torch.zeros(B, device=dev)
        self.chrome_bw_kbps = u(2200.0, 3000.0)
        self.chrome_max_kbps = torch.full((B,), 3200.0, device=dev)
        self.chrome_res_scale = torch.ones(B, device=dev)  # 1.0 = 720p, 0.75 = 540p, 0.5 = 360p, 0.375 = 270p
        self.ge_bad = torch.zeros(B, dtype=torch.bool, device=dev)

        # Sliding-window FEC memory (last 3 frames: media lost, parity survived, total pkts)
        self.hist_lost = torch.zeros((B, 3), device=dev)
        self.hist_par_ok = torch.zeros((B, 3), device=dev)
        self.hist_media_pkts = torch.full((B, 3), 8.0, device=dev)
        self.rtx_backlog = torch.zeros(B, device=dev)

        # Delayed RX->TX feedback ring buffer: (B, D, 7)
        # [qdelay_ms, pre_loss_pm, max_burst, unrec_pm, recov_ratio_q7, deliv_kbps, rtt_ms]
        self.fb_ring = torch.zeros((B, self.max_delay_slots, 7), device=dev)
        self.fb_ring[:, :, 4] = 127.0
        self.fb_ring[:, :, 5] = self.chrome_bw_kbps.unsqueeze(1)
        self.fb_ring[:, :, 6] = self.base_rtt_ms.unsqueeze(1)

        # TX sender-visible integer EWMA state (exact mirror of src/neurofec_udp_proxy.c)
        self.loss_fast_pm = torch.zeros(B, device=dev)
        self.loss_slow_pm = torch.zeros(B, device=dev)
        self.last_burst = torch.zeros(B, device=dev)
        self.burst_ewma_q8 = torch.zeros(B, device=dev)
        self.qdelay_ms = torch.zeros(B, device=dev)
        self.qdelay_slow_ms = torch.zeros(B, device=dev)
        self.rtt_est_ms = self.base_rtt_ms.clone()
        self.rtt_var_ms = torch.zeros(B, device=dev)
        self.unrec_pm = torch.zeros(B, device=dev)
        self.recov_ratio_q7 = torch.full((B,), 127.0, device=dev)
        self.rx_deliv_kbps = self.chrome_bw_kbps.clone()
        self.offered_kbps = self.chrome_bw_kbps.clone()
        self.mean_frame_bytes = self.chrome_bw_kbps * (1000.0 / 8.0 / 30.0)
        self.cur_parity_q8 = torch.zeros(B, device=dev)
        self.fb_age_ms = torch.zeros(B, device=dev)
        self.fb_received = torch.zeros(B, device=dev)
        self.kf_countdown = torch.randint(25, 90, (B,), device=dev, generator=g)

        self.rng = g
        return self._build_obs(torch.full((B,), 8.0, device=dev), self.mean_frame_bytes)

    def _build_obs(self, frame_pkts: torch.Tensor, frame_bytes: torch.Tensor) -> torch.Tensor:
        """Exact mirror of tx_build_features() in src/neurofec_udp_proxy.c -> int8 [-128..127]."""
        off_k = torch.clamp(self.offered_kbps, min=200.0)
        deliv_def = torch.where(
            self.fb_received > 0.5,
            torch.clamp(torch.trunc(((off_k - self.rx_deliv_kbps) * 100.0) / off_k), -128.0, 127.0),
            torch.zeros_like(off_k),
        )
        mean_fb = torch.clamp(self.mean_frame_bytes, min=100.0)
        fb_ratio = torch.clamp(torch.trunc((frame_bytes * 64.0) / mean_fb) - 64.0, -64.0, 127.0)

        x = torch.stack([
            torch.clamp(torch.floor(self.loss_fast_pm / 3.0), 0.0, 127.0),
            torch.clamp(torch.floor(self.loss_slow_pm / 3.0), 0.0, 127.0),
            torch.clamp(torch.floor(self.last_burst * 8.0), 0.0, 127.0),
            torch.clamp(torch.floor(self.burst_ewma_q8 / 32.0), 0.0, 127.0),
            torch.clamp(torch.floor(self.qdelay_ms), 0.0, 127.0),
            torch.clamp(torch.trunc(self.qdelay_ms - self.qdelay_slow_ms), -128.0, 127.0),
            torch.clamp(torch.floor(self.rtt_est_ms / 2.0), 0.0, 127.0),
            torch.clamp(torch.floor(self.rtt_var_ms * 2.0), 0.0, 127.0),
            deliv_def,
            torch.clamp(torch.floor(self.unrec_pm * 2.0), 0.0, 127.0),
            torch.clamp(torch.floor(self.recov_ratio_q7), 0.0, 127.0),
            torch.clamp(torch.floor(frame_pkts * 4.0), 0.0, 127.0),
            fb_ratio,
            torch.clamp(torch.floor(self.cur_parity_q8 / 2.0), 0.0, 127.0),
            torch.clamp(torch.floor(self.fb_age_ms / 8.0), 0.0, 127.0),
            torch.clamp(torch.floor(self.offered_kbps / 40.0), 0.0, 127.0),
        ], dim=-1)
        return x

    def step(
        self,
        parity_q8: torch.Tensor,
        span_w: torch.Tensor,
        cfg: argparse.Namespace,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        B, dev = self.B, self.device
        self.t += 1

        # Apply shared hard guardrails (identical to src/neurofec_udp_proxy.c)
        pq8 = torch.clamp(parity_q8, 0.0, 154.0)
        pq8 = torch.where(self.fb_age_ms > 800.0, torch.clamp(pq8, max=38.0), pq8)
        sw = torch.clamp(span_w, 1.0, 3.0)
        parity_frac = pq8 / 256.0

        # 1. Instantaneous bottleneck capacity & GE loss parameters at tick t
        in_fade = (self.t >= self.fade_start) & (self.t < self.fade_end)
        cap_kbps = torch.where(in_fade, self.fade_cap_kbps, self.base_cap_kbps)

        # Competing TCP CUBIC sawtooth bandwidth contention + queue pressure
        is_tcp = self.regime == REGIME_COMPETING_TCP
        tcp_wave = 0.5 * (1.0 + torch.sin(2.0 * math.pi * (self.t / self.tcp_period) + self.tcp_phase))
        tcp_occ_kbps = self.base_cap_kbps * (self.tcp_share * (0.45 + 0.55 * tcp_wave))
        cap_kbps = torch.where(is_tcp, torch.clamp(self.base_cap_kbps - tcp_occ_kbps, min=1100.0), cap_kbps)

        cur_p = self.ge_p.clone()
        cur_r = self.ge_r.clone()
        in_storm = (self.regime == REGIME_WIFI_STORM) & in_fade
        cur_p = torch.where(in_storm, self.storm_p, cur_p)
        cur_r = torch.where(in_storm, self.storm_r, cur_r)

        # 2. Chrome encodes next 30 fps video frame (periodic keyframes 2.3x larger)
        self.kf_countdown -= 1
        is_kf = self.kf_countdown <= 0
        self.kf_countdown = torch.where(is_kf, torch.randint(55, 110, (B,), device=dev, generator=self.rng), self.kf_countdown)

        base_frame_bytes = self.chrome_bw_kbps * (1000.0 / 8.0 / 30.0)
        jitter_mult = 0.85 + 0.30 * torch.rand(B, device=dev, generator=self.rng)
        frame_bytes = base_frame_bytes * jitter_mult * torch.where(is_kf, torch.tensor(2.2, device=dev), torch.tensor(1.0, device=dev))
        frame_bytes = torch.clamp(frame_bytes, 1400.0, 26000.0)
        frame_pkts = torch.clamp(torch.ceil(frame_bytes / 1080.0), 2.0, 24.0)
        self.mean_frame_bytes = (self.mean_frame_bytes * 7.0 + frame_bytes) / 8.0

        # Parity & Chrome RTX bytes offered to bottleneck this 33.3 ms tick
        par_pkts = torch.floor(frame_pkts * parity_frac + torch.rand(B, device=dev, generator=self.rng))
        par_pkts = torch.where(pq8 < 0.5, torch.zeros_like(par_pkts), torch.clamp(par_pkts, 0.0, 12.0))
        avg_pkt_bytes = frame_bytes / frame_pkts
        parity_bytes = par_pkts * (avg_pkt_bytes + 24.0)
        rtx_bytes = self.rtx_backlog * 1100.0
        media_wire_bytes = frame_bytes + frame_pkts * 16.0
        offered_wire_bytes = media_wire_bytes + parity_bytes + rtx_bytes

        # 3. Linux tc tbf FIFO queue & congestion tail-drop
        drain_bytes = cap_kbps * (1000.0 / 8.0 / 30.0)
        q_before = self.queue_bytes + offered_wire_bytes
        overflow_bytes = torch.clamp(q_before - (drain_bytes + self.buf_bytes), min=0.0)
        self.queue_bytes = torch.clamp(q_before - drain_bytes - overflow_bytes, min=0.0)

        cong_drop_prob = torch.clamp(overflow_bytes / torch.clamp(offered_wire_bytes, min=1.0), 0.0, 0.95)
        # Competing TCP also introduces occasional shared-queue tail drops when wave peaks
        tcp_drop = torch.where(is_tcp & (tcp_wave > 0.88), torch.full((B,), 0.025, device=dev), torch.zeros(B, device=dev))
        cong_drop_prob = torch.clamp(cong_drop_prob + tcp_drop, 0.0, 0.95)

        inst_qdelay_ms = (self.queue_bytes * 8.0) / torch.clamp(cap_kbps, min=500.0)
        # Competing TCP sawtooth adds realistic 10-45ms shared queue delay
        tcp_q_add = torch.where(is_tcp, 8.0 + 38.0 * tcp_wave, torch.zeros(B, device=dev))
        inst_qdelay_ms = inst_qdelay_ms + tcp_q_add
        inst_rtt_ms = self.base_rtt_ms + inst_qdelay_ms

        # 4. Exact packet-level Gilbert-Elliott burst loss + congestion drop simulation (pre-drawn RNG -> fast)
        u_ge_all = torch.rand((B, 36), device=dev, generator=self.rng)
        u_cg_all = torch.rand((B, 36), device=dev, generator=self.rng)
        media_lost = torch.zeros(B, device=dev)
        max_burst = torch.zeros(B, device=dev)
        cur_run = torch.zeros(B, device=dev)
        par_lost = torch.zeros(B, device=dev)

        for k in range(24):
            active = k < frame_pkts
            u_ge = u_ge_all[:, k]
            next_bad = torch.where(self.ge_bad, u_ge >= cur_r, u_ge < cur_p)
            self.ge_bad = torch.where(active, next_bad, self.ge_bad)
            dropped = active & (self.ge_bad | (u_cg_all[:, k] < cong_drop_prob))
            media_lost += dropped.float()
            cur_run = torch.where(active, torch.where(dropped, cur_run + 1.0, torch.zeros_like(cur_run)), cur_run)
            max_burst = torch.maximum(max_burst, cur_run)

        for k in range(12):
            active = k < par_pkts
            u_ge = u_ge_all[:, 24 + k]
            next_bad = torch.where(self.ge_bad, u_ge >= cur_r, u_ge < cur_p)
            self.ge_bad = torch.where(active, next_bad, self.ge_bad)
            dropped = active & (self.ge_bad | (u_cg_all[:, 24 + k] < cong_drop_prob))
            par_lost += dropped.float()

        par_ok = torch.clamp(par_pkts - par_lost, min=0.0)

        # 5. Hybrid Intra+Sliding Cauchy GF(256) MDS Recovery (exact W in {1,2,3} physics)
        # Shift 3-frame history
        self.hist_lost = torch.cat([self.hist_lost[:, 1:], media_lost.unsqueeze(1)], dim=1)
        self.hist_par_ok = torch.cat([self.hist_par_ok[:, 1:], par_ok.unsqueeze(1)], dim=1)
        self.hist_media_pkts = torch.cat([self.hist_media_pkts[:, 1:], frame_pkts.unsqueeze(1)], dim=1)

        # W=1: intra-frame only; W=2: last 2 frames; W=3: last 3 frames
        # Parity #0 intra-frame anchor guarantees isolated 1-pkt hits recover even if earlier frame unsolvable
        anchor_ok = (par_ok >= 1.0) & (media_lost <= 1.0)

        # Window sums for W=1, 2, 3
        l1 = self.hist_lost[:, 2]
        p1 = self.hist_par_ok[:, 2]
        l2 = self.hist_lost[:, 1] + l1
        p2 = self.hist_par_ok[:, 1] + p1
        l3 = self.hist_lost[:, 0] + l2
        p3 = self.hist_par_ok[:, 0] + p2

        win_lost = torch.where(sw < 1.5, l1, torch.where(sw < 2.5, l2, l3))
        win_par = torch.where(sw < 1.5, p1, torch.where(sw < 2.5, p2, p3))

        # MDS recovery: if win_par >= win_lost -> 100% of current frame's losses recovered
        # Partial anchor rescue: if anchor_ok, recovers 1 packet even when older frame poisoned window.
        full_win_solved = (win_par >= win_lost) & (media_lost > 0.0)
        # Also if current frame alone has p1 >= l1, pruned sliding window recovers current frame cleanly
        cur_frame_solved = (p1 >= l1) & (media_lost > 0.0)
        recovered_pkts = torch.where(
            full_win_solved | cur_frame_solved,
            media_lost,
            torch.where(anchor_ok, media_lost, torch.zeros_like(media_lost)),
        )
        # Consume solved losses from history so solved packets don't keep demanding future parity
        self.hist_lost[:, 2] = torch.clamp(media_lost - recovered_pkts, min=0.0)
        if_full_clear = full_win_solved
        self.hist_lost[:, 1] = torch.where(if_full_clear & (sw >= 2.0), torch.zeros_like(media_lost), self.hist_lost[:, 1])
        self.hist_lost[:, 0] = torch.where(if_full_clear & (sw >= 3.0), torch.zeros_like(media_lost), self.hist_lost[:, 0])

        unrecovered_pkts = torch.clamp(media_lost - recovered_pkts, min=0.0)
        post_loss_rate = unrecovered_pkts / torch.clamp(frame_pkts, min=1.0)
        self.rtx_backlog = unrecovered_pkts.clone()

        # 6. Closed-Loop Chrome 153 GCC & Freeze Physics
        # Delay-based GCC backoff + Loss-based GCC backoff (only sees POST-REPAIR loss)
        congested_gcc = (inst_qdelay_ms > 28.0) | (cong_drop_prob > 0.02)
        loss_gcc_hit = post_loss_rate > 0.06  # Chrome GCC loss controller triggers aggressively above 6-10%

        bw_next = self.chrome_bw_kbps.clone()
        bw_next = torch.where(congested_gcc, bw_next * 0.89, bw_next)
        bw_next = torch.where(loss_gcc_hit, bw_next * (1.0 - 0.35 * torch.clamp(post_loss_rate, max=0.5)), bw_next)
        bw_next = torch.where(~congested_gcc & ~loss_gcc_hit, bw_next * 1.022 + 12.0, bw_next)
        self.chrome_bw_kbps = torch.clamp(bw_next, 450.0, 3200.0)

        # Chrome resolution & freeze probability 
        # Unrecovered packet causes freeze probability proportional to RTT + hold + keyframe sensitivity
        hold_ms = torch.where(pq8 < 0.5, torch.zeros(B, device=dev),
                              torch.where(sw < 1.5, torch.full((B,), 22.0, device=dev),
                                          torch.where(sw < 2.5, torch.full((B,), 48.0, device=dev),
                                                      torch.full((B,), 65.0, device=dev))))
        # A frame freezes when unrecovered loss forces an RTT NACK that exceeds interactive playout
        nack_miss_prob = torch.clamp((inst_rtt_ms + hold_ms - 95.0) / 140.0, 0.15, 1.0)
        frame_failed = (unrecovered_pkts > 0.5).float()
        freeze_cost = frame_failed * nack_miss_prob * torch.where(is_kf, torch.tensor(2.5, device=dev), torch.tensor(1.0, device=dev))
        # Severe queue bloat (> 110ms) ALSO causes jitter-buffer freeze/stutter on congestion fade
        q_freeze = torch.clamp((inst_qdelay_ms - 85.0) / 120.0, 0.0, 1.5)

        # 7. Enqueue delayed RX->TX feedback & update TX sender-visible EWMAs (exact C mirror)
        delivered_bytes = torch.clamp(offered_wire_bytes - overflow_bytes, min=0.0) * (1.0 - (media_lost + par_lost) / torch.clamp(frame_pkts + par_pkts, min=1.0))
        inst_deliv_kbps = delivered_bytes * (8.0 * 30.0 / 1000.0)
        inst_offered_kbps = offered_wire_bytes * (8.0 * 30.0 / 1000.0)
        self.offered_kbps = (self.offered_kbps * 3.0 + inst_offered_kbps) / 4.0

        pre_loss_pm_now = (media_lost * 1000.0) / torch.clamp(frame_pkts, min=1.0)
        unrec_pm_now = (unrecovered_pkts * 1000.0) / torch.clamp(frame_pkts, min=1.0)
        recov_q7_now = torch.where(media_lost > 0.5, torch.clamp((recovered_pkts * 127.0) / torch.clamp(media_lost, min=1.0), 0.0, 127.0), torch.full((B,), 127.0, device=dev))

        new_fb = torch.stack([
            inst_qdelay_ms,
            pre_loss_pm_now,
            max_burst,
            unrec_pm_now,
            recov_q7_now,
            inst_deliv_kbps,
            inst_rtt_ms,
        ], dim=-1)
        self.fb_ring = torch.cat([self.fb_ring[:, 1:, :], new_fb.unsqueeze(1)], dim=1)

        # Read feedback delayed by ceil(RTT / 33.3ms) slots
        delay_slots = torch.clamp(torch.ceil(inst_rtt_ms / 33.33).long(), 1, self.max_delay_slots - 1)
        idx = (self.max_delay_slots - 1 - delay_slots).view(B, 1, 1).expand(B, 1, 7)
        fb_arr = torch.gather(self.fb_ring, 1, idx).squeeze(1)

        fb_ok = torch.rand(B, device=dev, generator=self.rng) >= self.rev_loss
        self.fb_received = torch.where(fb_ok, self.fb_received + 1.0, self.fb_received)
        self.fb_age_ms = torch.where(fb_ok, torch.zeros_like(self.fb_age_ms), self.fb_age_ms + 33.33)

        # Exact C integer EWMA updates when feedback arrives
        fb_qd, fb_pl, fb_mb, fb_un, fb_rr, fb_dk, fb_rtt = [fb_arr[:, i] for i in range(7)]
        rtt_err = torch.abs(fb_rtt - self.rtt_est_ms)
        self.rtt_var_ms = torch.where(fb_ok, (self.rtt_var_ms * 3.0 + rtt_err) / 4.0, self.rtt_var_ms)
        self.rtt_est_ms = torch.where(fb_ok, (self.rtt_est_ms * 7.0 + fb_rtt) / 8.0, self.rtt_est_ms)
        self.qdelay_ms = torch.where(fb_ok, (self.qdelay_ms * 3.0 + fb_qd) / 4.0, self.qdelay_ms)
        self.qdelay_slow_ms = torch.where(fb_ok, (self.qdelay_slow_ms * 15.0 + fb_qd) / 16.0, self.qdelay_slow_ms)
        self.loss_fast_pm = torch.where(fb_ok, (self.loss_fast_pm * 3.0 + fb_pl * 5.0) / 8.0, self.loss_fast_pm)
        self.loss_slow_pm = torch.where(fb_ok, (self.loss_slow_pm * 15.0 + fb_pl) / 16.0, self.loss_slow_pm)
        self.last_burst = torch.where(fb_ok, fb_mb, self.last_burst)
        self.burst_ewma_q8 = torch.where(fb_ok, (self.burst_ewma_q8 * 7.0 + fb_mb * 256.0) / 8.0, self.burst_ewma_q8)
        self.unrec_pm = torch.where(fb_ok, (self.unrec_pm * 3.0 + fb_un * 5.0) / 8.0, self.unrec_pm)
        self.recov_ratio_q7 = torch.where(fb_ok, (self.recov_ratio_q7 * 3.0 + fb_rr) / 4.0, self.recov_ratio_q7)
        self.rx_deliv_kbps = torch.where(fb_ok, (self.rx_deliv_kbps * 3.0 + fb_dk) / 4.0, self.rx_deliv_kbps)
        self.cur_parity_q8 = pq8

        # 8. Multi-Objective Reward (aligned directly to Chrome QoE + wire efficiency + congestion restraint)
        is_clean = (self.regime == REGIME_CLEAN_FIBER) | (self.regime == REGIME_CLEAN_NEAR_CAP)
        is_cong_only = (self.regime == REGIME_FADE_NOLOSS) | (self.regime == REGIME_COMPETING_TCP)
        is_lossy = (self.regime == REGIME_CROSS_OCEAN) | (self.regime == REGIME_WIFI_STORM) | (self.regime == REGIME_FADE_MIXED)

        # Chrome video quality reward: high bitrate (720p lock) minus freeze & unrecovered penalties
        bw_norm = self.chrome_bw_kbps / 3200.0
        rew_qoe = (
            cfg.bw_weight * bw_norm
            - cfg.freeze_weight * freeze_cost
            - cfg.unrec_weight * post_loss_rate * (2.2 * is_kf.float() + 1.0)
            - cfg.q_weight * (inst_qdelay_ms / 100.0 + q_freeze)
        )
        # Wire parity overhead cost:
        #   - Heavy penalty on clean links (forces exact 0.0% on clean fiber & near-cap)
        #   - Heavy penalty when queue is building / congestion-only regimes
        #   - Calibrated linear + mild quadratic overhead cost on lossy regimes
        q_mult = 1.0 + cfg.q_ovhd_mult * torch.clamp((inst_qdelay_ms - 25.0) / 50.0, 0.0, 3.0)
        ovhd_pen = torch.where(
            is_clean,
            cfg.clean_ovhd_weight * parity_frac,
            torch.where(
                is_cong_only,
                cfg.cong_ovhd_weight * parity_frac * q_mult,
                cfg.ovhd_weight * parity_frac * q_mult + 1.2 * parity_frac * parity_frac,
            ),
        )
        # Small span hold-delay penalty (don't use W=3 if W=1 or W=2 already solves)
        span_pen = torch.where(pq8 > 0.5, cfg.span_weight * (sw - 1.0), torch.zeros_like(sw))
        # Penalty for wasting parity when no loss is happening (quiet phase of wifi_storm / reverse_loss)
        quiet_now = (cur_p < 1e-4) & (cong_drop_prob < 0.005)
        quiet_pen = torch.where(quiet_now, cfg.quiet_ovhd_weight * parity_frac, torch.zeros_like(parity_frac))

        reward = rew_qoe - ovhd_pen - span_pen - quiet_pen

        info = {
            "freeze": freeze_cost,
            "unrec": post_loss_rate,
            "bw_kbps": self.chrome_bw_kbps,
            "parity": parity_frac,
            "qdelay": inst_qdelay_ms,
            "span": sw,
            "is_lossy": is_lossy.float(),
            "is_clean": is_clean.float(),
            "is_cong": is_cong_only.float(),
        }
        next_obs = self._build_obs(frame_pkts, frame_bytes)
        return next_obs, reward, info


# ---------------------------------------------------------------------------
# Bit-Exact INT8 Actor + FP32 Critic (FLAG_FOURBAND_ARCH, 20,476 B exact)
# ---------------------------------------------------------------------------

def ste_round_clamp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    y = torch.clamp(torch.round(x), lo, hi)
    return x + (y - x).detach()


def ste_floor_clamp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Bit-exact arithmetic right-shift (floor) forward, clean identity STE gradient backward."""
    y = torch.clamp(torch.floor(x), lo, hi)
    return x + (y - x).detach()


class QATNeuroFECActor(nn.Module):
    def __init__(self, shift1: int, shift2: int, shift3: int, h_alphas: Tuple[int, int, int, int], b3_p_init: float):
        super().__init__()
        self.s1 = shift1
        self.s2 = shift2
        self.s3 = shift3
        self.h_alphas = h_alphas

        self.w1 = nn.Parameter(torch.empty(L1_DIM, IN_DIM))
        self.b1 = nn.Parameter(torch.zeros(L1_DIM))
        self.w2 = nn.Parameter(torch.empty(L2_DIM, L1_DIM))
        self.b2 = nn.Parameter(torch.zeros(L2_DIM))
        self.w3 = nn.Parameter(torch.empty(OUT_DIM, L2_DIM))
        self.b3 = nn.Parameter(torch.zeros(OUT_DIM))

        nn.init.normal_(self.w1, 0.0, 18.0)
        nn.init.normal_(self.w2, 0.0, 14.0)
        nn.init.normal_(self.w3, 0.0, 14.0)
        with torch.no_grad():
            self.b3[0] = b3_p_init * (2 ** self.s3)
            self.b3[1] = 0.0
            self.b3[2] = 10.0 * (2 ** self.s3)

        self.log_std = nn.Parameter(torch.tensor([3.4, 1.0, 3.6]))

        p_lut, t_lut, s_lut = proxy_luts()
        self.register_buffer("parity_lut", torch.tensor(p_lut, dtype=torch.float32))
        self.register_buffer("span_lut", torch.tensor(s_lut, dtype=torch.float32))

        av = torch.zeros(H_DIM, dtype=torch.float32)
        for b in range(4):
            av[b * 8 : (b + 1) * 8] = float(h_alphas[b])
        self.register_buffer("alpha_vec", av)

    def forward_mean(self, x: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        w1q = ste_round_clamp(self.w1, -127.0, 127.0)
        b1q = ste_round_clamp(self.b1, -1e6, 1e6)
        w2q = ste_round_clamp(self.w2, -127.0, 127.0)
        b2q = ste_round_clamp(self.b2, -1e6, 1e6)
        w3q = ste_round_clamp(self.w3, -127.0, 127.0)
        b3q = ste_round_clamp(self.b3, -1e6, 1e6)

        inp = torch.cat([x, h], dim=-1)
        acc1 = F.linear(inp, w1q, b1q)
        a1 = ste_floor_clamp(acc1 / float(1 << self.s1), 0.0, 127.0)

        h_next = ste_floor_clamp(
            ((256.0 - self.alpha_vec) * h + self.alpha_vec * a1[:, :H_DIM] + 128.0) / 256.0,
            0.0, 127.0,
        )

        acc2 = F.linear(a1, w2q, b2q)
        pre2 = (acc2 / float(1 << self.s2)) + (a1 / 2.0)
        a2 = ste_floor_clamp(pre2, 0.0, 127.0)

        acc3 = F.linear(a2, w3q, b3q)
        out = ste_floor_clamp(acc3 / float(1 << self.s3), -128.0, 127.0)
        return out, h_next

    def raw_to_actions(self, raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        idx0 = torch.clamp(torch.round(raw[:, 0]).long() + 128, 0, 255)
        idx2 = torch.clamp(torch.round(raw[:, 2]).long() + 128, 0, 255)
        return self.parity_lut[idx0], self.span_lut[idx2]

    def export_pack(self, generation: int = 1) -> NeuroFECWeightPack:
        p_lut, t_lut, s_lut = proxy_luts()
        return NeuroFECWeightPack(
            w1=torch.clamp(torch.round(self.w1), -127, 127).detach().cpu().numpy().astype(np.int8),
            b1=torch.round(self.b1).detach().cpu().numpy().astype(np.int32),
            w2=torch.clamp(torch.round(self.w2), -127, 127).detach().cpu().numpy().astype(np.int8),
            b2=torch.round(self.b2).detach().cpu().numpy().astype(np.int32),
            w3=torch.clamp(torch.round(self.w3), -127, 127).detach().cpu().numpy().astype(np.int8),
            b3=torch.round(self.b3).detach().cpu().numpy().astype(np.int32),
            shift1=self.s1,
            shift2=self.s2,
            shift3=self.s3,
            h_alpha_q8=self.h_alphas[0],
            generation=generation,
            flags=FLAG_FOURBAND_ARCH,
            reserved0=pack_h_alphas(*self.h_alphas),
            parity_lut=p_lut,
            trim_lut=t_lut,
            span_lut=s_lut,
        )


class CriticNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(X_DIM + H_DIM + NUM_REGIMES, 192),
            nn.SiLU(),
            nn.Linear(192, 192),
            nn.SiLU(),
            nn.Linear(192, 1),
        )

    def forward(self, x: torch.Tensor, h: torch.Tensor, regime_oh: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([x / 64.0, h / 64.0, regime_oh], dim=-1)
        return self.net(inp).squeeze(-1)


# ---------------------------------------------------------------------------
# Bit-Exact Integer Forward Pass on GPU (for Evaluation & CRN-ES Polish)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_int8_pack_gpu(
    pack: NeuroFECWeightPack,
    env: ProxyChromeEnv,
    cfg: argparse.Namespace,
    seed: int = 99991,
) -> Dict[str, float]:
    dev = env.device
    w1 = torch.tensor(pack.w1, dtype=torch.int32, device=dev)
    b1 = torch.tensor(pack.b1, dtype=torch.int32, device=dev)
    w2 = torch.tensor(pack.w2, dtype=torch.int32, device=dev)
    b2 = torch.tensor(pack.b2, dtype=torch.int32, device=dev)
    w3 = torch.tensor(pack.w3, dtype=torch.int32, device=dev)
    b3 = torch.tensor(pack.b3, dtype=torch.int32, device=dev)
    p_lut = torch.tensor(pack.parity_lut.astype(np.int32), dtype=torch.float32, device=dev)
    s_lut = torch.tensor(pack.span_lut.astype(np.int32), dtype=torch.float32, device=dev)

    p = int(pack.reserved0)
    av = torch.zeros(H_DIM, dtype=torch.int32, device=dev)
    for b in range(4):
        band = (p >> (8 * b)) & 0xFF
        av[b * 8 : (b + 1) * 8] = band if band > 0 else int(pack.h_alpha_q8)
    inv_av = 256 - av

    obs = env.reset(seed=seed, eval_mode=True)
    h = torch.zeros((env.B, H_DIM), dtype=torch.int32, device=dev)

    tot_rew = torch.zeros(env.B, device=dev)
    tot_frz = torch.zeros(env.B, device=dev)
    tot_par = torch.zeros(env.B, device=dev)
    tot_bw = torch.zeros(env.B, device=dev)
    tot_qd = torch.zeros(env.B, device=dev)

    for _ in range(env.horizon):
        x_i = torch.clamp(torch.round(obs), -128, 127).to(torch.int32)
        inp = torch.cat([x_i, h], dim=-1)
        acc1 = (inp.float() @ w1.t().float()).to(torch.int32) + b1
        a1 = torch.clamp(acc1 >> pack.shift1, 0, 127)
        h = torch.clamp((inv_av * h + av * a1[:, :H_DIM] + 128) >> 8, 0, 127)
        acc2 = (a1.float() @ w2.t().float()).to(torch.int32) + b2
        a2 = torch.clamp((acc2 >> pack.shift2) + (a1 >> 1), 0, 127)
        acc3 = (a2.float() @ w3.t().float()).to(torch.int32) + b3
        out = torch.clamp(acc3 >> pack.shift3, -128, 127)

        pq8 = p_lut[(out[:, 0] + 128) & 255]
        sw = s_lut[(out[:, 2] + 128) & 255]
        obs, rew, info = env.step(pq8, sw, cfg)
        tot_rew += rew
        tot_frz += info["freeze"]
        tot_par += info["parity"]
        tot_bw += info["bw_kbps"]
        tot_qd += info["qdelay"]

    H = float(env.horizon)
    res: Dict[str, float] = {
        "mean_reward": float(tot_rew.mean().item() / H),
        "clean_par_pct": float(100.0 * tot_par[(env.regime == 0) | (env.regime == 1)].mean().item() / H),
        "fade_par_pct": float(100.0 * tot_par[env.regime == 2].mean().item() / H),
        "tcp_par_pct": float(100.0 * tot_par[env.regime == 3].mean().item() / H),
        "ocean_frz": float(tot_frz[env.regime == 4].mean().item() / H),
        "ocean_par_pct": float(100.0 * tot_par[env.regime == 4].mean().item() / H),
        "ocean_bw_kbps": float(tot_bw[env.regime == 4].mean().item() / H),
        "wifi_frz": float(tot_frz[env.regime == 5].mean().item() / H),
        "wifi_par_pct": float(100.0 * tot_par[env.regime == 5].mean().item() / H),
        "mixed_frz": float(tot_frz[env.regime == 6].mean().item() / H),
        "mixed_par_pct": float(100.0 * tot_par[env.regime == 6].mean().item() / H),
        "rev_par_pct": float(100.0 * tot_par[env.regime == 7].mean().item() / H),
    }
    return res


@torch.no_grad()
def eval_heuristic_gpu(env: ProxyChromeEnv, cfg: argparse.Namespace, seed: int = 99991) -> Dict[str, float]:
    """Exact mirror of tx_decide_heuristic() in src/neurofec_udp_proxy.c for reference."""
    obs = env.reset(seed=seed, eval_mode=True)
    tot_rew = torch.zeros(env.B, device=env.device)
    tot_frz = torch.zeros(env.B, device=env.device)
    tot_par = torch.zeros(env.B, device=env.device)
    tot_bw = torch.zeros(env.B, device=env.device)

    for _ in range(env.horizon):
        qd = env.qdelay_ms
        qds = env.qdelay_slow_ms
        off_k = torch.clamp(env.offered_kbps, min=200.0)
        deliv_def = torch.where(env.fb_received > 0.5, ((off_k - env.rx_deliv_kbps) * 100.0) / off_k, torch.zeros_like(off_k))
        clean = (env.fb_received < 0.5) | ((env.loss_fast_pm < 4.0) & (env.loss_slow_pm < 4.0) & (env.last_burst < 0.5))
        cong = (qd >= 35.0) | ((qd - qds) >= 20.0) | (deliv_def >= 18.0)
        cong_zero = cong & (env.loss_fast_pm < 30.0) & (env.last_burst <= 2.0)

        loss_eff = torch.maximum(env.loss_fast_pm, env.loss_slow_pm)
        pq8 = (loss_eff * 512.0) / 1000.0 + (env.burst_ewma_q8 * 13.0) / 256.0 + (env.unrec_pm * 384.0) / 1000.0
        pq8 = torch.where(cong, torch.clamp(pq8 * 3.0 / 8.0, max=32.0), pq8)
        pq8 = torch.where(clean | cong_zero, torch.zeros_like(pq8), pq8)
        pq8 = torch.clamp(pq8, 0.0, 154.0)
        pq8 = torch.where(env.fb_age_ms > 800.0, torch.clamp(pq8, max=38.0), pq8)

        b_pkt = env.burst_ewma_q8 / 256.0
        sw = torch.where((b_pkt >= 3.0) | (env.last_burst >= 4.0), torch.full_like(pq8, 3.0),
                         torch.where((b_pkt >= 2.0) | (env.last_burst >= 2.0) | (loss_eff >= 25.0),
                                     torch.full_like(pq8, 2.0), torch.ones_like(pq8)))
        sw = torch.where(clean | cong_zero, torch.ones_like(sw), sw)
        obs, rew, info = env.step(pq8, sw, cfg)
        tot_rew += rew
        tot_frz += info["freeze"]
        tot_par += info["parity"]
        tot_bw += info["bw_kbps"]

    H = float(env.horizon)
    return {
        "mean_reward": float(tot_rew.mean().item() / H),
        "clean_par_pct": float(100.0 * tot_par[(env.regime == 0) | (env.regime == 1)].mean().item() / H),
        "fade_par_pct": float(100.0 * tot_par[env.regime == 2].mean().item() / H),
        "tcp_par_pct": float(100.0 * tot_par[env.regime == 3].mean().item() / H),
        "ocean_frz": float(tot_frz[env.regime == 4].mean().item() / H),
        "ocean_par_pct": float(100.0 * tot_par[env.regime == 4].mean().item() / H),
        "ocean_bw_kbps": float(tot_bw[env.regime == 4].mean().item() / H),
        "wifi_frz": float(tot_frz[env.regime == 5].mean().item() / H),
        "wifi_par_pct": float(100.0 * tot_par[env.regime == 5].mean().item() / H),
        "mixed_frz": float(tot_frz[env.regime == 6].mean().item() / H),
        "mixed_par_pct": float(100.0 * tot_par[env.regime == 6].mean().item() / H),
        "rev_par_pct": float(100.0 * tot_par[env.regime == 7].mean().item() / H),
    }


# ---------------------------------------------------------------------------
# Stage 2: Direct Bit-Exact INT8 CRN-ES Polish
# ---------------------------------------------------------------------------

@torch.no_grad()
def crn_es_polish(
    actor: QATNeuroFECActor,
    eval_env: ProxyChromeEnv,
    cfg: argparse.Namespace,
    out_dir: Path,
) -> NeuroFECWeightPack:
    """Fully batched GPU CRN-ES: evaluates all P=es_pop antithetic INT8 candidates in ONE bmm pass!"""
    dev = eval_env.device
    best_pack = actor.export_pack(generation=1)
    best_metrics = eval_int8_pack_gpu(best_pack, eval_env, cfg, seed=777001)
    best_score = best_metrics["mean_reward"]
    print(f"[ES init] rew={best_score:.4f} clean_p={best_metrics['clean_par_pct']:.2f}% fade_p={best_metrics['fade_par_pct']:.2f}% "
          f"ocean_frz={best_metrics['ocean_frz']:.4f} ocean_p={best_metrics['ocean_par_pct']:.1f}%", flush=True)

    w1_f = torch.tensor(best_pack.w1.astype(np.float32), device=dev)
    b1_f = torch.tensor(best_pack.b1.astype(np.float32), device=dev)
    w2_f = torch.tensor(best_pack.w2.astype(np.float32), device=dev)
    b2_f = torch.tensor(best_pack.b2.astype(np.float32), device=dev)
    w3_f = torch.tensor(best_pack.w3.astype(np.float32), device=dev)
    b3_f = torch.tensor(best_pack.b3.astype(np.float32), device=dev)

    P = cfg.es_pop  # must be even (e.g. 128)
    Ph = P // 2
    E = 64  # 8 envs per regime x 8 regimes, shared identically across all P candidates
    es_env = ProxyChromeEnv(batch_size=P * E, device=dev, horizon=180)
    p_lut = torch.tensor(best_pack.parity_lut.astype(np.int32), dtype=torch.float32, device=dev)
    s_lut = torch.tensor(best_pack.span_lut.astype(np.int32), dtype=torch.float32, device=dev)
    av = actor.alpha_vec.to(torch.int32).view(1, 1, H_DIM)
    inv_av = 256 - av

    sigma_w = 1.5
    sigma_b = 16.0
    lr_es = 0.35

    def reset_shared_crn(seed_val: int) -> torch.Tensor:
        # Reset a single E-env prototype, then tile identically across all P candidates
        proto = ProxyChromeEnv(batch_size=E, device=dev, horizon=180)
        obs_e = proto.reset(seed=seed_val, eval_mode=True)
        for attr in (
            "regime", "base_cap_kbps", "fade_cap_kbps", "fade_start", "fade_end",
            "base_rtt_ms", "buf_bytes", "ge_p", "ge_r", "storm_p", "storm_r",
            "rev_loss", "tcp_phase", "tcp_period", "tcp_share",
            "queue_bytes", "chrome_bw_kbps", "chrome_max_kbps", "chrome_res_scale",
            "ge_bad", "hist_lost", "hist_par_ok", "hist_media_pkts", "rtx_backlog",
            "fb_ring", "loss_fast_pm", "loss_slow_pm", "last_burst", "burst_ewma_q8",
            "qdelay_ms", "qdelay_slow_ms", "rtt_est_ms", "rtt_var_ms", "unrec_pm",
            "recov_ratio_q7", "rx_deliv_kbps", "offered_kbps", "mean_frame_bytes",
            "cur_parity_q8", "fb_age_ms", "fb_received", "kf_countdown",
        ):
            t = getattr(proto, attr)
            rep = [P] + [1] * (t.dim() - 1)
            setattr(es_env, attr, t.repeat(*rep))
        es_env.t = 0
        es_env.rng = torch.Generator(device=dev)
        es_env.rng.manual_seed(seed_val + 17)
        return obs_e.repeat(P, 1)

    for it in range(1, cfg.es_iters + 1):
        ep_seed = cfg.seed * 1000 + it
        nw1 = torch.randn((Ph, L1_DIM, IN_DIM), device=dev)
        nb1 = torch.randn((Ph, L1_DIM), device=dev)
        nw2 = torch.randn((Ph, L2_DIM, L1_DIM), device=dev)
        nb2 = torch.randn((Ph, L2_DIM), device=dev)
        nw3 = torch.randn((Ph, OUT_DIM, L2_DIM), device=dev)
        nb3 = torch.randn((Ph, OUT_DIM), device=dev)

        # Antithetic pairs [+eps, -eps] -> (P, ...)
        cw1 = torch.clamp(torch.round(torch.cat([w1_f + sigma_w * nw1, w1_f - sigma_w * nw1], dim=0)), -127, 127)
        cb1 = torch.round(torch.cat([b1_f + sigma_b * nb1, b1_f - sigma_b * nb1], dim=0)).to(torch.int32).unsqueeze(1)
        cw2 = torch.clamp(torch.round(torch.cat([w2_f + sigma_w * nw2, w2_f - sigma_w * nw2], dim=0)), -127, 127)
        cb2 = torch.round(torch.cat([b2_f + sigma_b * nb2, b2_f - sigma_b * nb2], dim=0)).to(torch.int32).unsqueeze(1)
        cw3 = torch.clamp(torch.round(torch.cat([w3_f + sigma_w * nw3, w3_f - sigma_w * nw3], dim=0)), -127, 127)
        cb3 = torch.round(torch.cat([b3_f + sigma_b * nb3, b3_f - sigma_b * nb3], dim=0)).to(torch.int32).unsqueeze(1)

        cw1_t = cw1.transpose(1, 2).contiguous()
        cw2_t = cw2.transpose(1, 2).contiguous()
        cw3_t = cw3.transpose(1, 2).contiguous()

        obs = reset_shared_crn(ep_seed)
        h = torch.zeros((P, E, H_DIM), dtype=torch.int32, device=dev)
        tot = torch.zeros(P * E, device=dev)

        for _ in range(es_env.horizon):
            x_i = torch.clamp(torch.round(obs), -128, 127).to(torch.int32).view(P, E, X_DIM)
            inp = torch.cat([x_i, h], dim=-1)
            a1 = torch.clamp((torch.bmm(inp.float(), cw1_t).to(torch.int32) + cb1) >> actor.s1, 0, 127)
            h = torch.clamp((inv_av * h + av * a1[:, :, :H_DIM] + 128) >> 8, 0, 127)
            a2 = torch.clamp(((torch.bmm(a1.float(), cw2_t).to(torch.int32) + cb2) >> actor.s2) + (a1 >> 1), 0, 127)
            out = torch.clamp((torch.bmm(a2.float(), cw3_t).to(torch.int32) + cb3) >> actor.s3, -128, 127)
            out_flat = out.view(P * E, OUT_DIM)
            pq8 = p_lut[(out_flat[:, 0] + 128) & 255]
            sw = s_lut[(out_flat[:, 2] + 128) & 255]
            obs, rew, _ = es_env.step(pq8, sw, cfg)
            tot += rew

        scores = tot.view(P, E).mean(dim=1) / es_env.horizon
        diffs = scores[:Ph] - scores[Ph:]
        w_es = (diffs / (diffs.std() + 1e-8)) / float(Ph)

        w1_f = torch.clamp(w1_f + lr_es * sigma_w * (w_es.view(Ph, 1, 1) * nw1).sum(dim=0), -127.0, 127.0)
        b1_f = b1_f + lr_es * sigma_b * (w_es.view(Ph, 1) * nb1).sum(dim=0)
        w2_f = torch.clamp(w2_f + lr_es * sigma_w * (w_es.view(Ph, 1, 1) * nw2).sum(dim=0), -127.0, 127.0)
        b2_f = b2_f + lr_es * sigma_b * (w_es.view(Ph, 1) * nb2).sum(dim=0)
        w3_f = torch.clamp(w3_f + lr_es * sigma_w * (w_es.view(Ph, 1, 1) * nw3).sum(dim=0), -127.0, 127.0)
        b3_f = b3_f + lr_es * sigma_b * (w_es.view(Ph, 1) * nb3).sum(dim=0)

        if it % 20 == 0 or it == cfg.es_iters:
            p_lut_np, t_lut_np, s_lut_np = proxy_luts()
            cand = NeuroFECWeightPack(
                w1=torch.clamp(torch.round(w1_f), -127, 127).cpu().numpy().astype(np.int8),
                b1=torch.round(b1_f).cpu().numpy().astype(np.int32),
                w2=torch.clamp(torch.round(w2_f), -127, 127).cpu().numpy().astype(np.int8),
                b2=torch.round(b2_f).cpu().numpy().astype(np.int32),
                w3=torch.clamp(torch.round(w3_f), -127, 127).cpu().numpy().astype(np.int8),
                b3=torch.round(b3_f).cpu().numpy().astype(np.int32),
                shift1=actor.s1, shift2=actor.s2, shift3=actor.s3,
                h_alpha_q8=actor.h_alphas[0], generation=it,
                flags=FLAG_FOURBAND_ARCH, reserved0=pack_h_alphas(*actor.h_alphas),
                parity_lut=p_lut_np, trim_lut=t_lut_np, span_lut=s_lut_np,
            )
            m = eval_int8_pack_gpu(cand, eval_env, cfg, seed=777001)
            if m["mean_reward"] > best_score:
                best_score = m["mean_reward"]
                best_pack = cand
                best_metrics = m
                cand.save(out_dir / "best_weights.bin")
            print(f"[ES {it:3d}/{cfg.es_iters}] rew={m['mean_reward']:.4f} (best={best_score:.4f}) "
                  f"clean_p={m['clean_par_pct']:.2f}% fade_p={m['fade_par_pct']:.2f}% tcp_p={m['tcp_par_pct']:.2f}% "
                  f"ocean_frz={m['ocean_frz']:.4f} ocean_p={m['ocean_par_pct']:.1f}% wifi_frz={m['wifi_frz']:.4f}", flush=True)

    return best_pack


# ---------------------------------------------------------------------------
# Stage 1: QAT-PPO Training Loop
# ---------------------------------------------------------------------------

def warmstart_actor_from_teacher(
    actor: QATNeuroFECActor,
    env: ProxyChromeEnv,
    cfg: argparse.Namespace,
) -> None:
    """Fast 10s supervised warmstart so INT8 actor starts above the non-convex p=1..8% valley."""
    dev = env.device
    opt = torch.optim.Adam([
        {"params": [actor.w1, actor.w2, actor.w3], "lr": 1.2},
        {"params": [actor.b1, actor.b2, actor.b3], "lr": 32.0},
    ])
    # Collect 1 rollout using an informative sender-visible burst-aware policy
    with torch.no_grad():
        obs = env.reset(seed=cfg.seed + 101)
        obs_list = []
        tgt_p_list = []
        tgt_s_list = []
        for _ in range(env.horizon):
            obs_list.append(obs)
            qd = env.qdelay_ms
            qds = env.qdelay_slow_ms
            off_k = torch.clamp(env.offered_kbps, min=200.0)
            deliv_def = torch.where(env.fb_received > 0.5, ((off_k - env.rx_deliv_kbps) * 100.0) / off_k, torch.zeros_like(off_k))
            clean = (env.fb_received < 0.5) | ((env.loss_fast_pm < 4.0) & (env.loss_slow_pm < 4.0) & (env.last_burst < 0.5))
            cong = (qd >= 32.0) | ((qd - qds) >= 18.0) | (deliv_def >= 16.0)
            cong_zero = cong & (env.loss_fast_pm < 25.0) & (env.last_burst <= 2.0)

            loss_eff = torch.maximum(env.loss_fast_pm, env.loss_slow_pm)
            pq8 = (loss_eff * 680.0) / 1000.0 + (env.burst_ewma_q8 * 22.0) / 256.0 + (env.unrec_pm * 420.0) / 1000.0
            pq8 = torch.where(cong, torch.clamp(pq8 * 0.25, max=28.0), pq8)
            pq8 = torch.where(clean | cong_zero, torch.zeros_like(pq8), pq8)
            pq8 = torch.clamp(pq8, 0.0, 154.0)
            pq8 = torch.where(env.fb_age_ms > 800.0, torch.clamp(pq8, max=38.0), pq8)

            b_pkt = env.burst_ewma_q8 / 256.0
            sw = torch.where((b_pkt >= 2.6) | (env.last_burst >= 4.0), torch.full_like(pq8, 3.0),
                             torch.where((b_pkt >= 1.5) | (env.last_burst >= 2.0) | (loss_eff >= 20.0),
                                         torch.full_like(pq8, 2.0), torch.ones_like(pq8)))
            sw = torch.where(clean | cong_zero, torch.ones_like(sw), sw)

            # Invert proxy_luts() -> target raw out[0], out[2] in [-128..127]
            raw_p = torch.where(pq8 < 0.5, torch.full_like(pq8, -98.0), -77.0 + pq8 * (204.0 / 154.0))
            raw_s = torch.where(sw < 1.5, torch.full_like(sw, -85.0),
                                torch.where(sw < 2.5, torch.zeros_like(sw), torch.full_like(sw, 85.0)))
            tgt_p_list.append(raw_p)
            tgt_s_list.append(raw_s)
            obs, _, _ = env.step(pq8, sw, cfg)

        obs_seq = torch.stack(obs_list, dim=0)    # (H, B, 16)
        tgt_p = torch.stack(tgt_p_list, dim=0)    # (H, B)
        tgt_s = torch.stack(tgt_s_list, dim=0)    # (H, B)

    # Supervised truncated-BPTT steps (--warmstart-steps)
    for ep in range(cfg.warmstart_steps):
        b_idx = torch.randperm(env.B, device=dev)[:1024]
        h = torch.zeros((1024, H_DIM), device=dev)
        t_s = int(np.random.randint(0, max(1, env.horizon - 40)))
        loss = torch.tensor(0.0, device=dev)
        for t in range(t_s, min(env.horizon, t_s + 40)):
            mean, h = actor.forward_mean(obs_seq[t, b_idx], h)
            loss = loss + F.smooth_l1_loss(mean[:, 0], tgt_p[t, b_idx]) + 0.5 * F.smooth_l1_loss(mean[:, 2], tgt_s[t, b_idx])
        opt.zero_grad()
        (loss / 40.0).backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 4.0)
        opt.step()


def train(cfg: argparse.Namespace) -> None:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = torch.device(f"cuda:{cfg.gpu}" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    h_alphas = tuple(int(v) for v in cfg.h_alphas.split(","))
    assert len(h_alphas) == 4

    env = ProxyChromeEnv(batch_size=cfg.batch_size, device=dev, horizon=cfg.horizon)
    eval_env = ProxyChromeEnv(batch_size=2048, device=dev, horizon=240)

    h_ref = eval_heuristic_gpu(eval_env, cfg, seed=777001)
    print(f"[HEURISTIC REF] {json.dumps(h_ref)}", flush=True)

    actor = QATNeuroFECActor(cfg.shift1, cfg.shift2, cfg.shift3, h_alphas, cfg.b3_parity_init).to(dev)
    critic = CriticNet().to(dev)

    if cfg.warmstart_steps > 0:
        warmstart_actor_from_teacher(actor, env, cfg)
        wm = eval_int8_pack_gpu(actor.export_pack(0), eval_env, cfg, seed=777001)
        print(f"[WARMSTART] rew={wm['mean_reward']:.4f} (heur={h_ref['mean_reward']:.4f}) | "
              f"clean={wm['clean_par_pct']:.2f}% fade={wm['fade_par_pct']:.2f}% tcp={wm['tcp_par_pct']:.2f}% | "
              f"ocean: frz={wm['ocean_frz']:.4f} p={wm['ocean_par_pct']:.1f}% bw={wm['ocean_bw_kbps']:.0f}k", flush=True)

    opt_a = torch.optim.Adam([
        {"params": [actor.w1, actor.w2, actor.w3], "lr": cfg.lr_actor},
        {"params": [actor.b1, actor.b2, actor.b3], "lr": cfg.lr_actor * 28.0},
        {"params": [actor.log_std], "lr": 0.015},
    ])
    opt_c = torch.optim.Adam(critic.parameters(), lr=cfg.lr_critic)

    best_score = -1e9
    best_pack = actor.export_pack(0)
    t0 = time.time()

    for it in range(1, cfg.iters + 1):
        obs = env.reset()
        reg_oh = F.one_hot(env.regime, NUM_REGIMES).float()
        h = torch.zeros((env.B, H_DIM), device=dev)

        # Rollout storage (horizon steps)
        obs_buf = torch.empty((cfg.horizon, env.B, X_DIM), device=dev)
        h_buf = torch.empty((cfg.horizon, env.B, H_DIM), device=dev)
        act_buf = torch.empty((cfg.horizon, env.B, OUT_DIM), device=dev)
        logp_buf = torch.empty((cfg.horizon, env.B), device=dev)
        val_buf = torch.empty((cfg.horizon, env.B), device=dev)
        rew_buf = torch.empty((cfg.horizon, env.B), device=dev)

        with torch.no_grad():
            std = torch.exp(torch.clamp(actor.log_std, 0.5, 4.0))
            for t in range(cfg.horizon):
                obs_buf[t] = obs
                h_buf[t] = h
                mean, h_next = actor.forward_mean(obs, h)
                dist = torch.distributions.Normal(mean, std)
                act = torch.clamp(dist.sample(), -128.0, 127.0)
                # Only dims 0 (parity) and 2 (span) affect proxy action
                lp = dist.log_prob(act)[:, 0] + dist.log_prob(act)[:, 2]
                val = critic(obs, h, reg_oh)
                pq8, sw = actor.raw_to_actions(act)
                obs, rew, _ = env.step(pq8, sw, cfg)

                act_buf[t] = act
                logp_buf[t] = lp
                val_buf[t] = val
                rew_buf[t] = rew
                h = h_next
            last_val = critic(obs, h, reg_oh)

        # GAE(lambda=0.95, gamma=0.985)
        adv = torch.zeros_like(rew_buf)
        gae = torch.zeros(env.B, device=dev)
        gamma, lam = 0.985, 0.95
        for t in reversed(range(cfg.horizon)):
            nv = last_val if t == cfg.horizon - 1 else val_buf[t + 1]
            delta = rew_buf[t] + gamma * nv - val_buf[t]
            gae = delta + gamma * lam * gae
            adv[t] = gae
        ret = adv + val_buf
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Truncated BPTT PPO update (chunks of bptt_len along time)
        bptt = cfg.bptt_len
        n_chunks = cfg.horizon // bptt
        for _ in range(3):
            perm_c = torch.randperm(n_chunks, device=dev)
            for ci in perm_c:
                t_s = int(ci.item()) * bptt
                t_e = t_s + bptt
                # Subsample batch slice
                b_idx = torch.randperm(env.B, device=dev)[: cfg.minibatch_envs]
                h_cur = h_buf[t_s, b_idx].detach()
                reg_b = reg_oh[b_idx]

                loss_a_tot = torch.tensor(0.0, device=dev)
                loss_c_tot = torch.tensor(0.0, device=dev)
                std = torch.exp(torch.clamp(actor.log_std, 0.5, 4.0))

                for t in range(t_s, t_e):
                    o_t = obs_buf[t, b_idx]
                    a_t = act_buf[t, b_idx]
                    old_lp = logp_buf[t, b_idx]
                    adv_t = adv[t, b_idx]
                    ret_t = ret[t, b_idx]

                    mean, h_cur = actor.forward_mean(o_t, h_cur)
                    dist = torch.distributions.Normal(mean, std)
                    new_lp = dist.log_prob(a_t)[:, 0] + dist.log_prob(a_t)[:, 2]
                    ratio = torch.exp(torch.clamp(new_lp - old_lp, -5.0, 5.0))
                    s1 = ratio * adv_t
                    s2 = torch.clamp(ratio, 0.8, 1.2) * adv_t
                    ent = dist.entropy()[:, 0] + dist.entropy()[:, 2]
                    loss_a_tot = loss_a_tot - torch.minimum(s1, s2).mean() - 0.004 * ent.mean()

                    v_pred = critic(o_t, h_cur.detach(), reg_b)
                    loss_c_tot = loss_c_tot + F.mse_loss(v_pred, ret_t)

                opt_a.zero_grad()
                (loss_a_tot / bptt).backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 2.0)
                opt_a.step()

                opt_c.zero_grad()
                (loss_c_tot / bptt).backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
                opt_c.step()

        # Cosine LR decay preserving weight/bias/std ratios
        frac = max(0.08, 1.0 - (it / float(cfg.iters)))
        opt_a.param_groups[0]["lr"] = cfg.lr_actor * frac
        opt_a.param_groups[1]["lr"] = cfg.lr_actor * 28.0 * frac
        opt_a.param_groups[2]["lr"] = 0.015 * frac

        if it % cfg.eval_every == 0 or it == cfg.iters:
            pack = actor.export_pack(generation=it)
            m = eval_int8_pack_gpu(pack, eval_env, cfg, seed=777001)
            if m["mean_reward"] > best_score:
                best_score = m["mean_reward"]
                best_pack = pack
                pack.save(out_dir / "best_weights.bin")
            print(
                f"[PPO {it:3d}/{cfg.iters} {time.time()-t0:5.1f}s] rew={m['mean_reward']:.4f} (best={best_score:.4f} heur={h_ref['mean_reward']:.4f}) | "
                f"clean={m['clean_par_pct']:.2f}% fade={m['fade_par_pct']:.2f}% tcp={m['tcp_par_pct']:.2f}% | "
                f"ocean: frz={m['ocean_frz']:.4f} p={m['ocean_par_pct']:.1f}% bw={m['ocean_bw_kbps']:.0f}k | "
                f"wifi: frz={m['wifi_frz']:.4f} p={m['wifi_par_pct']:.1f}% | mixed: frz={m['mixed_frz']:.4f} p={m['mixed_par_pct']:.1f}%",
                flush=True,
            )

    # Load best PPO checkpoint into actor before ES polish
    with torch.no_grad():
        actor.w1.copy_(torch.tensor(best_pack.w1.astype(np.float32), device=dev))
        actor.b1.copy_(torch.tensor(best_pack.b1.astype(np.float32), device=dev))
        actor.w2.copy_(torch.tensor(best_pack.w2.astype(np.float32), device=dev))
        actor.b2.copy_(torch.tensor(best_pack.b2.astype(np.float32), device=dev))
        actor.w3.copy_(torch.tensor(best_pack.w3.astype(np.float32), device=dev))
        actor.b3.copy_(torch.tensor(best_pack.b3.astype(np.float32), device=dev))

    if cfg.es_iters > 0:
        best_pack = crn_es_polish(actor, eval_env, cfg, out_dir)

    # Export final verified 20,476-byte binary + 1,000-vector 0-LSB parity suite
    w_out = out_dir / "neurofec_proxy_20kb.bin"
    v_out = out_dir / "parity_vectors_20kb.bin"
    generate_parity_suite(best_pack, w_out, v_out, num_vectors=1000, seed=cfg.seed)
    final_m = eval_int8_pack_gpu(best_pack, eval_env, cfg, seed=888002)  # held-out eval seed
    final_h = eval_heuristic_gpu(eval_env, cfg, seed=888002)
    summary = {"neurofec": final_m, "heuristic": final_h, "config": vars(cfg)}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[FINAL HELD-OUT] NeuroFEC={json.dumps(final_m)}", flush=True)
    print(f"[FINAL HELD-OUT] Heuristic={json.dumps(final_h)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--iters", type=int, default=160)
    ap.add_argument("--es-iters", type=int, default=40)
    ap.add_argument("--es-pop", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--minibatch-envs", type=int, default=1024)
    ap.add_argument("--horizon", type=int, default=240)
    ap.add_argument("--bptt-len", type=int, default=30)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--lr-actor", type=float, default=0.35)
    ap.add_argument("--lr-critic", type=float, default=2e-3)
    ap.add_argument("--shift1", type=int, default=8)
    ap.add_argument("--shift2", type=int, default=9)
    ap.add_argument("--shift3", type=int, default=9)
    ap.add_argument("--h-alphas", type=str, default="224,112,32,8")
    ap.add_argument("--b3-parity-init", type=float, default=-76.0)
    ap.add_argument("--warmstart-steps", type=int, default=0)

    # Multi-objective Pareto weights
    ap.add_argument("--bw-weight", type=float, default=3.2)
    ap.add_argument("--freeze-weight", type=float, default=14.0)
    ap.add_argument("--unrec-weight", type=float, default=18.0)
    ap.add_argument("--q-weight", type=float, default=2.8)
    ap.add_argument("--ovhd-weight", type=float, default=1.9)
    ap.add_argument("--clean-ovhd-weight", type=float, default=22.0)
    ap.add_argument("--cong-ovhd-weight", type=float, default=14.0)
    ap.add_argument("--quiet-ovhd-weight", type=float, default=6.0)
    ap.add_argument("--q-ovhd-mult", type=float, default=3.0)
    ap.add_argument("--span-weight", type=float, default=0.20)
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
