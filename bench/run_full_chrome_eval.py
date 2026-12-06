#/usr/bin/env python3
"""
Full Unmodified Google Chrome 153 Multi-Scenario Rotated-Order Benchmark & Ablation Runner.
Run as root on a Linux host: `sudo python3 bench/run_full_chrome_eval.py ...`.

Supports:
  - Candidate screening (--screen-weights): one run per candidate across 5 scenarios
  - Full evaluation: every arm x every scenario x --trials, arm order rotated per trial
  - Codec selection (--codec) for H.264 sensitivity runs
  - Archives every run's RTCStatsReport, SDP, tc logs, proxy stats and optional WebM.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


SCREEN_SCENARIOS = [
    "clean_fiber",
    "cross_ocean_145ms",
    "transpacific_220ms",
    "congestion_fade_noloss",
    "competing_tcp_cubic",
]

FULL_SCENARIOS = [
    "clean_fiber",
    "clean_near_cap",
    "cross_ocean_145ms",
    "transpacific_220ms",
    "wifi_storm_80ms",
    "starlink_blackout",
    "congestion_fade_noloss",
    "congestion_fade_mixed",
    "competing_tcp_cubic",
    "reverse_loss",
]


def run_one(
    harness: Path,
    scenario: str,
    arm_name: str,
    mode: str,
    out_dir: Path,
    video: str,
    codec: str,
    weights: str | None,
    parity_pct: int | None,
    span: int | None,
    record: int,
    ns_prefix: str = "nf",
    subnet_octet: int = 88,
    port: int = 18080,
) -> Dict[str, Any]:
    cmd = [
        sys.executable, str(harness),
        "--scenario", scenario,
        "--mode", mode,
        "--codec", codec,
        "--video", video,
        "--record", str(record),
        "--ns-prefix", ns_prefix,
        "--subnet-octet", str(subnet_octet),
        "--port", str(port),
        "--out-dir", str(out_dir),
    ]
    if weights:
        cmd += ["--weights", weights]
    if parity_pct is not None:
        cmd += ["--parity-pct", str(parity_pct)]
    if span is not None:
        cmd += ["--span", str(span)]

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "harness_stdout.log"
    for attempt in range(2):
        res = subprocess.run(cmd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT)
        sp = out_dir / "summary.json"
        if res.returncode == 0 and sp.exists():
            data = json.loads(sp.read_text())
            if data.get("ok"):
                data["arm"] = arm_name
                return data
        time.sleep(1.0)
    return {"ok": False, "scenario": scenario, "arm": arm_name, "mode": mode}


def fmt_line(s: Dict[str, Any]) -> str:
    if not s.get("ok"):
        return f"  {s.get('scenario','?'):22s} | {s.get('arm','?'):16s} | FAILED"
    rx = s.get("rx", {})
    tx = s.get("tx", {})
    wb = s.get("wire_bytes", {}).get("v_tx", {})
    ptx = s.get("proxy_tx", {})
    prx = s.get("proxy_rx", {})
    return (
        f"  {s['scenario']:22s} | {s['arm']:16s} | "
        f"frz={rx.get('freeze_pct',0):5.2f}% (rvfc={rx.get('rvfc_freeze_pct',0):5.2f}% max={rx.get('rvfc_longest_gap_ms',0):4.0f}ms) | "
        f"res={rx.get('avg_height',0):5.1f}p(min={rx.get('min_height',0):3d}) fps={rx.get('avg_fps',0):4.1f} | "
        f"jb={rx.get('jitter_buffer_ms',0):5.1f}ms rtt={tx.get('remote_rtt_ms',0):5.1f}ms | "
        f"nack={rx.get('nack_count',0):3d} rtx={tx.get('rtx_packets_sent',0):3d} rec={prx.get('gf256_recovered_pkts',0):4d} | "
        f"par={ptx.get('mean_parity_pct',0):4.1f}% wire={wb.get('tx_bytes',0)/1e6:5.2f}MB"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=str, required=True)
    ap.add_argument("--weights", type=str, default=None, help="Path to frozen NeuroFEC 20KB .bin")
    ap.add_argument("--screen-weights", type=str, nargs="*", default=None, help="Screen multiple candidate .bin files")
    ap.add_argument("--scenarios", type=str, nargs="*", default=None)
    ap.add_argument("--arms", type=str, nargs="*", default=None)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--video", type=str, default=str(Path(__file__).resolve().parent.parent / "traces" / "chrome" / "clip_24s.mjpeg"))
    ap.add_argument("--codec", type=str, default="default")
    ap.add_argument("--record", type=int, default=1)
    ap.add_argument("--fixed-parity-pct", type=int, default=19)
    ap.add_argument("--ns-prefix", type=str, default="nf")
    ap.add_argument("--subnet-octet", type=int, default=88)
    ap.add_argument("--port", type=int, default=18080)
    args = ap.parse_args()

    harness = Path(__file__).resolve().parent / "chrome_webrtc_harness.py"
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    # Candidate screening mode
    if args.screen_weights:
        scenarios = args.scenarios or SCREEN_SCENARIOS
        arms: List[tuple[str, str, str | None, int | None, int | None]] = [
            ("stock", "stock", None, None, None),
            ("heuristic", "heuristic", None, None, None),
        ]
        for wp in args.screen_weights:
            name = Path(wp).parent.name
            arms.append((name, "neurofec", wp, None, None))
        results: List[Dict[str, Any]] = []
        for sc in scenarios:
            print(f"\n=== SCREENING SCENARIO: {sc} ===", flush=True)
            for arm_name, mode, wp, pp, sp in arms:
                r = run_one(harness, sc, arm_name, mode, out_root / f"{sc}__{arm_name}",
                            args.video, args.codec, wp, pp, sp, record=0,
                            ns_prefix=args.ns_prefix, subnet_octet=args.subnet_octet, port=args.port)
                results.append(r)
                print(fmt_line(r), flush=True)
        (out_root / "screen_results.json").write_text(json.dumps(results, indent=2))
        return

    # Full n-trial rotated-order benchmark
    scenarios = args.scenarios or FULL_SCENARIOS
    default_arms = ["stock", "uncoded", "static20", "static35", "heuristic", "neurofec", "ablation_no_h", "ablation_fixed"]
    arm_list = args.arms or default_arms

    all_runs: List[Dict[str, Any]] = []
    for trial in range(args.trials):
        # Rotate arm order every trial to eliminate any time-order / thermal drift bias
        rot_arms = arm_list[trial % len(arm_list):] + arm_list[:trial % len(arm_list)]
        for sc in scenarios:
            print(f"\n=== TRIAL {trial+1}/{args.trials} | SCENARIO: {sc} ===", flush=True)
            for arm in rot_arms:
                mode = arm
                wp = args.weights if arm in ("neurofec", "ablation_no_h", "ablation_fixed") else None
                pp = args.fixed_parity_pct if arm == "ablation_fixed" else None
                sp = 2 if arm == "ablation_fixed" else None
                rec = args.record if trial == 0 else 0  # Record full WebM on trial 0 for PSNR/SSIM (all arms)
                r = run_one(harness, sc, arm, mode, out_root / f"t{trial}__{sc}__{arm}",
                            args.video, args.codec, wp, pp, sp, record=rec,
                            ns_prefix=args.ns_prefix, subnet_octet=args.subnet_octet, port=args.port)
                r["trial"] = trial
                all_runs.append(r)
                print(fmt_line(r), flush=True)
            (out_root / "all_runs_partial.json").write_text(json.dumps(all_runs, indent=2))

    # Aggregate mean ± std by (scenario, arm)
    agg: Dict[str, Dict[str, Any]] = {}
    for sc in scenarios:
        agg[sc] = {}
        for arm in arm_list:
            rows = [r for r in all_runs if r.get("ok") and r["scenario"] == sc and r["arm"] == arm]
            if not rows:
                continue
            def mstd(vals: List[float]) -> Dict[str, float]:
                mu = statistics.mean(vals)
                sd = statistics.stdev(vals) if len(vals) >= 2 else 0.0
                return {"mean": round(mu, 3), "std": round(sd, 3)}
            agg[sc][arm] = {
                "n": len(rows),
                "freeze_pct": mstd([r["rx"]["freeze_pct"] for r in rows]),
                "rvfc_freeze_pct": mstd([r["rx"]["rvfc_freeze_pct"] for r in rows]),
                "longest_gap_ms": mstd([r["rx"]["rvfc_longest_gap_ms"] for r in rows]),
                "avg_height": mstd([r["rx"]["avg_height"] for r in rows]),
                "min_height": mstd([float(r["rx"]["min_height"]) for r in rows]),
                "avg_fps": mstd([r["rx"]["avg_fps"] for r in rows]),
                "jitter_buffer_ms": mstd([r["rx"]["jitter_buffer_ms"] for r in rows]),
                "nack_count": mstd([float(r["rx"]["nack_count"]) for r in rows]),
                "rtx_sent": mstd([float(r["tx"]["rtx_packets_sent"]) for r in rows]),
                "recovered_pkts": mstd([float(r.get("proxy_rx", {}).get("gf256_recovered_pkts", 0)) for r in rows]),
                "parity_pct": mstd([float(r.get("proxy_tx", {}).get("mean_parity_pct", 0.0)) for r in rows]),
                "span_w": mstd([float(r.get("proxy_tx", {}).get("mean_span_w", 1.0)) for r in rows]),
                "fwd_wire_mb": mstd([r["wire_bytes"]["v_tx"]["tx_bytes"] / 1e6 for r in rows]),
                "rev_wire_kb": mstd([r["wire_bytes"]["v_rx"]["tx_bytes"] / 1e3 for r in rows]),
                "tx_p50_us": mstd([float(r.get("proxy_tx", {}).get("proc_lat_us_p50", 0)) for r in rows]),
                "infer_us": mstd([float(r.get("proxy_tx", {}).get("infer_us_mean", 0.0)) for r in rows]),
            }

    (out_root / "all_runs.json").write_text(json.dumps(all_runs, indent=2))
    (out_root / "aggregate.json").write_text(json.dumps(agg, indent=2))
    print("\n=== FULL CHROME 153 BENCHMARK COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
