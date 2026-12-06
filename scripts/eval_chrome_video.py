#/usr/bin/env python3
"""
Python wrapper around ffmpeg + build/video_metrics_eval to compute BOTH:
  1. Frame-ID-aligned PSNR / SSIM (pure spatial sharpness, VITC-matched)
  2. 30 Hz hold-last-frame timeline PSNR / SSIM (freezes + drops + resolution blur)
over y=20..719 (excluding the top-left 16-bit VITC sync barcode).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"


def ensure_ref_y(ref_mp4: Path, cache_dir: Path) -> tuple[Path, int]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    ref_y = cache_dir / (ref_mp4.stem + ".y")
    meta_json = cache_dir / (ref_mp4.stem + ".meta.json")
    if ref_y.exists() and meta_json.exists():
        meta = json.loads(meta_json.read_text())
        return ref_y, int(meta["n_frames"])

    subprocess.run(
        [FFMPEG, "-y", "-v", "error", "-i", str(ref_mp4), "-vf", "extractplanes=y", "-f", "rawvideo", str(ref_y)],
        check=True,
    )
    n_frames = ref_y.stat().st_size // (1280 * 720)
    meta_json.write_text(json.dumps({"n_frames": n_frames}))
    return ref_y, n_frames


def eval_webm(ref_mp4: Path, rx_webm: Path, warmup_s: float, measure_s: float, eval_bin: Path) -> dict:
    cache_dir = Path("/tmp/nf_ref_y_cache")
    ref_y, n_ref = ensure_ref_y(ref_mp4, cache_dir)

    with tempfile.TemporaryDirectory(prefix="nf_veval_") as td:
        td_p = Path(td)
        pts_csv = td_p / "pts.csv"
        rx_y = td_p / "rx.y"

        pts_res = subprocess.run(
            [FFPROBE, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "frame=pts_time,width,height", "-of", "csv=p=0", str(rx_webm)],
            check=True, stdout=subprocess.PIPE, text=True,
        )
        pts_csv.write_text(pts_res.stdout)

        # Decode WebM frames at exact native count, extract pure Y-plane (zero range stretch)
        subprocess.run(
            [FFMPEG, "-y", "-v", "error", "-i", str(rx_webm),
             "-fps_mode", "passthrough", "-vf", "scale=1280:720:flags=bicubic,format=yuv420p,extractplanes=y",
             "-f", "rawvideo", str(rx_y)],
            check=True,
        )

        ev = subprocess.run(
            [str(eval_bin), str(ref_y), str(n_ref), str(rx_y), str(pts_csv), str(warmup_s), str(measure_s)],
            check=True, stdout=subprocess.PIPE, text=True,
        )
        return json.loads(ev.stdout)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=str, required=True)
    ap.add_argument("--rx", type=str, required=True)
    ap.add_argument("--warmup-s", type=float, default=3.0)
    ap.add_argument("--measure-s", type=float, default=20.0)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    eval_bin = root / "build" / "video_metrics_eval"
    res = eval_webm(Path(args.ref), Path(args.rx), args.warmup_s, args.measure_s, eval_bin)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
