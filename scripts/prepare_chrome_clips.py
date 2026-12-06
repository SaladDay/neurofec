#/usr/bin/env python3
"""
Generate frame-numbered 1280x720@30fps source clips with a top-left 16-bit VITC
fiducial barcode + human-readable frame counter for exact WebRTC Chrome 153
frame-ID alignment and PSNR/SSIM evaluation.

Barcode layout (top-left y=0..15, x=0..255, 16 cells of 16x16 px):
  cell 0:     1 (white calibration Y=235)
  cell 1:     0 (black calibration Y=16)
  cells 2..11: 10-bit frame_id (MSB first, 0..1023)
  cells 12..15: 4-bit checksum = (fid ^ (fid >> 4) ^ (fid >> 8) ^ 0xA) & 0xF

Human-readable frame counter: x=264..352, y=0..15 ("F0000" in crisp 2x 5x7 font).
PSNR/SSIM evaluation crops y=20..719 so the sync bar never biases video metrics.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

W, H = 1280, 720
Y_SIZE = W * H
UV_SIZE = (W // 2) * (H // 2)
FRAME_BYTES = Y_SIZE + 2 * UV_SIZE
FFMPEG = "ffmpeg"

FONT_5X7 = {
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
}


def stamp_yuv420_frame(buf: bytearray, frame_id: int) -> None:
    fid = frame_id & 0x3FF
    chk = (fid ^ (fid >> 4) ^ (fid >> 8) ^ 0xA) & 0xF
    bits = [1, 0] + [(fid >> (9 - i)) & 1 for i in range(10)] + [(chk >> (3 - i)) & 1 for i in range(4)]

    # Top guard/background box: x=0..356, y=0..18 -> black neutral chroma
    bar_w = 356
    bar_h = 18
    black_row = bytes([16]) * bar_w
    for y in range(bar_h):
        off = y * W
        buf[off : off + bar_w] = black_row

    uv_bar_w = bar_w // 2
    uv_bar_h = bar_h // 2
    neutral_row = bytes([128]) * uv_bar_w
    u_base = Y_SIZE
    v_base = Y_SIZE + UV_SIZE
    for cy in range(uv_bar_h):
        u_off = u_base + cy * (W // 2)
        v_off = v_base + cy * (W // 2)
        buf[u_off : u_off + uv_bar_w] = neutral_row
        buf[v_off : v_off + uv_bar_w] = neutral_row

    # 16 cells of 16x16 px at y=0..15, x=0..255
    white_cell = bytes([235]) * 16
    black_cell = bytes([16]) * 16
    for idx, b in enumerate(bits):
        cell_bytes = white_cell if b else black_cell
        x0 = idx * 16
        for y in range(16):
            off = y * W + x0
            buf[off : off + 16] = cell_bytes

    # Crisp human-readable label "F0000" at x=264, y=2 (2x scale 5x7 font -> 10x14 px/char)
    label = f"F{fid:04d}"
    for ci, ch in enumerate(label):
        glyph = FONT_5X7[ch]
        gx0 = 264 + ci * 14
        for gy, row_str in enumerate(glyph):
            for gx, pix in enumerate(row_str):
                if pix == "1":
                    px = gx0 + gx * 2
                    py = 2 + gy * 2
                    buf[py * W + px] = 235
                    buf[py * W + px + 1] = 235
                    buf[(py + 1) * W + px] = 235
                    buf[(py + 1) * W + px + 1] = 235


def read_raw_frames(mp4_path: Path) -> list[bytes]:
    cmd = [
        FFMPEG,
        "-v", "error",
        "-i", str(mp4_path),
        "-vf", f"scale={W}:{H},fps=30",
        "-pix_fmt", "yuv420p",
        "-f", "rawvideo",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    frames: list[bytes] = []
    assert proc.stdout is not None
    while True:
        chunk = proc.stdout.read(FRAME_BYTES)
        if len(chunk) < FRAME_BYTES:
            break
        frames.append(chunk)
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg decode failed for {mp4_path}")
    return frames


def write_stamped_outputs(raw_frames: list[bytes], out_stem: Path) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    ref_mp4 = out_stem.with_name(out_stem.name + "_ref.mp4")
    out_mjpeg = out_stem.with_suffix(".mjpeg")

    # Pipe stamped raw YUV420p into both visually lossless reference MP4 and Chrome MJPEG
    p_mp4 = subprocess.Popen(
        [
            FFMPEG, "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "12", "-pix_fmt", "yuv420p",
            str(ref_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    p_mjpeg = subprocess.Popen(
        [
            FFMPEG, "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
            "-c:v", "mjpeg", "-q:v", "3", "-pix_fmt", "yuvj420p", "-f", "mjpeg",
            str(out_mjpeg),
        ],
        stdin=subprocess.PIPE,
    )
    assert p_mp4.stdin is not None and p_mjpeg.stdin is not None

    for fid, raw in enumerate(raw_frames):
        buf = bytearray(raw)
        stamp_yuv420_frame(buf, fid)
        data = bytes(buf)
        p_mp4.stdin.write(data)
        p_mjpeg.stdin.write(data)

    p_mp4.stdin.close()
    p_mjpeg.stdin.close()
    rc1 = p_mp4.wait()
    rc2 = p_mjpeg.wait()
    if rc1 != 0 or rc2 != 0:
        raise RuntimeError(f"ffmpeg encode failed: rc_mp4={rc1}, rc_mjpeg={rc2}")
    print(
        f"Built {out_stem.name}: {len(raw_frames)} frames "
        f"| ref_mp4={ref_mp4.stat().st_size / 1e6:.2f} MB "
        f"| mjpeg={out_mjpeg.stat().st_size / 1e6:.2f} MB"
    )


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Stamp a source clip with VITC frame IDs for the Chrome benchmark.")
    ap.add_argument("--input", type=str, required=True,
                    help="Source video; rescaled to 1280x720 at 30 fps")
    ap.add_argument("--out", type=str, default=str(root / "traces" / "chrome" / "clip_24s"),
                    help="Output stem; writes <stem>.mjpeg (Chrome input) and <stem>_ref.mp4 (metric reference)")
    ap.add_argument("--repeat", type=int, default=2,
                    help="Concatenate the clip this many times (the published runs used a 12 s clip twice)")
    args = ap.parse_args()

    frames = read_raw_frames(Path(args.input)) * args.repeat
    if len(frames) > 1024:
        raise SystemExit(f"{len(frames)} frames; the 10-bit frame ID supports at most 1024 (34 s at 30 fps)")
    write_stamped_outputs(frames, Path(args.out))


if __name__ == "__main__":
    main()
