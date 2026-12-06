#/usr/bin/env python3
"""
Bit-exact Python mirror of include/neurofec_common.h & include/neurofec_infer.h.
Exact binary contract: 20,476 bytes (20.0 KB), 0 floats, 0-LSB parity.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np


MAGIC = 0x4E464543  # "NFEC"
VERSION = 1

X_DIM = 16
H_DIM = 32
IN_DIM = X_DIM + H_DIM  # 48
L1_DIM = 112
L2_DIM = 112
OUT_DIM = 3

PARITY_MIN_Q8 = 0
PARITY_MID_Q8 = 64    # ~0.250x fine proactive range (0.174%/step)
PARITY_MAX_Q8 = 160   # ~0.625x reactive burst range
TRIM_MIN_Q8 = 64      #  0.25x (750 kbps floor matching real WebRTC)
TRIM_MAX_Q8 = 256     #  1.00x
MULT_MIN_Q8 = 128     #  0.50x/frame (instant 2-frame congestion drain)
MULT_MAX_Q8 = 320     #  1.25x/frame (fast HD recovery)
FLAG_MULT_TRIM = 2
FLAG_MULTISCALE_H = 4
FLAG_IDR_DECOUPLED = 8
FLAG_FOURBAND_ARCH = 16

def pack_h_alphas(a0: int, a1: int, a2: int, a3: int) -> int:
    return (int(a0) & 0xFF) | ((int(a1) & 0xFF) << 8) | ((int(a2) & 0xFF) << 16) | ((int(a3) & 0xFF) << 24)

WEIGHT_BLOB_SIZE = 20476


def default_luts(mult_trim: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Smooth monotonic LUTs with clean zero-overhead deadzone at bottom of parity_lut
    and clean 1.00x deadzone for trim_lut (or multiplicative integrating rate step when mult_trim=True).
    """
    parity_lut = np.zeros(256, dtype=np.uint16)
    trim_lut = np.zeros(256, dtype=np.uint16)
    span_lut = np.zeros(256, dtype=np.uint8)

    for idx in range(256):
        # Piecewise parity_lut:
        #   idx   0..47  -> exact 0 parity (deadzone for clean and congestion-only links)
        #   idx  48..191 -> fine 0..80 Q8 (0%..31.25% proactive range)
        #   idx 192..255 -> rapid 80..168 Q8 (31.25%..65.6% reactive burst range)
        if idx < 48:
            parity_lut[idx] = 0
        elif idx < 192:
            parity_lut[idx] = int(((idx - 48) * PARITY_MID_Q8) // (192 - 48))
        else:
            parity_lut[idx] = PARITY_MID_Q8 + int(((idx - 192) * (PARITY_MAX_Q8 - PARITY_MID_Q8)) // (255 - 192))

        if mult_trim:
            # Multiplicative integrating rate step in [205..307] (0.80x..1.20x/frame), hold 1.00x on [116..140]
            if idx < 116:
                trim_lut[idx] = MULT_MIN_Q8 + int((idx * (256 - MULT_MIN_Q8)) // 116)
            elif idx <= 140:
                trim_lut[idx] = 256
            else:
                trim_lut[idx] = 256 + int(((idx - 140) * (MULT_MAX_Q8 - 256)) // (255 - 140))
        else:
            # idx 0..231 -> 141..256 (0.55x..1.00x); idx 232..255 -> exact 256 (1.00x full HD)
            if idx >= 232:
                trim_lut[idx] = TRIM_MAX_Q8
            else:
                trim_lut[idx] = TRIM_MIN_Q8 + int((idx * (TRIM_MAX_Q8 - TRIM_MIN_Q8)) // 232)

        # Spread window W in {1, 2, 3} frames
        if idx < 85:
            span_lut[idx] = 1
        elif idx < 170:
            span_lut[idx] = 2
        else:
            span_lut[idx] = 3

    return parity_lut, trim_lut, span_lut


@dataclass
class NeuroFECWeightPack:
    w1: np.ndarray  # (112, 48) int8
    b1: np.ndarray  # (112,) int32
    w2: np.ndarray  # (112, 112) int8
    b2: np.ndarray  # (112,) int32
    w3: np.ndarray  # (3, 112) int8
    b3: np.ndarray  # (3,) int32
    shift1: int = 8
    shift2: int = 8
    shift3: int = 8
    h_alpha_q8: int = 64
    generation: int = 1
    flags: int = 1
    reserved0: int = 0
    parity_lut: np.ndarray | None = None
    trim_lut: np.ndarray | None = None
    span_lut: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.w1 = np.asarray(self.w1, dtype=np.int8).reshape(L1_DIM, IN_DIM)
        self.b1 = np.asarray(self.b1, dtype=np.int32).reshape(L1_DIM)
        self.w2 = np.asarray(self.w2, dtype=np.int8).reshape(L2_DIM, L1_DIM)
        self.b2 = np.asarray(self.b2, dtype=np.int32).reshape(L2_DIM)
        self.w3 = np.asarray(self.w3, dtype=np.int8).reshape(OUT_DIM, L2_DIM)
        self.b3 = np.asarray(self.b3, dtype=np.int32).reshape(OUT_DIM)
        p_def, t_def, s_def = default_luts()
        self.parity_lut = p_def if self.parity_lut is None else np.asarray(self.parity_lut, dtype=np.uint16).reshape(256)
        self.trim_lut = t_def if self.trim_lut is None else np.asarray(self.trim_lut, dtype=np.uint16).reshape(256)
        self.span_lut = s_def if self.span_lut is None else np.asarray(self.span_lut, dtype=np.uint8).reshape(256)

    def to_bytes(self) -> bytes:
        hdr = struct.pack(
            "<IIIIBBBBIII",
            MAGIC, VERSION, int(self.generation), int(self.flags),
            int(self.shift1) & 0xFF, int(self.shift2) & 0xFF,
            int(self.shift3) & 0xFF, int(self.h_alpha_q8) & 0xFF,
            int(self.reserved0) & 0xFFFFFFFF, 0, 0,
        )
        blob = (
            hdr
            + self.w1.astype("<i1").tobytes()
            + self.b1.astype("<i4").tobytes()
            + self.w2.astype("<i1").tobytes()
            + self.b2.astype("<i4").tobytes()
            + self.w3.astype("<i1").tobytes()
            + self.b3.astype("<i4").tobytes()
            + self.parity_lut.astype("<u2").tobytes()
            + self.trim_lut.astype("<u2").tobytes()
            + self.span_lut.astype("<u1").tobytes()
        )
        assert len(blob) == WEIGHT_BLOB_SIZE, f"Expected {WEIGHT_BLOB_SIZE}B, got {len(blob)}B"
        return blob

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(self.to_bytes())

    @classmethod
    def load(cls, path: str | Path) -> "NeuroFECWeightPack":
        blob = Path(path).read_bytes()
        assert len(blob) == WEIGHT_BLOB_SIZE, f"Expected {WEIGHT_BLOB_SIZE}B, got {len(blob)}B"
        magic, ver, gen, flags, s1, s2, s3, alpha, res0, _, _ = struct.unpack_from("<IIIIBBBBIII", blob, 0)
        assert magic == MAGIC and ver == VERSION
        off = 32
        w1 = np.frombuffer(blob, dtype="<i1", count=L1_DIM * IN_DIM, offset=off).copy(); off += L1_DIM * IN_DIM
        b1 = np.frombuffer(blob, dtype="<i4", count=L1_DIM, offset=off).copy(); off += L1_DIM * 4
        w2 = np.frombuffer(blob, dtype="<i1", count=L2_DIM * L1_DIM, offset=off).copy(); off += L2_DIM * L1_DIM
        b2 = np.frombuffer(blob, dtype="<i4", count=L2_DIM, offset=off).copy(); off += L2_DIM * 4
        w3 = np.frombuffer(blob, dtype="<i1", count=OUT_DIM * L2_DIM, offset=off).copy(); off += OUT_DIM * L2_DIM
        b3 = np.frombuffer(blob, dtype="<i4", count=OUT_DIM, offset=off).copy(); off += OUT_DIM * 4
        p_lut = np.frombuffer(blob, dtype="<u2", count=256, offset=off).copy(); off += 512
        t_lut = np.frombuffer(blob, dtype="<u2", count=256, offset=off).copy(); off += 512
        s_lut = np.frombuffer(blob, dtype="<u1", count=256, offset=off).copy(); off += 256
        assert off == WEIGHT_BLOB_SIZE
        return cls(
            w1=w1, b1=b1, w2=w2, b2=b2, w3=w3, b3=b3,
            shift1=s1, shift2=s2, shift3=s3, h_alpha_q8=alpha,
            generation=gen, flags=flags, reserved0=res0,
            parity_lut=p_lut, trim_lut=t_lut, span_lut=s_lut,
        )

    def forward_step(
        self, x: np.ndarray, h_prev: np.ndarray
    ) -> Tuple[np.ndarray, int, int, int, np.ndarray]:
        """Exact bit-identical INT8 forward pass matching include/neurofec_infer.h."""
        x_i32 = np.asarray(x, dtype=np.int8).astype(np.int32).reshape(X_DIM)
        h_i32 = np.asarray(h_prev, dtype=np.int8).astype(np.int32).reshape(H_DIM)
        inp = np.concatenate([x_i32, h_i32], axis=0)

        s1, s2, s3 = self.shift1 & 15, self.shift2 & 15, self.shift3 & 15
        is_fourband = bool(self.flags & FLAG_FOURBAND_ARCH)
        alpha_vec = np.empty(H_DIM, dtype=np.int32)
        if is_fourband:
            p = int(self.reserved0) & 0xFFFFFFFF
            bands = [(p >> (8 * b)) & 0xFF for b in range(4)]
            bands = [b if b > 0 else int(self.h_alpha_q8) for b in bands]
            for b in range(4):
                alpha_vec[b * 8 : (b + 1) * 8] = bands[b]
        else:
            alpha_fast = int(self.h_alpha_q8)
            alpha_slow = max(1, alpha_fast >> 2) if (self.flags & FLAG_MULTISCALE_H) else alpha_fast
            alpha_vec[: H_DIM // 2] = alpha_fast
            alpha_vec[H_DIM // 2 :] = alpha_slow
        inv_vec = 256 - alpha_vec

        acc1 = self.w1.astype(np.int32) @ inp + self.b1.astype(np.int32)
        a1 = np.clip(acc1 >> s1, 0, 127).astype(np.int32)
        if is_fourband:
            h_next = np.clip((inv_vec * h_i32 + alpha_vec * a1[:H_DIM] + 128) >> 8, 0, 127).astype(np.int8)
        else:
            h_next = np.clip((inv_vec * h_i32 + alpha_vec * a1[:H_DIM]) >> 8, 0, 127).astype(np.int8)

        acc2 = self.w2.astype(np.int32) @ a1 + self.b2.astype(np.int32)
        pre2 = (acc2 >> s2) + (a1 >> 1) if is_fourband else (acc2 >> s2)
        a2 = np.clip(pre2, 0, 127).astype(np.int32)

        acc3 = self.w3.astype(np.int32) @ a2 + self.b3.astype(np.int32)
        out_raw = np.clip(acc3 >> s3, -128, 127).astype(np.int8)

        idx0 = (int(out_raw[0]) + 128) & 255
        idx1 = (int(out_raw[1]) + 128) & 255
        idx2 = (int(out_raw[2]) + 128) & 255
        return (
            out_raw,
            int(self.parity_lut[idx0]),
            int(self.trim_lut[idx1]),
            int(self.span_lut[idx2]),
            h_next,
        )


def generate_parity_suite(
    pack: NeuroFECWeightPack,
    weights_out: str | Path,
    vectors_out: str | Path,
    num_vectors: int = 1000,
    seed: int = 20261201,
) -> None:
    """Export weights + 1,000 random recurrent test vectors for C 0-LSB verification."""
    pack.save(weights_out)
    rng = np.random.default_rng(seed)
    h = np.zeros(H_DIM, dtype=np.int8)
    buf = bytearray(struct.pack("<I", num_vectors))
    for i in range(num_vectors):
        if i % 50 == 0:
            h = np.zeros(H_DIM, dtype=np.int8)
        x = rng.integers(-127, 128, size=X_DIM, dtype=np.int8)
        out_raw, pq8, tq8, sw, h_next = pack.forward_step(x, h)
        # Record: x[16], h_in[32], h_exp[32], out_exp[3], pad[1], pq8(u16), tq8(u16), sw(u8), pad[3]
        buf.extend(x.tobytes())
        buf.extend(h.tobytes())
        buf.extend(h_next.tobytes())
        buf.extend(out_raw.tobytes())
        buf.extend(struct.pack("<BHHB3x", 0, pq8, tq8, sw))
        h = h_next
    Path(vectors_out).parent.mkdir(parents=True, exist_ok=True)
    Path(vectors_out).write_bytes(bytes(buf))
