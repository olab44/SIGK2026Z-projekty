"""Strumień cech f0: wybór K ścian o największej normie, kwantyzacja b bitów, indeksy ścian.

nagłówek: K (u32), b (u8), skala (f16) = 7 B; indeksy: K * ceil(log2(F0)/8) B; wartości: K*8*b bitów.
"""
import math
import struct

import numpy as np

HEADER = struct.Struct("<IBe")


def idx_bytes(n_faces: int) -> int:
    return max(1, math.ceil(math.log2(max(n_faces, 2)) / 8))


def encode_features(f0: np.ndarray, frac: float, bits: int) -> bytes:
    F0, k = f0.shape
    K = int(math.ceil(frac * F0)) if frac > 0 else 0
    if K == 0:
        return HEADER.pack(0, bits, 1.0)
    idx = np.argsort(-np.linalg.norm(f0, axis=1))[:K]
    sel = f0[idx]
    scale = np.float16(max(float(sel.max()), 1e-3))
    Q = 2 ** bits - 1
    q = np.clip(np.round(sel / float(scale) * Q), 0, Q).astype(np.uint8).reshape(-1)
    if bits == 4:
        if len(q) % 2:
            q = np.append(q, 0)
        body = ((q[0::2] << 4) | q[1::2]).astype(np.uint8).tobytes()
    else:
        body = q.tobytes()
    ib = idx_bytes(F0)
    ibytes = b"".join(int(i).to_bytes(ib, "little") for i in idx)
    return HEADER.pack(K, bits, float(scale)) + ibytes + body


def decode_features(data: bytes, F0: int, k: int = 8) -> np.ndarray:
    K, bits, scale = HEADER.unpack_from(data)
    out = np.zeros((F0, k), np.float32)
    if K == 0:
        return out
    ib, off = idx_bytes(F0), HEADER.size
    idx = np.array([int.from_bytes(data[off + i * ib: off + (i + 1) * ib], "little") for i in range(K)])
    off += K * ib
    body = np.frombuffer(data, np.uint8, offset=off)
    if bits == 4:
        q = np.stack([body >> 4, body & 15], 1).reshape(-1)[:K * k]
    else:
        q = body[:K * k]
    Q = 2 ** bits - 1
    out[idx] = (q.reshape(K, k).astype(np.float32) / Q) * float(scale)
    return out


def stream_size(F0: int, K: int, bits: int, k: int = 8) -> int:
    return HEADER.size + K * idx_bytes(F0) + math.ceil(K * k * bits / 8) if K else HEADER.size
