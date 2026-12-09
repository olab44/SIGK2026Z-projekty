"""Prawdziwy strumień bitów dla kodu latentnego z ∈ [-1,1]^d.

Nagłówek: d (uint16), bits (uint8), level (uint8) = 4 B.
Wartości: integer q = round(z*Q), Q = 2^(bits-1)-1, zapisane jako q+Q (bez znaku), upakowane.
"""
import math
import struct

import numpy as np

HEADER = struct.Struct("<HBB")


def q_levels(bits: int) -> int:
    return 2 ** (bits - 1) - 1


def quantize(z: np.ndarray, bits: int) -> np.ndarray:
    Q = q_levels(bits)
    return np.clip(np.round(np.asarray(z) * Q), -Q, Q).astype(np.int64)


def encode_latent(z, bits: int, level: int, d: int | None = None) -> bytes:
    z = np.asarray(z, dtype=np.float64).ravel()
    d = len(z) if d is None else d
    assert bits in (4, 8, 16)
    u = quantize(z, bits) + q_levels(bits)
    if bits == 8:
        body = u.astype(np.uint8).tobytes()
    elif bits == 16:
        body = u.astype("<u2").tobytes()
    else:
        if len(u) % 2:
            u = np.append(u, 0)
        body = ((u[0::2] << 4) | u[1::2]).astype(np.uint8).tobytes()
    return HEADER.pack(d, bits, level) + body


def decode_latent(data: bytes):
    """-> (z float32 (d,), bits, level)"""
    d, bits, level = HEADER.unpack_from(data)
    body = np.frombuffer(data, dtype=np.uint8, offset=HEADER.size)
    if bits == 8:
        u = body[:d].astype(np.int64)
    elif bits == 16:
        u = np.frombuffer(data, dtype="<u2", offset=HEADER.size)[:d].astype(np.int64)
    else:
        u = np.stack([body >> 4, body & 15], 1).ravel()[:d].astype(np.int64)
    Q = q_levels(bits)
    return ((u - Q) / Q).astype(np.float32), bits, level


def expected_size(d: int, bits: int) -> int:
    return HEADER.size + math.ceil(d * bits / 8)
