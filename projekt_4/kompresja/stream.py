"""NMC1 transport for integer mesh latents and ordered triangle indices.

The little-endian header stores magic/version, decoder fingerprint, bits per
symbol, layout flags and two counts. A CRC32 covers header and body. Bit planes
are packed least significant first. Neither encoding changes the vertex order.
"""

import operator
import struct
import zlib

import numpy as np

_HEADER = struct.Struct("<4s8sBBII")
_CRC = struct.Struct("<I")
_MAGIC = b"NMC1"
_MAX_VERTICES = 1 << 18
_MAX_FACES = 1 << 19
_DEFLATE, _DELTA = 1, 2


def _check_tag(tag):
    if not isinstance(tag, bytes) or len(tag) != 8:
        raise ValueError("Expected an eight-byte decoder fingerprint")


def _sizes(n, f, bits):
    if not (3 <= n <= _MAX_VERTICES and 1 <= f <= _MAX_FACES and 6 <= bits <= 14):
        raise ValueError("Invalid vertex count, face count or latent precision")
    width = (n - 1).bit_length()
    return width, (3 * n * bits + 7) // 8, (3 * f * width + 7) // 8


def _planes(array, width):
    # Group repeated values in each channel and bit position for DEFLATE.
    values = array.T.reshape(-1)
    planes = np.empty((width, values.size), dtype=np.uint8)
    for k in range(width):
        planes[k] = (values >> k) & 1
    return np.packbits(planes, bitorder="little").tobytes()


def _values(data, rows, width):
    count = 3 * rows * width
    if count % 8 and data[-1] >> (count % 8):
        raise ValueError("Invalid bit padding")
    planes = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little", count=count)
    values = np.zeros(3 * rows, dtype=np.int64)
    for plane in planes.reshape(width, -1)[::-1]:
        values <<= 1
        values |= plane
    return values.reshape(3, rows).T.copy()


def _deflate(data):
    compressor = zlib.compressobj(6, wbits=-15)
    return compressor.compress(data) + compressor.flush()


def _inflate(data, size):
    reader = zlib.decompressobj(wbits=-15)
    try:
        result = reader.decompress(data, size + 1)
    except zlib.error as exc:
        raise ValueError("Invalid compressed data") from exc
    if not reader.eof or reader.unused_data or len(result) != size:
        raise ValueError("Wrong length or trailing compressed data")
    return result


def pack(codes, faces, bits, tag):
    """Encode integer arrays (N,3) and (F,3) into a self-contained byte string."""
    _check_tag(tag)
    bits = operator.index(bits)
    codes, faces = np.asarray(codes), np.asarray(faces)
    for x in (codes, faces):
        if x.ndim != 2 or x.shape[1] != 3 or x.dtype.kind not in "iu":
            raise ValueError("Expected an integer array with three columns")
    n, f = len(codes), len(faces)
    width, _, _ = _sizes(n, f, bits)
    if codes.min() < 0 or int(codes.max()) >= 1 << bits:
        raise ValueError("Latent code outside the quantizer range")
    if faces.min() < 0 or int(faces.max()) >= n:
        raise ValueError("Face index out of bounds")
    faces = faces.astype(np.int64, copy=False)
    latent = _planes(codes.astype(np.int64, copy=False), bits)
    raw = latent + _planes(faces, width)
    # Delta-code each column modulo 2**width. Zigzag maps small signed
    # differences to small unsigned symbols without increasing the bit count.
    half = 1 << (width - 1)
    diff = (np.diff(faces, axis=0, prepend=0) + half) % (2 * half) - half
    zigzag = (diff << 1) ^ (diff >> 63)
    alternatives = [
        (0, raw),
        (_DEFLATE, _deflate(raw)),
        (_DEFLATE | _DELTA, _deflate(latent + _planes(zigzag, width))),
    ]
    flags, body = min(alternatives, key=lambda item: len(item[1]))
    data = _HEADER.pack(_MAGIC, tag, bits, flags, n, f) + body
    return data + _CRC.pack(zlib.crc32(data))


def unpack(blob, tag):
    """Verify a stream and return (codes, faces, bits), using int64 arrays."""
    _check_tag(tag)
    if not isinstance(blob, bytes) or len(blob) < _HEADER.size + _CRC.size:
        raise ValueError("Expected a complete NMC1 stream")
    magic, saved_tag, bits, flags, n, f = _HEADER.unpack_from(blob)
    if magic != _MAGIC or flags not in (0, _DEFLATE, _DEFLATE | _DELTA):
        raise ValueError("Unknown format or flags")
    if saved_tag != tag:
        raise ValueError("Stream requires a different decoder")
    width, a, b = _sizes(n, f, bits)
    size = a + b
    data = memoryview(blob)[: -_CRC.size]
    if len(data) > _HEADER.size + size or zlib.crc32(data) != _CRC.unpack_from(blob, len(data))[0]:
        raise ValueError("Invalid stream size or checksum")
    body = data[_HEADER.size :]
    if flags & _DEFLATE:
        body = _inflate(body, size)
    if len(body) != size:
        raise ValueError("Truncated stream")
    codes, faces = _values(body[:a], n, bits), _values(body[a:], f, width)
    if flags & _DELTA:
        diff = (faces >> 1) ^ -(faces & 1)
        faces = np.cumsum(diff, axis=0) % (1 << width)
    if faces.max() >= n:
        raise ValueError("Invalid triangle index")
    return codes, faces, bits
