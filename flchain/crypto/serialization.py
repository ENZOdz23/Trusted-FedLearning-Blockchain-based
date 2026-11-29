"""Canonical byte format for model weights.

Hashing and storage both use this format, so the same weights give the
same bytes, and therefore the same hash, on every machine. It records
each array's dtype and shape, so it can be decoded without the model.

Layout (all integers little-endian):
    b"FLW1" | number of arrays (u32)
    per array: dtype length (u8) | dtype string | ndim (u8) | each dim (u64) | raw data
"""

import struct

import numpy as np

from flchain.core.types import Weights

MAGIC = b"FLW1"


def weights_to_bytes(weights: Weights) -> bytes:
    parts = [MAGIC, struct.pack("<I", len(weights))]
    for array in weights:
        a = np.ascontiguousarray(array)
        a = a.astype(a.dtype.newbyteorder("<"), copy=False)
        dtype = a.dtype.str.encode("ascii")
        parts += [struct.pack("<B", len(dtype)), dtype,
                  struct.pack("<B", a.ndim), struct.pack(f"<{a.ndim}Q", *a.shape),
                  a.tobytes(order="C")]
    return b"".join(parts)


def bytes_to_weights(data: bytes) -> Weights:
    if data[:4] != MAGIC:
        raise ValueError("Not a weights blob (bad header)")
    offset = 4
    (count,) = struct.unpack_from("<I", data, offset); offset += 4
    weights = []
    for _ in range(count):
        (dlen,) = struct.unpack_from("<B", data, offset); offset += 1
        dtype = np.dtype(data[offset:offset + dlen].decode("ascii")); offset += dlen
        (ndim,) = struct.unpack_from("<B", data, offset); offset += 1
        shape = struct.unpack_from(f"<{ndim}Q", data, offset); offset += 8 * ndim
        size = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        weights.append(np.frombuffer(data, dtype=dtype, count=size // dtype.itemsize,
                                     offset=offset).reshape(shape).copy())
        offset += size
    return weights
