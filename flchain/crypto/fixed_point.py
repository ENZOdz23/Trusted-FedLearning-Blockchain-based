"""Float <-> integer conversion.

Used by pairwise masking (masks only hide values perfectly on integers) and
for any value a smart contract must compute with (Solidity has no floats).
Integers are int64; masked arithmetic is done modulo 2^64 on their uint64 view.
"""

import numpy as np

from flchain.core.types import Weights


def to_fixed(weights: Weights, scale_bits: int = 20) -> list[np.ndarray]:
    """Round each value to the nearest multiple of 2^-scale_bits, as int64."""
    factor = float(1 << scale_bits)
    return [np.rint(np.asarray(w, dtype=np.float64) * factor).astype(np.int64) for w in weights]


def from_fixed(fixed: list[np.ndarray], scale_bits: int = 20, dtype=np.float32) -> Weights:
    factor = float(1 << scale_bits)
    return [(np.asarray(f, dtype=np.int64).astype(np.float64) / factor).astype(dtype) for f in fixed]
