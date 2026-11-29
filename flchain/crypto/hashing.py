"""Hashing: the fingerprints recorded on the ledger."""

import hashlib

from flchain.core.types import Weights
from flchain.crypto.serialization import weights_to_bytes


def hash_bytes(data: bytes) -> str:
    """SHA-256 as a 64-character hex string."""
    return hashlib.sha256(data).hexdigest()


def hash_weights(weights: Weights) -> str:
    """Fingerprint of a model: the same weights give the same hash everywhere."""
    return hash_bytes(weights_to_bytes(weights))
