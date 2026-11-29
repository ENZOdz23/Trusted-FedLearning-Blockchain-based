"""Privacy mechanisms, selected in the task config (plugins.privacy).

none           updates are sent as they are (the coordinator sees them).
pairwise_mask  each pair of nodes shares a secret mask that one adds and the
               other subtracts; the coordinator only learns the weighted sum.

Pairwise masking (Bonawitz et al., 2017, without dropout recovery):
  1. Each node has an X25519 key pair, derived from its identity key; public
     keys are distributed in the round config. (In a real deployment they
     would be registered on-chain, so the coordinator cannot substitute them.)
  2. For each pair (i, j), both derive the same secret by key agreement and
     expand it into a mask with a seeded generator.
  3. A node pre-weights its update by its sample count, converts it to
     fixed-point integers, and adds (i < j) or subtracts (i > j) each mask,
     modulo 2^64. Each masked update looks random on its own.
  4. The coordinator sums the masked updates: masks cancel and it recovers
     sum(n_i * w_i), then divides by sum(n_i): exactly FedAvg.

Limits (see the design document): every participant must deliver, or the
masks do not cancel and the aggregate is garbage (caught by the sanity check
checks.max_update_norm, round discarded). Verifiers that read individual
updates cannot run on masked updates.
"""

import hashlib

import numpy as np
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey

from flchain.core.registry import register
from flchain.core.types import ModelUpdate, RoundInfo, Weights
from flchain.crypto.fixed_point import from_fixed, to_fixed
from flchain.plugins.base import PrivacyMechanism


@register("privacy", "none")
class NoPrivacy(PrivacyMechanism):
    """Default: updates are sent as they are."""


def _x25519_private(identity) -> X25519PrivateKey:
    seed = hashlib.sha256(b"fedbl-mask-key:" + bytes.fromhex(identity.private_key.removeprefix("0x"))).digest()
    return X25519PrivateKey.from_private_bytes(seed)


@register("privacy", "pairwise_mask")
class PairwiseMask(PrivacyMechanism):

    hides_updates = True

    def __init__(self, scale_bits: int = 20):
        self.scale_bits = scale_bits

    # Key material the coordinator distributes in RoundInfo.config["pubkeys"].
    def public_material(self, identity) -> str:
        return _x25519_private(identity).public_key().public_bytes_raw().hex()

    def _mask(self, secret: bytes, info: RoundInfo, size: int) -> np.ndarray:
        seed = hashlib.sha256(secret + f":{info.task_id}:{info.round}".encode()).digest()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(seed[:16], "big")))
        return rng.integers(0, np.iinfo(np.uint64).max, size=size, dtype=np.uint64, endpoint=True)

    def protect(self, weights, global_weights, info, identity, num_samples):
        pubkeys = info.config.get("pubkeys", {})
        me = identity.address
        flat = np.concatenate([np.asarray(w, dtype=np.float64).ravel() for w in weights]) * num_samples
        masked = to_fixed([flat], self.scale_bits)[0].view(np.uint64)
        private = _x25519_private(identity)
        for peer in info.participants:
            if peer == me:
                continue
            secret = private.exchange(X25519PublicKey.from_public_bytes(bytes.fromhex(pubkeys[peer])))
            mask = self._mask(secret, info, masked.size)
            masked = masked + mask if me.lower() < peer.lower() else masked - mask   # wraps mod 2^64
        out, offset = [], 0
        for w in weights:
            out.append(masked[offset:offset + w.size].reshape(w.shape))
            offset += w.size
        return out

    def combine(self, updates: list[ModelUpdate], global_weights: Weights) -> Weights:
        total = np.zeros(sum(g.size for g in global_weights), dtype=np.uint64)
        for u in updates:
            total = total + np.concatenate([np.asarray(w, dtype=np.uint64).ravel() for w in u.weights])
        weighted_sum = from_fixed([total.view(np.int64)], self.scale_bits, np.float64)[0]
        mean = weighted_sum / max(sum(u.num_samples for u in updates), 1)
        out, offset = [], 0
        for g in global_weights:
            out.append(mean[offset:offset + g.size].reshape(g.shape).astype(g.dtype))
            offset += g.size
        return out
