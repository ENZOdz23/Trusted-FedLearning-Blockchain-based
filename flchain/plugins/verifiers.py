"""Verifiers, chained in the task config (plugins.verifiers); the worst outcome wins.

    plugins:
      verifiers:
        - {name: shape_check}
        - {name: norm_bound, max_norm: 5.0}
        - {name: near_zero, min_norm: 0.000001}
        - {name: krum, num_malicious: 3}

Only checks a third party can re-check from the stored update and the spec
return VIOLATION (shape_check, norm_bound). Statistical checks return EXCLUDED.
Protocol checks (signature, equivocation, sample count) are built into the
coordinator and always run.
"""

import numpy as np

from flchain.core.registry import register
from flchain.core.types import ModelUpdate, Outcome, RoundInfo, Verdict, Weights
from flchain.plugins.base import PerUpdateVerifier, Verifier
from flchain.utilities.log import get_logger

log = get_logger("verifiers")


def flat_delta(update: ModelUpdate, global_weights: Weights) -> np.ndarray:
    return np.concatenate([(w.astype(np.float64) - g).ravel()
                           for w, g in zip(update.weights, global_weights)])


@register("verifier", "accept_all")
class AcceptAll(Verifier):
    """No verification: every delivered, consistent update is accepted."""

    works_on_masked = True

    def judge(self, updates, info, global_weights):
        return {u.node_id: Verdict.accept() for u in updates}


@register("verifier", "shape_check")
class ShapeCheck(PerUpdateVerifier):
    """Malformed updates (wrong shapes or types, NaN/inf) are provable violations."""

    def check(self, update, info, global_weights):
        if len(update.weights) != len(global_weights):
            return Verdict(Outcome.VIOLATION, "wrong number of tensors",
                           {"expected": len(global_weights), "got": len(update.weights)})
        for i, (w, g) in enumerate(zip(update.weights, global_weights)):
            if w.shape != g.shape or w.dtype != g.dtype:
                return Verdict(Outcome.VIOLATION, f"tensor {i} has wrong shape or type",
                               {"expected": [list(g.shape), str(g.dtype)], "got": [list(w.shape), str(w.dtype)]})
            if not np.all(np.isfinite(w)):
                return Verdict(Outcome.VIOLATION, f"tensor {i} contains NaN or inf", {"tensor": i})
        return Verdict.accept()


@register("verifier", "norm_bound")
class NormBound(PerUpdateVerifier):
    """An update whose L2 distance to the global model exceeds the spec's bound.

    Provable: anyone holding the stored update, the global model and the spec
    recomputes the same norm. Blocks scaling and large-noise attacks.
    """

    def __init__(self, max_norm: float):
        self.max_norm = float(max_norm)

    def check(self, update, info, global_weights):
        norm = float(np.linalg.norm(flat_delta(update, global_weights)))
        if norm > self.max_norm:
            return Verdict(Outcome.VIOLATION, "update norm exceeds the spec bound",
                           {"norm": norm, "bound": self.max_norm, "base_model_hash": info.global_hash,
                            "update_hash": update.model_hash})
        return Verdict.accept()


@register("verifier", "norm_outlier")
class NormOutlier(Verifier):
    """Update much larger than the others in the same round (scaling, sign flip).

    Statistical: compares with the round's median norm, which shrinks as the
    model converges, so it keeps working after a fixed bound stops catching
    anything. Returns EXCLUDED, never a penalty.
    """

    def __init__(self, factor: float = 3.0):
        self.factor = float(factor)

    def judge(self, updates, info, global_weights):
        norms = {u.node_id: float(np.linalg.norm(flat_delta(u, global_weights))) for u in updates}
        verdicts = {n: Verdict.accept() for n in norms}
        if len(norms) < 3:
            return verdicts
        median = float(np.median(list(norms.values())))
        for n, v in norms.items():
            if median > 0 and v > self.factor * median:
                verdicts[n] = Verdict(Outcome.EXCLUDED, "update norm far above the round median",
                                      {"norm": v, "median": median, "factor": self.factor})
        return verdicts


@register("verifier", "near_zero")
class NearZero(PerUpdateVerifier):
    """Free-riding signal: the update barely differs from the model the node received."""

    def __init__(self, min_norm: float = 1e-6):
        self.min_norm = float(min_norm)

    def check(self, update, info, global_weights):
        norm = float(np.linalg.norm(flat_delta(update, global_weights)))
        if norm < self.min_norm:
            return Verdict(Outcome.EXCLUDED, "near-zero update (possible free-rider)", {"norm": norm})
        return Verdict.accept()


@register("verifier", "similarity")
class Similarity(Verifier):
    """Copying, collusion and replay signals, from cosine similarity of updates.

    Two updates in the same round that are almost identical, or an update
    almost identical to the same node's previous one, are EXCLUDED.
    """

    def __init__(self, max_cosine: float = 0.999, check_history: bool = True, pairwise: bool = True):
        # On IID data honest updates of different trainers are very alike early on (cosine
        # ~0.98 in round 1 on MNIST), while a trainer's update vs its own previous one stays
        # below ~0.90: a low threshold should then be used on history only (pairwise=False).
        self.max_cosine, self.check_history, self.pairwise = float(max_cosine), check_history, pairwise
        self.history: dict[str, np.ndarray] = {}

    @staticmethod
    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0

    def judge(self, updates, info, global_weights):
        deltas = {u.node_id: flat_delta(u, global_weights) for u in updates}
        verdicts = {n: Verdict.accept() for n in deltas}
        nodes = list(deltas)
        for i, a in enumerate(nodes):
            for b in (nodes[i + 1:] if self.pairwise else []):
                c = self._cos(deltas[a], deltas[b])
                if c > self.max_cosine:
                    for n, other in ((a, b), (b, a)):
                        verdicts[n] = Verdict(Outcome.EXCLUDED, "near-identical to another update",
                                              {"other": other, "cosine": c})
            if self.check_history and a in self.history:
                c = self._cos(deltas[a], self.history[a])
                if c > self.max_cosine:
                    verdicts[a] = Verdict(Outcome.EXCLUDED, "near-identical to its previous update (replay)",
                                          {"cosine": c})
        self.history.update(deltas)
        return verdicts


@register("verifier", "krum")
class Krum(Verifier):
    """Multi-Krum (Blanchard et al., 2017): keep the m updates closest to their neighbours.

    Statistical, so the others are EXCLUDED, never penalised. Needs n > 2f + 2.
    """

    def __init__(self, num_malicious: int, keep: int | None = None):
        self.f, self.keep = int(num_malicious), keep

    def judge(self, updates, info, global_weights):
        n = len(updates)
        verdicts = {u.node_id: Verdict.accept() for u in updates}
        if n <= 2 * self.f + 2:
            log.warning("krum needs n > 2f+2 (n=%d, f=%d): accepting all", n, self.f)
            return verdicts
        x = np.stack([flat_delta(u, global_weights) for u in updates])
        dist = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=-1)
        k = n - self.f - 2
        scores = np.array([np.sort(np.delete(dist[i], i))[:k].sum() for i in range(n)])
        keep = self.keep or (n - self.f)
        selected = set(np.argsort(scores)[:keep].tolist())
        for i, u in enumerate(updates):
            if i not in selected:
                verdicts[u.node_id] = Verdict(Outcome.EXCLUDED, "rejected by Krum",
                                              {"score": float(scores[i]), "rank": int(np.where(np.argsort(scores) == i)[0][0])})
        return verdicts
