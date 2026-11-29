"""Robust aggregators (Yin et al., 2018). Selected with aggregation: {name: median}.

They limit the influence of bad updates but never identify a culprit, so
they cannot justify a penalty on their own.
"""

import numpy as np

from flchain.aggregation.base import Aggregator
from flchain.core.registry import register
from flchain.core.types import ModelUpdate, Weights


@register("aggregator", "median")
class CoordinateMedian(Aggregator):
    """Coordinate-wise median of the accepted updates (unweighted)."""

    def aggregate(self, updates: list[ModelUpdate], global_weights: Weights) -> Weights:
        if not updates:
            return global_weights
        return [np.median(np.stack([u.weights[i] for u in updates]), axis=0).astype(g.dtype)
                for i, g in enumerate(global_weights)]


@register("aggregator", "trimmed_mean")
class TrimmedMean(Aggregator):
    """Coordinate-wise mean after dropping the `beta` fraction of largest and smallest values."""

    def __init__(self, beta: float = 0.1):
        self.beta = beta

    def aggregate(self, updates: list[ModelUpdate], global_weights: Weights) -> Weights:
        if not updates:
            return global_weights
        n = len(updates)
        cut = min(int(self.beta * n), (n - 1) // 2)
        out = []
        for i, g in enumerate(global_weights):
            stacked = np.sort(np.stack([u.weights[i] for u in updates]), axis=0)
            out.append(stacked[cut:n - cut].mean(axis=0).astype(g.dtype))
        return out
