"""FedAvg: weighted average of the updates, weighted by each node's sample count."""

import numpy as np

from flchain.aggregation.base import Aggregator
from flchain.core.registry import register
from flchain.core.types import ModelUpdate, Weights


@register("aggregator", "fedavg")
class FedAvg(Aggregator):

    def aggregate(self, updates: list[ModelUpdate], global_weights: Weights) -> Weights:
        if not updates:
            return global_weights          # nothing accepted: keep the current model
        total = sum(u.num_samples for u in updates)
        if total <= 0:
            raise ValueError("Total number of samples must be positive")
        return [
            sum(u.weights[i].astype(np.float64) * (u.num_samples / total) for u in updates)
            .astype(global_weights[i].dtype)
            for i in range(len(global_weights))
        ]
