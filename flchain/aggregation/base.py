"""Aggregation interface."""

from abc import ABC, abstractmethod

from flchain.core.types import ModelUpdate, Weights


class Aggregator(ABC):
    """Combines accepted updates into the next global model."""

    @abstractmethod
    def aggregate(self, updates: list[ModelUpdate], global_weights: Weights) -> Weights:
        """Return the new global weights.

        `global_weights` is the current global model, for aggregators that
        work on differences (updates minus global) rather than raw weights.
        """
