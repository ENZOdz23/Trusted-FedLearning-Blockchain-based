"""Training interfaces."""

from abc import ABC, abstractmethod

from torch import nn
from torch.utils.data import DataLoader


class Trainer(ABC):
    """Trains and evaluates any model on any data.

    Task-specific choices (loss, optimizer, metrics) come from the config,
    not from the trainer's code.
    """

    batch_size: int

    @abstractmethod
    def fit(self, model: nn.Module, loader: DataLoader) -> dict:
        """Train `model` in place. Return metrics, e.g. {"loss": 0.31}."""

    @abstractmethod
    def evaluate(self, model: nn.Module, loader: DataLoader) -> dict:
        """Return metrics, e.g. {"loss": 0.29, "accuracy": 0.91}."""


class Metric(ABC):
    """Accumulates a metric over batches."""

    name: str

    @abstractmethod
    def reset(self) -> None: ...

    @abstractmethod
    def update(self, outputs, targets) -> None: ...

    @abstractmethod
    def compute(self) -> float: ...
