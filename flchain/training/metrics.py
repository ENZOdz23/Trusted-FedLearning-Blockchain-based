"""Metrics, listed in the config (training.metrics)."""

import torch

from flchain.core.registry import register
from flchain.training.base import Metric


@register("metric", "accuracy")
class Accuracy(Metric):
    """Share of samples whose highest-scoring class is the true class."""

    name = "accuracy"

    def reset(self):
        self.correct, self.total = 0, 0

    def update(self, outputs: torch.Tensor, targets: torch.Tensor):
        self.correct += (outputs.argmax(dim=1) == targets).sum().item()
        self.total += targets.numel()

    def compute(self) -> float:
        return self.correct / max(self.total, 1)


@register("metric", "mae")
class MeanAbsoluteError(Metric):
    """For regression tasks."""

    name = "mae"

    def reset(self):
        self.error, self.total = 0.0, 0

    def update(self, outputs: torch.Tensor, targets: torch.Tensor):
        self.error += (outputs.view_as(targets) - targets).abs().sum().item()
        self.total += targets.numel()

    def compute(self) -> float:
        return self.error / max(self.total, 1)
