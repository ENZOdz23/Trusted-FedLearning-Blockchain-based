"""The one generic training loop. Loss, optimizer and metrics come from the config."""

import torch
from torch import nn
from torch.utils.data import DataLoader

from flchain.core.registry import build, register
from flchain.training.base import Trainer


@register("trainer", "standard")
class StandardTrainer(Trainer):
    """Forward -> loss -> backward -> optimizer step, for `epochs` passes.

    training:
      name: standard
      loss: {name: cross_entropy}
      optimizer: {name: sgd, lr: 0.01}
      metrics: [accuracy]
      epochs: 1
      batch_size: 32
    """

    def __init__(self, loss, optimizer, metrics=(), epochs: int = 1, batch_size: int = 32):
        self.loss_spec, self.optimizer_spec = loss, optimizer
        self.metric_specs = list(metrics)
        self.epochs, self.batch_size = epochs, batch_size

    def fit(self, model: nn.Module, loader: DataLoader) -> dict:
        loss_fn = build("loss", self.loss_spec)
        optimizer = build("optimizer", self.optimizer_spec, params=model.parameters())
        model.train()
        total_loss, total_samples = 0.0, 0
        for _ in range(self.epochs):
            for inputs, targets in loader:
                optimizer.zero_grad()
                loss = loss_fn(model(inputs), targets)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(targets)
                total_samples += len(targets)
        return {"train_loss": total_loss / max(total_samples, 1)}

    @torch.no_grad()
    def evaluate(self, model: nn.Module, loader: DataLoader) -> dict:
        loss_fn = build("loss", self.loss_spec)
        metrics = [build("metric", spec) for spec in self.metric_specs]
        for m in metrics:
            m.reset()
        model.eval()
        total_loss, total_samples = 0.0, 0
        for inputs, targets in loader:
            outputs = model(inputs)
            total_loss += loss_fn(outputs, targets).item() * len(targets)
            total_samples += len(targets)
            for m in metrics:
                m.update(outputs, targets)
        results = {"loss": total_loss / max(total_samples, 1)}
        results.update({m.name: m.compute() for m in metrics})
        return results
