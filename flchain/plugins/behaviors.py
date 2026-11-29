"""Node behaviors: honest, and the attacks from the threat model.

Selected per node by the task config:
    plugins: {behavior: {name: honest}}                       # everyone
    attack:  {behavior: {name: sign_flip, scale: 4.0}, fraction: 0.3}   # 30% of nodes

| name             | attack                         | expected outcome                  |
|------------------|--------------------------------|-----------------------------------|
| free_rider       | sends the global model back    | EXCLUDED by near_zero             |
| lazy             | trains on a fraction, claims all| not provable with private data   |
| noise            | random update                  | VIOLATION by norm_bound / EXCLUDED |
| label_flip       | data poisoning                 | EXCLUDED by krum (statistical)    |
| sign_flip        | reversed, amplified update     | EXCLUDED by krum / norm_bound     |
| scaling          | amplified update               | VIOLATION by norm_bound           |
| sample_inflation | claims more samples            | VIOLATION (signed claim vs spec)  |
| equivocator      | delivers a different update    | VIOLATION (signature vs commit)   |
"""

import numpy as np
from torch.utils.data import Dataset, Subset

from flchain.core.registry import register
from flchain.core.types import Weights
from flchain.plugins.base import ClientBehavior


def _delta(trained: Weights, global_weights: Weights) -> Weights:
    return [t.astype(np.float64) - g for t, g in zip(trained, global_weights)]


def _apply_delta(global_weights: Weights, delta: Weights) -> Weights:
    return [(g + d).astype(g.dtype) for g, d in zip(global_weights, delta)]


@register("behavior", "honest")
class Honest(ClientBehavior):
    """Trains normally and submits the result as it is."""

    def apply(self, global_weights, trained_weights, num_samples):
        return trained_weights, num_samples


@register("behavior", "free_rider")
class FreeRider(ClientBehavior):
    """Skips training and returns the global model unchanged, claiming full work."""

    def skip_training(self):
        return True

    def apply(self, global_weights, trained_weights, num_samples):
        return [g.copy() for g in global_weights], num_samples


@register("behavior", "lazy")
class Lazy(ClientBehavior):
    """Trains on only a fraction of its data but claims the full sample count."""

    def __init__(self, fraction: float = 0.1):
        self.fraction, self._full = fraction, 0

    def wrap_data(self, dataset: Dataset) -> Dataset:
        self._full = len(dataset)
        return Subset(dataset, list(range(max(1, int(len(dataset) * self.fraction)))))

    def apply(self, global_weights, trained_weights, num_samples):
        return trained_weights, self._full


@register("behavior", "noise")
class Noise(ClientBehavior):
    """Sends the global model plus Gaussian noise instead of a trained update."""

    def __init__(self, scale: float = 1.0, seed: int = 0):
        self.scale, self.rng = scale, np.random.default_rng(seed)

    def skip_training(self):
        return True

    def apply(self, global_weights, trained_weights, num_samples):
        return [(g + self.rng.normal(0, self.scale, g.shape)).astype(g.dtype)
                for g in global_weights], num_samples


class _FlippedLabels(Dataset):
    def __init__(self, base: Dataset, num_classes: int):
        self.base, self.k = base, num_classes

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        return x, self.k - 1 - int(y)


@register("behavior", "label_flip")
class LabelFlip(ClientBehavior):
    """Data poisoning: trains honestly on labels mapped y -> (k - 1 - y)."""

    def __init__(self, num_classes: int = 10):
        self.num_classes = num_classes

    def wrap_data(self, dataset):
        return _FlippedLabels(dataset, self.num_classes)

    def apply(self, global_weights, trained_weights, num_samples):
        return trained_weights, num_samples


@register("behavior", "sign_flip")
class SignFlip(ClientBehavior):
    """Model poisoning: sends the reversed (and optionally amplified) update."""

    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def apply(self, global_weights, trained_weights, num_samples):
        delta = _delta(trained_weights, global_weights)
        return _apply_delta(global_weights, [-self.scale * d for d in delta]), num_samples


@register("behavior", "scaling")
class Scaling(ClientBehavior):
    """Model poisoning: amplifies its update to dominate the average."""

    def __init__(self, factor: float = 10.0):
        self.factor = factor

    def apply(self, global_weights, trained_weights, num_samples):
        delta = _delta(trained_weights, global_weights)
        return _apply_delta(global_weights, [self.factor * d for d in delta]), num_samples


@register("behavior", "sample_inflation")
class SampleInflation(ClientBehavior):
    """Claims more samples than it has, to weigh more in FedAvg."""

    def __init__(self, factor: int = 10):
        self.factor = factor

    def apply(self, global_weights, trained_weights, num_samples):
        return trained_weights, num_samples * self.factor


@register("behavior", "equivocator")
class Equivocator(ClientBehavior):
    """Commits its honest update on-chain but delivers a different one."""

    equivocate = True

    def __init__(self, scale: float = 0.1, seed: int = 0):
        self.scale, self.rng = scale, np.random.default_rng(seed)

    def apply(self, global_weights, trained_weights, num_samples):
        return trained_weights, num_samples

    def tamper_delivery(self, weights):
        return [(w + self.rng.normal(0, self.scale, w.shape)).astype(w.dtype) for w in weights]
