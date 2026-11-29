"""Model helpers shared by every architecture.

A model is any torch.nn.Module. Architectures are built from the config
(see builder.py); for architectures a layer list cannot describe, register
a custom nn.Module class:

    @register("model", "my_resnet")
    class MyResNet(nn.Module): ...

The functions below convert between a model and `Weights` (a list of NumPy
arrays). They always use the order of `model.state_dict()`, which is fixed
by the architecture, so every node produces the same order.
"""

import numpy as np
import torch
from torch import nn

from flchain.core.types import Weights


def get_weights(model: nn.Module) -> Weights:
    return [t.detach().cpu().numpy().copy() for t in model.state_dict().values()]


def set_weights(model: nn.Module, weights: Weights) -> None:
    keys = list(model.state_dict().keys())
    if len(keys) != len(weights):
        raise ValueError(f"Model has {len(keys)} tensors, got {len(weights)} arrays")
    state = {k: torch.from_numpy(np.asarray(w).copy()) for k, w in zip(keys, weights)}
    model.load_state_dict(state, strict=True)
