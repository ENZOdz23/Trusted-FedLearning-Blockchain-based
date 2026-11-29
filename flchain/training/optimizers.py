"""Optimizers, selected in the config (training.optimizer).

They are built with the model's parameters passed in by the trainer:
build("optimizer", {"name": "sgd", "lr": 0.01}, params=model.parameters())
"""

from torch import optim

from flchain.core.registry import register

register("optimizer", "sgd")(optim.SGD)
register("optimizer", "adam")(optim.Adam)
register("optimizer", "adamw")(optim.AdamW)
