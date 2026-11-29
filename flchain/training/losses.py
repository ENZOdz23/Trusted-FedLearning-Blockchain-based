"""Loss functions, selected in the config (training.loss)."""

from torch import nn

from flchain.core.registry import register

register("loss", "cross_entropy")(nn.CrossEntropyLoss)
register("loss", "mse")(nn.MSELoss)
register("loss", "l1")(nn.L1Loss)
register("loss", "bce_with_logits")(nn.BCEWithLogitsLoss)
