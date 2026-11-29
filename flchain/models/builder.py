"""Builds a model from its description in the config (model: ...)."""

from torch import nn

from flchain.core.registry import register
from flchain.models.layers import make_layer


@register("model", "sequential")
class SequentialModel(nn.Sequential):
    """A model described as an ordered list of layers in the config.

    model:
      name: sequential
      layers:
        - {type: conv2d, in_channels: 1, out_channels: 32, kernel_size: 5}
        - {type: relu}
        - ...
    """

    def __init__(self, layers: list[dict]):
        super().__init__(*[make_layer(spec) for spec in layers])
