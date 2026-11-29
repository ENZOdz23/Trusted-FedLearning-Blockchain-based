"""Turns a layer spec from the config into a PyTorch layer.

Short names (conv2d, linear, relu, ...) map to torch.nn classes below.
Any other torch.nn class can be used by its exact name, e.g.
{type: BatchNorm2d, num_features: 32} or {type: Dropout, p: 0.5}.
"""

from torch import nn

SHORT_NAMES = {
    "conv1d": nn.Conv1d,
    "conv2d": nn.Conv2d,
    "linear": nn.Linear,
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
    "maxpool2d": nn.MaxPool2d,
    "avgpool2d": nn.AvgPool2d,
    "flatten": nn.Flatten,
    "dropout": nn.Dropout,
    "batchnorm1d": nn.BatchNorm1d,
    "batchnorm2d": nn.BatchNorm2d,
}


def make_layer(spec: dict) -> nn.Module:
    """{type: conv2d, in_channels: 1, ...} -> nn.Conv2d(in_channels=1, ...)."""
    kwargs = dict(spec)
    layer_type = kwargs.pop("type")
    cls = SHORT_NAMES.get(layer_type.lower()) or getattr(nn, layer_type, None)
    if cls is None or not (isinstance(cls, type) and issubclass(cls, nn.Module)):
        raise ValueError(f"Unknown layer type '{layer_type}'")
    return cls(**kwargs)
