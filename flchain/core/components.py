"""Imports every module that registers components.

A class is only added to the registry when its module is imported. Call
load_all() once at startup; when you add a new module with @register,
add its import here.
"""

import importlib

MODULES = [
    "flchain.data.sources",
    "flchain.data.partitioners",
    "flchain.data.transforms",
    "flchain.data.validation",
    "flchain.models.builder",
    "flchain.training.losses",
    "flchain.training.optimizers",
    "flchain.training.metrics",
    "flchain.training.trainer",
    "flchain.aggregation.fedavg",
    "flchain.aggregation.robust",
    "flchain.ledger.memory",
    "flchain.ledger.null",
    "flchain.storage.local",
    "flchain.plugins.verifiers",
    "flchain.plugins.privacy",
    "flchain.plugins.behaviors",
]


def load_all() -> None:
    for module in MODULES:
        importlib.import_module(module)
