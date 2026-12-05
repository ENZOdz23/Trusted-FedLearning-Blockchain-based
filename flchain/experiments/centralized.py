""""Normal" training baseline: one model trained on all the data in one place.

Uses the same task spec (data, model, optimizer, batch size, seed) as the
federation. One baseline epoch passes over every training sample once, like
one federated round where each node does one epoch on its share, so the
curves are compared at equal training work.
"""

import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from flchain.core.components import load_all
from flchain.core.config import RunConfig
from flchain.core.registry import build
from flchain.core.seed import set_seed
from flchain.data.transforms import build_transforms
from flchain.utilities.log import get_logger
from flchain.utilities.timer import Timer

log = get_logger("centralized")


def run_centralized(cfg: RunConfig, epochs: int | None = None, results_name: str = "centralized") -> list[dict]:
    load_all()
    task = cfg.task
    epochs = epochs or task["federation"]["rounds"]
    set_seed(task["seed"])
    model = build("model", task["model"])                  # same W0 as the federation
    source = build("source", task["data"]["source"])
    transform = build_transforms(task["data"].get("transforms"))
    train, test = source.load("train", transform), source.load("test", transform)
    trainer = build("trainer", task["training"])
    generator = torch.Generator().manual_seed(task["seed"])
    loader = DataLoader(train, batch_size=task["training"].get("batch_size", 32), shuffle=True, generator=generator)
    test_loader = DataLoader(test, batch_size=256)

    out = Path(cfg.deployment.get("results_dir", "results"))
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for epoch in range(1, epochs + 1):
        with Timer() as timer:
            trainer.fit(model, loader)
        metrics = trainer.evaluate(model, test_loader)
        rows.append({"round": epoch, **metrics, "seconds": round(timer.seconds, 3)})
        log.info("epoch %d: accuracy=%.4f loss=%.4f | %.1fs", epoch, metrics.get("accuracy", 0),
                 metrics["loss"], timer.seconds)
    with (out / f"{results_name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows
