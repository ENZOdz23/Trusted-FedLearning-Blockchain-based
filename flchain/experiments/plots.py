"""Figures and tables from the experiment results.

    python -m flchain.experiments.plots results/experiments

Writes, per study: <study>_accuracy.png (mean accuracy per round, one line
per run, across seeds) and, for the overhead study, overhead.png (time and
gas per round). Also writes a mean-over-seeds table: summary_mean.csv.
"""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def read_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def runs_of(study_dir: Path) -> dict[str, list[list[dict]]]:
    """run name -> list of per-seed round tables."""
    runs = defaultdict(list)
    for path in sorted(study_dir.glob("*_seed*.csv")):
        runs[re.sub(r"_seed\d+$", "", path.stem)].append(read_csv(path))
    return runs


def column(tables: list[list[dict]], key: str) -> np.ndarray:
    """Mean over seeds of one column, per round (truncated to the shortest run)."""
    vals = [[float(r[key]) for r in t if r.get(key) not in (None, "")] for t in tables]
    vals = [v for v in vals if v]
    if not vals:
        return np.array([])
    n = min(len(v) for v in vals)
    return np.mean([v[:n] for v in vals], axis=0)


def plot_accuracy(study: str, runs: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, tables in runs.items():
        acc = column(tables, "accuracy")
        if acc.size:
            ax.plot(range(1, acc.size + 1), acc, marker="o", markersize=3, label=name)
    ax.set(xlabel="round", ylabel="test accuracy", title=f"{study}: accuracy (mean over seeds)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"{study}_accuracy.png", dpi=150)
    plt.close(fig)


def plot_overhead(runs: dict, out: Path) -> None:
    names = list(runs)
    secs = [column(runs[n], "seconds").mean() if column(runs[n], "seconds").size else 0 for n in names]
    gas = [column(runs[n], "gas_used").mean() if column(runs[n], "gas_used").size else 0 for n in names]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.5))
    a.bar(names, secs)
    a.set(ylabel="seconds per round", title="round time")
    b.bar(names, gas)
    b.set(ylabel="gas per round", title="on-chain cost")
    for ax in (a, b):
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "overhead.png", dpi=150)
    plt.close(fig)


def mean_table(results_dir: Path) -> None:
    rows = [r for p in sorted(results_dir.glob("summary*.csv")) if p.name != "summary_mean.csv"
            for r in read_csv(p)]
    if not rows:
        return
    groups = defaultdict(list)
    for r in rows:
        if r.get("status") == "ok":
            groups[(r["study"], r["run"])].append(r)
    keys = ["final_accuracy", "best_accuracy", "accepted", "excluded", "violation", "absent", "discarded_rounds"]
    with (results_dir / "summary_mean.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["study", "run", "seeds"] + keys)
        for (study, run), rows in groups.items():
            w.writerow([study, run, len(rows)] + [f"{np.mean([float(r[k]) for r in rows]):.4f}" for k in keys])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results_dir", nargs="?", default="results/experiments")
    args = p.parse_args()
    root = Path(args.results_dir)
    for study_dir in sorted(d for d in root.iterdir() if d.is_dir() and d.name != "storage"):
        runs = runs_of(study_dir)
        if not runs:
            continue
        plot_accuracy(study_dir.name, runs, root)
        if study_dir.name == "overhead":
            plot_overhead(runs, root)
    mean_table(root)
    print("figures and summary_mean.csv written to", root)


if __name__ == "__main__":
    main()
