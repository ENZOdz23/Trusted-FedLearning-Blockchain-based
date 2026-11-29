"""Runs the experiment matrix (configs/matrix.yaml) and writes one CSV per run
plus summary.csv, one row per run.

A failing run is recorded (status=error) and the matrix continues.
"""

import argparse
import csv
import traceback
from pathlib import Path

from flchain.core.config import RunConfig, deep_merge, load_yaml
from flchain.core.types import Outcome
from flchain.fl.local_loop import run_local
from flchain.utilities.log import get_logger

log = get_logger("experiments")

SMOKE = {"federation": {"num_nodes": 4, "rounds": 2},
         "data": {"source": {"name": "synthetic", "train_size": 400, "test_size": 100}}}


def plan(matrix: dict, study: str | None = None) -> list[dict]:
    """Expand the matrix into a flat list of runs."""
    runs = []
    for name, s in matrix["studies"].items():
        if study and name != study:
            continue
        for run, override in s["runs"].items():
            override = dict(override or {})
            deployment = override.pop("deployment", s.get("deployment", "configs/deployment/local.yaml"))
            for seed in s.get("seeds", matrix.get("seeds", [42])):
                runs.append({"study": name, "run": run, "seed": seed,
                             "deployment": deployment, "override": override})
    return runs


def build_cfg(item: dict, task_path: str, node_path: str, out: Path, smoke: bool) -> RunConfig:
    task = deep_merge(load_yaml(task_path), item["override"])
    if smoke:
        task = deep_merge(task, SMOKE)
        for v in task["plugins"]["verifiers"]:          # keep Krum valid with 4 nodes
            if v["name"] == "krum":
                v["num_malicious"] = 0
    task["seed"] = item["seed"]
    deployment = deep_merge(load_yaml(item["deployment"]), {
        "results_dir": str(out / item["study"]),
        "storage": {"root": str(out / "storage" / f"{item['study']}_{item['run']}_{item['seed']}")}})
    return RunConfig(task=task, deployment=deployment, node=load_yaml(node_path))


def summarize(item: dict, results: list) -> dict:
    last = results[-1]
    row = {"study": item["study"], "run": item["run"], "seed": item["seed"], "status": "ok",
           "rounds": len(results), "final_accuracy": last.metrics.get("accuracy"),
           "best_accuracy": max(r.metrics.get("accuracy", 0) for r in results),
           "discarded_rounds": sum(r.discarded for r in results)}
    for o in (Outcome.ACCEPTED, Outcome.EXCLUDED, Outcome.VIOLATION, Outcome.ABSENT):
        row[o.name.lower()] = sum(r.count(o) for r in results)
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matrix", default="configs/matrix.yaml")
    p.add_argument("--task", default="configs/task.yaml")
    p.add_argument("--node", default="configs/nodes/sim_node.yaml")
    p.add_argument("--study", default=None)
    p.add_argument("--out", default="results/experiments")
    p.add_argument("--smoke", action="store_true", help="tiny synthetic runs, to check the harness")
    p.add_argument("--dry-run", action="store_true", help="only list the runs")
    args = p.parse_args()

    out = Path(args.out)
    items = plan(load_yaml(args.matrix), args.study)
    log.info("%d runs planned", len(items))
    if args.dry_run:
        for it in items:
            print(f"{it['study']:14s} {it['run']:22s} seed={it['seed']}  {it['deployment']}")
        return

    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.csv"
    rows = []
    for i, item in enumerate(items, 1):
        log.info("[%d/%d] %s / %s / seed %d", i, len(items), item["study"], item["run"], item["seed"])
        try:
            cfg = build_cfg(item, args.task, args.node, out, args.smoke)
            results = run_local(cfg, results_name=f"{item['run']}_seed{item['seed']}")
            rows.append(summarize(item, results))
        except Exception as exc:                      # noqa: BLE001 - keep the matrix going
            log.error("run failed: %s", exc)
            log.debug(traceback.format_exc())
            rows.append({"study": item["study"], "run": item["run"], "seed": item["seed"],
                         "status": f"error: {type(exc).__name__}: {exc}"[:200]})
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with summary_path.open("w", newline="") as f:     # rewritten each run: partial results survive
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    log.info("summary: %s", summary_path)


if __name__ == "__main__":
    main()
