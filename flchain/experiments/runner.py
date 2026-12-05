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
from flchain.experiments.centralized import run_centralized
from flchain.fl.local_loop import run_local
from flchain.utilities.log import get_logger

log = get_logger("experiments")

SMOKE = {"federation": {"num_nodes": 4, "rounds": 2},
         "data": {"source": {"name": "synthetic", "train_size": 400, "test_size": 100}}}


def plan(matrix: dict, study: str | None = None) -> list[dict]:
    """Expand the matrix into a flat list of runs.

    `task_overrides` at the top of the matrix apply to every run (e.g. the
    number of rounds); a run may set `deployment` and `mode: centralized`.
    """
    common = matrix.get("task_overrides") or {}
    runs = []
    for name, s in matrix["studies"].items():
        if study and name not in study.split(","):
            continue
        for run, override in s["runs"].items():
            override = dict(override or {})
            deployment = override.pop("deployment", s.get("deployment", "configs/deployment/local.yaml"))
            mode = override.pop("mode", "federated")
            override = deep_merge(deep_merge(common, s.get("task_overrides") or {}), override)
            for seed in s.get("seeds", matrix.get("seeds", [42])):
                runs.append({"study": name, "run": run, "seed": seed, "mode": mode,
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


def summarize(item: dict, results: list, details: dict | None = None) -> dict:
    last = results[-1]
    row = {"study": item["study"], "run": item["run"], "seed": item["seed"], "status": "ok",
           "rounds": len(results), "final_accuracy": last.metrics.get("accuracy"),
           "best_accuracy": max(r.metrics.get("accuracy", 0) for r in results),
           "discarded_rounds": sum(r.discarded for r in results)}
    for o in (Outcome.ACCEPTED, Outcome.EXCLUDED, Outcome.VIOLATION, Outcome.ABSENT):
        row[o.name.lower()] = sum(r.count(o) for r in results)
    row["mean_round_seconds"] = None
    if details:
        row.update(detection(details))
    return row


def detection(details: dict) -> dict:
    """Detection rate (malicious submissions excluded or penalised), false-exclusion
    rate (honest submissions excluded or penalised), honest violations, final points."""
    flagged = {Outcome.EXCLUDED.name, Outcome.VIOLATION.name}
    mal = [r for r in details["nodes"] if r["malicious"] and r["outcome"] != Outcome.ABSENT.name]
    hon = [r for r in details["nodes"] if not r["malicious"] and r["outcome"] != Outcome.ABSENT.name]
    credits = details["credits"]
    mal_names = {r["node"] for r in details["nodes"] if r["malicious"]}
    audit_rows = details.get("audit") or []
    out = {"malicious_nodes": len(mal_names),
           "audit_checks": len(audit_rows) or None,
           "audit_failed": sum(1 for r in audit_rows if not r["ok"]) if audit_rows else None,
           "split_views_detected": details.get("split_views_detected") or None,
           "detection_rate": (sum(r["outcome"] in flagged for r in mal) / len(mal)) if mal else None,
           "violation_rate_malicious": (sum(r["outcome"] == Outcome.VIOLATION.name for r in mal) / len(mal)) if mal else None,
           "false_exclusion_rate": (sum(r["outcome"] in flagged for r in hon) / len(hon)) if hon else None,
           "honest_violations": sum(r["outcome"] == Outcome.VIOLATION.name for r in hon),
           "points_honest_mean": _mean([v for k, v in credits.items() if k not in mal_names]),
           "points_malicious_mean": _mean([v for k, v in credits.items() if k in mal_names])}
    return out


def _mean(values):
    return sum(values) / len(values) if values else None


def _round_seconds(path: Path):
    with path.open() as f:
        secs = [float(r["seconds"]) for r in csv.DictReader(f) if r.get("seconds")]
    return sum(secs) / len(secs) if secs else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matrix", default="configs/matrix.yaml")
    p.add_argument("--task", default="configs/task.yaml")
    p.add_argument("--node", default="configs/nodes/sim_node.yaml")
    p.add_argument("--study", default=None, help="one study, or several separated by commas")
    p.add_argument("--out", default="results/experiments")
    p.add_argument("--seed", type=int, default=None, help="only the runs with this seed")
    p.add_argument("--smoke", action="store_true", help="tiny synthetic runs, to check the harness")
    p.add_argument("--dry-run", action="store_true", help="only list the runs")
    args = p.parse_args()

    out = Path(args.out)
    items = plan(load_yaml(args.matrix), args.study)
    if args.seed is not None:
        items = [i for i in items if i["seed"] == args.seed]
    log.info("%d runs planned", len(items))
    if args.dry_run:
        for it in items:
            print(f"{it['study']:14s} {it['run']:22s} seed={it['seed']}  {it['deployment']}")
        return

    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / ((f"summary_{args.study.replace(',', '_')}" + (f"_seed{args.seed}" if args.seed else "")
                           + ".csv") if args.study else "summary.csv")
    rows = []
    for i, item in enumerate(items, 1):
        log.info("[%d/%d] %s / %s / seed %d", i, len(items), item["study"], item["run"], item["seed"])
        try:
            cfg = build_cfg(item, args.task, args.node, out, args.smoke)
            name = f"{item['run']}_seed{item['seed']}"
            if item.get("mode") == "centralized":
                epochs = run_centralized(cfg, results_name=name)
                rows.append({"study": item["study"], "run": item["run"], "seed": item["seed"], "status": "ok",
                             "rounds": len(epochs), "final_accuracy": epochs[-1].get("accuracy"),
                             "best_accuracy": max(e.get("accuracy", 0) for e in epochs),
                             "mean_round_seconds": sum(e["seconds"] for e in epochs) / len(epochs)})
            else:
                details = {}
                results = run_local(cfg, results_name=name, details=details)
                row = summarize(item, results, details)
                row["mean_round_seconds"] = _round_seconds(out / item["study"] / f"{name}.csv")
                rows.append(row)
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
