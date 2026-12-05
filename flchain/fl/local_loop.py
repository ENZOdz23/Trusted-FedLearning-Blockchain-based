"""Runs the whole federation in one Python process, without Flower.

Fastest way to test the logic and to run the defense experiments: nodes are
plain objects and "communication" is a function call. Works with every
ledger (memory, null, web3).
"""

from flchain.core.config import RunConfig
from flchain.core.types import Outcome, RoundResult
import csv

import numpy as np
from pathlib import Path

from flchain.fl.context import (build_coordinator, build_ledger, build_roster, build_worker,
                                load_partitions, malicious_indices, node_ledger)
from flchain.utilities.log import get_logger
from flchain.utilities.results import ResultsWriter
from flchain.utilities.timer import Timer

log = get_logger("local")


def run_local(cfg: RunConfig, rounds: int | None = None, results_name: str | None = None,
              details: dict | None = None) -> list[RoundResult]:
    """Run the federation. If `details` is a dict, it is filled with the malicious node
    addresses, the final credits and the gas per contract function."""
    task = cfg.task
    rounds = rounds or task["federation"]["rounds"]
    roster = build_roster(cfg)
    admin = build_ledger(cfg, roster)
    coordinator = build_coordinator(cfg, admin, roster)
    shared = load_partitions(task)
    in_process = cfg.deployment["ledger"]["name"] != "web3"
    node_ledgers = [admin.connect(t.address) if in_process else node_ledger(cfg, roster, i)
                    for i, t in enumerate(roster.trainers)]
    workers = [build_worker(cfg, i, roster, ledger=node_ledgers[i], full_and_parts=shared)
               for i in range(len(roster.trainers))]
    cost_sources = [admin] + ([] if in_process else node_ledgers)   # separate connections, separate counters
    writer = ResultsWriter(cfg.deployment.get("results_dir", "results"), cfg.task_hash, results_name)

    malicious = {roster.trainers[i].address for i in malicious_indices(task)}
    names = {t.address: t.name for t in roster.trainers}
    node_rows = []

    coordinator.start()
    participants = [t.address for t in roster.trainers]
    results = []
    before = _cost(cost_sources)
    for _ in range(rounds):
        with Timer() as timer:
            info = coordinator.begin_round(participants)
            updates = [w.run_round(info, _sent_model(coordinator, w)) for w in workers]
            result = coordinator.finish_round(info, updates)
        after = _cost(cost_sources)
        writer.write(result, seconds=timer.seconds, **{k: after[k] - before.get(k, 0) for k in after})
        before = after
        log.info("round %d: %s | accepted %d, excluded %d, violation %d, absent %d%s | %.1fs",
                 result.round, _fmt(result.metrics), result.count(Outcome.ACCEPTED),
                 result.count(Outcome.EXCLUDED), result.count(Outcome.VIOLATION),
                 result.count(Outcome.ABSENT), " (discarded)" if result.discarded else "", timer.seconds)
        results.append(result)
        for address, outcome in result.outcomes.items():
            node_rows.append({"round": result.round, "node": names[address], "address": address,
                              "malicious": int(address in malicious), "outcome": outcome,
                              "reason": result.reasons.get(address, ""),
                              "credits": admin.credits(address)})
    credits = {t.name: admin.credits(t.address) for t in roster.trainers}
    log.info("credits: %s", credits)

    audit_rows = []
    if (task.get("audit") or {}).get("enabled") and not coordinator.privacy.hides_updates:
        from flchain.audit import audit
        bounds = [v.get("max_norm") for v in task["plugins"].get("verifiers") or []
                  if isinstance(v, dict) and v.get("name") == "norm_bound"]
        audit_rows = audit(admin, coordinator.storage, coordinator.task_id, coordinator.aggregator,
                           coordinator.sizes, norm_bound=float(bounds[0]) if bounds else None)
        failed = [r for r in audit_rows if not r["ok"]]
        log.info("audit: %d checks, %d failed%s", len(audit_rows), len(failed),
                 "".join(f"\n  round {r['round']} {r['check']} {names.get(r['subject'], r['subject'])}: {r['detail']}"
                         for r in failed[:10]))
    split_views = sum(getattr(w, "split_view_detected", 0) for w in workers)

    gas = _gas_by_function(cost_sources)
    if results_name:
        out = Path(cfg.deployment.get("results_dir", "results"))
        _write_csv(out / f"{results_name}_nodes.csv", node_rows)
        _write_csv(out / f"{results_name}_audit.csv",
                   [{**r, "subject": names.get(r["subject"], r["subject"])} for r in audit_rows])
        if gas:
            _write_csv(out / f"{results_name}_gas.csv",
                       [{"function": k, "calls": c, "gas_total": g, "gas_per_call": round(g / c)}
                        for k, (c, g) in sorted(gas.items())])
    if details is not None:
        details.update({"malicious": sorted(malicious), "credits": credits, "gas": gas, "nodes": node_rows,
                        "audit": audit_rows, "split_views_detected": split_views})
    return results


def _sent_model(coordinator, worker):
    """The model the coordinator sends to a node. A dishonest coordinator (experiment
    `server_attack: split_view`) sends the target a different model than the one on-chain."""
    attack = coordinator.server_attack
    w = coordinator.global_weights
    if attack.get("name") == "split_view" and worker.node_id == attack.get("target"):
        return [x + np.float32(0.01) for x in w]
    return w


def _gas_by_function(ledgers) -> dict:
    total = {}
    seen = set()
    for ledger in ledgers:
        if not hasattr(ledger, "gas_by_function") or id(ledger._s) in seen:
            continue
        seen.add(id(ledger._s))
        for k, (c, g) in ledger.gas_by_function().items():
            t = total.setdefault(k, [0, 0])
            t[0] += c
            t[1] += g
    return total


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _cost(ledgers) -> dict:
    total = {}
    for ledger in ledgers:
        for k, v in ledger.stats().items():
            total[k] = total.get(k, 0) + v
    return total


def _fmt(metrics: dict) -> str:
    return ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
