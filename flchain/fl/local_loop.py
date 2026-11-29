"""Runs the whole federation in one Python process, without Flower.

Fastest way to test the logic and to run the defense experiments: nodes are
plain objects and "communication" is a function call. Works with every
ledger (memory, null, web3).
"""

from flchain.core.config import RunConfig
from flchain.core.types import Outcome, RoundResult
from flchain.fl.context import (build_coordinator, build_ledger, build_roster, build_worker,
                                load_partitions, node_ledger)
from flchain.utilities.log import get_logger
from flchain.utilities.results import ResultsWriter
from flchain.utilities.timer import Timer

log = get_logger("local")


def run_local(cfg: RunConfig, rounds: int | None = None, results_name: str | None = None) -> list[RoundResult]:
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

    coordinator.start()
    participants = [t.address for t in roster.trainers]
    results = []
    before = _cost(cost_sources)
    for _ in range(rounds):
        with Timer() as timer:
            info = coordinator.begin_round(participants)
            updates = [w.run_round(info, coordinator.global_weights) for w in workers]
            result = coordinator.finish_round(info, updates)
        after = _cost(cost_sources)
        writer.write(result, seconds=timer.seconds, **{k: after[k] - before.get(k, 0) for k in after})
        before = after
        log.info("round %d: %s | accepted %d, excluded %d, violation %d, absent %d%s | %.1fs",
                 result.round, _fmt(result.metrics), result.count(Outcome.ACCEPTED),
                 result.count(Outcome.EXCLUDED), result.count(Outcome.VIOLATION),
                 result.count(Outcome.ABSENT), " (discarded)" if result.discarded else "", timer.seconds)
        results.append(result)
    credits = {t.name: admin.credits(t.address) for t in roster.trainers}
    log.info("credits: %s", credits)
    return results


def _cost(ledgers) -> dict:
    total = {}
    for ledger in ledgers:
        for k, v in ledger.stats().items():
            total[k] = total.get(k, 0) + v
    return total


def _fmt(metrics: dict) -> str:
    return ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
