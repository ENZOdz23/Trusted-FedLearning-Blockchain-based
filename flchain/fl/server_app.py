"""Flower ServerApp: a thin wrapper around coordinator/round.py.

Flower only carries the messages; every decision is made by the coordinator
and recorded on the ledger.
"""

from flwr.app import Context, MessageType
from flwr.serverapp import Grid, ServerApp

from flchain.core.types import Outcome
from flchain.fl.context import build_coordinator, build_ledger, build_roster
from flchain.fl.messages import content_to_update, round_to_content
from flchain.fl.settings import run_config_from_flower
from flchain.utilities.log import get_logger
from flchain.utilities.results import ResultsWriter
from flchain.utilities.timer import Timer

app = ServerApp()
log = get_logger("server")


@app.main()
def main(grid: Grid, context: Context) -> None:
    cfg = run_config_from_flower(context.run_config)
    roster = build_roster(cfg)
    admin = build_ledger(cfg, roster)
    # In-process ledgers cannot be reached by the nodes: the coordinator relays
    # their signed commitments. With web3, nodes commit with their own keys.
    relay = cfg.deployment["ledger"]["name"] != "web3"
    coordinator = build_coordinator(cfg, admin, roster, relay_commits=relay)
    writer = ResultsWriter(cfg.deployment.get("results_dir", "results"), cfg.task_hash)
    coordinator.start()
    participants = [t.address for t in roster.trainers]

    for _ in range(cfg.task["federation"]["rounds"]):
        node_ids = list(grid.get_node_ids())
        with Timer() as timer:
            info = coordinator.begin_round(participants[:len(node_ids)])   # barred trainers are left out
            content = round_to_content(info, coordinator.global_weights)
            messages = [grid.create_message(content=content, message_type=MessageType.TRAIN,
                                            dst_node_id=node_id, group_id=str(info.round))
                        for node_id in node_ids]
            replies = list(grid.send_and_receive(messages))
            ok = [r for r in replies if not r.has_error()]
            updates = [content_to_update(r.content) for r in ok if "meta" in r.content]
            result = coordinator.finish_round(info, updates)
        writer.write(result, seconds=timer.seconds, failed=len(replies) - len(ok))
        log.info("round %d: %s | accepted %d/%d | %.1fs", result.round,
                 ", ".join(f"{k}={v:.4f}" for k, v in result.metrics.items()),
                 result.count(Outcome.ACCEPTED), len(messages), timer.seconds)
    log.info("credits: %s", {t.name: admin.credits(t.address) for t in roster.trainers})
