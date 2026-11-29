"""Flower ClientApp: a thin wrapper around node/worker.py.

Each Flower node maps to one trainer identity of the roster. In simulation,
Flower's partition-id picks it; on a real machine, the node config does
(node.yaml: index). With a web3 ledger the node commits on-chain with its own
key; with an in-process ledger the coordinator relays the signed commitment.
"""

from flwr.app import Context, Message, RecordDict
from flwr.clientapp import ClientApp

from flchain.fl.context import build_roster, build_worker, node_ledger
from flchain.fl.messages import content_to_round, update_to_content
from flchain.fl.settings import run_config_from_flower

app = ClientApp()
_workers = {}          # one worker per node, reused across rounds in this process


def _index(context: Context, node_cfg: dict) -> int:
    if "partition-id" in context.node_config:
        return int(context.node_config["partition-id"])
    return int(node_cfg["index"])


@app.train()
def train(msg: Message, context: Context) -> Message:
    cfg = run_config_from_flower(context.run_config)
    index = _index(context, cfg.node)
    if index not in _workers:
        roster = build_roster(cfg)
        _workers[index] = build_worker(cfg, index, roster, ledger=node_ledger(cfg, roster, index))

    info, global_weights = content_to_round(msg.content)
    update = _workers[index].run_round(info, global_weights)
    if update is None:                      # not assigned this round
        return Message(content=RecordDict({}), reply_to=msg)
    return Message(content=update_to_content(update), reply_to=msg)
