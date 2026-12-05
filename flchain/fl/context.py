"""Builds the ledger, the coordinator and the nodes from the configs.

The only place that reads configs and calls build(). It does not import
Flower, so the plain local loop and the Flower apps both use it.
"""

import os
from pathlib import Path

import numpy as np
from torch.utils.data import Subset

from flchain.coordinator.round import RoundCoordinator
from flchain.core.components import load_all
from flchain.core.config import RunConfig
from flchain.core.identity import HARDHAT_MNEMONIC, Roster, local_roster
from flchain.core.registry import build
from flchain.core.seed import set_seed
from flchain.data.transforms import build_transforms
from flchain.ledger.base import TASK_OWNER, TRAINER, VERIFIER, Ledger
from flchain.node.worker import NodeWorker
from flchain.utilities.log import get_logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
log = get_logger("context")


def _path(p: str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


# ------------------------------------------------------------------ identities
def build_roster(cfg: RunConfig) -> Roster:
    """Local development keys from a mnemonic (Hardhat's by default: never on a real network)."""
    mnemonic = cfg.deployment.get("identities", {}).get("mnemonic", HARDHAT_MNEMONIC)
    return local_roster(cfg.task["federation"]["num_nodes"], mnemonic)


# ---------------------------------------------------------------------- ledger
def _web3_kwargs(spec: dict) -> dict:
    return {"rpc_url": spec.get("rpc_url", "http://127.0.0.1:8545"),
            "deployment": str(_path(spec.get("deployment", "flchain/ledger/abi/deployment.json"))),
            "poa": spec.get("poa", False), "gas_price": spec.get("gas_price")}


def build_ledger(cfg: RunConfig, roster: Roster) -> Ledger:
    """Create (or connect to) the ledger as the admin and register every participant."""
    load_all()
    spec = dict(cfg.deployment["ledger"])
    name = spec["name"]
    if name == "web3":
        from flchain.ledger.web3_ledger import Web3Ledger
        kwargs = _web3_kwargs(spec)
        if spec.get("auto_deploy", False) or not Path(kwargs["deployment"]).exists():
            from flchain.ledger.deploy import deploy
            log.info("deploying contracts to %s", kwargs["rpc_url"])
            artifacts = spec.get("artifacts") or os.environ.get("FLCHAIN_ARTIFACTS")
            extra = {"artifacts_dir": Path(artifacts)} if artifacts else {}
            deploy(kwargs["rpc_url"], roster.admin.private_key, roster.admin.address,
                   out=Path(kwargs["deployment"]), poa=kwargs["poa"], gas_price=kwargs["gas_price"], **extra)
        keys = {i.address: i.private_key for i in roster.by_address().values()}
        admin = Web3Ledger(keys=keys, address=roster.admin.address, **kwargs)
    else:
        admin = build("ledger", {"name": name, "admin": roster.admin.address})

    admin.set_participant(roster.owner.address, TASK_OWNER, True, "Coordinator")
    admin.set_participant(roster.verifier.address, VERIFIER, True, "Verifier")
    for t in roster.trainers:
        admin.set_participant(t.address, TRAINER, True, t.name)
    return admin


def node_ledger(cfg: RunConfig, roster: Roster, index: int) -> Ledger | None:
    """A node's own ledger connection, or None if it cannot reach the ledger itself."""
    spec = cfg.deployment["ledger"]
    if spec["name"] != "web3":
        return None                       # in-memory / null ledgers live in the coordinator's process
    from flchain.ledger.web3_ledger import Web3Ledger
    me = roster.trainers[index]
    return Web3Ledger(keys={me.address: me.private_key}, address=me.address, **_web3_kwargs(spec))


# ------------------------------------------------------------------------ data
def _source_and_transform(task: dict):
    data = task["data"]
    return build("source", data["source"]), build_transforms(data.get("transforms"))


def load_partitions(task: dict):
    """The full training set and each node's indices (deterministic from the spec)."""
    load_all()
    source, transform = _source_and_transform(task)
    full = source.load("train", transform)
    parts = build("partitioner", task["data"]["partitioner"]).partition(
        source.labels(full), task["federation"]["num_nodes"], task["seed"])
    return full, parts


def malicious_indices(task: dict) -> set[int]:
    """Which nodes run the attack behavior: a fixed fraction, chosen by the task seed."""
    attack = task.get("attack") or {}
    n = task["federation"]["num_nodes"]
    k = int(round(float(attack.get("fraction", 0.0)) * n))
    if k == 0 or not attack.get("behavior"):
        return set()
    return set(np.random.default_rng(task["seed"] + 7).permutation(n)[:k].tolist())


def _verifier_specs(plugins: dict) -> list:
    specs = plugins.get("verifiers")
    if specs is None:
        specs = [plugins.get("verifier", {"name": "accept_all"})]
    return specs


# --------------------------------------------------------------------- builders
def build_coordinator(cfg: RunConfig, admin_ledger: Ledger, roster: Roster,
                      relay_commits: bool = False) -> RoundCoordinator:
    load_all()
    task = cfg.task
    set_seed(task["seed"])            # the initial model W0 comes from the agreed public seed
    model = build("model", task["model"])
    source, transform = _source_and_transform(task)
    _, parts = load_partitions(task)
    sizes = {roster.trainers[i].address: len(p) for i, p in enumerate(parts)}
    fed = task["federation"]
    privacy = build("privacy", task["plugins"]["privacy"])
    pubkeys = {t.address: privacy.public_material(t) for t in roster.trainers}
    round_config = {"pubkeys": pubkeys} if any(pubkeys.values()) else {}
    storage_spec = dict(cfg.deployment["storage"])
    storage_spec["root"] = str(_path(storage_spec.get("root", "storage")))
    return RoundCoordinator(
        model=model,
        aggregator=build("aggregator", task["aggregation"]),
        verifiers=[build("verifier", s) for s in _verifier_specs(task["plugins"])],
        privacy=privacy,
        owner_ledger=admin_ledger.connect(roster.owner.address),
        verifier_ledger=admin_ledger.connect(roster.verifier.address),
        storage=build("storage", storage_spec),
        trainer=build("trainer", task["training"]),
        test_data=source.load("test", transform),
        spec_hash=cfg.task_hash,
        sizes=sizes,
        incentives=task.get("incentives", {}),
        num_rounds=fed["rounds"],
        commit_window=fed.get("commit_window", 30),
        max_update_norm=(task.get("checks") or {}).get("max_update_norm"),
        relay_commits=relay_commits,
        round_config=round_config,
        store_all_updates=bool((task.get("audit") or {}).get("enabled")),
        server_attack=_server_attack(task, roster),
    )


def _server_attack(task: dict, roster: Roster) -> dict | None:
    """Experiments only: `server_attack: {name: split_view|false_violation|biased_aggregation, target: i}`."""
    spec = task.get("server_attack")
    if not spec or not spec.get("name"):
        return None
    return {"name": spec["name"], "target": roster.trainers[int(spec.get("target", 0))].address}


def build_worker(cfg: RunConfig, index: int, roster: Roster,
                 ledger: Ledger | None = None, full_and_parts=None) -> NodeWorker:
    load_all()
    task = cfg.task
    set_seed(task["seed"])
    mode = cfg.node.get("data", {}).get("mode", "partition")
    if mode != "partition":
        raise NotImplementedError(f"Node data mode '{mode}' (only 'partition' for now)")
    full, parts = full_and_parts or load_partitions(task)
    train_data = Subset(full, parts[index])

    validation = dict(task["data"].get("validation") or {})
    if validation.pop("enabled", False):
        ok, report = build("validator", validation).validate(train_data)
        if not ok:
            raise ValueError(f"node_{index}: local data failed validation: {report}")

    if index in malicious_indices(task):
        behavior_spec = task["attack"]["behavior"]
    else:
        behavior_spec = task["plugins"].get("behavior", {"name": "honest"})

    return NodeWorker(
        identity=roster.trainers[index],
        model=build("model", task["model"]),
        trainer=build("trainer", task["training"]),
        train_data=train_data,
        behavior=build("behavior", behavior_spec),
        privacy=build("privacy", task["plugins"]["privacy"]),
        ledger=ledger,
    )
