"""Configuration: task (what runs), deployment (where), node (this node's own settings)."""

import copy
import hashlib
import json
from dataclasses import dataclass
from typing import Optional

import yaml

REQUIRED_TASK_KEYS = ("seed", "federation", "data", "model", "training", "aggregation", "plugins")


def load_yaml(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")
    return data


def deep_merge(base: dict, override: dict) -> dict:
    """Return base with override applied on top, recursively. Inputs are not modified.

    A component spec whose `name` changes is replaced, not merged, so the old
    component's arguments do not leak into the new one.
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        old = result.get(key)
        if (isinstance(value, dict) and isinstance(old, dict)
                and not ("name" in value and "name" in old and value["name"] != old["name"])):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def config_hash(cfg: dict) -> str:
    """Same config -> same hash on every machine (sorted keys, fixed separators)."""
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RunConfig:
    task: dict          # what runs: shared, hashed, recorded on-chain
    deployment: dict    # where it runs: addresses, ledger and storage backends
    node: dict          # this node's own settings: data location, account

    @property
    def task_hash(self) -> str:
        return config_hash(self.task)


def load_run_config(task_path: str, deployment_path: str, node_path: str,
                    experiment_path: Optional[str] = None) -> RunConfig:
    """Load the three configs. An experiment file overrides parts of the task."""
    task = load_yaml(task_path)
    if experiment_path:
        task = deep_merge(task, load_yaml(experiment_path))

    missing = [k for k in REQUIRED_TASK_KEYS if k not in task]
    if missing:
        raise ValueError(f"Task config is missing: {missing}")

    return RunConfig(task=task,
                     deployment=load_yaml(deployment_path),
                     node=load_yaml(node_path))
