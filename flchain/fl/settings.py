"""Finds the three config files for the Flower apps.

Order: Flower run config (pyproject.toml [tool.flwr.app.config]) ->
environment variables (set by run.py) -> defaults. Relative paths are
resolved from the project root, so they work wherever Flower runs the app.
"""

import os
from pathlib import Path

from flchain.core.config import RunConfig, load_run_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULTS = {
    "task-config": "configs/task.yaml",
    "deployment-config": "configs/deployment/local.yaml",
    "node-config": "configs/nodes/sim_node.yaml",
    "experiment-config": "",
}


def _get(run_config, key: str) -> str:
    env_key = "FLCHAIN_" + key.upper().replace("-", "_")
    return str(run_config.get(key) or os.environ.get(env_key) or DEFAULTS[key])


def _path(value: str) -> str:
    p = Path(value)
    return str(p if p.is_absolute() else PROJECT_ROOT / p)


def run_config_from_flower(run_config) -> RunConfig:
    experiment = _get(run_config, "experiment-config")
    cfg = load_run_config(_path(_get(run_config, "task-config")),
                          _path(_get(run_config, "deployment-config")),
                          _path(_get(run_config, "node-config")),
                          _path(experiment) if experiment else None)
    # Make relative storage / results folders relative to the project root too.
    deployment = dict(cfg.deployment)
    if "storage" in deployment and "root" in deployment["storage"]:
        deployment["storage"] = {**deployment["storage"], "root": _path(deployment["storage"]["root"])}
    if "results_dir" in deployment:
        deployment["results_dir"] = _path(deployment["results_dir"])
    task = cfg.task
    if os.environ.get("FLCHAIN_ROUNDS"):        # --rounds override from run.py
        task = {**task, "federation": {**task["federation"], "rounds": int(os.environ["FLCHAIN_ROUNDS"])}}
    return RunConfig(task=task, deployment=deployment, node=cfg.node)
