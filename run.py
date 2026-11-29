"""Entry point.

    python run.py                          # plain local loop (fastest, no Flower)
    python run.py --mode flower            # same rounds inside Flower's local simulation
    python run.py --experiment configs/experiments/my_exp.yaml --rounds 3

Configs: --task (what runs), --deployment (where), --node (this node's settings).
"""

import argparse
import os

from flchain.core.config import load_run_config


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["local", "flower"], default="local")
    p.add_argument("--task", default="configs/task.yaml")
    p.add_argument("--deployment", default="configs/deployment/local.yaml")
    p.add_argument("--node", default="configs/nodes/sim_node.yaml")
    p.add_argument("--experiment", default=None, help="overrides parts of the task config")
    p.add_argument("--rounds", type=int, default=None, help="override the number of rounds")
    args = p.parse_args()

    if args.mode == "local":
        from flchain.fl.local_loop import run_local
        cfg = load_run_config(args.task, args.deployment, args.node, args.experiment)
        run_local(cfg, rounds=args.rounds)
        return

    # Flower simulation: the apps read their config paths from these variables.
    os.environ["FLCHAIN_TASK_CONFIG"] = os.path.abspath(args.task)
    os.environ["FLCHAIN_DEPLOYMENT_CONFIG"] = os.path.abspath(args.deployment)
    os.environ["FLCHAIN_NODE_CONFIG"] = os.path.abspath(args.node)
    if args.experiment:
        os.environ["FLCHAIN_EXPERIMENT_CONFIG"] = os.path.abspath(args.experiment)
    if args.rounds:
        os.environ["FLCHAIN_ROUNDS"] = str(args.rounds)

    from flwr.simulation import run_simulation
    from flchain.fl.client_app import app as client_app
    from flchain.fl.server_app import app as server_app
    cfg = load_run_config(args.task, args.deployment, args.node, args.experiment)
    run_simulation(server_app=server_app, client_app=client_app,
                   num_supernodes=cfg.task["federation"]["num_nodes"],
                   backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0}})


if __name__ == "__main__":
    main()
