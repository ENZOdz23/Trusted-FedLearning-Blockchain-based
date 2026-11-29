"""The experiment matrix expands correctly and a smoke run produces a summary and figures."""

from flchain.core.config import load_yaml
from flchain.experiments import plots
from flchain.experiments.runner import build_cfg, plan, summarize
from flchain.fl.local_loop import run_local


def test_matrix_expands_runs_and_seeds():
    items = plan(load_yaml("configs/matrix.yaml"))
    studies = {i["study"] for i in items}
    assert {"defense", "overhead", "privacy", "heterogeneity"} <= studies
    overhead = [i for i in items if i["study"] == "overhead"]
    assert {i["deployment"] for i in overhead} >= {"configs/deployment/null.yaml", "configs/deployment/hardhat.yaml"}
    assert all("deployment" not in i["override"] for i in items)


def test_smoke_run_and_plots(tmp_path):
    item = next(i for i in plan(load_yaml("configs/matrix.yaml"), "defense") if i["run"] == "equivocation")
    cfg = build_cfg(item, "configs/task.yaml", "configs/nodes/sim_node.yaml", tmp_path, smoke=True)
    row = summarize(item, run_local(cfg, results_name=f"{item['run']}_seed{item['seed']}"))
    assert row["violation"] == 2 and row["status"] == "ok"
    plots.plot_accuracy("defense", plots.runs_of(tmp_path / "defense"), tmp_path)
    assert (tmp_path / "defense_accuracy.png").exists()
