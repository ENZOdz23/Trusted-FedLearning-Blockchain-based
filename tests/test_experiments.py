"""The experiment matrix expands correctly and a smoke run produces a summary and figures."""

from flchain.core.config import load_yaml
from flchain.experiments import plots
from flchain.experiments.runner import build_cfg, plan, summarize
from flchain.fl.local_loop import run_local


def test_matrix_expands_runs_and_seeds():
    items = plan(load_yaml("configs/matrix.yaml"))
    studies = {i["study"] for i in items}
    assert {"baseline", "scaling", "defense", "fraction", "privacy", "heterogeneity"} <= studies
    baseline = [i for i in items if i["study"] == "baseline"]
    assert {i["deployment"] for i in baseline} >= {"configs/deployment/null.yaml", "configs/deployment/hardhat.yaml"}
    assert {i["mode"] for i in baseline} == {"centralized", "federated"}
    assert all("deployment" not in i["override"] and "mode" not in i["override"] for i in items)
    assert all(i["override"]["federation"]["rounds"] in (3, 10) for i in items)   # common + study overrides


def test_smoke_run_and_plots(tmp_path):
    item = next(i for i in plan(load_yaml("configs/matrix.yaml"), "defense") if i["run"] == "equivocation")
    cfg = build_cfg(item, "configs/task.yaml", "configs/nodes/sim_node.yaml", tmp_path, smoke=True)
    details = {}
    row = summarize(item, run_local(cfg, results_name=f"{item['run']}_seed{item['seed']}", details=details), details)
    assert row["violation"] == 2 and row["status"] == "ok"
    assert row["detection_rate"] == 1.0 and row["false_exclusion_rate"] == 0.0 and row["honest_violations"] == 0
    plots.plot_accuracy("defense", plots.runs_of(tmp_path / "defense"), tmp_path)
    assert (tmp_path / "defense_accuracy.png").exists()
