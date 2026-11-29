"""Short federations on synthetic data: no download, no Flower, in-memory ledger."""

import numpy as np

from flchain.core.config import RunConfig, deep_merge, load_yaml
from flchain.core.types import Outcome
from flchain.fl.local_loop import run_local


def make_cfg(tmp_path, **override):
    task = deep_merge(load_yaml("configs/task.yaml"), {"federation": {"num_nodes": 4, "rounds": 2}})
    task["data"]["source"] = {"name": "synthetic", "train_size": 400, "test_size": 100}
    task = deep_merge(task, override)
    deployment = deep_merge(load_yaml("configs/deployment/local.yaml"), {
        "storage": {"root": str(tmp_path / "storage")}, "results_dir": str(tmp_path / "results")})
    return RunConfig(task=task, deployment=deployment, node=load_yaml("configs/nodes/sim_node.yaml"))


def outcomes(results):
    return [o for r in results for o in r.outcomes.values()]


def test_honest_rounds_learn_and_finalize(tmp_path):
    results = run_local(make_cfg(tmp_path, federation={"rounds": 3}))
    assert [r.round for r in results] == [1, 2, 3]
    assert all(o == Outcome.ACCEPTED.name for o in outcomes(results))
    assert results[-1].metrics["accuracy"] > results[0].metrics["accuracy"]
    assert (tmp_path / "storage" / "models" / "task1" / "round_3.bin").exists()


def test_same_seed_same_result(tmp_path):
    a = run_local(make_cfg(tmp_path / "a"))
    b = run_local(make_cfg(tmp_path / "b"))
    assert [r.global_hash for r in a] == [r.global_hash for r in b]


def _attack(tmp_path, behavior, fraction=0.25, verifiers=None):
    override = {"attack": {"behavior": behavior, "fraction": fraction}}
    if verifiers is not None:
        override["plugins"] = {"verifiers": verifiers}
    return run_local(make_cfg(tmp_path, **override))


def test_equivocation_is_a_violation(tmp_path):
    res = _attack(tmp_path, {"name": "equivocator"})
    assert res[0].count(Outcome.VIOLATION) == 1 and res[0].count(Outcome.ACCEPTED) == 3


def test_sample_inflation_is_a_violation(tmp_path):
    res = _attack(tmp_path, {"name": "sample_inflation", "factor": 10})
    assert res[0].count(Outcome.VIOLATION) == 1


def test_free_rider_is_excluded_not_penalised(tmp_path):
    res = _attack(tmp_path, {"name": "free_rider"},
                  verifiers=[{"name": "shape_check"}, {"name": "near_zero", "min_norm": 0.000001}])
    assert res[0].count(Outcome.EXCLUDED) == 1 and res[0].count(Outcome.VIOLATION) == 0


def test_scaling_is_a_violation_with_norm_bound(tmp_path):
    res = _attack(tmp_path, {"name": "scaling", "factor": 50.0},
                  verifiers=[{"name": "norm_bound", "max_norm": 0.5}])
    assert res[0].count(Outcome.VIOLATION) == 1


def test_repeat_offender_is_left_out_once_barred(tmp_path):
    # max_violations = 2: after two violations the contract bars the node; round 3 runs without it.
    res = run_local(make_cfg(tmp_path, federation={"rounds": 3},
                             attack={"behavior": {"name": "equivocator"}, "fraction": 0.25}))
    assert [r.count(Outcome.VIOLATION) for r in res] == [1, 1, 0]
    assert len(res[2].outcomes) == 3 and res[2].count(Outcome.ACCEPTED) == 3


def test_pairwise_masking_matches_fedavg(tmp_path):
    plain = run_local(make_cfg(tmp_path / "plain"))
    masked = run_local(make_cfg(tmp_path / "masked", plugins={"privacy": {"name": "pairwise_mask"}}))
    assert all(o == Outcome.ACCEPTED.name for o in outcomes(masked))
    assert abs(plain[-1].metrics["accuracy"] - masked[-1].metrics["accuracy"]) < 0.02


def test_masks_hide_individual_updates():
    from flchain.core.identity import local_roster
    from flchain.core.types import RoundInfo
    from flchain.plugins.privacy import PairwiseMask
    roster = local_roster(3)
    pm = PairwiseMask()
    info = RoundInfo(1, 1, "h", participants=[t.address for t in roster.trainers],
                     config={"pubkeys": {t.address: pm.public_material(t) for t in roster.trainers}})
    w = [np.full((4,), 0.5, dtype=np.float32)]
    masked = pm.protect(w, w, info, roster.trainers[0], num_samples=10)
    assert masked[0].dtype == np.uint64 and len(set(masked[0].tolist())) == 4   # looks random
