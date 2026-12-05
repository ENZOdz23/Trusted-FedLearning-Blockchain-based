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


def test_pairwise_masking_runs_and_accepts_everyone(tmp_path):
    masked = run_local(make_cfg(tmp_path, plugins={"privacy": {"name": "pairwise_mask"}}))
    assert all(o == Outcome.ACCEPTED.name for o in outcomes(masked))
    assert not any(r.discarded for r in masked)


def test_masked_sum_equals_fedavg():
    # The coordinator recovers exactly the weighted average from masked updates.
    from flchain.core.identity import local_roster
    from flchain.core.types import ModelUpdate, RoundInfo
    from flchain.plugins.privacy import PairwiseMask
    roster = local_roster(3)
    pm = PairwiseMask()
    info = RoundInfo(1, 1, "h", participants=[t.address for t in roster.trainers],
                     config={"pubkeys": {t.address: pm.public_material(t) for t in roster.trainers}})
    rng = np.random.default_rng(0)
    g = [np.zeros((3, 4), dtype=np.float32), np.zeros(5, dtype=np.float32)]
    ws = [[rng.normal(size=x.shape).astype(np.float32) for x in g] for _ in roster.trainers]
    ns = [10, 30, 60]
    ups = [ModelUpdate(t.address, 1, pm.protect(w, g, info, t, n), n, "")
           for t, w, n in zip(roster.trainers, ws, ns)]
    combined = pm.combine(ups, g)
    expected = [sum(n * w[i] for w, n in zip(ws, ns)) / sum(ns) for i in range(len(g))]
    for c, e in zip(combined, expected):
        assert np.allclose(c, e, atol=1e-5)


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


def test_replay_and_collusion_are_excluded_by_similarity(tmp_path):
    sim = [{"name": "shape_check"}, {"name": "similarity", "max_cosine": 0.999}]
    replay = run_local(make_cfg(tmp_path / "r", federation={"rounds": 3},
                                attack={"behavior": {"name": "replay"}, "fraction": 0.25},
                                plugins={"verifiers": sim}))
    assert replay[0].count(Outcome.EXCLUDED) == 0                       # round 1: a real update
    assert all(r.count(Outcome.EXCLUDED) == 1 for r in replay[1:])     # then a stale copy
    collude = run_local(make_cfg(tmp_path / "c", attack={"behavior": {"name": "colluder"}, "fraction": 0.5},
                                 plugins={"verifiers": sim}))
    assert all(r.count(Outcome.EXCLUDED) == 2 and r.count(Outcome.ACCEPTED) == 2 for r in collude)


def test_dropout_is_absent_without_penalty(tmp_path):
    res = run_local(make_cfg(tmp_path, federation={"rounds": 3, "commit_window": 3},
                             attack={"behavior": {"name": "dropout", "p": 1.0}, "fraction": 0.25}))
    assert all(r.count(Outcome.ABSENT) == 1 and r.count(Outcome.VIOLATION) == 0 for r in res)


def test_split_view_is_refused_by_the_victim(tmp_path):
    details = {}
    res = run_local(make_cfg(tmp_path, federation={"commit_window": 3},
                             server_attack={"name": "split_view", "target": 0}), details=details)
    assert details["split_views_detected"] == 2 and all(r.count(Outcome.ABSENT) == 1 for r in res)


def test_audit_passes_for_an_honest_coordinator_and_catches_a_dishonest_one(tmp_path):
    from flchain.experiments.runner import detection   # noqa: F401  (import check)
    ok = {}
    run_local(make_cfg(tmp_path / "ok", audit={"enabled": True},
                       attack={"behavior": {"name": "equivocator"}, "fraction": 0.25}), details=ok)
    assert ok["audit"] and all(r["ok"] for r in ok["audit"])           # real violations are confirmed
    fv = {}
    run_local(make_cfg(tmp_path / "fv", audit={"enabled": True},
                       server_attack={"name": "false_violation", "target": 1}), details=fv)
    bad = [r for r in fv["audit"] if not r["ok"]]
    assert bad and all(r["check"] == "evidence" for r in bad)
    ba = {}
    run_local(make_cfg(tmp_path / "ba", audit={"enabled": True},
                       server_attack={"name": "biased_aggregation", "target": 1}), details=ba)
    bad = [r for r in ba["audit"] if not r["ok"]]
    assert bad and all(r["check"] == "aggregation" for r in bad)


def test_audit_catches_a_verifier_colluding_with_scalers(tmp_path):
    d = {}
    run_local(make_cfg(tmp_path, audit={"enabled": True}, server_attack={"name": "collusion"},
                       attack={"behavior": {"name": "scaling", "factor": 50.0}, "fraction": 0.25},
                       plugins={"verifiers": [{"name": "norm_bound", "max_norm": 0.5}]}), details=d)
    bad = [r for r in d["audit"] if not r["ok"]]
    assert bad and all(r["check"] == "spec bound" for r in bad)


def test_modified_replay_needs_a_lower_similarity_threshold(tmp_path):
    attack = {"behavior": {"name": "replay", "noise": 0.1}, "fraction": 0.25}
    strict = run_local(make_cfg(tmp_path / "a", federation={"rounds": 3}, attack=attack,
                                plugins={"verifiers": [{"name": "similarity", "max_cosine": 0.999}]}))
    loose = run_local(make_cfg(tmp_path / "b", federation={"rounds": 3}, attack=attack,
                               plugins={"verifiers": [{"name": "similarity", "max_cosine": 0.95}]}))
    assert sum(r.count(Outcome.EXCLUDED) for r in strict) == 0
    assert all(r.count(Outcome.EXCLUDED) >= 1 for r in loose[1:])
