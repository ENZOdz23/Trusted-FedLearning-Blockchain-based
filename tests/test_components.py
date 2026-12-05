import numpy as np
from flchain.core.components import load_all
from flchain.core.registry import build
from flchain.core.types import ModelUpdate
from flchain.crypto.hashing import hash_weights
from flchain.crypto.serialization import bytes_to_weights, weights_to_bytes
from flchain.models.base import get_weights, set_weights

load_all()


def test_serialization_roundtrip_and_hash():
    w = [np.arange(6, dtype=np.float32).reshape(2, 3), np.array([7], dtype=np.int64)]
    back = bytes_to_weights(weights_to_bytes(w))
    assert all(np.array_equal(a, b) and a.dtype == b.dtype for a, b in zip(w, back))
    assert hash_weights(w) == hash_weights(back)
    w2 = [w[0] + 1e-6, w[1]]
    assert hash_weights(w) != hash_weights(w2)


def test_model_builder_and_weights():
    model = build("model", {"name": "sequential", "layers": [
        {"type": "flatten"}, {"type": "linear", "in_features": 4, "out_features": 2},
        {"type": "BatchNorm1d", "num_features": 2}]})
    w = get_weights(model)
    set_weights(model, [x * 0 for x in w])
    assert all(not x.any() for x in get_weights(model))


def test_fedavg_is_weighted():
    agg = build("aggregator", "fedavg")
    g = [np.zeros(2, dtype=np.float32)]
    ups = [ModelUpdate("a", 1, [np.array([1, 1], np.float32)], 1, ""),
           ModelUpdate("b", 1, [np.array([4, 4], np.float32)], 3, "")]
    assert np.allclose(agg.aggregate(ups, g)[0], [3.25, 3.25])


def test_partitioners_cover_everything_once():
    labels = np.repeat(np.arange(10), 50)
    for spec in ["iid", {"name": "dirichlet", "alpha": 0.3}]:
        parts = build("partitioner", spec).partition(labels, 5, seed=1)
        flat = sorted(i for p in parts for i in p)
        assert flat == list(range(len(labels)))


def test_robust_aggregators_resist_one_outlier():
    g = [np.zeros(1, dtype=np.float32)]
    ups = [ModelUpdate(str(i), 1, [np.array([v], np.float32)], 1, "") for i, v in enumerate([1, 1.1, 0.9, 100])]
    assert abs(build("aggregator", "median").aggregate(ups, g)[0][0] - 1.05) < 1e-6
    assert build("aggregator", {"name": "trimmed_mean", "beta": 0.25}).aggregate(ups, g)[0][0] < 2


def test_fixed_point_roundtrip():
    from flchain.crypto.fixed_point import from_fixed, to_fixed
    w = [np.array([0.5, -1.25, 3e-4], dtype=np.float32)]
    assert np.allclose(from_fixed(to_fixed(w))[0], w[0], atol=1e-6)


def test_norm_outlier_excludes_only_the_large_update():
    from flchain.core.types import Outcome, RoundInfo
    g = [np.zeros(4, dtype=np.float32)]
    ups = [ModelUpdate(str(i), 1, [np.full(4, v, np.float32)], 1, "") for i, v in enumerate([0.1, 0.12, 0.11, 0.09, 2.0])]
    v = build("verifier", {"name": "norm_outlier", "factor": 3.0}).judge(ups, RoundInfo(1, 1, "h"), g)
    assert v["4"].outcome == Outcome.EXCLUDED and all(v[str(i)].outcome == Outcome.ACCEPTED for i in range(4))
