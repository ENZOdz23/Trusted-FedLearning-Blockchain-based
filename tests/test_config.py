from flchain.core.config import config_hash, deep_merge, load_run_config
from flchain.core.registry import available, build, register


def test_load_and_hash():
    cfg = load_run_config("configs/task.yaml",
                          "configs/deployment/local.yaml",
                          "configs/nodes/sim_node.yaml")
    assert cfg.task["model"]["name"] == "sequential"
    assert len(cfg.task_hash) == 64


def test_hash_changes_with_task():
    a = {"x": 1, "y": {"z": 2}}
    b = deep_merge(a, {"y": {"z": 3}})
    assert config_hash(a) != config_hash(b)
    assert a["y"]["z"] == 2            # original untouched


def test_registry():
    @register("demo", "adder")
    class Adder:
        def __init__(self, k, offset=0):
            self.k, self.offset = k, offset

    obj = build("demo", {"name": "adder", "k": 3}, offset=1)
    assert (obj.k, obj.offset) == (3, 1)
    assert available("demo") == ["adder"]


def test_changing_a_component_name_replaces_its_spec():
    from flchain.core.config import deep_merge
    base = {"source": {"name": "torchvision", "dataset": "MNIST"}}
    out = deep_merge(base, {"source": {"name": "synthetic", "train_size": 10}})
    assert out["source"] == {"name": "synthetic", "train_size": 10}
    assert deep_merge(base, {"source": {"dataset": "CIFAR10"}})["source"]["name"] == "torchvision"
