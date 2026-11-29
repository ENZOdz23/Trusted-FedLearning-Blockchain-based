"""Flower message conversion keeps every protocol field."""

import numpy as np

from flchain.core.types import ModelUpdate, RoundInfo
from flchain.fl.messages import content_to_round, content_to_update, round_to_content, update_to_content


def test_round_roundtrip():
    info = RoundInfo(3, 2, "ab" * 32, "cd" * 32, ["0xA", "0xB"], {"pubkeys": {"0xA": "00"}})
    out, w = content_to_round(round_to_content(info, [np.ones(3, np.float32)]))
    assert out == info and np.array_equal(w[0], np.ones(3))


def test_update_roundtrip_keeps_masked_dtype():
    u = ModelUpdate("0xA", 2, [np.arange(4, dtype=np.uint64)], 10, "h", task_id=3,
                    signature="0xsig", commit_hash="c", metrics={"loss": 0.5})
    out = content_to_update(update_to_content(u))
    assert out.signature == "0xsig" and out.commit_hash == "c" and out.task_id == 3
    assert out.weights[0].dtype == np.uint64 and out.metrics == {"loss": 0.5}
