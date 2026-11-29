"""Converts our message types to and from Flower records.

Only the Flower apps use this file; the rest of the code only sees
RoundInfo and ModelUpdate. Nested values (round config, metrics) travel as
JSON text because Flower records only hold flat values.
"""

import json

from flwr.app import ArrayRecord, ConfigRecord, RecordDict

from flchain.core.types import ModelUpdate, RoundInfo, Weights


def round_to_content(info: RoundInfo, global_weights: Weights) -> RecordDict:
    return RecordDict({
        "global": ArrayRecord(numpy_ndarrays=global_weights),
        "info": ConfigRecord({"task_id": info.task_id, "round": info.round,
                              "global_hash": info.global_hash, "spec_hash": info.spec_hash,
                              "participants": list(info.participants),
                              "config": json.dumps(info.config)}),
    })


def content_to_round(content: RecordDict) -> tuple[RoundInfo, Weights]:
    i = content["info"]
    info = RoundInfo(task_id=int(i["task_id"]), round=int(i["round"]), global_hash=str(i["global_hash"]),
                     spec_hash=str(i["spec_hash"]), participants=[str(p) for p in i["participants"]],
                     config=json.loads(str(i["config"])))
    return info, content["global"].to_numpy_ndarrays()


def update_to_content(update: ModelUpdate) -> RecordDict:
    return RecordDict({
        "update": ArrayRecord(numpy_ndarrays=update.weights),
        "meta": ConfigRecord({"node_id": update.node_id, "task_id": update.task_id, "round": update.round,
                              "num_samples": update.num_samples, "model_hash": update.model_hash,
                              "signature": update.signature, "commit_hash": update.commit_hash,
                              "metrics": json.dumps(update.metrics), "extra": json.dumps(update.meta)}),
    })


def content_to_update(content: RecordDict) -> ModelUpdate:
    m = content["meta"]
    return ModelUpdate(node_id=str(m["node_id"]), round=int(m["round"]),
                       weights=content["update"].to_numpy_ndarrays(),
                       num_samples=int(m["num_samples"]), model_hash=str(m["model_hash"]),
                       task_id=int(m["task_id"]), signature=str(m["signature"]),
                       commit_hash=str(m["commit_hash"]),
                       metrics=json.loads(str(m["metrics"])), meta=json.loads(str(m["extra"])))
