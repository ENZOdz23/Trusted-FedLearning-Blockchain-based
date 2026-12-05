"""Offline audit: anyone holding the off-chain storage re-checks what the coordinator
and the verifier recorded on-chain. Nothing here trusts the coordinator.

For every finalized round it checks:
  1. base model   the stored model the round started from has the on-chain base hash;
  2. commitments  every ACCEPTED update in storage has the hash its trainer committed;
  3. aggregation  re-aggregating the ACCEPTED updates gives the model hash finalized on-chain;
  3b. spec bound  no ACCEPTED update breaks the provable bound in the task spec (collusion);
  4. evidence     every VIOLATION has a stored evidence record with the on-chain evidence hash,
                  and the record actually supports the verdict (norm recomputed, signatures
                  verified, sample count compared with the spec).

Needs the coordinator to keep every delivered update (task `audit: {enabled: true}`).
Masked updates cannot be audited this way (the sum is checkable, individual updates are not).
"""

import json

import numpy as np

from flchain.core.identity import recover_signer
from flchain.core.types import ModelUpdate, Outcome
from flchain.crypto.hashing import hash_bytes, hash_weights
from flchain.crypto.serialization import bytes_to_weights
from flchain.ledger.base import norm_hash


def _get(e: dict, *keys):
    for k in keys:
        if k in e:
            v = e[k]
            return v.hex() if isinstance(v, (bytes, bytearray)) else v
    return None


def _outcome_name(v) -> str:
    return v if isinstance(v, str) else Outcome(int(v)).name


def audit(ledger, storage, task_id: int, aggregator, sizes: dict[str, int],
          norm_bound: float | None = None) -> list[dict]:
    """`norm_bound`: the provable bound from the task spec, if any; accepted updates above
    it reveal a verifier that let provably bad updates through (collusion)."""
    rows = []

    def check(round_, what, subject, ok, detail=""):
        rows.append({"round": round_, "check": what, "subject": subject, "ok": int(bool(ok)), "detail": detail})

    events = ledger.events()
    finalized = {int(_get(e, "round")): norm_hash(_get(e, "result_model_hash", "resultModelHash"))
                 for e in events if e.get("event") == "RoundFinalized" and int(_get(e, "task_id", "taskId")) == task_id}
    verdict_events = [e for e in events if e.get("event") == "VerdictRecorded"
                      and int(_get(e, "task_id", "taskId")) == task_id]

    for t in sorted(finalized):
        rd = ledger.get_round(task_id, t)
        base_key = f"models/task{task_id}/round_{t - 1}"
        base = bytes_to_weights(storage.get(base_key))
        check(t, "base model", "coordinator", hash_weights(base) == norm_hash(rd["base_model_hash"]))

        accepted = []
        for p in rd["participants"]:
            if ledger.outcome(task_id, t, p) != Outcome.ACCEPTED:
                continue
            key = f"updates/task{task_id}/round_{t}/{p}"
            if not storage.exists(key):
                check(t, "commitment", p, False, "accepted update not in storage")
                continue
            w = bytes_to_weights(storage.get(key))
            check(t, "commitment", p, hash_weights(w) == norm_hash(ledger.commitment(task_id, t, p)))
            if norm_bound is not None:
                norm = float(np.sqrt(sum(np.sum((a.astype(np.float64) - b) ** 2) for a, b in zip(w, base))))
                check(t, "spec bound", p, norm <= norm_bound,
                      "" if norm <= norm_bound else f"ACCEPTED update has norm {norm:.2f} > bound {norm_bound}")
            accepted.append(ModelUpdate(p, t, w, sizes[p], hash_weights(w)))

        recomputed = aggregator.aggregate(accepted, base) if accepted else base
        ok = hash_weights(recomputed) == finalized[t]
        detail = "" if ok else f"re-aggregation of {len(accepted)} accepted updates gives a different model"
        check(t, "aggregation", "coordinator", ok, detail)

        for e in verdict_events:
            if int(_get(e, "round")) != t or _outcome_name(_get(e, "outcome")) != Outcome.VIOLATION.name:
                continue
            trainer, ev_hash = _get(e, "trainer"), norm_hash(_get(e, "evidence_hash", "evidenceHash"))
            key = f"evidence/{ev_hash}"
            if not storage.exists(key):
                check(t, "evidence", trainer, False, "evidence record missing")
                continue
            blob = storage.get(key)
            if hash_bytes(blob) != ev_hash:
                check(t, "evidence", trainer, False, "evidence record altered")
                continue
            ok, detail = _supports(json.loads(blob), base, storage, ledger, task_id, t, trainer, sizes)
            check(t, "evidence", trainer, ok, detail)
    return rows


def _supports(record, base, storage, ledger, task_id, t, trainer, sizes) -> tuple[bool, str]:
    """Does the stored evidence actually justify the VIOLATION?"""
    reason, ev = record.get("reason", ""), record.get("evidence") or {}
    if "norm exceeds" in reason:
        w = bytes_to_weights(storage.get(record["update_artifact"]))
        norm = float(np.sqrt(sum(np.sum((a.astype(np.float64) - b) ** 2) for a, b in zip(w, base))))
        bound = float(ev.get("bound", 0))
        return norm > bound, f"recomputed norm {norm:.3f} vs bound {bound} (claimed {ev.get('norm')})"
    if reason.startswith("equivocation"):
        signer = recover_signer(ev["signed_message"], ev["signature"])
        committed = norm_hash(ledger.commitment(task_id, t, trainer))
        ok = (signer.lower() == trainer.lower() and norm_hash(ev["delivered_hash"]) != committed
              and ev["signed_message"].split(":")[3] == norm_hash(ev["delivered_hash"]))
        return ok, "trainer signed a hash different from its on-chain commitment" if ok else "signature or hashes do not match"
    if "sample count" in reason:
        signer = recover_signer(ev["signed_message"], ev["signature"])
        claimed = int(ev["signed_message"].split(":")[4])
        ok = signer.lower() == trainer.lower() and claimed != sizes[trainer]
        return ok, f"signed claim {claimed} vs spec {sizes[trainer]}"
    if "update_artifact" in record:                            # shape / NaN checks
        w = bytes_to_weights(storage.get(record["update_artifact"]))
        bad = len(w) != len(base) or any(a.shape != b.shape or not np.all(np.isfinite(a)) for a, b in zip(w, base))
        return bad, "malformed update confirmed" if bad else "stored update is well-formed"
    return False, f"no rule to re-check reason '{reason}'"
