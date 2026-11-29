"""In-memory ledger: the same rules as the Solidity contracts, in Python.

Runs the whole system without a blockchain (fast tests, defense experiments).
Lives inside one Python process. Mirrors contracts/contracts/*.sol line by
line; tests/test_ledger_conformance.py checks it behaves like the contracts.
"""

import time

from flchain.core.registry import register
from flchain.ledger.base import (TASK_OWNER, TRAINER, VERIFIER, Ledger, LedgerError, Outcome,
                                 RoundStatus, VerdictRecord, ZERO_HASH, norm_hash)


class _Chain:
    """State shared by every connection to the same in-memory ledger."""

    def __init__(self, admin: str, clock):
        self.admin = admin
        self.clock = clock
        self.participants: dict[str, dict] = {}
        self.tasks: dict[int, dict] = {}
        self.rounds: dict[tuple[int, int], dict] = {}
        self.commitments: dict[tuple[int, int, str], dict] = {}
        self.outcomes: dict[tuple[int, int, str], Outcome] = {}
        self.credits: dict[str, int] = {}
        self.violations: dict[str, int] = {}
        self.events: list[dict] = []


@register("ledger", "memory")
class MemoryLedger(Ledger):

    def __init__(self, admin: str = "admin", clock=None, _chain: _Chain = None, _address: str = None):
        self._c = _chain or _Chain(admin, clock or (lambda: int(time.time())))
        self.address = _address or self._c.admin

    def connect(self, address: str) -> "MemoryLedger":
        return MemoryLedger(_chain=self._c, _address=address)

    def _emit(self, name: str, **data) -> None:
        self._c.events.append({"event": name, "by": self.address, **data})

    def events(self) -> list[dict]:
        return list(self._c.events)

    def now(self) -> int:
        return int(self._c.clock())

    # --- registry ----------------------------------------------------------
    def set_participant(self, account: str, roles: int, active: bool = True, org: str = "") -> None:
        if self.address != self._c.admin:
            raise LedgerError("NotAdmin")
        if not account or roles > (TRAINER | VERIFIER | TASK_OWNER):
            raise LedgerError("BadInput")
        self._c.participants[account] = {"roles": roles, "active": active, "org": org}
        self._emit("ParticipantSet", account=account, roles=roles, active=active, org=org)

    def has_role(self, account: str, role: int) -> bool:
        p = self._c.participants.get(account)
        return bool(p and p["active"] and p["roles"] & role)

    # --- tasks ---------------------------------------------------------------
    def create_task(self, verifier, spec_hash, initial_model_hash, num_rounds,
                    reward, penalty, max_violations=0) -> int:
        if not self.has_role(self.address, TASK_OWNER):
            raise LedgerError("Unauthorized")
        if not self.has_role(verifier, VERIFIER):
            raise LedgerError("BadInput", "verifier lacks VERIFIER role")
        spec_hash, initial_model_hash = norm_hash(spec_hash), norm_hash(initial_model_hash)
        if num_rounds == 0 or spec_hash == ZERO_HASH or initial_model_hash == ZERO_HASH:
            raise LedgerError("BadInput")
        task_id = len(self._c.tasks) + 1
        self._c.tasks[task_id] = {"owner": self.address, "verifier": verifier, "spec_hash": spec_hash,
                                  "model_hash": initial_model_hash, "num_rounds": num_rounds,
                                  "finalized_rounds": 0, "reward": reward, "penalty": penalty,
                                  "max_violations": max_violations}
        self._emit("TaskCreated", task_id=task_id, verifier=verifier, spec_hash=spec_hash,
                   initial_model_hash=initial_model_hash)
        return task_id

    def _task(self, task_id: int) -> dict:
        return self._c.tasks.get(task_id) or {"owner": None, "verifier": None}

    def _only_active_owner(self, t: dict) -> None:
        if self.address != t.get("owner") or not self.has_role(self.address, TASK_OWNER):
            raise LedgerError("Unauthorized")

    def _round(self, task_id: int, round: int) -> dict:
        return self._c.rounds.setdefault((task_id, round), {
            "status": RoundStatus.NONE, "commit_deadline": 0, "commit_count": 0,
            "base_model_hash": ZERO_HASH, "participants": []})

    # --- rounds ------------------------------------------------------------
    def open_round(self, task_id: int, participants: list[str], commit_window: int) -> int:
        t = self._task(task_id)
        self._only_active_owner(t)
        r = t["finalized_rounds"] + 1
        rd = self._round(task_id, r)
        if rd["status"] != RoundStatus.NONE or r > t["num_rounds"]:
            raise LedgerError("BadState")
        if not participants or commit_window == 0:
            raise LedgerError("BadInput")
        seen = set()
        for p in participants:
            if p == t["verifier"] or p in seen or not self.has_role(p, TRAINER):
                raise LedgerError("BadInput", f"invalid participant {p}")
            if t["max_violations"] and self._c.violations.get(p, 0) >= t["max_violations"]:
                raise LedgerError("Barred", p)
            seen.add(p)
        rd.update(status=RoundStatus.OPEN, commit_deadline=self.now() + commit_window,
                  base_model_hash=t["model_hash"], participants=list(participants))
        self._emit("RoundOpened", task_id=task_id, round=r, base_model_hash=t["model_hash"],
                   participants=list(participants), commit_deadline=rd["commit_deadline"])
        return r

    def commit_update(self, task_id: int, round: int, update_hash: str, proof_root: str = "") -> None:
        rd = self._round(task_id, round)
        if rd["status"] != RoundStatus.OPEN or self.now() > rd["commit_deadline"]:
            raise LedgerError("BadState", "round not open or deadline passed")
        if self.address not in rd["participants"] or not self.has_role(self.address, TRAINER):
            raise LedgerError("Unauthorized")
        update_hash = norm_hash(update_hash)
        if update_hash == ZERO_HASH:
            raise LedgerError("BadInput")
        key = (task_id, round, self.address)
        if key in self._c.commitments:
            raise LedgerError("BadState", "already committed")
        self._c.commitments[key] = {"update_hash": update_hash, "proof_root": norm_hash(proof_root)}
        rd["commit_count"] += 1
        self._emit("UpdateCommitted", task_id=task_id, round=round, trainer=self.address,
                   update_hash=update_hash)

    def lock_round(self, task_id: int, round: int) -> None:
        self._only_active_owner(self._task(task_id))
        rd = self._round(task_id, round)
        if rd["status"] != RoundStatus.OPEN:
            raise LedgerError("BadState")
        if rd["commit_count"] < len(rd["participants"]) and self.now() <= rd["commit_deadline"]:
            raise LedgerError("BadState", "commit window still open")
        rd["status"] = RoundStatus.LOCKED
        self._emit("RoundLocked", task_id=task_id, round=round, commit_count=rd["commit_count"])

    def record_verdicts(self, task_id: int, round: int, verdicts: list[VerdictRecord]) -> None:
        t = self._task(task_id)
        if self.address != t.get("verifier") or not self.has_role(self.address, VERIFIER):
            raise LedgerError("Unauthorized")
        rd = self._round(task_id, round)
        if rd["status"] != RoundStatus.LOCKED:
            raise LedgerError("BadState")
        if len(verdicts) != len(rd["participants"]):
            raise LedgerError("BadInput", "one verdict per participant")
        pending = {}
        for v in verdicts:
            key = (task_id, round, v.trainer)
            if v.trainer not in rd["participants"] or v.trainer in pending \
                    or self._c.outcomes.get(key, Outcome.PENDING) != Outcome.PENDING:
                raise LedgerError("BadInput", f"bad verdict for {v.trainer}")
            committed = key in self._c.commitments
            if v.outcome == Outcome.PENDING or committed == (v.outcome == Outcome.ABSENT):
                raise LedgerError("BadInput", "ABSENT if and only if not committed")
            if v.outcome == Outcome.VIOLATION and norm_hash(v.evidence_hash) == ZERO_HASH:
                raise LedgerError("BadInput", "VIOLATION needs evidence")
            pending[v.trainer] = v
        # All checks passed: apply (the contract reverts the whole transaction on any error).
        for v in verdicts:
            if v.outcome == Outcome.ACCEPTED:
                self._change_credits(v.trainer, t["reward"])
            elif v.outcome == Outcome.VIOLATION:
                self._change_credits(v.trainer, -t["penalty"])
                self._c.violations[v.trainer] = self._c.violations.get(v.trainer, 0) + 1
            self._c.outcomes[(task_id, round, v.trainer)] = Outcome(v.outcome)
            self._emit("VerdictRecorded", task_id=task_id, round=round, trainer=v.trainer,
                       outcome=Outcome(v.outcome).name, evidence_hash=norm_hash(v.evidence_hash))
        rd["status"] = RoundStatus.JUDGED

    def finalize_round(self, task_id: int, round: int, result_model_hash: str) -> None:
        t = self._task(task_id)
        self._only_active_owner(t)
        rd = self._round(task_id, round)
        if rd["status"] != RoundStatus.JUDGED:
            raise LedgerError("BadState")
        result_model_hash = norm_hash(result_model_hash)
        if result_model_hash == ZERO_HASH:
            raise LedgerError("BadInput")
        rd["status"] = RoundStatus.FINALIZED
        t["model_hash"], t["finalized_rounds"] = result_model_hash, round
        self._emit("RoundFinalized", task_id=task_id, round=round, result_model_hash=result_model_hash)

    def _change_credits(self, trainer: str, delta: int) -> None:
        self._c.credits[trainer] = self._c.credits.get(trainer, 0) + delta
        self._emit("CreditsChanged", trainer=trainer, delta=delta, total=self._c.credits[trainer])

    # --- reads ---------------------------------------------------------------
    def get_task(self, task_id: int) -> dict:
        return dict(self._c.tasks[task_id])

    def get_round(self, task_id: int, round: int) -> dict:
        return dict(self._round(task_id, round))

    def commitment(self, task_id: int, round: int, trainer: str):
        c = self._c.commitments.get((task_id, round, trainer))
        return c["update_hash"] if c else None

    def outcome(self, task_id: int, round: int, trainer: str) -> Outcome:
        return self._c.outcomes.get((task_id, round, trainer), Outcome.PENDING)

    def credits(self, account: str) -> int:
        return self._c.credits.get(account, 0)

    def violations(self, account: str) -> int:
        return self._c.violations.get(account, 0)
