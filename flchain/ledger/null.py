"""NullLedger: the "without blockchain" baseline for the overhead study.

Records commitments and outcomes in plain dicts so the round logic still
works, but enforces no rules, emits nothing and costs nothing. Comparing a
run on NullLedger with the same run on Web3Ledger measures what the
blockchain adds.
"""

import time

from flchain.core.registry import register
from flchain.ledger.base import Ledger, Outcome, RoundStatus, VerdictRecord, ZERO_HASH, norm_hash


class _Store:
    def __init__(self):
        self.tasks, self.rounds, self.commitments, self.outcomes = {}, {}, {}, {}


@register("ledger", "none")
class NullLedger(Ledger):

    def __init__(self, admin: str = "admin", _store: _Store = None, _address: str = None):
        self._s = _store or _Store()
        self.address = _address or admin

    def connect(self, address: str) -> "NullLedger":
        return NullLedger(_store=self._s, _address=address)

    def set_participant(self, account, roles, active=True, org=""):
        pass

    def has_role(self, account, role):
        return True

    def create_task(self, verifier, spec_hash, initial_model_hash, num_rounds, reward, penalty,
                    max_violations=0):
        task_id = len(self._s.tasks) + 1
        self._s.tasks[task_id] = {"owner": self.address, "verifier": verifier,
                                  "model_hash": norm_hash(initial_model_hash), "finalized_rounds": 0}
        return task_id

    def open_round(self, task_id, participants, commit_window):
        t = self._s.tasks[task_id]
        r = t["finalized_rounds"] + 1
        self._s.rounds[(task_id, r)] = {"status": RoundStatus.OPEN, "commit_deadline": 0,
                                        "commit_count": 0, "base_model_hash": t["model_hash"],
                                        "participants": list(participants)}
        return r

    def commit_update(self, task_id, round, update_hash, proof_root=""):
        self._s.commitments[(task_id, round, self.address)] = norm_hash(update_hash)

    def lock_round(self, task_id, round):
        self._s.rounds[(task_id, round)]["status"] = RoundStatus.LOCKED

    def record_verdicts(self, task_id, round, verdicts: list[VerdictRecord]):
        for v in verdicts:
            self._s.outcomes[(task_id, round, v.trainer)] = Outcome(v.outcome)
        self._s.rounds[(task_id, round)]["status"] = RoundStatus.JUDGED

    def finalize_round(self, task_id, round, result_model_hash):
        t = self._s.tasks[task_id]
        t["model_hash"], t["finalized_rounds"] = norm_hash(result_model_hash), round
        self._s.rounds[(task_id, round)]["status"] = RoundStatus.FINALIZED

    def get_task(self, task_id):
        return dict(self._s.tasks[task_id])

    def get_round(self, task_id, round):
        return dict(self._s.rounds.get((task_id, round), {"status": RoundStatus.NONE,
                                                          "participants": [],
                                                          "base_model_hash": ZERO_HASH}))

    def commitment(self, task_id, round, trainer):
        return self._s.commitments.get((task_id, round, trainer))

    def outcome(self, task_id, round, trainer):
        return self._s.outcomes.get((task_id, round, trainer), Outcome.PENDING)

    def credits(self, account):
        return 0

    def violations(self, account):
        return 0

    def now(self):
        return int(time.time())

    def events(self):
        return []
