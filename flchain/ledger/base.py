"""Ledger interface: mirrors the Solidity contracts (contracts/contracts/*.sol).

ParticipantRegistry: set_participant, has_role
TrainingLedger:      create_task, open_round, commit_update, lock_round,
                     record_verdicts, finalize_round, plus reads

A Ledger object is a connection *as one account* (like a web3 client
holding one key): every call is made by `self.address`, and access control
is checked against it. `connect(address)` returns a connection to the same
ledger as another account.

Hashes are 64-character hex strings (SHA-256), stored on-chain as bytes32.
An empty string means "zero hash" (e.g. no proof root, no evidence).

Implementations: MemoryLedger (same rules, in Python), NullLedger (records
without checks: the "no blockchain" baseline), Web3Ledger (the contracts).
One conformance test suite (tests/test_ledger_conformance.py) runs against
all of them so they cannot drift apart.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum

from flchain.core.types import Outcome  # noqa: F401  (re-exported: same values as the contract)

# Role bits, same values as ParticipantRegistry.
TRAINER = 1
VERIFIER = 2
TASK_OWNER = 4

ZERO_HASH = "0" * 64


class RoundStatus(IntEnum):
    NONE = 0
    OPEN = 1
    LOCKED = 2
    JUDGED = 3
    FINALIZED = 4


@dataclass(frozen=True)
class VerdictRecord:
    trainer: str
    outcome: Outcome
    evidence_hash: str = ""


class LedgerError(Exception):
    """A call the contract would reject. `reason` is the contract's error name
    (Unauthorized, BadState, BadInput, Barred, NotAdmin)."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def norm_hash(h: str) -> str:
    """Normalise a hash to 64 lowercase hex characters ('' -> zero hash)."""
    h = (h or "").lower().removeprefix("0x")
    return h.rjust(64, "0") if h else ZERO_HASH


class Ledger(ABC):

    address: str

    @abstractmethod
    def connect(self, address: str) -> "Ledger": ...

    # --- ParticipantRegistry (admin) -------------------------------------
    @abstractmethod
    def set_participant(self, account: str, roles: int, active: bool = True, org: str = "") -> None: ...

    @abstractmethod
    def has_role(self, account: str, role: int) -> bool: ...

    # --- TrainingLedger --------------------------------------------------
    @abstractmethod
    def create_task(self, verifier: str, spec_hash: str, initial_model_hash: str, num_rounds: int,
                    reward: int, penalty: int, max_violations: int = 0) -> int:
        """Task owner only. Returns the new task id."""

    @abstractmethod
    def open_round(self, task_id: int, participants: list[str], commit_window: int) -> int:
        """Task owner only. Opens the next round and returns its number."""

    @abstractmethod
    def commit_update(self, task_id: int, round: int, update_hash: str, proof_root: str = "") -> None:
        """Assigned trainer only, once, while the round is open and before the deadline."""

    @abstractmethod
    def lock_round(self, task_id: int, round: int) -> None:
        """Task owner only; everyone committed or the deadline passed."""

    @abstractmethod
    def record_verdicts(self, task_id: int, round: int, verdicts: list[VerdictRecord]) -> None:
        """Task verifier only; exactly one verdict per participant."""

    @abstractmethod
    def finalize_round(self, task_id: int, round: int, result_model_hash: str) -> None:
        """Task owner only, after verdicts."""

    # --- reads -----------------------------------------------------------
    @abstractmethod
    def get_task(self, task_id: int) -> dict: ...

    @abstractmethod
    def get_round(self, task_id: int, round: int) -> dict:
        """{status, commit_deadline, commit_count, base_model_hash, participants}"""

    @abstractmethod
    def commitment(self, task_id: int, round: int, trainer: str) -> str | None:
        """Committed update hash, or None if the trainer did not commit."""

    @abstractmethod
    def outcome(self, task_id: int, round: int, trainer: str) -> Outcome: ...

    @abstractmethod
    def credits(self, account: str) -> int: ...

    @abstractmethod
    def violations(self, account: str) -> int: ...

    def sync_clock(self) -> None:
        """Let the ledger's clock catch up with real time (no-op except on dev chains)."""

    def stats(self) -> dict:
        """Cumulative cost counters (e.g. transactions, gas). Empty if not applicable."""
        return {}

    @abstractmethod
    def now(self) -> int:
        """Current ledger time in seconds (block time on a real chain)."""
