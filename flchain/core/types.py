"""Messages that move through the system.

Every component exchanges these types, never framework-specific objects
(no Flower messages, no web3 receipts), so components stay swappable.
"""

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np

# A model's parameters: one NumPy array per layer tensor, in a fixed order.
Weights = list[np.ndarray]


class Outcome(IntEnum):
    """How an update was judged. Same values as TrainingLedger.Outcome."""
    PENDING = 0
    ACCEPTED = 1    # aggregated, +reward
    EXCLUDED = 2    # not aggregated, no penalty (statistical suspicion, missing delivery, ...)
    VIOLATION = 3   # not aggregated, -penalty; only with evidence a third party can re-check
    ABSENT = 4      # assigned but never committed


@dataclass
class RoundInfo:
    """Sent by the coordinator to every node at the start of a round."""
    task_id: int
    round: int
    global_hash: str                         # hash of the global model for this round
    spec_hash: str = ""                      # hash of the agreed task config
    participants: list[str] = field(default_factory=list)   # addresses assigned this round
    config: dict = field(default_factory=dict)              # per-round settings, if any


@dataclass
class ModelUpdate:
    """Sent by a node to the coordinator after local training."""
    node_id: str                             # the node's address
    round: int
    weights: Weights
    num_samples: int                         # claimed; must equal the spec's value
    model_hash: str                          # hash of `weights` as delivered
    task_id: int = 0
    signature: str = ""                      # node's signature over the delivery message
    commit_hash: str = ""                    # what the node committed on-chain (for relaying)
    metrics: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)  # extra data for plug-ins


@dataclass
class Verdict:
    """Result of checking one update."""
    outcome: Outcome
    reason: str = ""
    evidence: dict = field(default_factory=dict)

    @staticmethod
    def accept() -> "Verdict":
        return Verdict(Outcome.ACCEPTED)


@dataclass
class RoundResult:
    """Summary of a finished round, returned by the coordinator."""
    round: int
    global_hash: str
    outcomes: dict[str, str]                 # node address -> outcome name
    reasons: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    discarded: bool = False                  # aggregate failed the sanity check

    @property
    def accepted(self) -> list[str]:
        return [n for n, o in self.outcomes.items() if o == Outcome.ACCEPTED.name]

    def count(self, outcome: Outcome) -> int:
        return sum(o == outcome.name for o in self.outcomes.values())
