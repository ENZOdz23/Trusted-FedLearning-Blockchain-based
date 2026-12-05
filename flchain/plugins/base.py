"""Plug-in interfaces: the slots for verification, privacy and node behavior.

Each team member implements one of these and registers it by name; the
task config chooses which ones run. Defaults that do nothing live next to
them (verifiers.py, privacy.py, behaviors.py).

Rule for verifiers (professor's requirement): return VIOLATION only with
evidence a third party can re-check from stored artifacts and signed
messages. Statistical suspicion may only EXCLUDE.
"""

from abc import ABC, abstractmethod
from typing import Optional

from torch.utils.data import Dataset

from flchain.core.types import ModelUpdate, RoundInfo, Verdict, Weights


class Verifier(ABC):
    """Server side: judges the updates of one round.

    Gets every delivered update at once, so methods that compare updates
    (Krum, similarity) fit the same interface as per-update checks. Several
    verifiers can be chained in the config; the worst outcome wins.
    """

    #: False if the verifier must read update values (it cannot work on masked updates).
    works_on_masked = False

    @abstractmethod
    def judge(self, updates: list[ModelUpdate], info: RoundInfo,
              global_weights: Weights) -> dict[str, Verdict]:
        """Return a Verdict per node_id. Missing entries count as ACCEPTED."""


class PerUpdateVerifier(Verifier):
    """Convenience base: implement `check` for one update at a time."""

    def judge(self, updates, info, global_weights):
        return {u.node_id: self.check(u, info, global_weights) for u in updates}

    @abstractmethod
    def check(self, update: ModelUpdate, info: RoundInfo, global_weights: Weights) -> Verdict: ...


class PrivacyMechanism(ABC):
    """Protects updates. `protect` runs on the node, `combine` on the server."""

    #: True if updates leave the node in a form the server cannot read (e.g. masked).
    hides_updates = False

    def protect(self, weights: Weights, global_weights: Weights, info: RoundInfo,
                identity, num_samples: int) -> Weights:
        """Node side, before committing and sending. `identity` holds the node's keys."""
        return weights

    def public_material(self, identity) -> Optional[str]:
        """Public key material peers need (e.g. a key-agreement public key), or None."""
        return None

    def combine(self, updates: list[ModelUpdate], global_weights: Weights) -> Optional[Weights]:
        """Server side. Return the new global weights, or None to let the aggregator do it."""
        return None


class ClientBehavior(ABC):
    """Node side: how a node behaves. `honest` is the default; attacks override hooks.

    Hooks act on the data (label flipping), on training (free-riding), on the
    result (noise, sign flip, scaling), on the claimed sample count
    (inflation) or on delivery (equivocation).
    """

    #: Commit one update but deliver another (equivocation attack).
    equivocate = False

    def participates(self, round: int) -> bool:
        """False if the node silently skips this round (dropout): no commit, no delivery."""
        return True

    def wrap_data(self, dataset: Dataset) -> Dataset:
        """Before training. Return the dataset the node actually trains on."""
        return dataset

    def skip_training(self) -> bool:
        """True if the node does not train at all (e.g. free-rider)."""
        return False

    @abstractmethod
    def apply(self, global_weights: Weights, trained_weights: Weights,
              num_samples: int) -> tuple[Weights, int]:
        """After training. Return the weights and sample count the node submits."""

    def tamper_delivery(self, weights: Weights) -> Weights:
        """Only used when `equivocate` is True: what is delivered instead of what was committed."""
        return weights
