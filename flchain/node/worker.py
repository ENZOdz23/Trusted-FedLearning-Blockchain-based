"""What a training node does in one round. No Flower, no network addresses."""

import hashlib

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from flchain.core.identity import Identity, delivery_message
from flchain.core.types import ModelUpdate, RoundInfo, Weights
from flchain.crypto.hashing import hash_weights
from flchain.ledger.base import Ledger, LedgerError
from flchain.models.base import get_weights, set_weights
from flchain.plugins.base import ClientBehavior, PrivacyMechanism
from flchain.training.base import Trainer
from flchain.utilities.log import get_logger

log = get_logger("node")


def round_seed(spec_hash: str, round: int, address: str) -> int:
    """Training seed H(specHash, round, trainer): nobody chooses it."""
    digest = hashlib.sha256(f"{spec_hash}:{round}:{address}".encode()).hexdigest()
    return int(digest[:16], 16)


class NodeWorker:

    def __init__(self, identity: Identity, model: nn.Module, trainer: Trainer, train_data: Dataset,
                 behavior: ClientBehavior, privacy: PrivacyMechanism, ledger: Ledger | None = None):
        self.identity = identity
        self.node_id = identity.address
        self.model, self.trainer, self.train_data = model, trainer, train_data
        self.behavior, self.privacy = behavior, privacy
        self.ledger = ledger          # connection as this node, or None if the coordinator relays

    def run_round(self, info: RoundInfo, global_weights: Weights) -> ModelUpdate | None:
        if info.participants and self.identity.address not in info.participants:
            return None                     # not assigned this round (e.g. barred)
        if not self.behavior.participates(info.round):
            return None                     # dropout: the round will record us ABSENT

        # 1. Split-view defense: the model we received must be the one on the ledger.
        #    If not, refuse to train on it: no commitment, so the round records us ABSENT
        #    and the coordinator cannot use our work on a model the others never saw.
        if hash_weights(global_weights) != info.global_hash:
            log.error("%s: SPLIT VIEW detected in round %d: received model %s..., on-chain hash %s...; "
                      "refusing to train", self.identity.name, info.round,
                      hash_weights(global_weights)[:10], info.global_hash[:10])
            self.split_view_detected = getattr(self, "split_view_detected", 0) + 1
            return None

        # 2. Train locally (or not, for a free-rider), on the data the behavior chooses.
        set_weights(self.model, global_weights)
        data = self.behavior.wrap_data(self.train_data)
        metrics = {}
        if not self.behavior.skip_training():
            generator = torch.Generator().manual_seed(round_seed(info.spec_hash, info.round, self.node_id))
            loader = DataLoader(data, batch_size=self.trainer.batch_size, shuffle=True, generator=generator)
            metrics = self.trainer.fit(self.model, loader)

        # 3. Behavior (honest or attack), then privacy.
        weights, num_samples = self.behavior.apply(global_weights, get_weights(self.model), len(data))
        weights = self.privacy.protect(weights, global_weights, info, self.identity, num_samples)

        # 4. Commit on the ledger (signed with the node's own key), then deliver a signed copy.
        commit_hash = hash_weights(weights)
        if self.ledger is not None:
            try:
                self.ledger.commit_update(info.task_id, info.round, commit_hash)
            except LedgerError as exc:      # e.g. missed the commit window: the round marks us ABSENT
                log.warning("%s could not commit round %d: %s", self.identity.name, info.round, exc.reason)
        if self.behavior.equivocate:
            weights = self.behavior.tamper_delivery(weights)
        delivered_hash = hash_weights(weights)
        signature = self.identity.sign(delivery_message(info.task_id, info.round, delivered_hash, num_samples))
        return ModelUpdate(node_id=self.node_id, task_id=info.task_id, round=info.round,
                           weights=weights, num_samples=num_samples, model_hash=delivered_hash,
                           signature=signature, commit_hash=commit_hash, metrics=metrics)
