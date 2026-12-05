"""What the coordinator (task owner) and the verifier do each round.

No Flower, no network addresses. begin_round() and finish_round() are
separate so any transport (plain loop, Flower, real machines) can do the
communication in between.

Round life cycle (mirrors TrainingLedger): open -> commit -> lock -> judge -> finalize.
"""

import json
import time

import numpy as np
from torch import nn
from torch.utils.data import DataLoader, Dataset

from flchain.aggregation.base import Aggregator
from flchain.core.identity import delivery_message, recover_signer
from flchain.core.types import ModelUpdate, Outcome, RoundInfo, RoundResult, Verdict, Weights
from flchain.crypto.hashing import hash_bytes, hash_weights
from flchain.crypto.serialization import weights_to_bytes
from flchain.ledger.base import Ledger, LedgerError, VerdictRecord
from flchain.models.base import get_weights, set_weights
from flchain.plugins.base import PrivacyMechanism, Verifier
from flchain.storage.base import Storage
from flchain.training.base import Trainer
from flchain.utilities.log import get_logger

log = get_logger("coordinator")
SEVERITY = {Outcome.ACCEPTED: 0, Outcome.EXCLUDED: 1, Outcome.VIOLATION: 2}


class RoundCoordinator:

    def __init__(self, model: nn.Module, aggregator: Aggregator, verifiers: list[Verifier],
                 privacy: PrivacyMechanism, owner_ledger: Ledger, verifier_ledger: Ledger,
                 storage: Storage, trainer: Trainer, test_data: Dataset, spec_hash: str,
                 sizes: dict[str, int], incentives: dict, num_rounds: int,
                 commit_window: int = 30, max_update_norm: float | None = None,
                 relay_commits: bool = False, round_config: dict | None = None,
                 store_all_updates: bool = False, server_attack: dict | None = None):
        self.model = model
        self.aggregator, self.verifiers, self.privacy = aggregator, verifiers, privacy
        self.owner, self.verifier = owner_ledger, verifier_ledger
        self.storage, self.trainer, self.test_data = storage, trainer, test_data
        self.spec_hash, self.sizes, self.incentives = spec_hash, sizes, incentives
        self.num_rounds, self.commit_window = num_rounds, commit_window
        self.max_update_norm, self.relay_commits = max_update_norm, relay_commits
        self.round_config = round_config or {}
        # Keep every delivered update (not only excluded/penalized ones), so anyone can
        # re-check the aggregation offline (flchain/audit.py).
        self.store_all_updates = store_all_updates
        # Experiments only: a dishonest coordinator/verifier. {"name": ..., "target": address}
        self.server_attack = server_attack or {}
        self.global_weights = get_weights(model)
        self.task_id = 0
        if privacy.hides_updates:
            readers = [type(v).__name__ for v in verifiers if not v.works_on_masked]
            if readers:
                log.warning("Privacy hides updates: verifiers %s cannot read them and are skipped", readers)
                self.verifiers = [v for v in verifiers if v.works_on_masked]

    # ------------------------------------------------------------------ task
    def start(self) -> int:
        """Record the agreed task spec and the initial model on the ledger."""
        initial = hash_weights(self.global_weights)
        self.task_id = self.owner.create_task(
            self.verifier.address, self.spec_hash, initial, self.num_rounds,
            self.incentives.get("reward", 10), self.incentives.get("penalty", 50),
            self.incentives.get("max_violations", 0))
        self.storage.put(f"models/task{self.task_id}/round_0", weights_to_bytes(self.global_weights))
        return self.task_id

    # ----------------------------------------------------------------- round
    def begin_round(self, participants: list[str]) -> RoundInfo:
        """Open a round for the given trainers, leaving out those the contract has barred."""
        limit = self.incentives.get("max_violations", 0)
        if limit:
            barred = [p for p in participants if self.owner.violations(p) >= limit]
            if barred:
                log.warning("leaving out barred trainers: %s", barred)
            participants = [p for p in participants if p not in barred]
        round_ = self.owner.open_round(self.task_id, participants, self.commit_window)
        return RoundInfo(task_id=self.task_id, round=round_, global_hash=hash_weights(self.global_weights),
                         spec_hash=self.spec_hash, participants=list(participants),
                         config=dict(self.round_config))

    def finish_round(self, info: RoundInfo, updates: list[ModelUpdate | None]) -> RoundResult:
        by_node = {u.node_id: u for u in updates if u is not None and u.node_id in info.participants}

        # 1. Relay commitments when nodes cannot reach the ledger (in-memory ledger under Flower).
        if self.relay_commits:
            for u in by_node.values():
                if self.owner.commitment(info.task_id, info.round, u.node_id) is None:
                    try:
                        self.owner.connect(u.node_id).commit_update(info.task_id, info.round, u.commit_hash)
                    except LedgerError as exc:
                        log.warning("relay commit for %s failed: %s", u.node_id, exc)

        # 2. Lock: no more commitments once checks start.
        self._lock(info)

        # 3. Judge: built-in protocol checks, then the configured verifiers.
        verdicts = self._judge(info, by_node)
        target = self.server_attack.get("target")
        if self.server_attack.get("name") == "collusion":
            # Dishonest verifier colluding with attackers: accepts every delivered update.
            for n, v in verdicts.items():
                if v.outcome in (Outcome.EXCLUDED, Outcome.VIOLATION) and n in by_node \
                        and by_node[n].model_hash == self.owner.commitment(info.task_id, info.round, n):
                    verdicts[n] = Verdict.accept()
        if self.server_attack.get("name") == "false_violation" and target in verdicts \
                and verdicts[target].outcome == Outcome.ACCEPTED:
            # Dishonest verifier: penalize an honest trainer with made-up evidence.
            verdicts[target] = Verdict(Outcome.VIOLATION, "update norm exceeds the spec bound",
                                       {"norm": 9.99, "bound": 2.0, "base_model_hash": info.global_hash,
                                        "update_hash": by_node[target].model_hash})

        # Update norms of honest-looking updates, to calibrate norm_bound / near_zero on real data.
        norms = self._norms([by_node[n] for n, v in verdicts.items() if v.outcome == Outcome.ACCEPTED])

        # 4. Aggregate the accepted updates, then sanity-check the result.
        accepted = [by_node[n] for n, v in verdicts.items() if v.outcome == Outcome.ACCEPTED]
        if self.server_attack.get("name") == "biased_aggregation":
            # Dishonest coordinator: rewards the target as ACCEPTED but silently leaves its update out.
            accepted = [u for u in accepted if u.node_id != target]
        new_weights, discarded = self._aggregate(accepted)
        if discarded:
            for n, v in verdicts.items():
                if v.outcome == Outcome.ACCEPTED:
                    verdicts[n] = Verdict(Outcome.EXCLUDED, "aggregate failed the sanity check")

        # 5. Record verdicts (as the verifier), with evidence stored off-chain.
        self._record(info, verdicts, by_node)

        # 6. Finalize with the new model (or the previous one if discarded).
        if not discarded:
            self.global_weights = new_weights
        new_hash = hash_weights(self.global_weights)
        self.storage.put(f"models/task{info.task_id}/round_{info.round}", weights_to_bytes(self.global_weights))
        self.owner.finalize_round(info.task_id, info.round, new_hash)

        return RoundResult(round=info.round, global_hash=new_hash,
                           outcomes={n: v.outcome.name for n, v in verdicts.items()},
                           reasons={n: v.reason for n, v in verdicts.items() if v.reason},
                           metrics={**self.evaluate(), **norms}, discarded=discarded)

    def _norms(self, updates: list[ModelUpdate]) -> dict:
        if self.privacy.hides_updates or not updates:
            return {}
        norms = [float(np.sqrt(sum(np.sum((w.astype(np.float64) - g) ** 2)
                                   for w, g in zip(u.weights, self.global_weights)))) for u in updates]
        return {"update_norm_mean": float(np.mean(norms)), "update_norm_max": float(np.max(norms))}

    def evaluate(self) -> dict:
        set_weights(self.model, self.global_weights)
        return self.trainer.evaluate(self.model, DataLoader(self.test_data, batch_size=256))

    # --------------------------------------------------------------- helpers
    def _lock(self, info: RoundInfo) -> None:
        try:
            self.owner.lock_round(info.task_id, info.round)
        except LedgerError as exc:
            if exc.reason != "BadState":
                raise
            # Someone has not committed: the contract makes us wait for the promised deadline.
            self.owner.sync_clock()
            deadline = self.owner.get_round(info.task_id, info.round)["commit_deadline"]
            wait = max(0, deadline - self.owner.now()) + 1
            log.info("round %d: waiting %ds for the commit deadline", info.round, wait)
            time.sleep(wait)
            for attempt in range(5):
                self.owner.sync_clock()             # dev chains: on-chain time moves only with blocks
                try:
                    self.owner.lock_round(info.task_id, info.round)
                    return
                except LedgerError as again:
                    if again.reason != "BadState" or attempt == 4:
                        raise
                    time.sleep(2)

    def _judge(self, info: RoundInfo, by_node: dict[str, ModelUpdate]) -> dict[str, Verdict]:
        verdicts: dict[str, Verdict] = {}
        checked: list[ModelUpdate] = []
        for node in info.participants:
            committed = self.owner.commitment(info.task_id, info.round, node)
            u = by_node.get(node)
            if committed is None:
                verdicts[node] = Verdict(Outcome.ABSENT, "never committed")
            elif u is None:
                verdicts[node] = Verdict(Outcome.EXCLUDED, "committed but not delivered")
            else:
                verdicts[node] = self._protocol_checks(info, u, committed)
                if verdicts[node].outcome == Outcome.ACCEPTED:
                    checked.append(u)

        for verifier in self.verifiers:
            for node, v in verifier.judge(checked, info, self.global_weights).items():
                if SEVERITY.get(v.outcome, 0) > SEVERITY.get(verdicts[node].outcome, 0):
                    verdicts[node] = v
        return verdicts

    def _protocol_checks(self, info: RoundInfo, u: ModelUpdate, committed: str) -> Verdict:
        """Checks every round needs, independent of the verification method."""
        message = delivery_message(info.task_id, info.round, u.model_hash, u.num_samples)
        try:
            signer = recover_signer(message, u.signature)
        except Exception:                                      # noqa: BLE001 - malformed signature
            signer = None
        if signer is None or signer.lower() != u.node_id.lower():
            return Verdict(Outcome.EXCLUDED, "invalid delivery signature")
        if hash_weights(u.weights) != u.model_hash:
            # Signed hash is right but bytes differ: corrupted in transit, nobody provably at fault.
            return Verdict(Outcome.EXCLUDED, "delivered bytes do not match the signed hash")
        if u.model_hash != committed:
            return Verdict(Outcome.VIOLATION, "equivocation: delivered update differs from the commitment",
                           {"committed_hash": committed, "delivered_hash": u.model_hash,
                            "signed_message": message, "signature": u.signature})
        expected = self.sizes.get(u.node_id)
        if expected is not None and u.num_samples != expected:
            return Verdict(Outcome.VIOLATION, "claimed sample count differs from the task spec",
                           {"claimed": u.num_samples, "spec": expected,
                            "signed_message": message, "signature": u.signature})
        return Verdict.accept()

    def _aggregate(self, accepted: list[ModelUpdate]) -> tuple[Weights, bool]:
        if not accepted:
            return self.global_weights, False
        combined = self.privacy.combine(accepted, self.global_weights)
        new = combined if combined is not None else self.aggregator.aggregate(accepted, self.global_weights)
        delta = np.sqrt(sum(float(np.sum((n.astype(np.float64) - g) ** 2))
                            for n, g in zip(new, self.global_weights)))
        if not np.isfinite(delta) or (self.max_update_norm is not None and delta > self.max_update_norm):
            log.warning("aggregate rejected by sanity check (update norm %.3g)", delta)
            return self.global_weights, True
        return new, False

    def _record(self, info: RoundInfo, verdicts: dict[str, Verdict], by_node: dict) -> None:
        records = []
        for node in info.participants:
            v = verdicts[node]
            evidence_hash = ""
            if self.store_all_updates and node in by_node:
                self.storage.put(f"updates/task{info.task_id}/round_{info.round}/{node}",
                                 weights_to_bytes(by_node[node].weights))
            if v.outcome in (Outcome.VIOLATION, Outcome.EXCLUDED):
                record = {"task_id": info.task_id, "round": info.round, "trainer": node,
                          "outcome": v.outcome.name, "reason": v.reason, "evidence": v.evidence}
                if node in by_node:
                    key = f"updates/task{info.task_id}/round_{info.round}/{node}"
                    self.storage.put(key, weights_to_bytes(by_node[node].weights))
                    record["update_artifact"] = key
                blob = json.dumps(record, sort_keys=True, default=str).encode()
                evidence_hash = hash_bytes(blob)
                self.storage.put(f"evidence/{evidence_hash}", blob)
            records.append(VerdictRecord(node, v.outcome, evidence_hash))
        self.verifier.record_verdicts(info.task_id, info.round, records)
