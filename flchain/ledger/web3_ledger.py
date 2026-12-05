"""Web3Ledger: the Ledger interface on the real Solidity contracts (Hardhat or Besu).

Each connection acts as one account and signs its own transactions with its
private key, so trainers sign their own commitments (the coordinator cannot
forge them). Contract errors are mapped to LedgerError with the contract's
error name (Unauthorized, BadState, BadInput, Barred, NotAdmin).

Deployment config example:
    ledger: {name: web3, rpc_url: http://127.0.0.1:8545,
             deployment: flchain/ledger/abi/deployment.json, poa: false}
Keys: passed in by the caller (from the local mnemonic in development, from
.env on real nodes). Never put private keys in a config file.
"""

import json
import re
import time
from pathlib import Path

from web3 import Web3

from flchain.core.registry import register
from flchain.ledger.base import (Ledger, LedgerError, Outcome, RoundStatus, VerdictRecord,
                                 norm_hash)

ABI_DIR = Path(__file__).resolve().parent / "abi"


def _b32(h: str) -> bytes:
    return bytes.fromhex(norm_hash(h))


def _hex(b: bytes) -> str:
    return bytes(b).hex()


def connect_web3(rpc_url: str, poa: bool = False) -> Web3:
    w3 = Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": 60}))
    if poa:  # QBFT block headers (Besu) need this to be readable
        from web3.middleware import ExtraDataToPOAMiddleware
        w3.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)
    if not w3.is_connected():
        raise ConnectionError(f"Cannot reach blockchain node at {rpc_url}")
    return w3


class _Shared:
    """Connection state shared by every account using the same deployment."""

    def __init__(self, w3: Web3, deployment: dict, keys: dict[str, str], gas_price):
        self.w3, self.keys, self.gas_price = w3, keys, gas_price
        self.chain_id = w3.eth.chain_id
        reg_abi = json.loads((ABI_DIR / "ParticipantRegistry.json").read_text())
        led_abi = json.loads((ABI_DIR / "TrainingLedger.json").read_text())
        self.registry = w3.eth.contract(address=deployment["ParticipantRegistry"], abi=reg_abi)
        self.ledger = w3.eth.contract(address=deployment["TrainingLedger"], abi=led_abi)
        self.admin = deployment["admin"]
        self.txs, self.gas_used = 0, 0          # shared by every connection: the run's total cost
        self.ledger_seconds = 0.0               # time spent sending transactions and waiting for receipts
        self.by_function: dict[str, list] = {}  # function name -> [calls, gas]
        # Custom error selector -> name, for readable LedgerErrors.
        self.errors = {}
        for abi in (reg_abi, led_abi):
            for item in abi:
                if item.get("type") == "error":
                    sig = f"{item['name']}({','.join(i['type'] for i in item['inputs'])})"
                    self.errors[Web3.keccak(text=sig)[:4].hex()] = item["name"]


@register("ledger", "web3")
class Web3Ledger(Ledger):

    def __init__(self, rpc_url: str = "http://127.0.0.1:8545",
                 deployment: str = str(ABI_DIR / "deployment.json"),
                 keys: dict[str, str] | None = None, poa: bool = False, gas_price=None,
                 address: str | None = None, _shared: _Shared = None):
        if _shared is None:
            dep = json.loads(Path(deployment).read_text())
            keys = {Web3.to_checksum_address(a): k for a, k in (keys or {}).items()}
            _shared = _Shared(connect_web3(rpc_url, poa), dep, keys, gas_price)
        self._s = _shared
        self.address = Web3.to_checksum_address(address or self._s.admin)

    def connect(self, address: str) -> "Web3Ledger":
        return Web3Ledger(_shared=self._s, address=address)

    def stats(self) -> dict:
        return {"txs": self._s.txs, "gas_used": self._s.gas_used,
                "ledger_seconds": round(self._s.ledger_seconds, 4)}

    def gas_by_function(self) -> dict[str, list]:
        """Function name -> [calls, total gas], for this connection's shared state."""
        return {k: list(v) for k, v in self._s.by_function.items()}

    def add_keys(self, keys: dict[str, str]) -> None:
        self._s.keys.update({Web3.to_checksum_address(a): k for a, k in keys.items()})

    # --- transactions --------------------------------------------------------
    def _send(self, fn):
        start = time.perf_counter()
        try:
            return self._send_timed(fn)
        finally:
            self._s.ledger_seconds += time.perf_counter() - start

    def _send_timed(self, fn):
        key = self._s.keys.get(self.address)
        if key is None:
            raise LedgerError("NoKey", f"no private key for {self.address}")
        w3 = self._s.w3
        params = {"from": self.address, "chainId": self._s.chain_id,
                  "nonce": w3.eth.get_transaction_count(self.address, "pending")}
        if self._s.gas_price is not None:
            params["gasPrice"] = int(self._s.gas_price)
        try:
            tx = fn.build_transaction(params)     # gas estimation reverts on a contract error
        except Exception as exc:                    # noqa: BLE001 - mapped below
            raise self._as_ledger_error(exc) from None
        signed = w3.eth.account.sign_transaction(tx, key)
        try:                                        # can still revert if the state moved since estimation
            tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
        except Exception as exc:                    # noqa: BLE001
            raise self._as_ledger_error(exc) from None
        receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
        self._s.txs += 1
        self._s.gas_used += receipt.gasUsed
        entry = self._s.by_function.setdefault(fn.fn_name, [0, 0])
        entry[0] += 1
        entry[1] += receipt.gasUsed
        if receipt.status != 1:
            raise LedgerError("Reverted", receipt.transactionHash.hex())
        return receipt

    def _as_ledger_error(self, exc: Exception) -> LedgerError:
        data = getattr(exc, "data", None)
        if data is None and exc.args and isinstance(exc.args[0], dict):   # Web3RPCError
            data = exc.args[0].get("data")
        if isinstance(data, dict):          # some nodes wrap it: {"message": ..., "data": "0x..."}
            data = data.get("data")
        if isinstance(data, str) and data.startswith("0x") and len(data) >= 10:
            name = self._s.errors.get(data[2:10])
            if name:
                return LedgerError(name, str(exc))
        match = re.search(r"custom error '(\w+)\(", str(exc))
        if match:
            return LedgerError(match.group(1), str(exc))
        return LedgerError("Reverted", str(exc))

    # --- registry ---------------------------------------------------------------
    def set_participant(self, account, roles, active=True, org=""):
        self._send(self._s.registry.functions.setParticipant(
            Web3.to_checksum_address(account), roles, active, org))

    def has_role(self, account, role):
        return self._s.registry.functions.hasRole(Web3.to_checksum_address(account), role).call()

    # --- ledger -------------------------------------------------------------------
    def create_task(self, verifier, spec_hash, initial_model_hash, num_rounds, reward, penalty,
                    max_violations=0):
        receipt = self._send(self._s.ledger.functions.createTask(
            Web3.to_checksum_address(verifier), _b32(spec_hash), _b32(initial_model_hash),
            num_rounds, reward, penalty, max_violations))
        return int(self._s.ledger.events.TaskCreated().process_receipt(receipt)[0].args.taskId)

    def open_round(self, task_id, participants, commit_window):
        receipt = self._send(self._s.ledger.functions.openRound(
            task_id, [Web3.to_checksum_address(p) for p in participants], commit_window))
        return int(self._s.ledger.events.RoundOpened().process_receipt(receipt)[0].args.round)

    def commit_update(self, task_id, round, update_hash, proof_root=""):
        self._send(self._s.ledger.functions.commitUpdate(task_id, round, _b32(update_hash),
                                                         _b32(proof_root)))

    def lock_round(self, task_id, round):
        self._send(self._s.ledger.functions.lockRound(task_id, round))

    def record_verdicts(self, task_id, round, verdicts: list[VerdictRecord]):
        self._send(self._s.ledger.functions.recordVerdicts(task_id, round, [
            (Web3.to_checksum_address(v.trainer), int(v.outcome), _b32(v.evidence_hash))
            for v in verdicts]))

    def finalize_round(self, task_id, round, result_model_hash):
        self._send(self._s.ledger.functions.finalizeRound(task_id, round, _b32(result_model_hash)))

    # --- reads ------------------------------------------------------------------------
    def get_task(self, task_id):
        t = self._s.ledger.functions.tasks(task_id).call()
        keys = ["owner", "verifier", "spec_hash", "model_hash", "num_rounds", "finalized_rounds",
                "reward", "penalty", "max_violations"]
        task = dict(zip(keys, t))
        task["spec_hash"], task["model_hash"] = _hex(task["spec_hash"]), _hex(task["model_hash"])
        return task

    def get_round(self, task_id, round):
        status, deadline, count, base, participants = self._s.ledger.functions.getRound(task_id, round).call()
        return {"status": RoundStatus(status), "commit_deadline": deadline, "commit_count": count,
                "base_model_hash": _hex(base), "participants": list(participants)}

    def commitment(self, task_id, round, trainer):
        update_hash, _ = self._s.ledger.functions.commitments(
            task_id, round, Web3.to_checksum_address(trainer)).call()
        h = _hex(update_hash)
        return None if int(h, 16) == 0 else h

    def outcome(self, task_id, round, trainer):
        return Outcome(self._s.ledger.functions.outcomes(
            task_id, round, Web3.to_checksum_address(trainer)).call())

    def credits(self, account):
        return int(self._s.ledger.functions.credits(Web3.to_checksum_address(account)).call())

    def violations(self, account):
        return int(self._s.ledger.functions.violations(Web3.to_checksum_address(account)).call())

    def now(self):
        return int(self._s.w3.eth.get_block("latest").timestamp)

    def sync_clock(self) -> None:
        """On a development chain (Hardhat), time only moves when a block is mined, so a
        deadline can pass in real time but not on-chain. Mine an empty block; real
        networks (Besu QBFT) produce blocks on their own and reject this call."""
        try:
            self._s.w3.provider.make_request("evm_mine", [])
        except Exception:                           # noqa: BLE001 - not a dev chain
            pass

    def events(self) -> list[dict]:
        out = []
        for contract in (self._s.registry, self._s.ledger):
            for event in contract.events:
                for log in event.get_logs(from_block=0):
                    out.append({"event": log.event, "block": log.blockNumber,
                                "index": log.logIndex, **dict(log.args)})
        return sorted(out, key=lambda e: (e["block"], e["index"]))
