"""Deploy the contracts from Python (alternative to contracts/scripts/deploy.js).

Uses the compiled Hardhat artifacts (run `npx hardhat compile` in contracts/
first) and writes flchain/ledger/abi/deployment.json.

    python -m flchain.ledger.deploy --rpc http://127.0.0.1:8545
"""

import argparse
import json
from pathlib import Path

from web3 import Web3

from flchain.core.identity import HARDHAT_MNEMONIC, from_mnemonic
from flchain.ledger.web3_ledger import ABI_DIR, connect_web3

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = PROJECT_ROOT / "contracts" / "artifacts" / "contracts"


def _artifact(name: str, artifacts_dir: Path) -> dict:
    return json.loads((artifacts_dir / f"{name}.sol" / f"{name}.json").read_text())


def _deploy_one(w3: Web3, key: str, sender: str, artifact: dict, *args, gas_price=None) -> str:
    contract = w3.eth.contract(abi=artifact["abi"], bytecode=artifact["bytecode"])
    params = {"from": sender, "nonce": w3.eth.get_transaction_count(sender, "pending"),
              "chainId": w3.eth.chain_id}
    if gas_price is not None:
        params["gasPrice"] = int(gas_price)
    tx = contract.constructor(*args).build_transaction(params)
    signed = w3.eth.account.sign_transaction(tx, key)
    receipt = w3.eth.wait_for_transaction_receipt(w3.eth.send_raw_transaction(signed.raw_transaction))
    return receipt.contractAddress


def deploy(rpc_url: str, admin_key: str, admin_address: str, artifacts_dir: Path = ARTIFACTS,
           out: Path = ABI_DIR / "deployment.json", poa: bool = False, gas_price=None) -> dict:
    w3 = connect_web3(rpc_url, poa)
    reg = _artifact("ParticipantRegistry", artifacts_dir)
    led = _artifact("TrainingLedger", artifacts_dir)
    registry = _deploy_one(w3, admin_key, admin_address, reg, gas_price=gas_price)
    ledger = _deploy_one(w3, admin_key, admin_address, led, registry, gas_price=gas_price)
    deployment = {"network": rpc_url, "chainId": w3.eth.chain_id, "admin": admin_address,
                  "ParticipantRegistry": registry, "TrainingLedger": ledger}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(deployment, indent=2))
    for name, art in (("ParticipantRegistry", reg), ("TrainingLedger", led)):
        (ABI_DIR / f"{name}.json").write_text(json.dumps(art["abi"], indent=2))
    return deployment


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rpc", default="http://127.0.0.1:8545")
    p.add_argument("--mnemonic", default=HARDHAT_MNEMONIC, help="development only")
    p.add_argument("--poa", action="store_true", help="Besu / QBFT")
    p.add_argument("--gas-price", type=int, default=None, help="0 on Besu")
    a = p.parse_args()
    admin = from_mnemonic(a.mnemonic, 0, "admin")
    print(json.dumps(deploy(a.rpc, admin.private_key, admin.address, poa=a.poa,
                            gas_price=a.gas_price), indent=2))
