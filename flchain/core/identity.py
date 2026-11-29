"""Identities: every participant is an Ethereum key pair.

The same keys are used to sign ledger transactions (with Web3Ledger) and to
sign delivered updates (all ledgers), so a node's commitment and its delivery
can be compared by anyone.

For local development, keys are derived from a mnemonic. The default is
Hardhat's public development mnemonic: NEVER use it outside a local chain.
Real nodes load their own key from the environment (.env).
"""

from dataclasses import dataclass

from eth_account import Account
from eth_account.messages import encode_defunct

Account.enable_unaudited_hdwallet_features()

HARDHAT_MNEMONIC = "test test test test test test test test test test test junk"


@dataclass(frozen=True)
class Identity:
    name: str
    address: str
    private_key: str

    def sign(self, message: str) -> str:
        """Sign a text message (EIP-191). Returns the signature as hex."""
        signed = Account.sign_message(encode_defunct(text=message), private_key=self.private_key)
        return signed.signature.hex()


def recover_signer(message: str, signature: str) -> str:
    """Address that produced `signature` over `message`."""
    return Account.recover_message(encode_defunct(text=message), signature=bytes.fromhex(
        signature.removeprefix("0x")))


def from_mnemonic(mnemonic: str, index: int, name: str) -> Identity:
    acct = Account.from_mnemonic(mnemonic, account_path=f"m/44'/60'/0'/0/{index}")
    return Identity(name=name, address=acct.address, private_key=acct.key.hex())


@dataclass(frozen=True)
class Roster:
    """Who is who in a local deployment: admin, task owner, verifier, trainers."""
    admin: Identity
    owner: Identity
    verifier: Identity
    trainers: list[Identity]

    def by_address(self) -> dict[str, Identity]:
        everyone = [self.admin, self.owner, self.verifier, *self.trainers]
        return {i.address: i for i in everyone}


def local_roster(num_trainers: int, mnemonic: str = HARDHAT_MNEMONIC) -> Roster:
    """Accounts 0..2 are admin, owner and verifier; trainers start at account 3."""
    return Roster(
        admin=from_mnemonic(mnemonic, 0, "admin"),
        owner=from_mnemonic(mnemonic, 1, "owner"),
        verifier=from_mnemonic(mnemonic, 2, "verifier"),
        trainers=[from_mnemonic(mnemonic, 3 + i, f"node_{i}") for i in range(num_trainers)],
    )


def delivery_message(task_id: int, round: int, update_hash: str, num_samples: int) -> str:
    """What a node signs when it delivers an update to the coordinator."""
    return f"fedbl-delivery:{task_id}:{round}:{update_hash}:{num_samples}"
