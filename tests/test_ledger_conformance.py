"""One test suite for every Ledger implementation, so they cannot drift apart.

MemoryLedger always runs. Web3Ledger runs against a real chain when one is
available:
    cd contracts && npx hardhat compile && npx hardhat node     # other terminal
    FLCHAIN_TEST_RPC=http://127.0.0.1:8545 python -m pytest tests/test_ledger_conformance.py
"""

import os
from pathlib import Path

import pytest

from flchain.core.identity import local_roster
from flchain.ledger.base import (TASK_OWNER, TRAINER, VERIFIER, LedgerError, Outcome, RoundStatus,
                                 VerdictRecord)
from flchain.ledger.memory import MemoryLedger

RPC = os.environ.get("FLCHAIN_TEST_RPC")
ARTIFACTS = Path(os.environ.get("FLCHAIN_TEST_ARTIFACTS",
                                Path(__file__).resolve().parents[1] / "contracts" / "artifacts" / "contracts"))
WINDOW, REWARD, PENALTY, MAX_V = 60, 10, 50, 2
H = lambda s: (s.encode().hex() * 64)[:64]          # deterministic non-zero test hash


class Clock:
    def __init__(self):
        self.t = 1_000_000

    def __call__(self):
        return self.t


def _memory(roster):
    clock = Clock()
    ledger = MemoryLedger(admin=roster.admin.address, clock=clock)

    def advance(seconds):
        clock.t += seconds
    return ledger, advance


def _web3(roster, tmp_path):
    from flchain.ledger.deploy import deploy
    from flchain.ledger.web3_ledger import Web3Ledger
    out = tmp_path / "deployment.json"
    deploy(RPC, roster.admin.private_key, roster.admin.address, artifacts_dir=ARTIFACTS, out=out)
    keys = {i.address: i.private_key for i in roster.by_address().values()}
    ledger = Web3Ledger(rpc_url=RPC, deployment=str(out), keys=keys)
    w3 = ledger._s.w3

    def advance(seconds):
        w3.provider.make_request("evm_increaseTime", [seconds])
        w3.provider.make_request("evm_mine", [])
    return ledger, advance


params = ["memory"] + (["web3"] if RPC else [])


@pytest.fixture(params=params)
def env(request, tmp_path):
    roster = local_roster(3)
    admin, advance = _memory(roster) if request.param == "memory" else _web3(roster, tmp_path)
    admin.set_participant(roster.owner.address, TASK_OWNER, True, "Coordinator")
    admin.set_participant(roster.verifier.address, VERIFIER, True, "Verifier")
    for t in roster.trainers:
        admin.set_participant(t.address, TRAINER, True, t.name)
    owner = admin.connect(roster.owner.address)
    verifier = admin.connect(roster.verifier.address)
    trainers = [admin.connect(t.address) for t in roster.trainers]
    return dict(admin=admin, owner=owner, verifier=verifier, trainers=trainers,
                roster=roster, advance=advance)


def _task(e):
    return e["owner"].create_task(e["roster"].verifier.address, H("spec"), H("w0"), 3,
                                  REWARD, PENALTY, MAX_V)


def _addrs(e):
    return [t.address for t in e["trainers"]]


def test_only_admin_registers(env):
    with pytest.raises(LedgerError) as err:
        env["owner"].set_participant(env["roster"].trainers[0].address, TRAINER)
    assert err.value.reason == "NotAdmin"


def test_roles_and_suspension(env):
    a = env["roster"].trainers[0].address
    assert env["admin"].has_role(a, TRAINER)
    env["admin"].set_participant(a, TRAINER, False, "suspended")
    assert not env["admin"].has_role(a, TRAINER)


def test_task_creation_rules(env):
    with pytest.raises(LedgerError) as err:
        env["trainers"][0].create_task(env["roster"].verifier.address, H("s"), H("w"), 1, 1, 1, 0)
    assert err.value.reason == "Unauthorized"
    with pytest.raises(LedgerError) as err:
        env["owner"].create_task(env["roster"].trainers[0].address, H("s"), H("w"), 1, 1, 1, 0)
    assert err.value.reason == "BadInput"
    assert _task(env) == 1


def test_full_round_and_credits(env):
    task = _task(env)
    a = _addrs(env)
    r = env["owner"].open_round(task, a, WINDOW)
    assert r == 1
    assert env["owner"].get_round(task, r)["base_model_hash"] == H("w0")
    env["trainers"][0].commit_update(task, r, H("u0"))
    env["trainers"][1].commit_update(task, r, H("u1"))
    with pytest.raises(LedgerError) as err:
        env["owner"].lock_round(task, r)                    # t2 missing, deadline not passed
    assert err.value.reason == "BadState"
    env["advance"](WINDOW + 5)
    env["owner"].lock_round(task, r)
    assert env["owner"].commitment(task, r, a[0]) == H("u0")
    assert env["owner"].commitment(task, r, a[2]) is None
    env["verifier"].record_verdicts(task, r, [
        VerdictRecord(a[0], Outcome.ACCEPTED),
        VerdictRecord(a[1], Outcome.VIOLATION, H("evidence")),
        VerdictRecord(a[2], Outcome.ABSENT)])
    assert env["admin"].credits(a[0]) == REWARD
    assert env["admin"].credits(a[1]) == -PENALTY
    assert env["admin"].violations(a[1]) == 1
    assert env["admin"].outcome(task, r, a[2]) == Outcome.ABSENT
    env["owner"].finalize_round(task, r, H("w1"))
    assert env["admin"].get_task(task)["model_hash"] == H("w1")
    assert env["admin"].get_round(task, r)["status"] == RoundStatus.FINALIZED


def test_commit_rules(env):
    task = _task(env)
    a = _addrs(env)
    r = env["owner"].open_round(task, a[:2], WINDOW)
    env["trainers"][0].commit_update(task, r, H("u0"))
    for bad_call, reason in [
        (lambda: env["trainers"][0].commit_update(task, r, H("again")), "BadState"),     # double
        (lambda: env["trainers"][2].commit_update(task, r, H("x")), "Unauthorized"),      # not assigned
    ]:
        with pytest.raises(LedgerError) as err:
            bad_call()
        assert err.value.reason == reason
    env["advance"](WINDOW + 5)
    with pytest.raises(LedgerError) as err:
        env["trainers"][1].commit_update(task, r, H("late"))                              # late
    assert err.value.reason == "BadState"


def test_verdict_rules(env):
    task = _task(env)
    a = _addrs(env)
    r = env["owner"].open_round(task, a[:2], WINDOW)
    env["trainers"][0].commit_update(task, r, H("u0"))
    env["advance"](WINDOW + 5)
    env["owner"].lock_round(task, r)
    bad = [
        ([VerdictRecord(a[0], Outcome.ACCEPTED)], "BadInput"),                            # missing one
        ([VerdictRecord(a[0], Outcome.ABSENT), VerdictRecord(a[1], Outcome.ABSENT)], "BadInput"),
        ([VerdictRecord(a[0], Outcome.VIOLATION), VerdictRecord(a[1], Outcome.ABSENT)], "BadInput"),
    ]
    for verdicts, reason in bad:
        with pytest.raises(LedgerError) as err:
            env["verifier"].record_verdicts(task, r, verdicts)
        assert err.value.reason == reason
    with pytest.raises(LedgerError) as err:
        env["owner"].record_verdicts(task, r, [VerdictRecord(a[0], Outcome.ACCEPTED),
                                               VerdictRecord(a[1], Outcome.ABSENT)])
    assert err.value.reason == "Unauthorized"


def test_repeat_offender_is_barred(env):
    task = _task(env)
    a = _addrs(env)
    for _ in range(MAX_V):
        r = env["owner"].open_round(task, [a[0]], WINDOW)
        env["trainers"][0].commit_update(task, r, H(f"bad{r}"))
        env["owner"].lock_round(task, r)
        env["verifier"].record_verdicts(task, r, [VerdictRecord(a[0], Outcome.VIOLATION, H(f"ev{r}"))])
        env["owner"].finalize_round(task, r, H(f"w{r}"))
    with pytest.raises(LedgerError) as err:
        env["owner"].open_round(task, a, WINDOW)
    assert err.value.reason == "Barred"
