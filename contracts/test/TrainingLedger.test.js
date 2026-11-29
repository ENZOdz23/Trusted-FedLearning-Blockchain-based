const { expect } = require("chai");
const { ethers } = require("hardhat");
const { loadFixture, time } = require("@nomicfoundation/hardhat-toolbox/network-helpers");

const TRAINER = 1, VERIFIER = 2, TASK_OWNER = 4;
const Outcome = { Pending: 0, Accepted: 1, Excluded: 2, Violation: 3, Absent: 4 };
const h = (s) => ethers.keccak256(ethers.toUtf8Bytes(s));   // any non-zero bytes32
const ZERO = ethers.ZeroHash;
const WINDOW = 60;                                          // commit window, seconds
const REWARD = 10, PENALTY = 50, MAX_VIOLATIONS = 2;

async function deploy() {
  const [admin, owner, verifier, t1, t2, t3, stranger] = await ethers.getSigners();
  const registry = await (await ethers.getContractFactory("ParticipantRegistry")).deploy();
  const ledger = await (await ethers.getContractFactory("TrainingLedger")).deploy(registry);
  await registry.setParticipant(owner, TASK_OWNER, true, "Coordinator Org");
  await registry.setParticipant(verifier, VERIFIER, true, "Verifier Org");
  for (const [i, t] of [t1, t2, t3].entries()) {
    await registry.setParticipant(t, TRAINER, true, `Trainer Org ${i + 1}`);
  }
  return { registry, ledger, admin, owner, verifier, t1, t2, t3, stranger };
}

async function withTask() {
  const f = await deploy();
  await f.ledger.connect(f.owner).createTask(f.verifier, h("spec"), h("w0"), 3, REWARD, PENALTY, MAX_VIOLATIONS);
  return { ...f, taskId: 1n };
}

async function withOpenRound() {
  const f = await withTask();
  await f.ledger.connect(f.owner).openRound(f.taskId, [f.t1, f.t2, f.t3], WINDOW);
  return f;
}

describe("ParticipantRegistry", () => {
  it("only the admin can register members", async () => {
    const { registry, stranger } = await loadFixture(deploy);
    await expect(registry.connect(stranger).setParticipant(stranger, TRAINER, true, "x"))
      .to.be.revertedWithCustomError(registry, "NotAdmin");
  });

  it("suspended members lose their roles", async () => {
    const { registry, t1 } = await loadFixture(deploy);
    expect(await registry.hasRole(t1, TRAINER)).to.equal(true);
    await registry.setParticipant(t1, TRAINER, false, "Trainer Org 1");
    expect(await registry.hasRole(t1, TRAINER)).to.equal(false);
  });

  it("lists every registered member", async () => {
    const { registry } = await loadFixture(deploy);
    expect((await registry.allMembers()).length).to.equal(5);
  });
});

describe("TrainingLedger: tasks", () => {
  it("only a task owner can create a task, with a real verifier", async () => {
    const { ledger, owner, verifier, t1 } = await loadFixture(deploy);
    await expect(ledger.connect(t1).createTask(verifier, h("s"), h("w"), 1, 1, 1, 0))
      .to.be.revertedWithCustomError(ledger, "Unauthorized");
    await expect(ledger.connect(owner).createTask(t1, h("s"), h("w"), 1, 1, 1, 0))
      .to.be.revertedWithCustomError(ledger, "BadInput");
    await expect(ledger.connect(owner).createTask(verifier, h("s"), h("w"), 1, 1, 1, 0))
      .to.emit(ledger, "TaskCreated");
  });
});

describe("TrainingLedger: rounds", () => {
  it("refuses the verifier, duplicates and non-trainers as participants", async () => {
    const { registry, ledger, owner, verifier, t1, stranger, taskId } = await loadFixture(withTask);
    await registry.setParticipant(verifier, VERIFIER | TRAINER, true, "Verifier Org");
    await expect(ledger.connect(owner).openRound(taskId, [verifier], WINDOW))
      .to.be.revertedWithCustomError(ledger, "BadInput");
    await expect(ledger.connect(owner).openRound(taskId, [t1, t1], WINDOW))
      .to.be.revertedWithCustomError(ledger, "BadInput");
    await expect(ledger.connect(owner).openRound(taskId, [stranger], WINDOW))
      .to.be.revertedWithCustomError(ledger, "BadInput");
  });

  it("only the owner opens rounds, and a suspended owner cannot act", async () => {
    const { registry, ledger, owner, t1, taskId } = await loadFixture(withTask);
    await expect(ledger.connect(t1).openRound(taskId, [t1], WINDOW))
      .to.be.revertedWithCustomError(ledger, "Unauthorized");
    await registry.setParticipant(owner, TASK_OWNER, false, "Coordinator Org");
    await expect(ledger.connect(owner).openRound(taskId, [t1], WINDOW))
      .to.be.revertedWithCustomError(ledger, "Unauthorized");
  });

  it("accepts one commitment per assigned trainer, before the deadline", async () => {
    const { ledger, t1, t2, stranger, taskId } = await loadFixture(withOpenRound);
    await expect(ledger.connect(t1).commitUpdate(taskId, 1, h("u1"), ZERO))
      .to.emit(ledger, "UpdateCommitted");
    await expect(ledger.connect(t1).commitUpdate(taskId, 1, h("u1b"), ZERO))
      .to.be.revertedWithCustomError(ledger, "BadState");              // double commit
    await expect(ledger.connect(stranger).commitUpdate(taskId, 1, h("x"), ZERO))
      .to.be.revertedWithCustomError(ledger, "Unauthorized");          // not assigned
    await time.increase(WINDOW + 1);
    await expect(ledger.connect(t2).commitUpdate(taskId, 1, h("u2"), ZERO))
      .to.be.revertedWithCustomError(ledger, "BadState");              // late
  });

  it("cannot lock early unless everyone committed", async () => {
    const { ledger, owner, t1, t2, t3, taskId } = await loadFixture(withOpenRound);
    await ledger.connect(t1).commitUpdate(taskId, 1, h("u1"), ZERO);
    await expect(ledger.connect(owner).lockRound(taskId, 1))
      .to.be.revertedWithCustomError(ledger, "BadState");
    await ledger.connect(t2).commitUpdate(taskId, 1, h("u2"), ZERO);
    await ledger.connect(t3).commitUpdate(taskId, 1, h("u3"), ZERO);
    await expect(ledger.connect(owner).lockRound(taskId, 1)).to.emit(ledger, "RoundLocked");
  });

  it("can lock after the deadline with missing commitments", async () => {
    const { ledger, owner, t1, taskId } = await loadFixture(withOpenRound);
    await ledger.connect(t1).commitUpdate(taskId, 1, h("u1"), ZERO);
    await time.increase(WINDOW + 1);
    await expect(ledger.connect(owner).lockRound(taskId, 1))
      .to.emit(ledger, "RoundLocked").withArgs(taskId, 1, 1);
  });
});

describe("TrainingLedger: verdicts and credits", () => {
  async function lockedWithTwoCommits() {
    const f = await withOpenRound();
    await f.ledger.connect(f.t1).commitUpdate(f.taskId, 1, h("u1"), ZERO);
    await f.ledger.connect(f.t2).commitUpdate(f.taskId, 1, h("u2"), ZERO);
    await time.increase(WINDOW + 1);
    await f.ledger.connect(f.owner).lockRound(f.taskId, 1);
    return f;
  }

  it("only the task's verifier records verdicts, once the round is locked", async () => {
    const f = await loadFixture(lockedWithTwoCommits);
    const v = [[f.t1.address, Outcome.Accepted, ZERO], [f.t2.address, Outcome.Accepted, ZERO],
               [f.t3.address, Outcome.Absent, ZERO]];
    await expect(f.ledger.connect(f.owner).recordVerdicts(f.taskId, 1, v))
      .to.be.revertedWithCustomError(f.ledger, "Unauthorized");
  });

  it("requires exactly one verdict per participant, ABSENT iff nothing committed", async () => {
    const f = await loadFixture(lockedWithTwoCommits);
    const L = f.ledger.connect(f.verifier);
    await expect(L.recordVerdicts(f.taskId, 1, [[f.t1.address, Outcome.Accepted, ZERO]]))
      .to.be.revertedWithCustomError(f.ledger, "BadInput");            // missing verdicts
    await expect(L.recordVerdicts(f.taskId, 1, [[f.t1.address, Outcome.Absent, ZERO],
      [f.t2.address, Outcome.Accepted, ZERO], [f.t3.address, Outcome.Absent, ZERO]]))
      .to.be.revertedWithCustomError(f.ledger, "BadInput");            // committed but ABSENT
    await expect(L.recordVerdicts(f.taskId, 1, [[f.t1.address, Outcome.Accepted, ZERO],
      [f.t2.address, Outcome.Accepted, ZERO], [f.t3.address, Outcome.Excluded, ZERO]]))
      .to.be.revertedWithCustomError(f.ledger, "BadInput");            // not committed but not ABSENT
  });

  it("a VIOLATION needs evidence", async () => {
    const f = await loadFixture(lockedWithTwoCommits);
    await expect(f.ledger.connect(f.verifier).recordVerdicts(f.taskId, 1, [
      [f.t1.address, Outcome.Violation, ZERO], [f.t2.address, Outcome.Accepted, ZERO],
      [f.t3.address, Outcome.Absent, ZERO]])).to.be.revertedWithCustomError(f.ledger, "BadInput");
  });

  it("applies credits: +reward / 0 / -penalty / 0", async () => {
    const f = await loadFixture(lockedWithTwoCommits);
    await expect(f.ledger.connect(f.verifier).recordVerdicts(f.taskId, 1, [
      [f.t1.address, Outcome.Accepted, ZERO], [f.t2.address, Outcome.Violation, h("evidence")],
      [f.t3.address, Outcome.Absent, ZERO]]))
      .to.emit(f.ledger, "CreditsChanged").withArgs(f.t1.address, REWARD, REWARD);
    expect(await f.ledger.credits(f.t1)).to.equal(REWARD);
    expect(await f.ledger.credits(f.t2)).to.equal(-PENALTY);
    expect(await f.ledger.credits(f.t3)).to.equal(0);
    expect(await f.ledger.violations(f.t2)).to.equal(1);
  });

  it("finalizing updates the task's model hash and opens the way to the next round", async () => {
    const f = await loadFixture(lockedWithTwoCommits);
    await f.ledger.connect(f.verifier).recordVerdicts(f.taskId, 1, [
      [f.t1.address, Outcome.Accepted, ZERO], [f.t2.address, Outcome.Excluded, ZERO],
      [f.t3.address, Outcome.Absent, ZERO]]);
    await expect(f.ledger.connect(f.owner).finalizeRound(f.taskId, 1, h("w1")))
      .to.emit(f.ledger, "RoundFinalized").withArgs(f.taskId, 1, h("w1"));
    expect((await f.ledger.tasks(f.taskId)).modelHash).to.equal(h("w1"));
    await expect(f.ledger.connect(f.owner).openRound(f.taskId, [f.t1], WINDOW))
      .to.emit(f.ledger, "RoundOpened");
    expect((await f.ledger.getRound(f.taskId, 2)).baseModelHash).to.equal(h("w1"));
  });
});

describe("TrainingLedger: repeat offenders", () => {
  it("bars a trainer after maxViolations", async () => {
    const f = await loadFixture(withTask);
    for (let r = 1; r <= MAX_VIOLATIONS; r++) {
      await f.ledger.connect(f.owner).openRound(f.taskId, [f.t1], WINDOW);
      await f.ledger.connect(f.t1).commitUpdate(f.taskId, r, h(`bad${r}`), ZERO);
      await f.ledger.connect(f.owner).lockRound(f.taskId, r);
      await f.ledger.connect(f.verifier).recordVerdicts(f.taskId, r,
        [[f.t1.address, Outcome.Violation, h(`ev${r}`)]]);
      await f.ledger.connect(f.owner).finalizeRound(f.taskId, r, h(`w${r}`));
    }
    expect(await f.ledger.isBarred(f.taskId, f.t1)).to.equal(true);
    await expect(f.ledger.connect(f.owner).openRound(f.taskId, [f.t1, f.t2], WINDOW))
      .to.be.revertedWithCustomError(f.ledger, "Barred").withArgs(f.t1.address);
  });
});
