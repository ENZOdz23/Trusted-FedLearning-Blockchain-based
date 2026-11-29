// Everything the dashboard knows about the contracts lives here.
import { Contract, JsonRpcProvider, BrowserProvider, Wallet } from "ethers";

export const ROLES = { 1: "Trainer", 2: "Verifier", 4: "Task owner" };
export const OUTCOMES = ["Pending", "Accepted", "Excluded", "Violation", "Absent"];
export const STATUSES = ["None", "Open", "Locked", "Judged", "Finalized"];

export function roleNames(mask) {
  return Object.entries(ROLES).filter(([bit]) => mask & Number(bit)).map(([, n]) => n);
}

export const short = (h) => (h ? `${h.slice(0, 6)}…${h.slice(-4)}` : "");

async function json(path) {
  const r = await fetch(path, { cache: "no-store" });
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
}

export async function connect(rpcUrl) {
  const [deployment, regAbi, ledAbi] = await Promise.all([
    json("/contracts/deployment.json"),
    json("/contracts/ParticipantRegistry.json"),
    json("/contracts/TrainingLedger.json"),
  ]);
  const provider = new JsonRpcProvider(rpcUrl, undefined, { staticNetwork: true, polling: true });
  const registry = new Contract(deployment.ParticipantRegistry, regAbi, provider);
  const ledger = new Contract(deployment.TrainingLedger, ledAbi, provider);
  return { provider, registry, ledger, deployment, regAbi, ledAbi };
}

// Members, with roles, credits and violation counts.
export async function loadMembers({ registry, ledger }) {
  const addrs = await registry.allMembers();
  return Promise.all(addrs.map(async (a) => {
    const [p, credits, violations] = await Promise.all([
      registry.participants(a), ledger.credits(a), ledger.violations(a),
    ]);
    return { address: a, roles: Number(p[0]), active: p[1], org: p[2],
             credits: Number(credits), violations: Number(violations) };
  }));
}

export async function loadTasks({ ledger }) {
  const n = Number(await ledger.taskCount());
  const tasks = [];
  for (let id = 1; id <= n; id++) {
    const t = await ledger.tasks(id);
    // Task struct: owner, verifier, specHash, modelHash (current global model), numRounds,
    // finalizedRounds, reward, penalty, maxViolations.
    const finalized = Number(t[5]), numRounds = Number(t[4]);
    const next = finalized < numRounds ? Number((await ledger.getRound(id, finalized + 1)).status) : 0;
    tasks.push({ id, owner: t[0], verifier: t[1], specHash: t[2], modelHash: t[3],
                 numRounds, finalizedRounds: finalized,
                 currentRound: next !== 0 ? finalized + 1 : finalized,   // include a round in progress
                 reward: Number(t[6]), penalty: Number(t[7]), maxViolations: Number(t[8]) });
  }
  return tasks;
}

// One round: status, and per participant its commitment and outcome.
export async function loadRound({ ledger }, taskId, round) {
  const r = await ledger.getRound(taskId, round);
  const participants = [...r.participants];
  const rows = await Promise.all(participants.map(async (p) => {
    const [c, o] = await Promise.all([ledger.commitments(taskId, round, p), ledger.outcomes(taskId, round, p)]);
    const zero = /^0x0+$/.test(c[0]);
    return { trainer: p, updateHash: zero ? null : c[0], outcome: OUTCOMES[Number(o)] };
  }));
  return { round, status: STATUSES[Number(r.status)], deadline: Number(r.commitDeadline),
           commitCount: Number(r.commitCount), baseModelHash: r.baseModelHash, rows };
}

// Recent events of both contracts, newest first.
export async function loadEvents({ provider, registry, ledger }, fromBlock = 0) {
  const [a, b] = await Promise.all([registry.queryFilter("*", fromBlock), ledger.queryFilter("*", fromBlock)]);
  return [...a, ...b]
    .filter((e) => e.fragment)
    .sort((x, y) => y.blockNumber - x.blockNumber || y.index - x.index)
    .map((e) => ({ key: `${e.transactionHash}-${e.index}`, block: e.blockNumber, name: e.fragment.name,
                   args: Object.fromEntries(e.fragment.inputs.map((inp, i) => [inp.name, String(e.args[i])])) }));
}

// A signer for write calls: the browser wallet, or a local dev key typed in.
export async function getSigner(provider, devKey) {
  if (devKey) return new Wallet(devKey, provider);
  if (!window.ethereum) throw new Error("No browser wallet found: paste a local dev key instead.");
  return (await new BrowserProvider(window.ethereum).getSigner());
}

// Turns a revert into the contract's custom error name (NotAdmin, Unauthorized, ...).
export function revertReason(err, contract) {
  const data = err?.data ?? err?.info?.error?.data ?? err?.error?.data;
  try {
    if (data) return contract.interface.parseError(typeof data === "string" ? data : data.data)?.name;
  } catch { /* fall through */ }
  return err?.revert?.name ?? err?.shortMessage ?? err?.message ?? String(err);
}
