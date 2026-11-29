import { useCallback, useEffect, useState } from "react";
import { connect, getSigner, loadEvents, loadMembers, loadRound, loadTasks, revertReason, roleNames, short } from "./chain.js";

const DEFAULT_RPC = "http://127.0.0.1:8545";
const POLL_MS = 3000;

export default function App() {
  const [rpc, setRpc] = useState(DEFAULT_RPC);
  const [chain, setChain] = useState(null);
  const [error, setError] = useState("");
  const [block, setBlock] = useState(null);
  const [members, setMembers] = useState([]);
  const [tasks, setTasks] = useState([]);
  const [taskId, setTaskId] = useState(null);
  const [rounds, setRounds] = useState([]);
  const [events, setEvents] = useState([]);

  const doConnect = useCallback(async () => {
    setError("");
    try {
      const c = await connect(rpc);
      await c.provider.getBlockNumber();
      setChain(c);
    } catch (e) {
      setChain(null);
      setError(`Cannot reach the ledger: ${e.message}`);
    }
  }, [rpc]);

  useEffect(() => { doConnect(); }, []);           // eslint-disable-line react-hooks/exhaustive-deps

  const refresh = useCallback(async () => {
    if (!chain) return;
    try {
      const [b, m, t, ev] = await Promise.all([chain.provider.getBlockNumber(), loadMembers(chain),
                                               loadTasks(chain), loadEvents(chain)]);
      setBlock(b); setMembers(m); setTasks(t); setEvents(ev.slice(0, 200));
      const id = taskId ?? (t.length ? t[t.length - 1].id : null);
      if (id !== taskId) setTaskId(id);
      const task = t.find((x) => x.id === id);
      if (task) {
        const rs = [];
        for (let r = task.currentRound; r >= 1; r--) rs.push(await loadRound(chain, id, r));
        setRounds(rs);
      } else setRounds([]);
    } catch (e) {
      setError(e.message);
    }
  }, [chain, taskId]);

  useEffect(() => {
    refresh();
    const h = setInterval(refresh, POLL_MS);
    return () => clearInterval(h);
  }, [refresh]);

  const names = Object.fromEntries(members.map((m) => [m.address.toLowerCase(), m.org || short(m.address)]));
  const who = (a) => names[a?.toLowerCase()] ?? short(a);
  const task = tasks.find((t) => t.id === taskId);

  return (
    <div className="page">
      <header>
        <div>
          <h1>FedBl ledger</h1>
          <p className="muted">Federated training rounds, as recorded on-chain</p>
        </div>
        <div className="conn">
          <input value={rpc} onChange={(e) => setRpc(e.target.value)} aria-label="RPC URL" />
          <button onClick={doConnect}>Connect</button>
          <span className={`dot ${chain ? "on" : ""}`} />
          <span className="muted">{chain ? `block ${block ?? "…"}` : "not connected"}</span>
        </div>
      </header>
      {error && <div className="error">{error}</div>}

      {chain && (
        <>
          <section className="stats">
            <Stat label="Members" value={members.length} />
            <Stat label="Tasks" value={tasks.length} />
            <Stat label="Rounds finalized" value={task ? `${task.finalizedRounds} / ${task.numRounds}` : "–"} />
            <Stat label="Violations recorded" value={members.reduce((s, m) => s + m.violations, 0)} />
          </section>

          <div className="grid">
            <section className="card">
              <h2>Members</h2>
              <table>
                <thead><tr><th>Name</th><th>Address</th><th>Roles</th><th className="num">Credits</th><th className="num">Violations</th></tr></thead>
                <tbody>
                  {members.map((m) => (
                    <tr key={m.address} className={m.active ? "" : "inactive"}>
                      <td>{m.org || "–"}</td>
                      <td className="mono" title={m.address}>{short(m.address)}</td>
                      <td>{roleNames(m.roles).map((r) => <span key={r} className="tag">{r}</span>)}</td>
                      <td className={`num ${m.credits < 0 ? "neg" : ""}`}>{m.credits}</td>
                      <td className="num">{m.violations}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>

            <section className="card">
              <div className="row">
                <h2>Task</h2>
                <select value={taskId ?? ""} onChange={(e) => setTaskId(Number(e.target.value))}>
                  {tasks.map((t) => <option key={t.id} value={t.id}>Task {t.id}</option>)}
                </select>
              </div>
              {task ? (
                <dl className="kv">
                  <dt>Owner</dt><dd>{who(task.owner)}</dd>
                  <dt>Verifier</dt><dd>{who(task.verifier)}</dd>
                  <dt>Spec hash</dt><dd className="mono" title={task.specHash}>{short(task.specHash)}</dd>
                  <dt>Current model</dt><dd className="mono" title={task.modelHash}>{short(task.modelHash)}</dd>
                  <dt>Incentives</dt><dd>+{task.reward} accepted, −{task.penalty} violation, barred after {task.maxViolations || "∞"}</dd>
                </dl>
              ) : <p className="muted">No task yet.</p>}
            </section>
          </div>

          <section className="card">
            <h2>Rounds</h2>
            {rounds.length === 0 && <p className="muted">No rounds yet.</p>}
            {rounds.map((r) => (
              <details key={r.round} open={r.round === rounds[0]?.round}>
                <summary>
                  <b>Round {r.round}</b>
                  <span className={`status s-${r.status.toLowerCase()}`}>{r.status}</span>
                  <span className="muted">{r.commitCount}/{r.rows.length} committed · base model {short(r.baseModelHash)}</span>
                </summary>
                <table>
                  <thead><tr><th>Trainer</th><th>Committed update</th><th>Outcome</th></tr></thead>
                  <tbody>
                    {r.rows.map((x) => (
                      <tr key={x.trainer}>
                        <td>{who(x.trainer)}</td>
                        <td className="mono" title={x.updateHash ?? ""}>{x.updateHash ? short(x.updateHash) : <span className="muted">none</span>}</td>
                        <td><span className={`outcome o-${x.outcome.toLowerCase()}`}>{x.outcome}</span></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </details>
            ))}
          </section>

          <div className="grid">
            <AdminPanel chain={chain} onDone={refresh} />
            <section className="card">
              <h2>Events</h2>
              <ul className="events">
                {events.map((e) => (
                  <li key={e.key}>
                    <span className="muted mono">#{e.block}</span> <b>{e.name}</b>{" "}
                    <span className="muted">{describe(e, who)}</span>
                  </li>
                ))}
              </ul>
            </section>
          </div>
        </>
      )}
    </div>
  );
}

function Stat({ label, value }) {
  return <div className="stat"><div className="muted">{label}</div><div className="value">{value}</div></div>;
}

function describe(e, who) {
  const a = e.args;
  switch (e.name) {
    case "ParticipantSet": return `${a.org || who(a.account)} roles=${a.roles} active=${a.active}`;
    case "TaskCreated": return `task ${a.taskId} by ${who(a.owner)}`;
    case "RoundOpened": return `task ${a.taskId} round ${a.round}`;
    case "UpdateCommitted": return `${who(a.trainer)} round ${a.round}: ${short(a.updateHash)}`;
    case "RoundLocked": return `round ${a.round}, ${a.commitCount} commitments`;
    case "VerdictRecorded": return `${who(a.trainer)} round ${a.round}: ${["Pending","Accepted","Excluded","Violation","Absent"][Number(a.outcome)]}`;
    case "RoundFinalized": return `round ${a.round} → ${short(a.resultModelHash)}`;
    case "CreditsChanged": return `${who(a.trainer)} ${Number(a.delta) >= 0 ? "+" : ""}${a.delta} (total ${a.total})`;
    default: return "";
  }
}

// Write access, to show the contract's access control: only the admin may register.
function AdminPanel({ chain, onDone }) {
  const [account, setAccount] = useState("");
  const [org, setOrg] = useState("");
  const [roles, setRoles] = useState(1);
  const [devKey, setDevKey] = useState("");
  const [msg, setMsg] = useState("");

  async function submit(e) {
    e.preventDefault();
    setMsg("Sending…");
    try {
      const signer = await getSigner(chain.provider, devKey.trim());
      const tx = await chain.registry.connect(signer).setParticipant(account, roles, true, org);
      await tx.wait();
      setMsg(`Registered ${org || short(account)}.`);
      onDone();
    } catch (err) {
      setMsg(`Refused by the contract: ${revertReason(err, chain.registry)}`);
    }
  }

  return (
    <section className="card">
      <h2>Register a participant</h2>
      <p className="muted">Only the registry admin can do this; any other signer is refused by the contract (NotAdmin).</p>
      <form onSubmit={submit} className="form">
        <label>Address<input value={account} onChange={(e) => setAccount(e.target.value)} placeholder="0x…" required /></label>
        <label>Name<input value={org} onChange={(e) => setOrg(e.target.value)} placeholder="Hospital C" /></label>
        <label>Role
          <select value={roles} onChange={(e) => setRoles(Number(e.target.value))}>
            <option value={1}>Trainer</option><option value={2}>Verifier</option><option value={4}>Task owner</option>
          </select>
        </label>
        <label>Signer key (local dev chain only; empty = browser wallet)
          <input value={devKey} onChange={(e) => setDevKey(e.target.value)} type="password" placeholder="0x…" />
        </label>
        <button type="submit">Register</button>
      </form>
      {msg && <p className="note">{msg}</p>}
    </section>
  );
}
