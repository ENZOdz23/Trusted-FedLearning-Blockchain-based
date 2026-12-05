# FedBl: Trusted Federated Learning on a Blockchain

Several institutions (hospitals, banks, universities) train **one shared model
without sharing their data**. Each one trains locally and sends only model
updates. A private Ethereum blockchain keeps a record that no single party
controls:

- who was assigned to each training round;
- the hash of the update each participant committed, signed with its own key;
- how each submission was judged: **accepted**, **excluded**, **violation** or **absent**;
- the non-transferable points each participant earned (+10 accepted, −50 violation).

Weights and data never go on-chain, only their hashes.

Course project, *Introduction to Blockchain* (Prof. Noureddine Lasla), ENSIA, 2026.

| Document | What it covers |
|---|---|
| [`report/main.pdf`](report/main.pdf) | The project report: threat model, why a blockchain, design, security, limitations |
| [`report/code_guide.pdf`](report/code_guide.pdf) | How the code works, module by module, and how to extend it |

---

## Contents
1. [How it works in one minute](#how-it-works-in-one-minute)
2. [Requirements](#requirements)
3. [Installation](#installation)
4. [Quick start (no blockchain needed)](#quick-start-no-blockchain-needed)
5. [Full demo: real contracts and the dashboard](#full-demo-real-contracts-and-the-dashboard)
6. [Simulating attacks](#simulating-attacks)
7. [Running the experiments](#running-the-experiments)
8. [Configuration](#configuration)
9. [Tests](#tests)
10. [Private Besu network (optional)](#private-besu-network-optional)
11. [Project structure](#project-structure)
12. [Troubleshooting](#troubleshooting)
13. [Security notes](#security-notes)

---

## How it works in one minute

Each round follows the same steps, enforced by the smart contract:

1. **Open**: the coordinator opens a round for the registered trainers, with a commit deadline.
2. **Train**: each trainer checks that the global model it received has the hash recorded
   on-chain, then trains on its own private data.
3. **Commit**: each trainer records the hash of its update on-chain, signed with its own key,
   and sends the update with a signed delivery message.
4. **Lock**: no more commitments are accepted.
5. **Judge**: the verifier checks every submission and records one outcome per trainer.
   The contract updates the points.
6. **Finalize**: accepted updates are averaged (FedAvg), and the hash of the new model is recorded.

Cheating that can be **proven** is penalised: sending a different update than the one
committed, lying about the number of samples, or sending an update far too large. Behaviour
that is only **suspicious** (free-riding, outliers) is excluded from the average without
a penalty.

---

## Requirements

| Tool | Version | Used for |
|---|---|---|
| Python | 3.10 to 3.13 | Federated learning, protocol, experiments |
| Node.js | 18 or newer (with npm) | Smart contracts (Hardhat), dashboard |
| Git | any | Cloning the repository |
| Docker | optional | Only for the private Besu network |

Everything runs on one machine, on CPU. No GPU and no real cryptocurrency are needed.

---

## Installation

```bash
git clone https://github.com/ENZOdz23/Trusted-FedLearning-Blockchain-based.git
cd Trusted-FedLearning-Blockchain-based
```

**Python environment** (conda shown; `python -m venv .venv` works too):
```bash
conda create -n fedbl python=3.11 -y
conda activate fedbl
pip install -r requirements.txt
```
> On a machine without a GPU, you can install the smaller CPU build of PyTorch first:
> `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`

**Smart contracts:**
```bash
cd contracts
npm install
npx hardhat compile      # downloads the Solidity compiler the first time
npx hardhat test         # 15 contract tests should pass
cd ..
```

**Dashboard** (only needed for the full demo):
```bash
cd frontend
npm install
cd ..
```

**Check that everything works:**
```bash
python -m pytest tests -q      # about 15 s, no download needed
```

---

## Quick start (no blockchain needed)

The fastest way to see a federation run. The ledger is an in-memory copy of the contract
rules, so nothing else needs to be started.

```bash
python run.py --rounds 3
```

The first run downloads MNIST (about 12 MB) into `data/`. Each round prints one line with
the test loss and accuracy and the number of accepted, excluded, violating and absent
nodes, for example:
```
round 1: loss=..., accuracy=..., update_norm_mean=..., update_norm_max=... | accepted 10, excluded 0, violation 0, absent 0 | ...s
```
At the end it prints the points of each node. Results are written to `results/` (one CSV
row per round) and models to `storage/`.

The same rounds inside Flower's simulation engine:
```bash
python run.py --mode flower --rounds 3
```

---

## Full demo: real contracts and the dashboard

This runs the federation on the real Solidity contracts and shows it live in the browser.
Use **three terminals**, all starting in the project folder.

**Terminal 1: start a local blockchain**
```bash
cd contracts
npx hardhat node
```
Leave it running. It listens on `http://127.0.0.1:8545`.

**Terminal 2: run a federation on it**
```bash
python run.py --deployment configs/deployment/hardhat.yaml --rounds 3
```
The contracts are deployed automatically at the start. Their addresses are written to
`flchain/ledger/abi/deployment.json`, which the dashboard reads.

To see a penalty, run an attack instead:
```bash
python run.py --deployment configs/deployment/hardhat.yaml --experiment configs/experiments/attack_equivocation.yaml --rounds 3
```

**Terminal 3: start the dashboard**
```bash
cd frontend
npm run dev
```
Open <http://localhost:5173>. You will see:
- the members, with their roles, points and violations;
- the task: owner, verifier, specification hash, current model hash, incentives;
- every round, with each trainer's committed hash and outcome;
- the live list of contract events.

**Access control demo:** in "Register a participant", enter any address and, as signer key,
the key of a trainer, for example Hardhat's account #3:
`0x7c852118294e51e653712a81e05800f419141751be58f605c371e15141b007a6`.
The contract refuses it with `NotAdmin`. With the admin's key (account #0,
`0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80`), it works.
These are Hardhat's public test keys: **never use them on a real network.**

> If you restart `npx hardhat node`, the chain starts empty: run a federation again, then
> restart `npm run dev` so the dashboard copies the new contract addresses.

---

## Simulating attacks

An experiment file changes only part of the task. A share of the nodes, chosen by the seed,
runs the attack.

| Command | Attack | Expected outcome |
|---|---|---|
| `python run.py --experiment configs/experiments/attack_equivocation.yaml` | 20% deliver a different update than they committed | **Violation** (−50), barred after 2 |
| `python run.py --experiment configs/experiments/attack_free_rider.yaml` | 30% send the model back without training | **Excluded** (no points, no penalty) |
| `python run.py --experiment configs/experiments/attack_sign_flip.yaml` | 30% send reversed, amplified updates | **Excluded** by Krum, **violation** if over the norm bound |
| `python run.py --experiment configs/experiments/privacy_masking.yaml` | no attack; updates are masked | Same accuracy; the coordinator never sees individual updates |
| `python run.py --experiment configs/experiments/non_iid.yaml` | no attack; non-IID data | Slower learning |

Add `--rounds 3` to any command for a shorter run, and
`--deployment configs/deployment/hardhat.yaml` to run it on the real contracts.

Available attacks (`attack.behavior.name`): `free_rider`, `lazy`, `noise`, `label_flip`,
`sign_flip`, `scaling`, `sample_inflation`, `equivocator`, `replay` (`noise` for modified
replay), `colluder` (`noise` for modified copying), `dropout` (`p`).

**A dishonest server** (experiments only): `server_attack: {name: <attack>, target: <node index>}` with
`split_view` (the target gets a different model), `false_violation` (the verifier penalizes
an honest trainer with made-up evidence), `biased_aggregation` (an accepted update is
silently left out) or `collusion` (the verifier accepts every update).

**Offline audit:** with `audit: {enabled: true}` in the task, every delivered update is
kept and, after the run, `flchain/audit.py` re-checks every round from the chain and the
stored files only: base model hash, each accepted update against its commitment and the
spec's norm bound, the aggregate against the finalized hash, and the evidence behind each
penalty. Results go to `<run>_audit.csv`.
Available checks (`plugins.verifiers`): `shape_check`, `norm_bound`, `norm_outlier`,
`near_zero`, `similarity` (`max_cosine`, `pairwise`, `check_history`), `krum`, `accept_all`.

---

## Running the experiments

All the report's experiments are listed in `configs/matrix.yaml`: 10 studies, 56 runs,
10 rounds each (3 for scaling). On a laptop CPU, a 10-node MNIST round takes about 35 s, so
a run takes about 6 minutes and the whole matrix about 2.5 hours on one core.

```bash
python -m flchain.experiments.runner --dry-run                    # list the runs, run nothing
python -m flchain.experiments.runner --smoke                      # tiny synthetic runs (~2 min): checks the harness
python -m flchain.experiments.runner --study baseline             # one study (needs `npx hardhat node`)
python -m flchain.experiments.runner --study defense,fraction     # several studies
python -m flchain.experiments.report_figures results/experiments report   # report figures + LaTeX tables
```
Two studies can run at the same time in two terminals (different `--study`), which uses
two CPU cores. Run `baseline` alone if you want clean timings.

| Study | Question |
|---|---|
| `baseline` | Normal (centralized) training vs federated learning without and with a blockchain: same accuracy? what does the blockchain cost in time and gas? |
| `scaling` | How does the on-chain cost grow with 5, 10, 20 trainers? (Hardhat) |
| `defense` | Does each check catch its attack, and with which outcome? |
| `fraction` | How does accuracy change with 10% to 40% attackers? |
| `privacy` | Does masking change accuracy or time? |
| `heterogeneity` | Effect of non-IID data |
| `threats_nodes`, `threats_extra` | Noise, lazy training, replay, colluders, modified replay/copying, dropouts |
| `threats_server` | Split view, false verdicts, biased aggregation, collusion, dropouts under masking, with the audit |
| `seeds` | Key runs repeated with seeds 43 and 44 (`--seed 43` runs one seed) |

Each run writes to `results/experiments/<study>/`: a CSV per round, a CSV per node and round
(outcome, points, attacker or not), and on Hardhat the gas per contract function. The
`summary_*.csv` files have one row per run, with the final accuracy, detection rate,
false-exclusion rate and final points of honest and attacking nodes.

## Configuration

The code separates **what runs** from **where it runs**.

| File | Role |
|---|---|
| `configs/task.yaml` | **What** runs: data, model, training, aggregation, incentives, checks, attacks. Identical on every node; its hash is recorded on-chain. |
| `configs/deployment/local.yaml` | **Where**: in-memory ledger (default, fastest) |
| `configs/deployment/null.yaml` | No blockchain at all (baseline for the overhead study) |
| `configs/deployment/hardhat.yaml` | Real contracts on a local Hardhat chain |
| `configs/deployment/besu.yaml` | Real contracts on a private Besu network |
| `configs/experiments/*.yaml` | Only what changes from the task |
| `configs/matrix.yaml` | The experiment matrix |

Every option of `run.py`:
```
python run.py [--mode local|flower] [--task FILE] [--deployment FILE]
              [--node FILE] [--experiment FILE] [--rounds N]
```

Main task settings:
```yaml
federation: {num_nodes: 10, rounds: 20, commit_window: 30}
aggregation: {name: fedavg}            # or median, trimmed_mean
incentives: {reward: 10, penalty: 50, max_violations: 2}
checks: {max_update_norm: 50.0}        # round discarded if the new model moves further
plugins:
  verifiers: [{name: shape_check}]     # chained; the worst outcome wins
  privacy: {name: none}                # or pairwise_mask
attack: {behavior: null, fraction: 0.0}
```
> YAML tip: write decimals in full (`0.001`, not `1e-3`).

---

## Tests

```bash
python -m pytest tests -q                        # 38 Python tests, synthetic data, ~1 min
cd contracts && npx hardhat test                 # 15 contract tests
```
To also check that the Python copy of the rules matches the deployed contracts (7 more tests),
start `npx hardhat node`, then:
```bash
# Linux / macOS
FLCHAIN_TEST_RPC=http://127.0.0.1:8545 python -m pytest tests/test_ledger_conformance.py -q
# Windows PowerShell
$env:FLCHAIN_TEST_RPC="http://127.0.0.1:8545"; python -m pytest tests/test_ledger_conformance.py -q
```

---

## Private Besu network (optional)

Four Hyperledger Besu validators with QBFT consensus (tolerates one faulty validator),
zero gas price. Needs Docker. **These scripts are written but have not been run yet.**

```bash
cd deploy/besu
./setup.sh               # genesis file + 4 validator keys (once)
docker compose up -d     # RPC on http://127.0.0.1:8545
./check.sh               # block number grows, 3 peers, 4 validators
cd ../..
python run.py --deployment configs/deployment/besu.yaml --rounds 3
```
Stop Hardhat first: both use port 8545. Details in [`deploy/besu/README.md`](deploy/besu/README.md).

---

## Project structure

```
contracts/          Solidity contracts (ParticipantRegistry, TrainingLedger), Hardhat tests
flchain/
  core/             component registry, configs, seeds, identities and signatures, shared types
  crypto/           canonical weight format, hashing, fixed point
  data/ models/ training/ aggregation/    the machine learning parts, chosen by name
  ledger/           ledger interface: memory, none, web3 (the contracts); deploy script
  storage/          off-chain storage of models, updates and evidence
  plugins/          verifiers (checks), privacy (masking), behaviors (attacks)
  node/             what a trainer does in a round
  coordinator/      what the coordinator and verifier do in a round
  fl/               wiring; plain local loop and Flower apps
  experiments/      experiment runner and plots
frontend/           React + ethers.js dashboard
deploy/besu/        private QBFT network
configs/            task, deployments, experiments, experiment matrix
tests/              Python tests
report/             report and code guide (PDF + LaTeX)
run.py              entry point
```

To add a check, an attack, a dataset or an aggregator: write one class with
`@register("<kind>", "<name>")` and select it by name in a config. See the
"Extending the Code" section of [`report/code_guide.pdf`](report/code_guide.pdf).

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Cannot reach blockchain node at http://127.0.0.1:8545` | Start `npx hardhat node` in `contracts/` first. |
| Dashboard shows "Cannot reach the ledger" or `could not decode result data` | The addresses are from an older chain. Run a federation on Hardhat, then restart `npm run dev`. |
| Port 8545 already in use | Another Hardhat or Besu node is running: stop it. |
| `npx hardhat compile` cannot download the compiler | It needs internet access the first time (binaries.soliditylang.org). |
| Many nodes are **absent** | The commit window is too short for all nodes to train one after another: raise `federation.commit_window` (120 s by default). |
| More than 17 trainers on Hardhat fail to commit | `npx hardhat node` must be started with the project's `hardhat.config.js` (50 funded accounts), from the `contracts/` folder. |
| The coordinator says "waiting Ns for the commit deadline" | A node did not commit; the contract makes the coordinator wait until the deadline. This is expected. |
| `No ledger named 'None'` | Use `name: none`, not `name: null`: YAML reads `null` as empty. |
| Training is slow | Runs are deterministic, so one CPU thread is used. Use `--rounds 3`, or fewer nodes in `federation.num_nodes`. |
| `KeyError` / `TypeError` from a config | A component name or argument is misspelled; the error lists the available names. |

---

## Security notes

- Private keys never go in config files. Local runs use Hardhat's **public** development
  mnemonic, for local chains only. Real deployments read keys from `.env` (template:
  `.env.example`), which git ignores.
- Every transaction is signed locally by the account it belongs to.
- The contracts hold no ether and the points cannot be transferred.
- Known limits (honest training cannot be proven with private data, the coordinator is
  trusted for liveness, masking disables per-update checks, and more) are listed in the
  report's *Limitations* section.
