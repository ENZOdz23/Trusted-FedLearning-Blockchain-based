"""Figures (PDF) and LaTeX tables for the report, from results/experiments.

    python -m flchain.experiments.report_figures results/experiments report

Writes report/figures/exp_*.pdf and report/tables/exp_*.tex. Every number in
the tables is read from the CSVs; nothing is typed by hand.
"""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

# Categorical palette, fixed order (validated for colour-vision deficiencies).
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "^", "D"]
INK, GRID = "#1d2433", "#e3e6eb"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#9aa1ad", "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "lines.linewidth": 2, "savefig.bbox": "tight"})


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def col(rows, key, cast=float):
    return [cast(r[key]) for r in rows if r.get(key) not in (None, "")]


def fmt(x, digits=3, pct=False):
    if x in (None, ""):
        return "--"
    x = float(x)
    return f"{100 * x:.1f}\\%" if pct else f"{x:.{digits}f}"


class Results:
    def __init__(self, root: Path):
        self.root = root
        self.summary = {}
        for p in root.glob("summary*.csv"):
            if p.name == "summary_mean.csv":
                continue
            for r in read(p):
                self.summary[(r["study"], r["run"])] = r

    def rounds(self, study, run, seed=42):
        return read(self.root / study / f"{run}_seed{seed}.csv")

    def nodes(self, study, run, seed=42):
        return read(self.root / study / f"{run}_seed{seed}_nodes.csv")

    def gas(self, study, run, seed=42):
        return read(self.root / study / f"{run}_seed{seed}_gas.csv")

    def s(self, study, run):
        return self.summary.get((study, run), {})


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=160)
    plt.close(fig)


def table(out: Path, name: str, header: list[str], rows: list[list[str]], align: str):
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / f"{name}.tex").write_text("\n".join(lines) + "\n")


def line_chart(series, ylabel, title, path_out, name, ylim=None, xlabel="round"):
    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    for i, (label, xs, ys) in enumerate(series):
        ax.plot(xs, ys, color=C[i % 4], marker=MARKERS[i % 4], markersize=4.5, label=label)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(fontsize=8, loc="lower right")
    save(fig, path_out, name)


# ----------------------------------------------------------------------------- studies
def baseline(R: Results, figs: Path, tabs: Path):
    runs = [("centralized", "Centralized (normal training)"), ("fl_no_ledger", "FL, no blockchain"),
            ("fl_memory_ledger", "FL, contract rules in memory"), ("fl_hardhat", "FL, real contracts (Hardhat)")]
    data = {r: R.rounds("baseline", r) for r, _ in runs}
    if not data["centralized"] or not data["fl_no_ledger"]:
        return
    fl_hashes = {r: tuple(x["global_hash"] for x in data[r]) for r, _ in runs[1:] if data[r]}
    identical = len(set(fl_hashes.values())) == 1
    series = [(runs[0][1], col(data["centralized"], "round", int), col(data["centralized"], "accuracy"))]
    label = "Federated learning (identical with every ledger)" if identical else runs[1][1]
    series.append((label, col(data["fl_no_ledger"], "round", int), col(data["fl_no_ledger"], "accuracy")))
    line_chart(series, "test accuracy", "Normal training vs federated learning (MNIST)", figs, "exp_baseline_accuracy",
               xlabel="round (federated) / epoch (centralized)")

    rows = []
    for r, label in runs:
        d = data[r]
        if not d:
            continue
        g = col(d, "gas_used")
        rows.append([label, fmt(d[-1]["accuracy"], pct=True), fmt(sum(col(d, "seconds")) / len(d), 1),
                     fmt(sum(col(d, "ledger_seconds")) / len(d), 2) if col(d, "ledger_seconds") else "--",
                     f"{sum(g) / len(g):,.0f}".replace(",", "\\,") if g else "--",
                     f"{sum(col(d, 'txs')) / len(d):.0f}" if col(d, "txs") else "--"])
    table(tabs, "exp_baseline", ["Setting", "Acc.", "s/round", "ledger s", "gas/round", "tx/round"],
          rows, "lrrrrr")
    (tabs / "exp_baseline_hashes.tex").write_text(
        ("identical" if identical else "different") + "\n")

    gas = R.gas("baseline", "fl_hardhat")
    if gas:
        table(tabs, "exp_gas_functions", ["Contract function", "calls", "gas per call"],
              [[f"\\texttt{{{g['function']}}}", g["calls"], f"{int(g['gas_per_call']):,}".replace(",", "\\,")]
               for g in sorted(gas, key=lambda g: -int(g["gas_per_call"]))], "lrr")

    # time per round, with and without the ledger
    labels, secs = [], []
    for r, label in runs[1:]:
        if data[r]:
            labels.append(label.replace("FL, ", "").replace(" (Hardhat)", "\n(Hardhat)"))
            secs.append(sum(col(data[r], "seconds")) / len(data[r]))
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    bars = ax.barh(labels[::-1], secs[::-1], color=C[0], height=0.55)
    for b, v in zip(bars, secs[::-1]):
        ax.text(v, b.get_y() + b.get_height() / 2, f"  {v:.1f} s", va="center", fontsize=8, color=INK)
    ax.set(xlabel="mean seconds per round (10 nodes, training included)", title="Time per round")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(secs) * 1.25)
    save(fig, figs, "exp_overhead_time")


def scaling(R: Results, figs: Path, tabs: Path):
    pts = []
    for n in (5, 10, 20):
        d = R.rounds("scaling", f"nodes_{n}")
        if d:
            pts.append((n, sum(col(d, "gas_used")) / len(d), sum(col(d, "txs")) / len(d),
                        sum(col(d, "ledger_seconds")) / len(d), sum(col(d, "seconds")) / len(d)))
    if not pts:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for ax, k, lab, scale, unit in ((axes[0], 1, "gas per round (millions)", 1e6, "M"),
                                    (axes[1], 2, "transactions per round", 1, "")):
        ys = [p[k] / scale for p in pts]
        ax.plot([p[0] for p in pts], ys, color=C[0], marker="o", markersize=5)
        for p, y in zip(pts, ys):
            ax.annotate(f"{y:.2f}{unit}" if unit else f"{y:.0f}", (p[0], y), textcoords="offset points",
                        xytext=(-4, 7), ha="right", fontsize=7.5, color=INK)
        ax.set(xlabel="number of trainers", title=lab, xticks=[p[0] for p in pts])
        ax.set_ylim(0, max(ys) * 1.25)
    save(fig, figs, "exp_scaling")
    table(tabs, "exp_scaling", ["Trainers", "gas / round", "tx / round", "ledger s / round", "s / round"],
          [[str(p[0]), f"{p[1]:,.0f}".replace(",", "\\,"), f"{p[2]:.0f}", f"{p[3]:.2f}", f"{p[4]:.1f}"] for p in pts],
          "rrrrr")


DEFENSE = [
    ("free_rider", "Free-riding", "near-zero check"),
    ("sign_flip_no_defense", "Sign flip", "none"),
    ("sign_flip_krum", "Sign flip", "Krum"),
    ("sign_flip_median", "Sign flip", "median aggregation"),
    ("sign_flip_norm_checks", "Sign flip", "norm checks"),
    ("scaling_no_defense", "Scaling", "none"),
    ("scaling_norm_checks", "Scaling", "norm checks"),
    ("label_flip_no_defense", "Label flip", "none"),
    ("label_flip_krum", "Label flip", "Krum"),
    ("equivocation", "Equivocation (20\\%)", "protocol check"),
    ("sample_inflation", "Sample inflation (20\\%)", "protocol check"),
]


def defense(R: Results, figs: Path, tabs: Path, honest_acc):
    rows, bars = [], []
    for run, attack, check in DEFENSE:
        s = R.s("defense", run)
        if not s or s.get("status") != "ok":
            continue
        rows.append([attack, check, fmt(s["final_accuracy"], pct=True), fmt(s.get("detection_rate"), pct=True),
                     fmt(s.get("violation_rate_malicious"), pct=True), fmt(s.get("false_exclusion_rate"), pct=True),
                     fmt(s.get("points_honest_mean"), 0), fmt(s.get("points_malicious_mean"), 0)])
        bars.append((f"{attack.replace(chr(92) + '%', '%')}: {check}", float(s["final_accuracy"])))
    if not rows:
        return
    table(tabs, "exp_defense", ["Attack", "Defense", "Acc.", "Det.", "Pen.", "F.\\,excl.", "Pts H", "Pts A"],
          rows, "llrrrrrr")
    fig, ax = plt.subplots(figsize=(6.2, 0.32 * len(bars) + 0.9))
    labels = [b[0] for b in bars][::-1]
    vals = [100 * b[1] for b in bars][::-1]
    hb = ax.barh(labels, vals, color=C[0], height=0.6)
    for b, v in zip(hb, vals):
        ax.text(v, b.get_y() + b.get_height() / 2, f" {v:.1f}%", va="center", fontsize=7.5, color=INK)
    if honest_acc:
        ax.axvline(100 * honest_acc, color=INK, linewidth=1, linestyle=(0, (3, 2)))
        ax.annotate(f"no attack: {100 * honest_acc:.1f}%", xy=(100 * honest_acc, 1), xycoords=("data", "axes fraction"),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set(xlabel="final test accuracy after 10 rounds (%)", xlim=(0, 112),
           title="Accuracy under attack (30% attackers unless noted)\n")
    ax.grid(axis="y", visible=False)
    save(fig, figs, "exp_defense_accuracy")


def fraction(R: Results, figs: Path, tabs: Path, honest_acc):
    pts = []
    for p in (10, 20, 30, 40):
        s = R.s("fraction", f"sign_flip_krum_{p}")
        if s and s.get("status") == "ok":
            pts.append((p, float(s["final_accuracy"]), s.get("detection_rate"), s.get("false_exclusion_rate")))
    if not pts:
        return
    xs = [0] + [p[0] for p in pts]
    ys = [100 * (honest_acc or 0)] + [100 * p[1] for p in pts]
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    ax.plot(xs, ys, color=C[0], marker="o", markersize=5)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 7) if y > 50 else (12, 4),
                    ha="center" if y > 50 else "left", fontsize=7.5)
    ax.set(xlabel="share of attacking trainers (%)", ylabel="final test accuracy (%)", xticks=xs,
           title="Sign flip with Krum vs attacker share", ylim=(0, 108))
    save(fig, figs, "exp_fraction")
    table(tabs, "exp_fraction", ["Attackers", "Final acc.", "Detected", "Honest wrongly excl."],
          [[f"{p[0]}\\%", fmt(p[1], pct=True), fmt(p[2], pct=True), fmt(p[3], pct=True)] for p in pts], "rrrr")


def points(R: Results, figs: Path):
    rows = R.nodes("defense", "equivocation")
    if not rows:
        return
    rounds = sorted({int(r["round"]) for r in rows})
    names = sorted({r["node"] for r in rows})
    mal = {r["node"] for r in rows if r["malicious"] == "1"}
    last = {}
    series = {n: [] for n in names}
    for t in rounds:
        for r in rows:
            if int(r["round"]) == t:
                last[r["node"]] = int(r["credits"])
        for n in names:
            series[n].append(last.get(n, 0))
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    honest_mean = [sum(series[n][i] for n in names if n not in mal) / max(1, len(names) - len(mal)) for i in range(len(rounds))]
    ax.plot(rounds, honest_mean, color=C[0], marker="o", markersize=4, label="honest trainers (mean)")
    for j, n in enumerate(sorted(mal)):
        ax.plot(rounds, series[n], color=C[1], marker="s", markersize=4,
                label="equivocating trainers" if j == 0 else None)
    ax.axhline(0, color="#9aa1ad", linewidth=0.8)
    ax.set(xlabel="round", ylabel="points on-chain", title="Points: honest vs equivocating trainers", xticks=rounds)
    ax.legend(fontsize=8, loc="center right")
    save(fig, figs, "exp_points")


def privacy_hetero(R: Results, figs: Path, tabs: Path):
    plain = R.rounds("baseline", "fl_memory_ledger")
    masked = R.rounds("privacy", "pairwise_mask")
    if plain and masked:
        line_chart([("FedAvg, plain updates", col(plain, "round", int), col(plain, "accuracy")),
                    ("FedAvg, pairwise masking", col(masked, "round", int), col(masked, "accuracy"))],
                   "test accuracy", "Privacy: masked vs plain updates", figs, "exp_privacy")
    het = [("IID", plain)] + [(f"Dirichlet $\\alpha$={a}", R.rounds("heterogeneity", f"dirichlet_{a}")) for a in ("0.5", "0.1")]
    het = [(l, d) for l, d in het if d]
    if len(het) > 1:
        line_chart([(l, col(d, "round", int), col(d, "accuracy")) for l, d in het],
                   "test accuracy", "Data heterogeneity", figs, "exp_heterogeneity")
    rows = []
    for label, d in [("Plain updates", plain), ("Pairwise masking", masked)] + het[1:]:
        if d:
            rows.append([label, fmt(d[-1]["accuracy"], pct=True), fmt(sum(col(d, "seconds")) / len(d), 1)])
    if rows:
        table(tabs, "exp_privacy_hetero", ["Setting", "Final acc.", "s / round"], rows, "lrr")


# outcome colours: state, not series (accepted / excluded / violation / absent / not assigned)
OUTCOME_COLORS = {"ACCEPTED": "#2f9e5b", "EXCLUDED": "#f2a600", "VIOLATION": "#d64545",
                  "ABSENT": "#9aa1ad", "": "#ffffff"}


def attack_curves(R: Results, figs: Path):
    honest = R.rounds("baseline", "fl_memory_ledger")
    panels = [("Sign flip (30% attackers)", [("no defense", "sign_flip_no_defense"), ("Krum", "sign_flip_krum"),
                                              ("median", "sign_flip_median"), ("norm checks", "sign_flip_norm_checks")]),
              ("Scaling x10 (30% attackers)", [("no defense", "scaling_no_defense"), ("norm checks", "scaling_norm_checks")])]
    if not honest or not R.rounds("defense", "sign_flip_no_defense"):
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
    for ax, (title, runs) in zip(axes, panels):
        ax.plot(col(honest, "round", int), col(honest, "accuracy"), color=INK, linewidth=1,
                linestyle=(0, (3, 2)), label="no attack")
        for i, (label, run) in enumerate(runs):
            d = R.rounds("defense", run)
            if d:
                ax.plot(col(d, "round", int), col(d, "accuracy"), color=C[i], marker=MARKERS[i], markersize=3.5, label=label)
        ax.set(title=title, xlabel="round")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(fontsize=7, loc="center right")
    axes[0].set_ylabel("test accuracy")
    save(fig, figs, "exp_attack_curves")


def outcome_timeline(R: Results, figs: Path):
    runs = [("defense", "equivocation", "Equivocation (provable)"), ("defense", "sign_flip_krum", "Sign flip + Krum"),
            ("defense", "free_rider", "Free-riding"), ("threats_nodes", "replay_similarity", "Replay + similarity"),
            ("threats_nodes", "dropout", "Dropout (p = 0.5)"), ("threats_server", "false_violation", "Dishonest verifier")]
    runs = [r for r in runs if R.nodes(r[0], r[1])]
    if not runs:
        return
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    order = ["", "ACCEPTED", "EXCLUDED", "VIOLATION", "ABSENT"]
    cmap = ListedColormap([OUTCOME_COLORS[o] for o in order])
    cols = 3
    rows_n = (len(runs) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(7.6, 2.3 * rows_n + 0.4))
    axes = np.atleast_1d(axes).ravel()
    for ax, (study, run, title) in zip(axes, runs):
        rows = R.nodes(study, run)
        names = sorted({r["node"] for r in rows}, key=lambda n: int(n.split("_")[1]))
        rounds = sorted({int(r["round"]) for r in rows})
        grid = np.zeros((len(names), len(rounds)))
        for r in rows:
            grid[names.index(r["node"]), rounds.index(int(r["round"]))] = order.index(r["outcome"])
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=len(order) - 1, aspect="auto", interpolation="nearest")
        mal = {r["node"] for r in rows if r["malicious"] == "1"}
        ax.set_yticks(range(len(names)), [("* " if n in mal else "") + n.replace("node_", "n") for n in names], fontsize=6)
        ax.set_xticks(range(len(rounds)), rounds, fontsize=6)
        ax.set_xticks(np.arange(-.5, len(rounds)), minor=True)
        ax.set_yticks(np.arange(-.5, len(names)), minor=True)
        ax.grid(which="minor", color="white", linewidth=1)
        ax.grid(which="major", visible=False)
        ax.tick_params(which="minor", length=0)
        ax.set_title(title, fontsize=8)
    for ax in axes[len(runs):]:
        ax.axis("off")
    handles = [Patch(color=OUTCOME_COLORS[o], label=o.capitalize()) for o in order[1:]]
    handles.append(Patch(facecolor="white", edgecolor="#9aa1ad", label="Not assigned (barred)"))
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, figs, "exp_outcome_timeline")


def gas_chart(R: Results, figs: Path):
    gas = R.gas("baseline", "fl_hardhat")
    if not gas:
        return
    gas = sorted(gas, key=lambda g: int(g["gas_per_call"]))
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    vals = [int(g["gas_per_call"]) / 1000 for g in gas]
    bars = ax.barh([g["function"] for g in gas], vals, color=C[0], height=0.6)
    for b, v in zip(bars, vals):
        ax.text(v, b.get_y() + b.get_height() / 2, f" {v:,.0f}k", va="center", fontsize=7.5, color=INK)
    ax.set(xlabel="gas per call (thousands), 10 trainers", title="Cost of each contract function")
    ax.set_xlim(0, max(vals) * 1.18)
    ax.grid(axis="y", visible=False)
    save(fig, figs, "exp_gas_functions")


THREATS_NODES = [
    ("noise_no_defense", "Random noise", "none"),
    ("noise_norm_checks", "Random noise", "norm checks"),
    ("lazy", "Lazy training (10\\% of data)", "norm + near-zero checks"),
    ("replay_no_defense", "Replay of an old update", "none"),
    ("replay_similarity", "Replay of an old update", "similarity"),
    ("colluders_no_defense", "Colluders copying one update", "none"),
    ("colluders_similarity", "Colluders copying one update", "similarity"),
    ("replay_modified_sim999", "Modified replay (+10\\% noise)", "similarity 0.999"),
    ("replay_modified_sim95", "Modified replay (+10\\% noise)", "similarity 0.95"),
    ("replay_modified_history95", "Modified replay (+10\\% noise)", "own history 0.95"),
    ("colluders_modified_sim95", "Modified copying (+10\\% noise)", "similarity 0.95"),
    ("colluders_modified_sim99", "Modified copying (+10\\% noise)", "pairs only 0.99"),
    ("dropout", "Dropout (20\\%, p = 0.5)", "deadline (absent)"),
]


def threats_nodes(R: Results, tabs: Path):
    rows = []
    for run, attack, check in THREATS_NODES:
        s = R.s("threats_nodes", run) or R.s("threats_extra", run)
        if not s or s.get("status") != "ok":
            continue
        rows.append([attack, check, fmt(s["final_accuracy"], pct=True), fmt(s.get("detection_rate"), pct=True),
                     fmt(s.get("violation_rate_malicious"), pct=True), fmt(s.get("false_exclusion_rate"), pct=True),
                     s.get("absent", "0"), fmt(s.get("points_honest_mean"), 0), fmt(s.get("points_malicious_mean"), 0)])
    if rows:
        table(tabs, "exp_threats_nodes", ["Attack", "Defense", "Acc.", "Det.", "Pen.", "F.\\,excl.", "Absent",
                                          "Pts H", "Pts A"], rows, "llrrrrrrr")


def threats_server(R: Results, tabs: Path):
    spec = [("audit_real_violations", "None (equivocating trainers)", "audit confirms every violation"),
            ("split_view", "Split view: victim gets another model", "victim refuses (hash check)"),
            ("false_violation", "False violation of an honest trainer", "audit: evidence does not hold"),
            ("biased_aggregation", "Accepted update silently left out", "audit: aggregate mismatch"),
            ("server_collusion", "Verifier accepts scaling attackers", "audit: accepted update over bound"),
            ("dropout_with_masking", "None (dropouts under masking)", "sanity check discards round")]
    rows = []
    for run, attack, detect in spec:
        s = R.s("threats_server", run) or R.s("threats_extra", run)
        if not s or s.get("status") != "ok":
            continue
        audit = f"{int(float(s['audit_failed']))} / {int(float(s['audit_checks']))}" if s.get("audit_checks") else "--"
        rows.append([attack, detect, fmt(s["final_accuracy"], pct=True), audit,
                     s.get("split_views_detected") or "--", s.get("discarded_rounds", "0"), s.get("absent", "0")])
    if rows:
        table(tabs, "exp_threats_server", ["Dishonest behaviour", "How it is caught", "Acc.", "Audit failed",
                                           "Refusals", "Discarded", "Absent"], rows, "llrrrrr")
    for run in ("false_violation", "biased_aggregation", "audit_real_violations", "server_collusion"):
        a = read(R.root / "threats_server" / f"{run}_seed42_audit.csv") or \
            read(R.root / "threats_extra" / f"{run}_seed42_audit.csv")
        if a:
            failed = [r for r in a if r["ok"] == "0"]
            (tabs / f"exp_audit_{run}.tex").write_text(
                "\\begin{tabular}{rlll}\n\\toprule\nRound & Check & Subject & Finding \\\\\n\\midrule\n"
                + "".join(f"{r['round']} & {r['check']} & {r['subject'].replace('_', chr(92) + '_')} & {r['detail'].replace('_', chr(92) + '_')} \\\\\n"
                          for r in (failed or a)[:6])
                + "\\bottomrule\n\\end{tabular}\n")


def seeds(R: Results, tabs: Path):
    """Mean and spread over seeds 42-44 for the runs repeated in the `seeds` study."""
    spec = [("baseline", "centralized", "Centralized training"), ("baseline", "fl_memory_ledger", "Federated learning"),
            ("defense", "sign_flip_no_defense", "Sign flip, no defense"), ("defense", "sign_flip_krum", "Sign flip, Krum"),
            ("defense", "sign_flip_norm_checks", "Sign flip, norm checks"), ("defense", "label_flip_krum", "Label flip, Krum")]
    rows = []
    for study, run, label in spec:
        accs = []
        for seed in (42, 43, 44):
            d = R.rounds(study, run, seed) or R.rounds("seeds", run, seed)
            if d:
                accs.append(100 * float(d[-1]["accuracy"]))
        if len(accs) > 1:
            m = sum(accs) / len(accs)
            sd = (sum((a - m) ** 2 for a in accs) / (len(accs) - 1)) ** 0.5
            rows.append([label, str(len(accs)), f"{m:.2f}\\%", f"{sd:.2f}", f"{min(accs):.2f}--{max(accs):.2f}"])
    if rows:
        table(tabs, "exp_seeds", ["Run", "Seeds", "Mean acc.", "Std. dev.", "Range"], rows, "lrrrr")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results_dir", nargs="?", default="results/experiments")
    p.add_argument("report_dir", nargs="?", default="report")
    a = p.parse_args()
    R = Results(Path(a.results_dir))
    figs, tabs = Path(a.report_dir) / "figures", Path(a.report_dir) / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tabs.mkdir(parents=True, exist_ok=True)
    honest = R.rounds("baseline", "fl_memory_ledger")
    honest_acc = float(honest[-1]["accuracy"]) if honest else None
    baseline(R, figs, tabs)
    scaling(R, figs, tabs)
    defense(R, figs, tabs, honest_acc)
    fraction(R, figs, tabs, honest_acc)
    points(R, figs)
    privacy_hetero(R, figs, tabs)
    attack_curves(R, figs)
    outcome_timeline(R, figs)
    gas_chart(R, figs)
    threats_nodes(R, tabs)
    threats_server(R, tabs)
    seeds(R, tabs)
    print("figures:", sorted(f.name for f in figs.glob("exp_*.pdf")))
    print("tables:", sorted(f.name for f in tabs.glob("exp_*.tex")))


if __name__ == "__main__":
    main()
