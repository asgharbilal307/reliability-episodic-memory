"""
analysis.py
All evaluation metrics from the proposal, computed correctly, plus figures.

    python src/analysis.py results/<run_name>

Reads   results/<run_name>/episode_logs.json
        results/<run_name>/ablation/ablation_logs.json   (if present)
Writes  results/<run_name>/summary.md, summary.json, figures/*.png

Fixes vs. the old notebook
--------------------------
* Similarity-vs-reliability gap: compares the memory *IDs* each policy puts at
  rank 1. The old code compared a cosine score with a composite score, which
  are different quantities and are almost never equal.
* Calibration (ECE): confidence is a prediction about how often a memory will
  help in *future* episodes, so it is scored against the outcome of every
  episode that later retrieved the memory — not the episode that wrote it.
* Significance: agents solve the SAME tasks, so comparisons are paired by
  (seed, task): paired bootstrap CI on the difference + exact McNemar test.
"""

import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

AGENTS = ["Baseline_A_NoMemory", "Baseline_B_SimilarityOnly", "Ours_ReliabilityAware"]
LABELS = {"Baseline_A_NoMemory": "A: No memory",
          "Baseline_B_SimilarityOnly": "B: Similarity-only",
          "Ours_ReliabilityAware": "Ours: Reliability-aware"}
# Categorical slots 1-4 of the validated reference palette (fixed order).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
CATS = ["off_by_one", "type_error", "scope_error", "logic_error"]
N_BOOT = 10_000
RNG = np.random.default_rng(0)


# ------------------------------------------------------------------ #
#  Statistics helpers                                                  #
# ------------------------------------------------------------------ #
def boot_ci(x, n=N_BOOT):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan, np.nan)
    idx = RNG.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def mcnemar_exact(b, c):
    """b = first wins only, c = second wins only. Two-sided exact p."""
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)))


def paired(logs_x, logs_y):
    """Pair two agents' eval episodes by (seed, task_id)."""
    ky = {(l["seed"], l["task_id"]): l["success"] for l in logs_y}
    xs, ys = [], []
    for l in logs_x:
        k = (l["seed"], l["task_id"])
        if k in ky:
            xs.append(l["success"])
            ys.append(ky[k])
    xs, ys = np.array(xs, float), np.array(ys, float)
    d = xs - ys
    b = int(((xs == 1) & (ys == 0)).sum())
    c = int(((xs == 0) & (ys == 1)).sum())
    return {"n": len(d), "diff": float(d.mean()) if len(d) else np.nan,
            "ci": boot_ci(d), "x_only": b, "y_only": c, "p_mcnemar": mcnemar_exact(b, c)}


def ece(conf, outcome, n_bins=10):
    conf, outcome = np.asarray(conf, float), np.asarray(outcome, float)
    if len(conf) == 0:
        return np.nan, []
    bins = np.clip((conf * n_bins).astype(int), 0, n_bins - 1)   # 1.0 goes in last bin
    total, rows = 0.0, []
    for b in range(n_bins):
        m = bins == b
        if m.sum() == 0:
            continue
        acc, cf = outcome[m].mean(), conf[m].mean()
        total += m.sum() / len(conf) * abs(acc - cf)
        rows.append((b, int(m.sum()), float(cf), float(acc)))
    return float(total), rows


# ------------------------------------------------------------------ #
def analyse_main(logs, out):
    ev = [l for l in logs if l["phase"] == "eval" and not l["is_control"]]
    ctrl = [l for l in logs if l["phase"] == "eval" and l["is_control"]]
    by = {a: [l for l in ev if l["agent_name"] == a] for a in AGENTS}
    seeds = sorted({l["seed"] for l in ev})
    res = {"seeds": seeds, "models": sorted({str(l.get("model_used")) for l in logs})}

    # 1. success rates
    res["success"] = {}
    for a in AGENTS:
        s = [l["success"] for l in by[a]]
        per_seed = [np.mean([l["success"] for l in by[a] if l["seed"] == sd]) for sd in seeds
                    if any(l["seed"] == sd for l in by[a])]
        res["success"][a] = {"n": len(s), "rate": float(np.mean(s)) if s else np.nan,
                             "ci": boot_ci(s), "per_seed": [float(x) for x in per_seed]}

    # 2. paired comparisons
    res["paired"] = {
        "Ours vs A": paired(by["Ours_ReliabilityAware"], by["Baseline_A_NoMemory"]),
        "Ours vs B": paired(by["Ours_ReliabilityAware"], by["Baseline_B_SimilarityOnly"]),
        "B vs A":    paired(by["Baseline_B_SimilarityOnly"], by["Baseline_A_NoMemory"]),
    }

    # 3. per category
    res["per_category"] = {a: {c: (lambda s: (float(np.mean(s)) if s else np.nan, len(s)))(
        [l["success"] for l in by[a] if l["bug_category"] == c]) for c in CATS} for a in AGENTS}

    # 4. controls (already-correct code): did the agent keep it correct?
    if ctrl:
        res["control"] = {a: float(np.mean([l["success"] for l in ctrl if l["agent_name"] == a]))
                          for a in AGENTS if any(l["agent_name"] == a for l in ctrl)}

    # 5. similarity-vs-reliability gap (by memory ID), Ours agent
    ours = [l for l in by["Ours_ReliabilityAware"] if l.get("sim_top1_id")]
    gap = [l for l in ours if l["sim_top1_id"] != l["rel_top1_id"]]
    nogap = [l for l in ours if l["sim_top1_id"] == l["rel_top1_id"]]
    res["gap"] = {"episodes": len(ours), "differ": len(gap),
                  "rate": len(gap) / len(ours) if ours else np.nan,
                  "success_when_differ": float(np.mean([l["success"] for l in gap])) if gap else np.nan,
                  "success_when_same": float(np.mean([l["success"] for l in nogap])) if nogap else np.nan}

    # 6. false-memory rate & precision, per memory agent (eval retrievals)
    res["retrieval"] = {}
    for a in AGENTS[1:]:
        mems = [m for l in by[a] for m in l["retrieved_memories"]]
        tested = [m for m in mems if (m.get("times_retrieved") or 0) >= 3]
        res["retrieval"][a] = {
            "retrieved": len(mems),
            "false_memory_rate": float(np.mean([m["_sr"] < 0.3 for m in tested])) if tested else np.nan,
            "n_with_evidence": len(tested),
            "precision_from_success": float(np.mean([bool(m.get("from_success")) for m in mems])) if mems else np.nan,
            "distinct_memories": len({m["memory_id"] for m in mems}),
        }

    # 7. calibration: each retrieval event = (memory confidence, episode success)
    res["calibration"] = {}
    for a in AGENTS[1:]:
        pairs = [(m["confidence"], l["success"]) for l in logs
                 if l["agent_name"] == a for m in l["retrieved_memories"]]
        if pairs:
            c, o = zip(*pairs)
            e, rows = ece(c, o)
            rho = stats.spearmanr(c, o).statistic if len(set(c)) > 1 else np.nan
            res["calibration"][a] = {"n_events": len(pairs), "ece": e, "spearman": float(rho),
                                     "bins": rows, "mean_conf": float(np.mean(c)),
                                     "mean_outcome": float(np.mean(o))}

    # 8. learning curve (batches of 10 eval episodes, averaged over seeds)
    res["learning"] = {}
    for a in AGENTS:
        xs, ys = [], []
        for sd in seeds:
            seq = sorted([l for l in by[a] if l["seed"] == sd], key=lambda l: l["episode_id"])
            for i in range(0, len(seq), 10):
                xs.append(i // 10 + 1)
                ys.append(np.mean([l["success"] for l in seq[i:i + 10]]))
        if len(set(xs)) >= 2:
            lr = stats.linregress(xs, ys)
            res["learning"][a] = {"slope": float(lr.slope), "p": float(lr.pvalue)}
        res["learning"].setdefault(a, {})["curve"] = (
            [int(x) for x in sorted(set(xs))],
            [float(np.mean([y for x2, y in zip(xs, ys) if x2 == x])) for x in sorted(set(xs))])

    figures_main(res, by, out)
    return res


def analyse_ablation(logs):
    ev = [l for l in logs if l["phase"] == "eval" and not l["is_control"]]
    variants = list(dict.fromkeys(l["ablation_variant"] for l in ev))
    res = {}
    base = [l for l in ev if l["ablation_variant"] == "sim_only"]
    for v in variants:
        s = [l for l in ev if l["ablation_variant"] == v]
        res[v] = {"n": len(s), "rate": float(np.mean([l["success"] for l in s])),
                  "ci": boot_ci([l["success"] for l in s]),
                  "vs_sim_only": paired(s, base) if v != "sim_only" else None}
    return res


# ------------------------------------------------------------------ #
#  Figures                                                             #
# ------------------------------------------------------------------ #
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666",
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                         "axes.axisbelow": True, "font.size": 10})
    return plt


def figures_main(res, by, out):
    plt = _style()
    os.makedirs(out, exist_ok=True)

    # success with 95% CI
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, a in enumerate(AGENTS):
        r = res["success"][a]
        lo, hi = r["ci"]
        ax.bar(i, r["rate"], width=0.55, color=COLORS[i], edgecolor="white", linewidth=2)
        ax.errorbar(i, r["rate"], yerr=[[r["rate"] - lo], [hi - r["rate"]]],
                    color="#191919", capsize=4, linewidth=1.2)
        ax.text(i, hi + 0.02, f"{r['rate']:.1%}", ha="center", color="#191919")
    ax.set_xticks(range(3), [LABELS[a] for a in AGENTS])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Success rate on real bugs (eval)")
    ax.set_title(f"Task success, 95% bootstrap CI — {len(res['seeds'])} seed(s)", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "success_rates.png"), dpi=160)
    plt.close(fig)

    # learning curve
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, a in enumerate(AGENTS):
        x, y = res["learning"][a]["curve"]
        if x:
            ax.plot(x, y, marker="o", markersize=5, linewidth=2, color=COLORS[i], label=LABELS[a])
    ax.set_xlabel("Evaluation batch (10 episodes)")
    ax.set_ylabel("Success rate")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    ax.set_title("Learning curve (mean over seeds)", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "learning_curve.png"), dpi=160)
    plt.close(fig)

    # reliability diagram
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="#999999", linewidth=1, linestyle="--", label="Perfect calibration")
    for i, a in enumerate(AGENTS[1:], start=1):
        cal = res["calibration"].get(a)
        if cal and cal["bins"]:
            _, n, cf, acc = zip(*cal["bins"])
            ax.plot(cf, acc, marker="o", markersize=6, linewidth=2, color=COLORS[i],
                    label=f"{LABELS[a]} (ECE {cal['ece']:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Memory confidence (LLM estimate)")
    ax.set_ylabel("Fraction of retrievals where task succeeded")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Confidence calibration", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "calibration.png"), dpi=160)
    plt.close(fig)


def figure_ablation(abl, out):
    plt = _style()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, (v, r) in enumerate(abl.items()):
        lo, hi = r["ci"]
        ax.bar(i, r["rate"], width=0.55, color=COLORS[0], edgecolor="white", linewidth=2)
        ax.errorbar(i, r["rate"], yerr=[[r["rate"] - lo], [hi - r["rate"]]],
                    color="#191919", capsize=4, linewidth=1.2)
        ax.text(i, hi + 0.02, f"{r['rate']:.1%}", ha="center")
    ax.set_xticks(range(len(abl)), list(abl))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Success rate on real bugs (eval)")
    ax.set_title("Ablation of Eq. 1 terms, 95% CI", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "ablation.png"), dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ #
def fmt_ci(ci):
    return f"[{ci[0]:.1%}, {ci[1]:.1%}]"


def write_summary(res, abl, path):
    L = [f"# Results summary\n", f"Seeds: {res['seeds']}  |  Models answering: {res['models']}\n",
         "## Success on real bugs (evaluation phase)\n",
         "| Agent | n | Success | 95% CI | Per seed |", "|---|---|---|---|---|"]
    for a in AGENTS:
        r = res["success"][a]
        L.append(f"| {LABELS[a]} | {r['n']} | {r['rate']:.1%} | {fmt_ci(r['ci'])} | "
                 + ", ".join(f"{x:.0%}" for x in r["per_seed"]) + " |")
    L += ["\n## Paired comparisons (same seed + task)\n",
          "| Comparison | n | Difference | 95% CI | first-only wins | second-only wins | McNemar p |",
          "|---|---|---|---|---|---|---|"]
    for k, p in res["paired"].items():
        L.append(f"| {k} | {p['n']} | {p['diff']:+.1%} | [{p['ci'][0]:+.1%}, {p['ci'][1]:+.1%}] | "
                 f"{p['x_only']} | {p['y_only']} | {p['p_mcnemar']:.3f} |")
    L += ["\n## Per bug category\n", "| Agent | " + " | ".join(CATS) + " |", "|---" * (len(CATS) + 1) + "|"]
    for a in AGENTS:
        L.append(f"| {LABELS[a]} | " + " | ".join(
            f"{r:.0%} (n={n})" if n else "–" for r, n in res["per_category"][a].values()) + " |")
    if "control" in res:
        L += ["\n## Control problems (code already correct — kept correct?)\n"]
        L += [f"- {LABELS[a]}: {v:.1%}" for a, v in res["control"].items()]
    g = res["gap"]
    L += ["\n## Similarity-vs-reliability gap (Ours, by memory ID)\n",
          f"- Top-1 differs in {g['differ']}/{g['episodes']} episodes ({g['rate']:.1%})",
          f"- Success when the policies disagree: {g['success_when_differ']:.1%}; when they agree: "
          f"{g['success_when_same']:.1%}"]
    L += ["\n## Retrieval quality (evaluation retrievals)\n",
          "| Agent | retrieved | distinct memories | false-memory rate (SR<0.3, ≥3 uses) | share from successful episodes |",
          "|---|---|---|---|---|"]
    for a, r in res["retrieval"].items():
        L.append(f"| {LABELS[a]} | {r['retrieved']} | {r['distinct_memories']} | "
                 f"{r['false_memory_rate']:.1%} (n={r['n_with_evidence']}) | {r['precision_from_success']:.1%} |")
    L += ["\n## Confidence calibration (each retrieval = one prediction)\n",
          "| Agent | events | ECE | Spearman ρ | mean confidence | mean outcome |", "|---|---|---|---|---|---|"]
    for a, c in res["calibration"].items():
        L.append(f"| {LABELS[a]} | {c['n_events']} | {c['ece']:.3f} | {c['spearman']:.3f} | "
                 f"{c['mean_conf']:.2f} | {c['mean_outcome']:.2f} |")
    L += ["\n## Learning-curve slope (success per batch of 10)\n"]
    for a in AGENTS:
        s = res["learning"][a]
        if "slope" in s:
            L.append(f"- {LABELS[a]}: slope {s['slope']:+.4f} (p={s['p']:.3f})")
    if abl:
        L += ["\n## Ablation\n", "| Variant | n | Success | 95% CI | vs sim_only | McNemar p |",
              "|---|---|---|---|---|---|"]
        for v, r in abl.items():
            p = r["vs_sim_only"]
            L.append(f"| {v} | {r['n']} | {r['rate']:.1%} | {fmt_ci(r['ci'])} | "
                     + (f"{p['diff']:+.1%} | {p['p_mcnemar']:.3f}" if p else "– | –") + " |")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python src/analysis.py results/<run_name>")
    run_dir = sys.argv[1]
    with open(os.path.join(run_dir, "episode_logs.json")) as f:
        logs = json.load(f)
    fig_dir = os.path.join(run_dir, "figures")
    res = analyse_main(logs, fig_dir)

    abl = None
    abl_path = os.path.join(run_dir, "ablation", "ablation_logs.json")
    if os.path.exists(abl_path):
        with open(abl_path) as f:
            abl = analyse_ablation(json.load(f))
        figure_ablation(abl, fig_dir)

    write_summary(res, abl, os.path.join(run_dir, "summary.md"))
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump({"main": res, "ablation": abl}, f, indent=2, default=float)
    print(open(os.path.join(run_dir, "summary.md")).read())
    print(f"Figures in {fig_dir}")


if __name__ == "__main__":
    main()
