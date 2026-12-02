"""
run_ablation.py
Factorial ablation of Equation 1, same warm-up/eval protocol and seeds as
run_experiment.py. Each variant gets its own empty memory bank.

Variants:
  sim_only:  alpha=1.0, beta=0.0, gamma=0.0, delta=0.0
  sim_sr:    alpha=0.5, beta=0.5, gamma=0.0, delta=0.0
  sim_sr_r:  alpha=0.4, beta=0.4, gamma=0.2, delta=0.0
  full:      alpha=0.4, beta=0.3, gamma=0.2, delta=0.1

Usage:
    python src/run_ablation.py
    python src/run_ablation.py --seeds 0 --max_eval 20 --max_warmup 20
"""

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(__file__))

from agents import OurAgent  # noqa: E402
from experiment_common import (RESULTS_DIR, add_llm_args, load_split, make_llm,  # noqa: E402
                               run_agent, save_json, summarise)
from memory_store import MemoryStore  # noqa: E402

ABLATION_VARIANTS = [
    {"name": "sim_only", "alpha": 1.0, "beta": 0.0, "gamma": 0.0, "delta": 0.0},
    {"name": "sim_sr",   "alpha": 0.5, "beta": 0.5, "gamma": 0.0, "delta": 0.0},
    {"name": "sim_sr_r", "alpha": 0.4, "beta": 0.4, "gamma": 0.2, "delta": 0.0},
    {"name": "full",     "alpha": 0.4, "beta": 0.3, "gamma": 0.2, "delta": 0.1},
]


def run_seed(seed, args, llm, seed_dir):
    warm, ev = load_split(seed, args.warmup_frac, args.include_controls,
                          args.max_warmup, args.max_eval)
    print(f"\n### Seed {seed}: {len(warm)} warm-up, {len(ev)} eval problems")
    logs = []
    partial = os.path.join(seed_dir, "ablation_logs.partial.json")
    try:
        for v in ABLATION_VARIANTS:
            weights = {k: v[k] for k in ("alpha", "beta", "gamma", "delta")}
            mem = MemoryStore()
            agent = OurAgent(llm, memory=mem, top_k=args.top_k, **weights)
            agent.name = f"ablation_{v['name']}"
            vlogs = run_agent(agent, warm, "warmup", seed)
            vlogs += run_agent(agent, ev, "eval", seed, episode_offset=len(warm))
            for l in vlogs:
                l["ablation_variant"] = v["name"]
                l["ablation_weights"] = weights
            logs += vlogs
            save_json(logs, partial)
            save_json(mem.export(), os.path.join(seed_dir, f"memory_bank_{agent.name}.json"))
    except Exception:
        save_json(logs, partial)
        print(f"\n[ABORTED] seed {seed}; partial logs in {partial}. Re-run to redo this seed.")
        raise
    save_json(logs, os.path.join(seed_dir, "ablation_logs.json"))
    if os.path.exists(partial):
        os.remove(partial)
    summarise(logs, f"Ablation seed {seed} — evaluation phase")
    return logs


def main():
    parser = argparse.ArgumentParser()
    add_llm_args(parser)
    args = parser.parse_args()

    run_name = args.run_name or (args.model if args.backend == "api" else args.backend).replace("/", "_")
    run_dir = os.path.join(RESULTS_DIR, run_name, "ablation")
    os.makedirs(run_dir, exist_ok=True)
    llm = make_llm(args)

    all_logs = []
    for seed in args.seeds:
        seed_dir = os.path.join(run_dir, f"seed_{seed}")
        done = os.path.join(seed_dir, "ablation_logs.json")
        if os.path.exists(done):
            with open(done) as f:
                all_logs += json.load(f)
            continue
        all_logs += run_seed(seed, args, llm, seed_dir)

    combined = os.path.join(run_dir, "ablation_logs.json")
    save_json(all_logs, combined)
    shutil.copyfile(combined, os.path.join(RESULTS_DIR, "ablation_logs.json"))
    summarise(all_logs, f"ABLATION — ALL SEEDS {args.seeds}")
    print(f"Analyse with:  python src/analysis.py {os.path.dirname(run_dir)}")


if __name__ == "__main__":
    main()
