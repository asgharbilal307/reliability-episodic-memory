"""
run_experiment.py
Three-agent comparison, repeated over several seeds.

Per seed:
  Phase 1 (warm-up): Baseline B and Our Agent each build their own memory
                     bank on the warm-up problems (not counted in results).
  Phase 2 (eval):    All three agents run on the held-out problems. Memory
                     agents keep learning online. Results = Phase 2 only.

Outputs (results/<run_name>/):
  seed_<s>/episode_logs.json        all episodes of that seed (warm-up + eval)
  seed_<s>/memory_bank_<agent>.json final memory banks (for calibration analysis)
  episode_logs.json                 all seeds combined
Also copies the combined logs to results/episode_logs.json for 04_results.ipynb.

Usage:
    export GROQ_API_KEY=gsk_...
    python src/build_dataset.py                       # once
    python src/run_experiment.py                      # Llama 3.1 8B, seeds 0 1 2
    python src/run_experiment.py --seeds 0 --max_eval 20 --max_warmup 20   # quick test
    python src/run_experiment.py --model qwen/qwen3.8-27b --run_name qwen27b
    python src/run_experiment.py --backend local
Re-running the same command skips seeds that are already finished.
"""

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(__file__))

from agents import BaselineAAgent, BaselineBAgent, OurAgent  # noqa: E402
from experiment_common import (RESULTS_DIR, add_llm_args, load_split, make_llm,  # noqa: E402
                               run_agent, save_json, summarise)
from memory_store import MemoryStore  # noqa: E402


def run_seed(seed, args, llm, seed_dir):
    warm, ev = load_split(seed, args.warmup_frac, args.include_controls,
                          args.max_warmup, args.max_eval)
    print(f"\n### Seed {seed}: {len(warm)} warm-up, {len(ev)} eval problems")

    mem_b, mem_our = MemoryStore(), MemoryStore()
    agent_a = BaselineAAgent(llm, top_k=args.top_k)
    agent_b = BaselineBAgent(llm, memory=mem_b, top_k=args.top_k)
    agent_o = OurAgent(llm, memory=mem_our, top_k=args.top_k)

    logs = []
    partial = os.path.join(seed_dir, "episode_logs.partial.json")
    try:
        print("\n[PHASE 1] Warm-up (not counted)")
        logs += run_agent(agent_b, warm, "warmup", seed)
        save_json(logs, partial)
        logs += run_agent(agent_o, warm, "warmup", seed)
        save_json(logs, partial)

        print("\n[PHASE 2] Evaluation")
        off = len(warm)
        logs += run_agent(agent_a, ev, "eval", seed, episode_offset=off)
        save_json(logs, partial)
        logs += run_agent(agent_b, ev, "eval", seed, episode_offset=off)
        save_json(logs, partial)
        logs += run_agent(agent_o, ev, "eval", seed, episode_offset=off)
    except Exception:
        save_json(logs, partial)
        print(f"\n[ABORTED] seed {seed} stopped by an error; partial logs in {partial}.\n"
              "API errors are NOT counted as task failures. Re-run the same command to redo this seed.")
        raise

    save_json(mem_b.export(), os.path.join(seed_dir, f"memory_bank_{agent_b.name}.json"))
    save_json(mem_our.export(), os.path.join(seed_dir, f"memory_bank_{agent_o.name}.json"))
    save_json(logs, os.path.join(seed_dir, "episode_logs.json"))
    if os.path.exists(partial):
        os.remove(partial)
    summarise(logs, f"Seed {seed} — evaluation phase")
    return logs


def main():
    parser = argparse.ArgumentParser()
    add_llm_args(parser)
    args = parser.parse_args()

    run_name = args.run_name or (args.model if args.backend == "api" else args.backend).replace("/", "_")
    run_dir = os.path.join(RESULTS_DIR, run_name)
    os.makedirs(run_dir, exist_ok=True)
    save_json(vars(args) | {"api_key": None}, os.path.join(run_dir, "config.json"))

    llm = make_llm(args)

    all_logs = []
    for seed in args.seeds:
        seed_dir = os.path.join(run_dir, f"seed_{seed}")
        done = os.path.join(seed_dir, "episode_logs.json")
        if os.path.exists(done):
            print(f"\nSeed {seed} already finished — loading {done}")
            with open(done) as f:
                all_logs += json.load(f)
            continue
        all_logs += run_seed(seed, args, llm, seed_dir)

    combined = os.path.join(run_dir, "episode_logs.json")
    save_json(all_logs, combined)
    shutil.copyfile(combined, os.path.join(RESULTS_DIR, "episode_logs.json"))
    summarise(all_logs, f"ALL SEEDS {args.seeds} — evaluation phase")
    print(f"\nLLM calls made this session: {llm.n_calls}")
    print(f"Analyse with:  python src/analysis.py {run_dir}")


if __name__ == "__main__":
    main()
