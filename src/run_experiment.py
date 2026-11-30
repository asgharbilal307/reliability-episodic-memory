"""
run_experiment.py
Two-phase experiment:
  Phase 1 (warm-up): Baseline B and Our Agent run on 40 problems
                     to build real memory banks with actual SR values.
  Phase 2 (eval):    All three agents run on the remaining 40 problems.
                     Results are reported on Phase 2 only.

Usage:
    python src/run_experiment.py --backend api --api_key KEY
    python src/run_experiment.py --backend api --api_key KEY --warmup 40 --eval 40
"""

import argparse
import json
import os
import random
import sys
import time
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(__file__))

from agents import BaselineAAgent, BaselineBAgent, OurAgent
from llm_client import LLMClient
from memory_store import MemoryStore

PROBLEMS_FILE = os.path.join(
    os.path.dirname(__file__), "..", "data", "processed", "problems_clean.json"
)
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
DEFAULT_MODEL_PATH = os.path.expanduser(
    "~/models/qwen2.5-3b/qwen2.5-3b-instruct-q4_k_m.gguf"
)


def load_problems(path: str) -> list[dict]:
    with open(path) as f:
        problems = json.load(f)
    random.seed(42)
    random.shuffle(problems)
    return problems


def run_agent(agent, problems, label, episode_offset=0, silent=False):
    logs = []
    total = len(problems)
    for i, problem in enumerate(problems):
        ep = episode_offset + i + 1
        if not silent:
            print(f"  [{label}] Episode {ep} "
                  f"— {problem['task_id']} ({problem['bug_category']})", end=" ")
        try:
            log = agent.run_episode(episode_id=ep, problem=problem)
            status = "OK" if log.success else "FAIL"
            if not silent:
                print(f"→ {status} ({log.latency_s}s)")
            logs.append(asdict(log))
        except Exception as e:
            if not silent:
                print(f"→ ERROR: {e}")
            logs.append({
                "episode_id": ep,
                "task_id": problem["task_id"],
                "bug_category": problem["bug_category"],
                "agent_name": label,
                "success": False,
                "error": str(e),
                "retrieved_memories": [],
                "reflection": "",
                "confidence": 0.0,
                "confidence_reason": "",
                "attempt_code": "",
                "latency_s": 0.0,
            })
        time.sleep(0.3)
    return logs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["local", "api"], default="api")
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--warmup", type=int, default=40,
                        help="Episodes used to warm up memory banks (not counted in results).")
    parser.add_argument("--eval", type=int, default=40,
                        help="Episodes used for evaluation (counted in results).")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("\nInitializing LLM...")
    llm = LLMClient(
        backend=args.backend,
        api_key=args.api_key,
        model_path=args.model_path,
    )

    all_problems = load_problems(PROBLEMS_FILE)
    warmup_problems = all_problems[:args.warmup]
    eval_problems   = all_problems[args.warmup:args.warmup + args.eval]

    print(f"Warm-up problems:    {len(warmup_problems)}")
    print(f"Evaluation problems: {len(eval_problems)}")
    print("=" * 60)

    # ── Phase 1: Warm-up Baseline B and Our Agent ────────────── #
    print("\n[PHASE 1] Warming up memory banks...")
    print("(These episodes build real SR signal — not counted in results)\n")

    mem_b   = MemoryStore()
    mem_our = MemoryStore()

    warmup_b   = BaselineBAgent(llm=llm, memory=mem_b)
    warmup_our = OurAgent(llm=llm, memory=mem_our)

    print("  Warming up Baseline B...")
    run_agent(warmup_b, warmup_problems, "Warmup_B", silent=False)

    print("\n  Warming up Our Agent...")
    run_agent(warmup_our, warmup_problems, "Warmup_Ours", silent=False)

    print(f"\nMemory bank after warm-up:")
    print(f"  Baseline B:  {mem_b.count()} memories")
    print(f"  Our Agent:   {mem_our.count()} memories")

    # ── Phase 2: Evaluation ───────────────────────────────────── #
    print("\n[PHASE 2] Evaluation run (results counted here)")
    print("=" * 60)

    all_logs = []

    # Baseline A — no memory, fresh start
    print("\nRunning Baseline A (No Memory)...")
    agent_a = BaselineAAgent(llm=llm)
    logs_a  = run_agent(agent_a, eval_problems, "Baseline_A_NoMemory")
    all_logs.extend(logs_a)

    # Baseline B — uses warm memory bank, retrieves by similarity
    print("\nRunning Baseline B (Similarity-Only)...")
    agent_b = BaselineBAgent(llm=llm, memory=mem_b)
    logs_b  = run_agent(agent_b, eval_problems,
                        "Baseline_B_SimilarityOnly",
                        episode_offset=args.warmup)
    all_logs.extend(logs_b)

    # Our Agent — uses warm memory bank, retrieves by reliability
    print("\nRunning Our Agent (Reliability-Aware)...")
    agent_our = OurAgent(llm=llm, memory=mem_our)
    logs_our  = run_agent(agent_our, eval_problems,
                          "Ours_ReliabilityAware",
                          episode_offset=args.warmup)
    all_logs.extend(logs_our)

    # ── Save ─────────────────────────────────────────────────── #
    out_path = os.path.join(RESULTS_DIR, "episode_logs.json")
    with open(out_path, "w") as f:
        json.dump(all_logs, f, indent=2)
    print(f"\nSaved {len(all_logs)} evaluation episode logs to {out_path}")

    # ── Summary ──────────────────────────────────────────────── #
    print("\n" + "=" * 60)
    print("RESULTS (Evaluation Phase Only)")
    print("=" * 60)
    for agent_name, logs in [
        ("Baseline A (No Memory)",   logs_a),
        ("Baseline B (Sim-Only)",    logs_b),
        ("Ours (Reliability-Aware)", logs_our),
    ]:
        successes = sum(1 for l in logs if l.get("success"))
        total     = len(logs)
        print(f"  {agent_name}: {successes}/{total} = {successes/total:.1%}")
    print("=" * 60)
    print("\nRun notebooks/04_results.ipynb to generate all plots.")


if __name__ == "__main__":
    main()
