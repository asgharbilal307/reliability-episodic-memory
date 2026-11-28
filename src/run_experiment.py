"""
run_experiment.py
Runs all three agents across the 80-problem dataset.
Logs every episode to results/episode_logs.json.

Usage:
    python src/run_experiment.py --api_key <GROQ_KEY>
    python src/run_experiment.py --api_key <GROQ_KEY> --episodes 20   # quick test
"""

import argparse
import json
import os
import random
import sys
import time
from dataclasses import asdict

# Allow imports from src/
sys.path.insert(0, os.path.dirname(__file__))

from agents import BaselineAAgent, BaselineBAgent, OurAgent
from llm_client import LLMClient
from memory_store import MemoryStore

SYNTHETIC_MEMORIES = os.path.join(
    os.path.dirname(__file__), "..", "data", "synthetic_memories.json"
)
PROBLEMS_FILE = os.path.join(
    os.path.dirname(__file__), "..", "data", "processed", "problems_clean.json"
)
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def load_problems(path: str, n: int) -> list[dict]:
    with open(path) as f:
        problems = json.load(f)
    random.seed(42)
    random.shuffle(problems)
    return problems[:n]


def run_agent(agent, problems: list[dict], label: str) -> list[dict]:
    logs = []
    total = len(problems)
    for i, problem in enumerate(problems):
        print(f"  [{label}] Episode {i+1}/{total} — {problem['task_id']} ({problem['bug_category']})", end=" ")
        try:
            log = agent.run_episode(episode_id=i + 1, problem=problem)
            status = "OK" if log.success else "FAIL"
            print(f"→ {status} ({log.latency_s}s)")
            logs.append(asdict(log))
        except Exception as e:
            print(f"→ ERROR: {e}")
            logs.append({
                "episode_id": i + 1,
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
        # Small sleep to stay within Groq rate limits
        time.sleep(0.3)
    return logs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api_key", required=True, help="Groq API key")
    parser.add_argument("--episodes", type=int, default=80,
                        help="Number of episodes per agent (default 80, max 80)")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    llm      = LLMClient(api_key=args.api_key)
    problems = load_problems(PROBLEMS_FILE, args.episodes)

    print(f"\nLoaded {len(problems)} problems.")
    print("=" * 60)

    all_logs = []

    # ── Baseline A: No Memory ────────────────────────────────────── #
    print("\nRunning Baseline A (No Memory)...")
    agent_a = BaselineAAgent(llm=llm)
    logs_a  = run_agent(agent_a, problems, "Baseline_A_NoMemory")
    all_logs.extend(logs_a)

    # ── Baseline B: Similarity-Only ──────────────────────────────── #
    print("\nRunning Baseline B (Similarity-Only)...")
    mem_b   = MemoryStore()
    mem_b.load_synthetic_memories(SYNTHETIC_MEMORIES)
    agent_b = BaselineBAgent(llm=llm, memory=mem_b)
    logs_b  = run_agent(agent_b, problems, "Baseline_B_SimilarityOnly")
    all_logs.extend(logs_b)

    # ── Our Agent: Reliability-Aware ─────────────────────────────── #
    print("\nRunning Our Agent (Reliability-Aware)...")
    mem_our   = MemoryStore()
    mem_our.load_synthetic_memories(SYNTHETIC_MEMORIES)
    agent_our = OurAgent(llm=llm, memory=mem_our)
    logs_our  = run_agent(agent_our, problems, "Ours_ReliabilityAware")
    all_logs.extend(logs_our)

    # ── Save all logs ────────────────────────────────────────────── #
    out_path = os.path.join(RESULTS_DIR, "episode_logs.json")
    with open(out_path, "w") as f:
        json.dump(all_logs, f, indent=2)
    print(f"\nSaved {len(all_logs)} episode logs to {out_path}")

    # ── Quick summary ────────────────────────────────────────────── #
    print("\n" + "=" * 60)
    print("QUICK SUMMARY")
    print("=" * 60)
    for agent_name, logs in [
        ("Baseline A (No Memory)",    logs_a),
        ("Baseline B (Sim-Only)",     logs_b),
        ("Ours (Reliability-Aware)",  logs_our),
    ]:
        successes = sum(1 for l in logs if l.get("success"))
        total     = len(logs)
        print(f"  {agent_name}: {successes}/{total} = {successes/total:.1%}")
    print("=" * 60)
    print("\nRun notebooks/04_results.ipynb to generate all plots and metrics.")


if __name__ == "__main__":
    main()
