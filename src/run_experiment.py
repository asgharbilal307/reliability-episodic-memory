"""
run_experiment.py

Runs all three agents across the problem dataset:
1. Baseline A: No Memory
2. Baseline B: Similarity-Only
3. Our Agent: Reliability-Aware

Supports local GGUF models and Groq API.

Examples:
    python src/run_experiment.py --backend local --episodes 1

    python src/run_experiment.py --backend local --episodes 20

    python src/run_experiment.py --backend api --api_key YOUR_GROQ_KEY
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


SYNTHETIC_MEMORIES = os.path.join(
    os.path.dirname(__file__),
    "..",
    "data",
    "synthetic_memories.json"
)

PROBLEMS_FILE = os.path.join(
    os.path.dirname(__file__),
    "..",
    "data",
    "processed",
    "problems_clean.json"
)

RESULTS_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "results"
)


DEFAULT_MODEL_PATH = os.path.expanduser(
    "~/models/qwen2.5-3b/qwen2.5-3b-instruct-q4_k_m.gguf"
)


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

        print(
            f"  [{label}] Episode {i + 1}/{total} "
            f"— {problem['task_id']} "
            f"({problem['bug_category']})",
            end=" "
        )

        try:

            log = agent.run_episode(
                episode_id=i + 1,
                problem=problem
            )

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
                "latency_s": 0.0
            })

        # Small delay between episodes.
        time.sleep(0.3)

    return logs


def main():

    parser = argparse.ArgumentParser(
        description="Reliability Episodic Memory Experiment"
    )

    parser.add_argument(
        "--backend",
        choices=["local", "api"],
        default="local",
        help="Choose local model or Groq API."
    )

    parser.add_argument(
        "--api_key",
        default=None,
        help="Groq API key. Required only for API backend."
    )

    parser.add_argument(
        "--model_path",
        default=DEFAULT_MODEL_PATH,
        help="Path to local GGUF model."
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=80,
        help="Number of episodes per agent (maximum 80)."
    )

    args = parser.parse_args()

    if not 1 <= args.episodes <= 80:
        parser.error("--episodes must be between 1 and 80.")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("\nInitializing LLM...")
    print(f"Backend: {args.backend}")

    llm = LLMClient(
        backend=args.backend,
        api_key=args.api_key,
        model_path=args.model_path
    )

    problems = load_problems(
        PROBLEMS_FILE,
        args.episodes
    )

    if not problems:
        raise RuntimeError("No problems were loaded.")

    print(f"\nLoaded {len(problems)} problems.")
    print("=" * 60)

    all_logs = []

    # ---------------------------------------------------------
    # Baseline A: No Memory
    # ---------------------------------------------------------

    print("\nRunning Baseline A (No Memory)...")

    agent_a = BaselineAAgent(llm=llm)

    logs_a = run_agent(
        agent_a,
        problems,
        "Baseline_A_NoMemory"
    )

    all_logs.extend(logs_a)

    # ---------------------------------------------------------
    # Baseline B: Similarity-Only
    # ---------------------------------------------------------

    print("\nRunning Baseline B (Similarity-Only)...")

    mem_b = MemoryStore()
    mem_b.load_synthetic_memories(SYNTHETIC_MEMORIES)

    agent_b = BaselineBAgent(
        llm=llm,
        memory=mem_b
    )

    logs_b = run_agent(
        agent_b,
        problems,
        "Baseline_B_SimilarityOnly"
    )

    all_logs.extend(logs_b)

    # ---------------------------------------------------------
    # Our Agent: Reliability-Aware
    # ---------------------------------------------------------

    print("\nRunning Our Agent (Reliability-Aware)...")

    mem_our = MemoryStore()
    mem_our.load_synthetic_memories(SYNTHETIC_MEMORIES)

    agent_our = OurAgent(
        llm=llm,
        memory=mem_our
    )

    logs_our = run_agent(
        agent_our,
        problems,
        "Ours_ReliabilityAware"
    )

    all_logs.extend(logs_our)

    # ---------------------------------------------------------
    # Save results
    # ---------------------------------------------------------

    out_path = os.path.join(
        RESULTS_DIR,
        "episode_logs.json"
    )

    with open(out_path, "w") as f:
        json.dump(all_logs, f, indent=2)

    print(f"\nSaved {len(all_logs)} episode logs to {out_path}")

    # ---------------------------------------------------------
    # Quick summary
    # ---------------------------------------------------------

    print("\n" + "=" * 60)
    print("QUICK SUMMARY")
    print("=" * 60)

    for agent_name, logs in [
        ("Baseline A (No Memory)", logs_a),
        ("Baseline B (Sim-Only)", logs_b),
        ("Ours (Reliability-Aware)", logs_our)
    ]:

        successes = sum(
            1 for log in logs
            if log.get("success")
        )

        total = len(logs)

        rate = successes / total if total else 0

        print(
            f"  {agent_name}: "
            f"{successes}/{total} = {rate:.1%}"
        )

    print("=" * 60)

    print(
        "\nRun notebooks/04_results.ipynb "
        "to generate all plots and metrics."
    )


if __name__ == "__main__":
    main()
