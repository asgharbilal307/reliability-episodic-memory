"""
run_ablation.py

Factorial ablation study isolating the contribution
of each scoring term.

Variants:
  sim_only: alpha=1.0, beta=0.0, gamma=0.0, delta=0.0
  sim_sr:   alpha=0.5, beta=0.5, gamma=0.0, delta=0.0
  sim_sr_r: alpha=0.4, beta=0.4, gamma=0.2, delta=0.0
  full:     alpha=0.4, beta=0.3, gamma=0.2, delta=0.1

Examples:
    python src/run_ablation.py --backend local --episodes 1

    python src/run_ablation.py --backend local --episodes 20

    python src/run_ablation.py --backend api --api_key YOUR_GROQ_KEY
"""

import argparse
import json
import os
import random
import sys
import time
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(__file__))

from agents import OurAgent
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


ABLATION_VARIANTS = [
    {
        "name": "sim_only",
        "alpha": 1.0,
        "beta": 0.0,
        "gamma": 0.0,
        "delta": 0.0
    },
    {
        "name": "sim_sr",
        "alpha": 0.5,
        "beta": 0.5,
        "gamma": 0.0,
        "delta": 0.0
    },
    {
        "name": "sim_sr_r",
        "alpha": 0.4,
        "beta": 0.4,
        "gamma": 0.2,
        "delta": 0.0
    },
    {
        "name": "full",
        "alpha": 0.4,
        "beta": 0.3,
        "gamma": 0.2,
        "delta": 0.1
    }
]


def load_problems(path: str, n: int) -> list[dict]:

    with open(path) as f:
        problems = json.load(f)

    random.seed(42)
    random.shuffle(problems)

    return problems[:n]


def run_variant(
    variant: dict,
    llm: LLMClient,
    problems: list[dict]
) -> list[dict]:

    name = variant["name"]

    mem = MemoryStore()
    mem.load_synthetic_memories(SYNTHETIC_MEMORIES)

    agent = OurAgent(
        llm=llm,
        memory=mem,
        alpha=variant["alpha"],
        beta=variant["beta"],
        gamma=variant["gamma"],
        delta=variant["delta"]
    )

    logs = []
    total = len(problems)

    for i, problem in enumerate(problems):

        print(
            f"  [{name}] Episode {i + 1}/{total} "
            f"— {problem['task_id']}",
            end=" "
        )

        try:

            log = agent.run_episode(
                episode_id=i + 1,
                problem=problem
            )

            status = "OK" if log.success else "FAIL"

            print(f"→ {status}")

            d = asdict(log)

            d["ablation_variant"] = name

            d["ablation_weights"] = {
                "alpha": variant["alpha"],
                "beta": variant["beta"],
                "gamma": variant["gamma"],
                "delta": variant["delta"]
            }

            logs.append(d)

        except Exception as e:

            print(f"→ ERROR: {e}")

            logs.append({
                "episode_id": i + 1,
                "task_id": problem["task_id"],
                "bug_category": problem["bug_category"],
                "agent_name": name,
                "success": False,
                "error": str(e),
                "ablation_variant": name,
                "ablation_weights": {
                    "alpha": variant["alpha"],
                    "beta": variant["beta"],
                    "gamma": variant["gamma"],
                    "delta": variant["delta"]
                }
            })

        time.sleep(0.3)

    return logs


def main():

    parser = argparse.ArgumentParser(
        description="Reliability Episodic Memory Ablation Study"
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
        help="Number of episodes per variant (maximum 80)."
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

    print(
        f"\nAblation study — "
        f"{len(ABLATION_VARIANTS)} variants x "
        f"{len(problems)} episodes"
    )

    print("=" * 60)

    all_logs = []

    for variant in ABLATION_VARIANTS:

        print(
            f"\nVariant: {variant['name']} "
            f"— weights: {variant}"
        )

        logs = run_variant(
            variant,
            llm,
            problems
        )

        all_logs.extend(logs)

        successes = sum(
            1 for log in logs
            if log.get("success")
        )

        total = len(logs)

        rate = successes / total if total else 0

        print(
            f"  → Success rate: "
            f"{successes}/{total} = {rate:.1%}"
        )

    # ---------------------------------------------------------
    # Save results
    # ---------------------------------------------------------

    out_path = os.path.join(
        RESULTS_DIR,
        "ablation_logs.json"
    )

    with open(out_path, "w") as f:
        json.dump(all_logs, f, indent=2)

    print(
        f"\nSaved {len(all_logs)} ablation logs to {out_path}"
    )

    print(
        "Run notebooks/04_results.ipynb "
        "for ablation bar charts."
    )


if __name__ == "__main__":
    main()
