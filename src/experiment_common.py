"""
experiment_common.py
Shared helpers for run_experiment.py and run_ablation.py.

* Problems come from data/processed/problems_v2.json (build_dataset.py).
* Warm-up / evaluation split is done by SOURCE problem, so a mutant of
  function f in the eval set never has a sibling mutant of f in the warm-up
  set. Memory has to generalise across functions, not memorise one.
* API failures (rate limits, daily quota) abort the run instead of being
  logged as failed tasks — the old runner counted them as agent failures.
"""

import json
import os
import random
import sys
import time
from dataclasses import asdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROBLEMS_FILE = os.path.join(ROOT, "data", "processed", "problems_v2.json")
RESULTS_DIR = os.path.join(ROOT, "results")


def add_llm_args(parser):
    parser.add_argument("--backend", choices=["local", "api", "mock"], default="api",
                        help="mock = fake LLM for smoke tests (no API calls)")
    parser.add_argument("--api_key", default=None, help="or set GROQ_API_KEY")
    parser.add_argument("--model", default="llama-3.1-8b-instant",
                        help="Groq model id (default: Llama 3.1 8B, as in the proposal)")
    parser.add_argument("--fallback_model", default=None,
                        help="Optional. Off by default: switching models mid-run confounds results.")
    parser.add_argument("--model_path", default=os.path.expanduser(
        "~/models/qwen2.5-3b/qwen2.5-3b-instruct-q4_k_m.gguf"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--warmup_frac", type=float, default=0.5,
                        help="Fraction of source problems used for warm-up.")
    parser.add_argument("--max_eval", type=int, default=None,
                        help="Cap evaluation episodes per seed (to save API quota).")
    parser.add_argument("--max_warmup", type=int, default=None)
    parser.add_argument("--include_controls", action="store_true",
                        help="Also run the already-correct control problems (reported separately).")
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--run_name", default=None)


def make_llm(args):
    if args.backend == "mock":
        from mock_llm import MockLLM
        return MockLLM()
    from llm_client import LLMClient
    return LLMClient(backend=args.backend, api_key=args.api_key, model=args.model,
                     fallback_model=args.fallback_model, model_path=args.model_path)


def load_split(seed: int, warmup_frac: float, include_controls: bool,
               max_warmup=None, max_eval=None, path: str = PROBLEMS_FILE):
    if not os.path.exists(path):
        sys.exit(f"{path} not found — run `python src/build_dataset.py` first.")
    with open(path) as f:
        problems = json.load(f)
    if not include_controls:
        problems = [p for p in problems if not p["is_control"]]

    rng = random.Random(seed)
    sources = sorted({p["source_task"] for p in problems})
    rng.shuffle(sources)
    n_warm = int(round(len(sources) * warmup_frac))
    warm_src = set(sources[:n_warm])

    warm = [p for p in problems if p["source_task"] in warm_src]
    ev = [p for p in problems if p["source_task"] not in warm_src]
    rng.shuffle(warm)
    rng.shuffle(ev)
    return warm[:max_warmup], ev[:max_eval]


def run_agent(agent, problems, phase, seed, label=None, episode_offset=0):
    label = label or agent.name
    logs = []
    for i, problem in enumerate(problems):
        ep = episode_offset + i + 1
        print(f"  [seed {seed}] [{label}] {phase} {i + 1}/{len(problems)} "
              f"{problem['task_id']} ({problem['bug_category']})", end=" ", flush=True)
        log = agent.run_episode(episode_id=ep, problem=problem, phase=phase, seed=seed)
        print("OK" if log.success else f"FAIL ({(log.error or '')[:60]})")
        logs.append(asdict(log))
        time.sleep(0.2)
    return logs


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def summarise(logs, title):
    import collections
    print("\n" + "=" * 64 + f"\n{title}\n" + "=" * 64)
    by = collections.defaultdict(list)
    for l in logs:
        if l["phase"] == "eval":
            by[(l["agent_name"], l["is_control"])].append(l["success"])
    for (agent, ctrl), s in sorted(by.items()):
        tag = "control" if ctrl else "real bugs"
        print(f"  {agent:30s} {tag:9s} {sum(s):4d}/{len(s):<4d} = {sum(s) / len(s):.1%}")
    print("=" * 64)
