"""
mock_llm.py
Fake LLM for smoke-testing the pipeline with no API calls:
    python src/run_experiment.py --backend mock --seeds 0 --max_eval 15 --max_warmup 15 --run_name smoke

It looks up the canonical fix for each problem and returns it with a fixed
probability (higher when a retrieved hint has the same bug category). It
sometimes wraps code in prose / echoed prompt text to exercise the extractor.
The numbers it produces mean NOTHING about the real method.
"""

import hashlib
import json
import os
import random

PROBLEMS = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "problems_v2.json")


class MockLLM:
    def __init__(self, seed=0):
        with open(PROBLEMS) as f:
            self.by_prompt = {p["prompt"]: p for p in json.load(f)}
        self.rng = random.Random(seed)
        self.model = self.last_model = "mock"
        self.n_calls = 0

    def attempt_task(self, buggy_code, test_code, memories):
        self.n_calls += 1
        p = self.by_prompt[buggy_code]
        good_hint = any(m.get("task_category") == p["bug_category"] for m in memories)
        p_fix = 0.45 + (0.2 if good_hint else 0.0)
        code = p["canonical_solution"] if self.rng.random() < p_fix else buggy_code
        style = self.rng.random()
        if style < 0.2:
            return f"```python\n{code}\n```\nThis fixes the bug."
        if style < 0.3:
            return f"{code}\n\nTests that the corrected code must pass:\n{test_code}"
        return code

    def reflect(self, buggy_code, corrected_code, success, bug_category, error=None):
        self.n_calls += 1
        h = hashlib.md5(buggy_code.encode()).hexdigest()[:4]
        return f"For {bug_category} bugs check the {'boundary' if success else 'types'} first ({h})."

    def estimate_confidence(self, reflection, bug_category, task_context):
        self.n_calls += 1
        return round(self.rng.choice([0.3, 0.5, 0.7, 0.8, 0.9]), 3), "mock"
