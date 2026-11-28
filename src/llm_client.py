"""
llm_client.py
All Groq LLM calls: task attempt, reflection, confidence estimation.
Primary model:  qwen/qwen3.8-27b
Fallback model: openai/gpt-oss-20b
Includes retry logic with exponential backoff for rate limit errors.
"""

import re
import time
from groq import Groq

PRIMARY_MODEL  = "qwen/qwen3.8-27b"
FALLBACK_MODEL = "openai/gpt-oss-20b"
MAX_RETRIES    = 5
BASE_WAIT      = 15


class LLMClient:
    def __init__(self, api_key: str):
        self.client = Groq(api_key=api_key)

    def _call(self, system: str, user: str, max_tokens: int = 512) -> str:
        """
        Try PRIMARY_MODEL first. On empty response or model-level error,
        fall back to FALLBACK_MODEL. Rate-limit 429s are retried with
        exponential backoff on whichever model is active.
        """
        for model in [PRIMARY_MODEL, FALLBACK_MODEL]:
            for attempt in range(MAX_RETRIES):
                try:
                    resp = self.client.chat.completions.create(
                        model=model,
                        messages=[
                            {"role": "system", "content": system},
                            {"role": "user",   "content": user},
                        ],
                        max_tokens=max_tokens,
                        temperature=0.0,
                    )
                    content = resp.choices[0].message.content
                    if not content or not content.strip():
                        raise ValueError("Empty response from model")
                    return content.strip()

                except Exception as e:
                    err = str(e)

                    # Rate limit — wait and retry same model
                    if "429" in err or "rate_limit" in err.lower():
                        wait = BASE_WAIT * (2 ** attempt)
                        m = re.search(r"try again in (\d+)m", err)
                        if m:
                            wait = int(m.group(1)) * 60 + 15
                        print(f"\n    [Rate limit on {model}] Waiting {wait}s "
                              f"(retry {attempt+1}/{MAX_RETRIES})...")
                        time.sleep(wait)

                    # Daily token limit exhausted — switch to fallback immediately
                    elif "tokens per day" in err.lower() or "tpd" in err.lower():
                        print(f"\n    [Daily limit on {model}] Switching to fallback...")
                        break

                    # Model not found or unavailable — switch to fallback
                    elif any(code in err for code in ["404", "503", "502", "model_not_found",
                                                       "model_decommissioned", "Empty response"]):
                        print(f"\n    [{model} unavailable] Switching to fallback...")
                        break

                    else:
                        raise
            else:
                print(f"\n    [Max retries on {model}] Switching to fallback...")
                continue

        raise RuntimeError("Both primary and fallback models failed.")

    # ------------------------------------------------------------------ #
    #  Task Attempt                                                        #
    # ------------------------------------------------------------------ #

    def attempt_task(self, buggy_code: str, test_code: str, memories: list[dict]) -> str:
        memory_block = ""
        if memories:
            hints = []
            for i, m in enumerate(memories, 1):
                hints.append(
                    f"Hint {i} (past success rate: {m.get('success_rate', 0.0):.0%}): "
                    f"{m['reflection']}"
                )
            memory_block = "\n\nRelevant lessons from past experience:\n" + "\n".join(hints)

        system = (
            "You are an expert Python debugger. "
            "You will be given a buggy Python function and a failing test. "
            "Return ONLY the corrected function — no explanation, no markdown, "
            "no backticks, just the raw Python code."
        )
        user = (
            f"Buggy function:\n{buggy_code}"
            f"\n\nFailing test:\n{test_code}"
            f"{memory_block}"
            f"\n\nReturn the corrected function only."
        )
        return self._call(system, user, max_tokens=400)

    # ------------------------------------------------------------------ #
    #  Reflection                                                          #
    # ------------------------------------------------------------------ #

    def reflect(self, buggy_code: str, corrected_code: str, success: bool, bug_category: str) -> str:
        outcome = "succeeded" if success else "failed"
        system = (
            "You are an expert at writing concise, generalizable debugging lessons. "
            "Write exactly ONE sentence that captures the key lesson learned. "
            "The sentence must be actionable and specific. "
            "Do not start with 'I'. Do not use first person."
        )
        user = (
            f"Bug category: {bug_category}\n"
            f"Outcome: The fix {outcome}.\n\n"
            f"Buggy code:\n{buggy_code}\n\n"
            f"Corrected code:\n{corrected_code}\n\n"
            f"Write a one-sentence lesson that would help fix similar bugs in the future."
        )
        return self._call(system, user, max_tokens=120)

    # ------------------------------------------------------------------ #
    #  Confidence Estimation                                               #
    # ------------------------------------------------------------------ #

    def estimate_confidence(self, reflection: str, bug_category: str, task_context: str) -> tuple[float, str]:
        system = (
            "You are evaluating how generalizable a debugging lesson is. "
            "Respond in this exact format:\n"
            "SCORE: <number between 0.0 and 1.0>\n"
            "REASON: <one sentence>\n"
            "Do not add anything else. Commit to a specific number — do not hedge."
        )
        user = (
            f"Bug category: {bug_category}\n"
            f"Task context: {task_context}\n\n"
            f"Lesson learned: {reflection}\n\n"
            f"How likely is this lesson to generalise to structurally similar future tasks? "
            f"Give a score from 0.0 to 1.0."
        )
        raw = self._call(system, user, max_tokens=80)

        score = 0.5
        justification = raw
        score_match  = re.search(r"SCORE:\s*([0-9]*\.?[0-9]+)", raw)
        reason_match = re.search(r"REASON:\s*(.+)", raw)
        if score_match:
            score = max(0.0, min(1.0, float(score_match.group(1))))
        if reason_match:
            justification = reason_match.group(1).strip()

        return round(score, 3), justification
