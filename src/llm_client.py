"""
llm_client.py
One LLM client shared by all agents (Groq API or local llama.cpp).

Changes vs. the first version
-----------------------------
* The model is a parameter (CLI: --model). Default is the proposal's
  Llama 3.1 8B (`llama-3.1-8b-instant` on Groq).
* No silent fallback model. Switching models halfway through a run changes
  the backbone for some agents/episodes and confounds the comparison. A
  fallback is still available (--fallback_model) but OFF by default, and every
  call records which model answered (`last_model`).
* The task prompt is identical for every agent. Past success rates are no
  longer printed next to hints (that leaked SR into Baseline B). Hints are
  explicitly optional and the model is told to keep already-correct code.
* <think> blocks from reasoning models are stripped.
"""

import os
import re
import time
import json
from urllib import request, error

DEFAULT_API_MODEL = "openai/gpt-oss-120b"

MAX_RETRIES = 6
BASE_WAIT = 10

DEFAULT_LOCAL_MODEL = os.path.expanduser(
    "~/models/qwen2.5-3b/qwen2.5-3b-instruct-q4_k_m.gguf"
)

TASK_SYSTEM = (
    "You are an expert Python debugger. You will be given Python code that "
    "may contain a bug, and the tests it must pass. Return the complete, "
    "corrected, executable code: keep every function, import and global the "
    "code needs. If the code is already correct, return it unchanged. "
    "Do not include the tests. Return ONLY Python code — no explanations, "
    "no markdown."
)


def _strip_think(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    return re.sub(r"<think>.*", "", text, flags=re.S | re.I).strip()


class LLMClient:

    def __init__(
        self,
        api_key=None,
        backend="api",
        model=DEFAULT_API_MODEL,
        fallback_model=None,
        model_path=DEFAULT_LOCAL_MODEL,
        ollama_url="http://localhost:11434",
    ):
        self.backend = backend
        self.model = model
        self.fallback_model = fallback_model
        self.client = None
        self.local_model = None
        self.ollama_url = ollama_url.rstrip("/")
        self.last_model = None
        self.n_calls = 0

        if backend == "ollama":
            self.model = model or "qwen3:4b"
            try:
                request.urlopen(f"{self.ollama_url}/api/tags", timeout=5).close()
            except error.URLError as exc:
                raise RuntimeError(
                    f"Cannot reach Ollama at {self.ollama_url}: {exc.reason}"
                ) from exc
            print(f"[LLM] Ollama backend, model={self.model}")

        elif backend == "api":
            api_key = api_key or os.environ.get("GROQ_API_KEY")
            if not api_key:
                raise ValueError("Groq API key required (--api_key or GROQ_API_KEY).")
            from groq import Groq
            self.client = Groq(api_key=api_key)
            print(f"[LLM] Groq API backend, model={model}, fallback={fallback_model}")

        elif backend == "local":
            if not os.path.isfile(model_path):
                raise FileNotFoundError(f"Local model not found: {model_path}")
            from llama_cpp import Llama
            print("[LLM] Loading local model...")
            self.local_model = Llama(model_path=model_path, n_ctx=4096,
                                     n_threads=os.cpu_count() or 4, verbose=False)
            self.model = os.path.basename(model_path)
            print(f"[LLM] Local model loaded: {self.model}")

        else:
            raise ValueError(f"Unsupported backend: {backend}")

    # -------------------------------------------------------------- #
    def _call(self, system: str, user: str, max_tokens: int = 512) -> str:
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        self.n_calls += 1

        if self.backend == "ollama":
            payload = json.dumps({
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": max_tokens},
            }).encode("utf-8")
            req = request.Request(
                f"{self.ollama_url}/api/chat",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with request.urlopen(req, timeout=300) as response:
                    data = json.loads(response.read().decode("utf-8"))
            except error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"Ollama request failed ({exc.code}): {detail}") from exc
            except error.URLError as exc:
                raise RuntimeError(f"Cannot reach Ollama: {exc.reason}") from exc

            content = _strip_think(data.get("message", {}).get("content", "") or "")
            if not content:
                raise ValueError("Empty response from Ollama.")
            self.last_model = self.model
            return content

        if self.backend == "local":
            response = self.local_model.create_chat_completion(
                messages=messages, max_tokens=max_tokens, temperature=0.0)
            content = _strip_think(response["choices"][0]["message"]["content"] or "")
            if not content:
                raise ValueError("Empty response from local model.")
            self.last_model = self.model
            return content

        models = [self.model] + ([self.fallback_model] if self.fallback_model else [])
        last_err = None
        for model in models:
            for attempt in range(MAX_RETRIES):
                try:
                    response = self.client.chat.completions.create(
                        model=model, messages=messages,
                        max_tokens=max_tokens, temperature=0.0)
                    content = _strip_think(response.choices[0].message.content or "")
                    if not content:
                        raise ValueError("Empty response from model")
                    self.last_model = model
                    return content
                except Exception as e:  # noqa: BLE001
                    last_err = e
                    err = str(e)
                    low = err.lower()
                    if "tokens per day" in low or "tpd" in low or "requests per day" in low:
                        print(f"\n[Daily limit on {model}]")
                        break
                    if "429" in err or "rate_limit" in low:
                        wait = BASE_WAIT * (2 ** attempt)
                        m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", err)
                        if m:
                            wait = int(m.group(1) or 0) * 60 + float(m.group(2)) + 2
                        print(f"\n[Rate limit on {model}] waiting {wait:.0f}s "
                              f"(retry {attempt + 1}/{MAX_RETRIES})")
                        time.sleep(wait)
                        continue
                    if any(c in err for c in ("500", "502", "503", "Empty response")):
                        time.sleep(BASE_WAIT)
                        continue
                    raise
        raise RuntimeError(f"All models failed. Last error: {last_err}")

    # -------------------------------------------------------------- #
    def attempt_task(self, buggy_code: str, test_code: str, memories: list[dict]) -> str:
        memory_block = ""
        if memories:
            hints = "\n".join(f"- {m['reflection']}" for m in memories)
            memory_block = (
                "\n\nLessons from past debugging tasks (they may or may not "
                "apply to this code — use one only if it fits):\n" + hints
            )
        user = (
            f"Code:\n{buggy_code}"
            f"\n\nTests:\n{test_code}"
            f"{memory_block}"
            "\n\nReturn the complete corrected Python code only."
        )
        return self._call(TASK_SYSTEM, user, max_tokens=700)

    # -------------------------------------------------------------- #
    def reflect(self, buggy_code: str, corrected_code: str, success: bool,
                bug_category: str, error: str | None = None) -> str:
        system = (
            "You write concise, generalizable debugging lessons. Write exactly "
            "ONE sentence, actionable and specific to the kind of bug, not to "
            "variable names. No first person."
        )
        if success:
            outcome = "The fix below passed all tests."
            ask = "Write a one-sentence lesson that would help fix similar bugs."
        else:
            outcome = f"The fix below FAILED the tests (error: {error})."
            ask = ("Write a one-sentence lesson about what to check or avoid "
                   "next time for this kind of bug.")
        user = (
            f"Bug category: {bug_category}\n{outcome}\n\n"
            f"Original code:\n{buggy_code}\n\nAttempted fix:\n{corrected_code}\n\n{ask}"
        )
        return self._call(system, user, max_tokens=120)

    # -------------------------------------------------------------- #
    def estimate_confidence(self, reflection: str, bug_category: str,
                            task_context: str) -> tuple[float, str]:
        system = (
            "You evaluate how generalizable a debugging lesson is. "
            "Respond in this exact format:\n"
            "SCORE: <number between 0.0 and 1.0>\n"
            "REASON: <one sentence>\n"
            "Commit to a specific number — do not hedge."
        )
        user = (
            f"Bug category: {bug_category}\nTask context: {task_context}\n\n"
            f"Lesson: {reflection}\n\n"
            "How likely is this lesson to help on structurally similar future "
            "tasks? Give a score from 0.0 to 1.0."
        )
        raw = self._call(system, user, max_tokens=80)
        score, justification = 0.5, raw
        m = re.search(r"SCORE:\s*([0-9]*\.?[0-9]+)", raw)
        r = re.search(r"REASON:\s*(.+)", raw)
        if m:
            score = max(0.0, min(1.0, float(m.group(1))))
        if r:
            justification = r.group(1).strip()
        return round(score, 3), justification
