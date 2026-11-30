import os
import re
import time


PRIMARY_MODEL = "qwen/qwen3.8-27b"
FALLBACK_MODEL = "openai/gpt-oss-20b"

MAX_RETRIES = 5
BASE_WAIT = 15

DEFAULT_LOCAL_MODEL = os.path.expanduser(
    "~/models/qwen2.5-3b/qwen2.5-3b-instruct-q4_k_m.gguf"
)


class LLMClient:

    def __init__(
        self,
        api_key=None,
        backend="api",
        model_path=DEFAULT_LOCAL_MODEL
    ):

        self.backend = backend
        self.client = None
        self.local_model = None

        if backend == "api":

            if not api_key:
                raise ValueError(
                    "Groq API key is required for API backend."
                )

            from groq import Groq

            self.client = Groq(api_key=api_key)

            print("[LLM] Using Groq API backend.")

        elif backend == "local":

            if not os.path.isfile(model_path):
                raise FileNotFoundError(
                    f"Local model not found: {model_path}"
                )

            from llama_cpp import Llama

            print("[LLM] Loading local Qwen model...")

            self.local_model = Llama(
                model_path=model_path,
                n_ctx=4096,
                n_threads=4,
                verbose=False
            )

            print("[LLM] Local Qwen model loaded successfully.")

        else:
            raise ValueError(
                f"Unsupported backend: {backend}"
            )

    def _call(
        self,
        system: str,
        user: str,
        max_tokens: int = 512
    ) -> str:

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ]

        # --------------------------------------------------
        # LOCAL BACKEND
        # --------------------------------------------------

        if self.backend == "local":

            response = self.local_model.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.0
            )

            content = response["choices"][0]["message"]["content"]

            if not content or not content.strip():
                raise ValueError(
                    "Empty response from local model."
                )

            return content.strip()

        # --------------------------------------------------
        # GROQ API BACKEND
        # --------------------------------------------------

        for model in [PRIMARY_MODEL, FALLBACK_MODEL]:

            for attempt in range(MAX_RETRIES):

                try:

                    response = self.client.chat.completions.create(
                        model=model,
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=0.0
                    )

                    content = response.choices[0].message.content

                    if not content or not content.strip():
                        raise ValueError("Empty response from model")

                    return content.strip()

                except Exception as e:

                    err = str(e)

                    if "429" in err or "rate_limit" in err.lower():

                        wait = BASE_WAIT * (2 ** attempt)

                        match = re.search(
                            r"try again in (\d+)m",
                            err
                        )

                        if match:
                            wait = int(match.group(1)) * 60 + 15

                        print(
                            f"\n[Rate limit on {model}] "
                            f"Waiting {wait}s "
                            f"(retry {attempt + 1}/{MAX_RETRIES})..."
                        )

                        time.sleep(wait)

                    elif (
                        "tokens per day" in err.lower()
                        or "tpd" in err.lower()
                    ):

                        print(
                            f"\n[Daily limit on {model}] "
                            "Switching to fallback..."
                        )
                        break

                    elif any(
                        code in err
                        for code in [
                            "404",
                            "503",
                            "502",
                            "model_not_found",
                            "model_decommissioned",
                            "Empty response"
                        ]
                    ):

                        print(
                            f"\n[{model} unavailable] "
                            "Switching to fallback..."
                        )
                        break

                    else:
                        raise

            else:

                print(
                    f"\n[Max retries on {model}] "
                    "Switching to fallback..."
                )
                continue

        raise RuntimeError(
            "Both primary and fallback models failed."
        )

    # --------------------------------------------------
    # TASK ATTEMPT
    # --------------------------------------------------

    def attempt_task(
        self,
        buggy_code: str,
        test_code: str,
        memories: list[dict]
    ) -> str:

        memory_block = ""

        if memories:

            hints = []

            for i, memory in enumerate(memories, 1):

                hints.append(
                    f"Hint {i} "
                    f"(past success rate: "
                    f"{memory.get('success_rate', 0.0):.0%}): "
                    f"{memory['reflection']}"
                )

            memory_block = (
                "\n\nRelevant lessons from past experience:\n"
                + "\n".join(hints)
            )

        # IMPORTANT:
        # System and user prompts must be outside if memories.
        # This ensures Baseline A also receives the same instructions.

        system = (
            "You are an expert Python debugger. "
            "You will be given buggy Python code and tests. "
            "Your job is to produce a complete, corrected, executable "
            "version of the entire code, not just the function. "
            "Preserve all necessary global variables, imports, "
            "initializations, and supporting code. "
            "Fix the bugs while ensuring that the provided tests pass. "
            "Do not omit any code required for execution. "
            "Do not include the tests in your returned solution. "
            "Return ONLY raw Python code, without explanations, "
            "markdown, or code fences."
        )

        user = (
            f"Original buggy code:\n{buggy_code}"
            f"\n\nTests that the corrected code must pass:\n{test_code}"
            f"{memory_block}"
            f"\n\nReturn the complete corrected Python solution only. "
            "Do not repeat the test assertions."
        )

        return self._call(system, user, max_tokens=600)

    # --------------------------------------------------
    # REFLECTION
    # --------------------------------------------------

    def reflect(
        self,
        buggy_code: str,
        corrected_code: str,
        success: bool,
        bug_category: str
    ) -> str:

        outcome = "succeeded" if success else "failed"

        system = (
            "You are an expert at writing concise, generalizable "
            "debugging lessons. "
            "Write exactly ONE sentence that captures the key lesson "
            "learned. "
            "The sentence must be actionable and specific. "
            "Do not start with 'I'. Do not use first person."
        )

        user = (
            f"Bug category: {bug_category}\n"
            f"Outcome: The fix {outcome}.\n\n"
            f"Buggy code:\n{buggy_code}\n\n"
            f"Corrected code:\n{corrected_code}\n\n"
            "Write a one-sentence lesson that would help fix "
            "similar bugs in the future."
        )

        return self._call(system, user, max_tokens=120)

    # --------------------------------------------------
    # CONFIDENCE ESTIMATION
    # --------------------------------------------------

    def estimate_confidence(
        self,
        reflection: str,
        bug_category: str,
        task_context: str
    ) -> tuple[float, str]:

        system = (
            "You are evaluating how generalizable a debugging lesson is. "
            "Respond in this exact format:\n"
            "SCORE: <number between 0.0 and 1.0>\n"
            "REASON: <one sentence>\n"
            "Do not add anything else. Commit to a specific number — "
            "do not hedge."
        )

        user = (
            f"Bug category: {bug_category}\n"
            f"Task context: {task_context}\n\n"
            f"Lesson learned: {reflection}\n\n"
            "How likely is this lesson to generalise to structurally "
            "similar future tasks? Give a score from 0.0 to 1.0."
        )

        raw = self._call(system, user, max_tokens=80)

        score = 0.5
        justification = raw

        score_match = re.search(
            r"SCORE:\s*([0-9]*\.?[0-9]+)",
            raw
        )

        reason_match = re.search(
            r"REASON:\s*(.+)",
            raw
        )

        if score_match:
            score = max(
                0.0,
                min(1.0, float(score_match.group(1)))
            )

        if reason_match:
            justification = reason_match.group(1).strip()

        return round(score, 3), justification
