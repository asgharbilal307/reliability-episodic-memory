"""
task_scorer.py
Automated binary success scoring: exec the agent's fix + test assertions.
No human evaluation required per episode.
"""

import re
import textwrap


def _clean_code(code: str) -> str:
    """Strip markdown fences and leading/trailing whitespace."""
    code = re.sub(r"```(?:python)?", "", code)
    code = re.sub(r"```", "", code)
    return textwrap.dedent(code).strip()


def score_attempt(canonical_or_attempt: str, test_code: str) -> bool:
    """
    Execute the agent's corrected function in a sandboxed namespace,
    then run the test assertions.
    Returns True (success) if all assertions pass, False otherwise.
    """
    code = _clean_code(canonical_or_attempt)
    namespace: dict = {}
    try:
        exec(compile(code, "<agent_fix>", "exec"), namespace)
        exec(compile(test_code, "<test>", "exec"), namespace)
        return True
    except AssertionError:
        return False
    except SyntaxError:
        return False
    except Exception:
        return False


def score_with_detail(attempt: str, test_code: str) -> dict:
    """Extended scorer that also returns the error type for logging."""
    code = _clean_code(attempt)
    namespace: dict = {}
    try:
        exec(compile(code, "<agent_fix>", "exec"), namespace)
        exec(compile(test_code, "<test>", "exec"), namespace)
        return {"success": True, "error": None}
    except AssertionError as e:
        return {"success": False, "error": f"AssertionError: {e}"}
    except SyntaxError as e:
        return {"success": False, "error": f"SyntaxError: {e}"}
    except Exception as e:
        return {"success": False, "error": f"{type(e).__name__}: {e}"}
