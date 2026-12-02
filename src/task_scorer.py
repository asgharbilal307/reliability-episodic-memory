"""
task_scorer.py
Automated binary success scoring: run the agent's fix + test assertions.

Changes vs. the first version
-----------------------------
* `extract_code` pulls the Python out of the model reply. The old version only
  stripped ``` fences, so when a model echoed prompt text such as
  "Tests that the corrected code must pass:" the whole attempt became a
  SyntaxError and was scored as a failed fix.
* Code runs in a separate Python process with a timeout, so an infinite loop
  in a generated fix can no longer hang the whole experiment.
"""

import ast
import os
import re
import subprocess
import sys
import tempfile

DEFAULT_TIMEOUT_S = 5

# Lines that are clearly prompt echo / prose, never code.
_ECHO_MARKERS = (
    "tests that the corrected code must pass",
    "original buggy code",
    "relevant lessons from past experience",
    "return the complete corrected",
    "hint ",
)


def extract_code(raw: str) -> str:
    """Return only the executable Python from an LLM reply."""
    if raw is None:
        return ""
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S | re.I)
    text = re.sub(r"<think>.*", "", text, flags=re.S | re.I)  # unterminated think block

    # Prefer fenced code blocks if the model used them.
    fences = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if fences:
        text = max(fences, key=len)
    else:
        text = re.sub(r"```(?:python|py)?", "", text, flags=re.I)

    # Cut at the first echoed prompt heading.
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip().lower().startswith(_ECHO_MARKERS):
            lines = lines[:i]
            break
    text = "\n".join(lines).strip()

    # If it still doesn't parse, drop trailing lines until it does
    # (handles trailing prose like "This fixes the off-by-one.").
    tree = None
    lines = text.splitlines()
    for end in range(len(lines), 0, -1):
        try:
            tree = ast.parse("\n".join(lines[:end]))
            text = "\n".join(lines[:end])
            break
        except SyntaxError:
            continue
    if tree is None:
        return text  # let the runner report the SyntaxError

    # Remove top-level asserts / __main__ blocks the model may have added:
    # only the provided tests decide success.
    body = []
    for node in tree.body:
        if isinstance(node, ast.Assert):
            continue
        if (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__"):
            continue
        body.append(node)
    tree.body = body
    return ast.unparse(tree)


def _run(code: str, test_code: str, timeout: float) -> dict:
    program = code + "\n\n# ---- tests ----\n" + test_code + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(program)
        path = f.name
    try:
        proc = subprocess.run(
            [sys.executable, "-I", path],
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"success": False, "error": f"Timeout: exceeded {timeout}s"}
    finally:
        os.unlink(path)

    if proc.returncode == 0:
        return {"success": True, "error": None}
    err_lines = [l for l in proc.stderr.strip().splitlines() if l.strip()]
    last = err_lines[-1] if err_lines else f"exit code {proc.returncode}"
    return {"success": False, "error": last.replace(path, "<agent_fix>")}


def score_with_detail(attempt: str, test_code: str, timeout: float = DEFAULT_TIMEOUT_S) -> dict:
    """Returns {"success": bool, "error": str | None, "clean_code": str}."""
    code = extract_code(attempt)
    if not code.strip():
        return {"success": False, "error": "EmptyAttempt: no code found", "clean_code": ""}
    result = _run(code, test_code, timeout)
    result["clean_code"] = code
    return result


def score_attempt(attempt: str, test_code: str) -> bool:
    return score_with_detail(attempt, test_code)["success"]
