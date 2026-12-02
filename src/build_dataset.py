"""
build_dataset.py
Builds data/processed/problems_v2.json — the evaluation dataset used by
run_experiment.py and run_ablation.py.

Why this exists
---------------
The original 80-problem set has two problems that make results meaningless:
  1. 50/80 "buggy" prompts already pass their own tests (43 are byte-identical
     to the canonical solution). An agent can only lose on these — memory hints
     push it to "fix" correct code. They are kept, but flagged `is_control`.
  2. Three tests were wrong (HE_041, HE_043, HE_056): even the canonical
     solution failed them.

To get enough *real* bugs, we also generate mutants of every canonical
solution with category-specific AST mutation operators and keep only mutants
that (a) compile, (b) differ from the original and (c) FAIL the tests.

Usage:
    python src/build_dataset.py                # default: up to 35 per category
    python src/build_dataset.py --per_category 50 --seed 0
"""

import argparse
import ast
import copy
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from task_scorer import score_with_detail  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
RAW_FILE = os.path.join(ROOT, "data", "humaneval_subset.json")
OUT_FILE = os.path.join(ROOT, "data", "processed", "problems_v2.json")

# ------------------------------------------------------------------ #
#  1. Test fixes for the three broken problems                         #
# ------------------------------------------------------------------ #
TEST_FIXES = {
    # No triple in [-3,9,-1,3,2,30] sums to 0 -> use HumanEval's own case.
    "HE_041": ("assert triples_sum_to_zero([-3,9,-1,3,2,30])==True",
               "assert triples_sum_to_zero([1,3,-2,1])==True"),
    # Median of [-10,4,6,1000,10,20] is (6+10)/2 = 8.0, not 15.0.
    "HE_043": ("-15.0)<1e-6", "-8.0)<1e-6"),
    # Missing closing parenthesis.
    "HE_056": ("assert total_match([],[]==[]", "assert total_match([],[])==[]"),
}


# ------------------------------------------------------------------ #
#  2. Mutation operators                                               #
# ------------------------------------------------------------------ #

class _SiteMutator(ast.NodeTransformer):
    """Applies operator `op` at the k-th matching site only (k=None -> count)."""

    def __init__(self, op: str, target: int | None):
        self.op = op
        self.target = target
        self.count = 0
        self.applied = False

    def _hit(self) -> bool:
        i = self.count
        self.count += 1
        return self.target is not None and i == self.target

    # ---- off_by_one ------------------------------------------------ #
    def visit_Compare(self, node):
        self.generic_visit(node)
        swaps_obo = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt}
        swaps_logic = {ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
        table = swaps_obo if self.op == "cmp_boundary" else swaps_logic if self.op == "eq_flip" else None
        if table and len(node.ops) == 1 and type(node.ops[0]) in table:
            if self._hit():
                node.ops = [table[type(node.ops[0])]()]
                self.applied = True
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        name = node.func.id if isinstance(node.func, ast.Name) else None
        if self.op in ("range_stop_plus", "range_stop_minus") and name == "range" and node.args:
            if self._hit():
                idx = 0 if len(node.args) == 1 else 1
                op = ast.Add() if self.op == "range_stop_plus" else ast.Sub()
                node.args[idx] = ast.BinOp(left=node.args[idx], op=op, right=ast.Constant(1))
                self.applied = True
        elif self.op == "minmax_swap" and name in ("min", "max"):
            if self._hit():
                node.func = ast.Name(id="max" if name == "min" else "min", ctx=ast.Load())
                self.applied = True
        elif self.op == "unwrap_cast" and name in ("int", "str", "float", "list") and len(node.args) == 1:
            if self._hit():
                self.applied = True
                return node.args[0]
        elif self.op == "drop_len" and name == "len" and len(node.args) == 1:
            if self._hit():
                self.applied = True
                return node.args[0]
        return node

    # ---- logic / type ---------------------------------------------- #
    def visit_BoolOp(self, node):
        self.generic_visit(node)
        if self.op == "andor_swap" and self._hit():
            node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
            self.applied = True
        return node

    def visit_UnaryOp(self, node):
        self.generic_visit(node)
        if self.op == "drop_not" and isinstance(node.op, ast.Not) and self._hit():
            self.applied = True
            return node.operand
        return node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if self.op == "floordiv_swap" and isinstance(node.op, (ast.FloorDiv, ast.Div)):
            if self._hit():
                node.op = ast.Div() if isinstance(node.op, ast.FloorDiv) else ast.FloorDiv()
                self.applied = True
        elif self.op == "addsub_swap" and isinstance(node.op, (ast.Add, ast.Sub)):
            if self._hit():
                node.op = ast.Sub() if isinstance(node.op, ast.Add) else ast.Add()
                self.applied = True
        return node

    def visit_Return(self, node):
        self.generic_visit(node)
        if (self.op == "bool_return_flip" and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, bool)):
            if self._hit():
                node.value = ast.Constant(not node.value.value)
                self.applied = True
        return node


def _scope_mutants(tree: ast.Module) -> list[ast.Module]:
    """
    scope_error: move a local accumulator initialisation (`x = <const>` that is
    later updated with `x += ...`) out of the function to module level.
    Produces UnboundLocalError — the classic Python scope bug (cf. HE_055).
    """
    out = []
    for fi, fn in enumerate(tree.body):
        if not isinstance(fn, ast.FunctionDef):
            continue
        aug_names = {n.target.id for n in ast.walk(fn)
                     if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name)}
        for si, stmt in enumerate(fn.body):
            if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id in aug_names
                    and isinstance(stmt.value, (ast.Constant, ast.List, ast.Dict))):
                t = copy.deepcopy(tree)
                f = t.body[fi]
                moved = f.body.pop(si)
                if not f.body:
                    continue
                name = moved.targets[0].id
                moved.targets[0].id = name.upper()
                # rename every use inside the function to the global name
                for n in ast.walk(f):
                    if isinstance(n, ast.Name) and n.id == name:
                        n.id = name.upper()
                t.body.insert(fi, moved)
                out.append(t)
    return out


OPERATORS = {
    "off_by_one":  ["range_stop_plus", "range_stop_minus", "cmp_boundary"],
    "logic_error": ["andor_swap", "eq_flip", "drop_not", "bool_return_flip",
                    "minmax_swap", "addsub_swap"],
    "type_error":  ["floordiv_swap", "unwrap_cast", "drop_len"],
}

DESCRIPTIONS = {
    "range_stop_plus":  "Loop range upper bound is one too large",
    "range_stop_minus": "Loop range upper bound is one too small",
    "cmp_boundary":     "Boundary comparison uses the wrong strictness (< vs <=)",
    "andor_swap":       "Boolean operator swapped (and/or)",
    "eq_flip":          "Equality check inverted (== vs !=)",
    "drop_not":         "Missing negation in a condition",
    "bool_return_flip": "Returns the wrong boolean literal",
    "minmax_swap":      "min/max swapped",
    "addsub_swap":      "Arithmetic operator swapped (+/-)",
    "floordiv_swap":    "Integer vs float division confused (// vs /)",
    "unwrap_cast":      "Missing type conversion",
    "drop_len":         "Collection used where its length (an int) was needed",
    "global_accum":     "Accumulator defined at module scope, assigned inside function",
}


def mutants_of(code: str):
    """Yield (category, operator, mutant_code) for every applicable site."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return
    for cat, ops in OPERATORS.items():
        for op in ops:
            counter = _SiteMutator(op, None)
            counter.visit(copy.deepcopy(tree))
            for k in range(counter.count):
                m = _SiteMutator(op, k)
                t = m.visit(copy.deepcopy(tree))
                if m.applied:
                    ast.fix_missing_locations(t)
                    yield cat, op, ast.unparse(t)
    for t in _scope_mutants(tree):
        ast.fix_missing_locations(t)
        yield "scope_error", "global_accum", ast.unparse(t)


# ------------------------------------------------------------------ #
#  3. Build                                                            #
# ------------------------------------------------------------------ #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_category", type=int, default=30,
                    help="Max real-bug problems per category (handwritten first, then mutants).")
    ap.add_argument("--max_per_source", type=int, default=4,
                    help="Max mutants per (source problem, category) — keeps variety.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    with open(RAW_FILE) as f:
        raw = json.load(f)

    # -- fix tests
    for p in raw:
        if p["task_id"] in TEST_FIXES:
            old, new = TEST_FIXES[p["task_id"]]
            assert old in p["test"], f"{p['task_id']}: expected text not found"
            p["test"] = p["test"].replace(old, new)

    bad = [p["task_id"] for p in raw if not score_with_detail(p["canonical_solution"], p["test"])["success"]]
    if bad:
        sys.exit(f"Canonical solutions still failing after fixes: {bad}")

    problems = []
    handwritten_real = Counter()
    for p in raw:
        is_control = score_with_detail(p["prompt"], p["test"])["success"]
        q = dict(p)
        q.update(source_task=p["task_id"], source="handwritten",
                 is_control=is_control, mutation_op=None)
        q.pop("split", None)
        problems.append(q)
        if not is_control:
            handwritten_real[p["bug_category"]] += 1

    # -- mutants
    pool = defaultdict(list)          # category -> list of candidate dicts
    seen = set()
    for p in raw:
        per_src = Counter()
        cands = list(mutants_of(p["canonical_solution"]))
        rng.shuffle(cands)
        for cat, op, code in cands:
            if per_src[cat] >= args.max_per_source:
                continue
            key = code.strip()
            if key in seen or key == ast.unparse(ast.parse(p["canonical_solution"])).strip():
                continue
            seen.add(key)
            if score_with_detail(code, p["test"])["success"]:
                continue                      # tests don't catch it -> not a usable bug
            per_src[cat] += 1
            pool[cat].append({
                "task_id": f"{p['task_id']}_M{per_src[cat]}{cat[:2].upper()}",
                "bug_category": cat,
                "prompt": code,
                "canonical_solution": p["canonical_solution"],
                "test": p["test"],
                "description": DESCRIPTIONS[op],
                "function_length": len(code.strip().splitlines()),
                "complexity": p.get("complexity"),
                "source_task": p["task_id"],
                "source": "mutant",
                "is_control": False,
                "mutation_op": op,
            })

    for cat in ["off_by_one", "type_error", "scope_error", "logic_error"]:
        need = max(0, args.per_category - handwritten_real[cat])
        rng.shuffle(pool[cat])
        problems.extend(pool[cat][:need])

    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    with open(OUT_FILE, "w") as f:
        json.dump(problems, f, indent=2)

    real = [p for p in problems if not p["is_control"]]
    print(f"Wrote {len(problems)} problems to {OUT_FILE}")
    print(f"  control (already correct): {sum(p['is_control'] for p in problems)}")
    print(f"  real bugs:                 {len(real)}")
    for cat in ["off_by_one", "type_error", "scope_error", "logic_error"]:
        c = [p for p in real if p["bug_category"] == cat]
        print(f"    {cat:12s} {len(c):3d}  (handwritten {sum(p['source']=='handwritten' for p in c)}, "
              f"mutant {sum(p['source']=='mutant' for p in c)}, "
              f"available mutants {len(pool[cat])})")


if __name__ == "__main__":
    main()
