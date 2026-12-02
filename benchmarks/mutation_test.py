"""Lightweight mutation testing of the numerical core (no extra dependencies).

For each target module, every arithmetic operator (+ - * / ** //), comparison (< <= > >= == !=) and
boolean constant in function bodies is a candidate mutation site. A random sample of sites
(fixed seed) is mutated one at a time (+ <-> -, * <-> /, ** -> *, // -> /, < <-> <=, > <-> >=,
== <-> !=, True <-> False) in a temporary copy of the package, and the test suite is run against
the copy. A mutant is *killed* when at least one test fails or errors (or the run exceeds the
time limit), and *survives* otherwise. The mutation score is killed / total.

Usage: python benchmarks/mutation_test.py [--per-module 40] [--workers 4]
Output: benchmarks/mutation_results.json
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = [
    "HyperRD/linalg.py",
    "HyperRD/dynamics/contagion.py",
    "HyperRD/dynamics/random_walks.py",
    "HyperRD/dynamics/synchronization.py",
    "HyperRD/analysis/early_warning.py",
    "HyperRD/analysis/information.py",
    "HyperRD/generators.py",
    "HyperRD/centrality.py",
]
SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult, ast.Pow: ast.Mult,
        ast.FloorDiv: ast.Div, ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
        ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}


def sites(tree: ast.AST) -> list[tuple[str, int]]:
    """Mutation sites inside function bodies, as (kind, index-in-walk-order)."""
    out = []
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        for node in ast.walk(fn):
            if isinstance(node, (ast.BinOp,)) and type(node.op) in SWAP:
                out.append(("binop", id(node)))
            elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in SWAP:
                out.append(("cmp", id(node)))
            elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
                out.append(("bool", id(node)))
    seen, uniq = set(), []
    for s in out:  # nested functions are walked twice
        if s[1] not in seen:
            seen.add(s[1])
            uniq.append(s)
    return uniq


def mutate(src: str, k: int) -> tuple[str, str, int]:
    tree = ast.parse(src)
    kind, target = sites(tree)[k]
    for node in ast.walk(tree):
        if id(node) != target:
            continue
        if kind == "binop":
            old = type(node.op).__name__
            node.op = SWAP[type(node.op)]()
            desc = f"{old} -> {type(node.op).__name__}"
        elif kind == "cmp":
            old = type(node.ops[0]).__name__
            node.ops = [SWAP[type(node.ops[0])]()]
            desc = f"{old} -> {type(node.ops[0]).__name__}"
        else:
            desc = f"{node.value} -> {not node.value}"
            node.value = not node.value
        return ast.unparse(tree), desc, node.lineno
    raise RuntimeError("site not found")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-module", type=int, default=40)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    rng = random.Random(2026)
    cmd = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "tests"]
    jobs = []
    for rel in TARGETS:
        original = (ROOT / rel).read_text()
        n_sites = len(sites(ast.parse(original)))
        jobs += [(rel, k) for k in sorted(rng.sample(range(n_sites), min(args.per_module, n_sites)))]

    local = threading.local()
    copies: list[Path] = []
    lock = threading.Lock()

    def workdir() -> Path:  # one private copy of the package and tests per worker thread
        if not hasattr(local, "tmp"):
            local.tmp = Path(tempfile.mkdtemp(prefix="hrd_mut_"))
            skip = shutil.ignore_patterns("__pycache__", "*.pyc")
            shutil.copytree(ROOT / "HyperRD", local.tmp / "HyperRD", ignore=skip)
            shutil.copytree(ROOT / "tests", local.tmp / "tests", ignore=skip)
            with lock:
                copies.append(local.tmp)
        return local.tmp

    def env(tmp: Path) -> dict:
        # no bytecode cache: a mutant often has the same size and mtime second as the previous source, and
        # Python would then silently reuse the stale .pyc of the unmutated module
        return {**os.environ, "PYTHONPATH": str(tmp), "PYTHONDONTWRITEBYTECODE": "1"}

    base_dir = workdir()
    base = subprocess.run(cmd, cwd=base_dir, env=env(base_dir), capture_output=True, text=True)
    assert base.returncode == 0, "test suite must pass on the unmutated code\n" + base.stdout[-2000:]
    t0 = time.perf_counter()

    def run(job):
        rel, k = job
        tmp = workdir()
        path = tmp / rel
        original = path.read_text()
        mutated, desc, line = mutate(original, k)
        path.write_text(mutated)
        try:
            r = subprocess.run(cmd, cwd=tmp, env=env(tmp), capture_output=True, text=True, timeout=args.timeout)
            killed = r.returncode != 0
        except subprocess.TimeoutExpired:
            killed = True
        finally:
            path.write_text(original)
        print(f"{'killed ' if killed else 'SURVIVED'} {rel}:{line} {desc}  [{time.perf_counter() - t0:5.0f}s]",
              flush=True)
        return {"module": rel, "line": line, "mutation": desc, "killed": killed}

    try:
        with ThreadPoolExecutor(args.workers) as pool:
            results = list(pool.map(run, jobs))
    finally:
        for c in copies:
            shutil.rmtree(c, ignore_errors=True)
    by_mod = {}
    for r in results:
        d = by_mod.setdefault(r["module"], [0, 0])
        d[0] += r["killed"]
        d[1] += 1
    summary = {"killed": sum(r["killed"] for r in results), "total": len(results),
               "per_module": {m: {"killed": k, "total": t} for m, (k, t) in by_mod.items()}}
    summary["score"] = summary["killed"] / summary["total"]
    (ROOT / "benchmarks" / "mutation_results.json").write_text(json.dumps({"summary": summary, "mutants": results},
                                                                          indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
