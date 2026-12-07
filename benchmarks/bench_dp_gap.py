#!/usr/bin/env python3
"""Repeatable performance benchmark comparing HEAD vs working tree on dp-gap hot paths.

Measures 4 real hot paths with N=25 timed runs (after warmup), reporting median,
IQR spread, speedup ratio, and honest limiter analysis:
  1. Tiered dataset construction (build_tiered_problem_bank, 900 problems)
  2. Logical evaluator fast matcher (_normalise + _quick_match, 2,700 pairs)
  3. Structured JSON extraction (_extract_json, 900 clean/fenced/prose payloads)
  4. Benchmark metric aggregation (multi-pass per-rule filtering vs single-pass O(N), 9,000 rows)

Run:
    /Users/amar/Codes/ak/_overhaul/.venv/bin/python benchmarks/bench_dp_gap.py
"""

from __future__ import annotations

import json
import math
import random
import re
import statistics
import subprocess
import sys
import time
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis import compute_rule_metrics  # noqa: E402
from src.evaluator import _normalise as after_normalise, _quick_match as after_quick_match  # noqa: E402
from src.llm_client import _extract_json as after_extract_json  # noqa: E402
from src.models import Problem, ProblemBank  # noqa: E402
from src.problems import build_problem_bank  # noqa: E402
from src.problems_tiered import build_tiered_problem_bank as after_build_tiered  # noqa: E402
from src.rules import RULES  # noqa: E402


def _git_show(rel_path: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "show", f"HEAD:{rel_path}"],
        text=True,
    )


def _load_head_problems_tiered():
    """Load HEAD:src/problems_tiered.py using the same Problem/ProblemBank classes."""
    src = _git_show("src/problems_tiered.py")
    # Replace relative imports so it executes cleanly in an isolated module
    src = src.replace("from .models import Problem, ProblemBank", "")
    src = src.replace("from .problems import build_problem_bank", "")
    mod = types.ModuleType("head_problems_tiered")
    mod.__dict__.update({
        "Problem": Problem,
        "ProblemBank": ProblemBank,
        "build_problem_bank": build_problem_bank,
    })
    exec(compile(src, "HEAD:src/problems_tiered.py", "exec"), mod.__dict__)
    return mod.build_tiered_problem_bank


def _load_head_evaluator():
    """Extract HEAD's exact _normalise and _quick_match functions."""
    src = _git_show("src/evaluator.py")
    # Extract only the pure-stdlib _normalise and _quick_match definitions
    m = re.search(
        r"(def _normalise\(.*?)(?=\ndef score_declarative)",
        src,
        flags=re.DOTALL,
    )
    assert m is not None, "Could not locate _normalise/_quick_match in HEAD:src/evaluator.py"
    ns: dict = {"re": re, "json": json}
    exec(compile(m.group(1), "HEAD:src/evaluator.py", "exec"), ns)
    return ns["_normalise"], ns["_quick_match"]


def _load_head_extract_json():
    """Extract HEAD's exact _extract_json function."""
    src = _git_show("src/llm_client.py")
    m = re.search(
        r"(def _extract_json\(.*?)(?=\n# ---|\nclass LLMClient)",
        src,
        flags=re.DOTALL,
    )
    assert m is not None, "Could not locate _extract_json in HEAD:src/llm_client.py"
    ns: dict = {"re": re, "json": json}
    exec(compile(m.group(1), "HEAD:src/llm_client.py", "exec"), ns)
    return ns["_extract_json"]


def _head_style_multipass_metrics(rows: list[dict]) -> list[dict]:
    """Pure-Python equivalent of HEAD's groupby + 3 condition scans per rule."""
    by_rule: dict[str, list[dict]] = {}
    for row in rows:
        by_rule.setdefault(row["rule_id"], []).append(row)

    out = []
    for rid in sorted(by_rule):
        grp = by_rule[rid]
        da_vals = [float(r["score"]) for r in grp if r["condition"] == "declarative"]
        pa_vals = [float(r["score"]) for r in grp if r["condition"] == "procedural"]
        pra_vals = [float(r["score"]) for r in grp if r["condition"] == "primed"]
        da = sum(da_vals) / len(da_vals) if da_vals else math.nan
        pa = sum(pa_vals) / len(pa_vals) if pa_vals else math.nan
        pra = sum(pra_vals) / len(pra_vals) if pra_vals else math.nan
        out.append({
            "rule_id": rid,
            "rule_name": grp[0]["rule_name"],
            "complexity": grp[0]["complexity"],
            "DA": da,
            "PA": pa,
            "PrA": pra,
            "DP_Gap": da - pa,
            "Priming_Effect": pra - pa,
        })
    return out


def _bench(fn, runs: int = 25, warmup: int = 3) -> tuple[float, float, float, float]:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)  # ms
    samples.sort()
    med = statistics.median(samples)
    q1 = samples[runs // 4]
    q3 = samples[(3 * runs) // 4]
    return med, q3 - q1, samples[0], samples[-1]


def main() -> int:
    runs = 25
    print(f"dp-gap Performance Benchmark (HEAD vs working tree, N={runs} runs, warmup=3)\n")

    # 1. Tiered dataset construction
    head_build_tiered = _load_head_problems_tiered()
    h_banks = head_build_tiered(seed=42)
    a_banks = after_build_tiered(seed=42)
    for tier in ("tier1", "tier2", "tier3"):
        assert h_banks[tier].model_dump() == a_banks[tier].model_dump(), f"Mismatch in {tier}"

    h_med, h_iqr, _, _ = _bench(lambda: head_build_tiered(seed=42), runs=runs)
    a_med, a_iqr, _, _ = _bench(lambda: after_build_tiered(seed=42), runs=runs)
    print(
        f"1. build_tiered_problem_bank (900 problems)\n"
        f"   HEAD : median={h_med:7.3f} ms  IQR={h_iqr:6.3f} ms\n"
        f"   AFTER: median={a_med:7.3f} ms  IQR={a_iqr:6.3f} ms\n"
        f"   Speedup: {h_med / a_med:.2f}x  "
        f"(Limiter: Problem dataclass allocation & rng.sample in _wrap_adversarial)\n"
    )

    # 2. Logical evaluator (_normalise + _quick_match on 2,700 pairs)
    head_normalise, head_quick_match = _load_head_evaluator()
    all_probs = a_banks["tier1"].problems + a_banks["tier2"].problems + a_banks["tier3"].problems
    eval_pairs = []
    for p in all_probs:
        gt = p.ground_truth
        eval_pairs.append((gt, gt))
        eval_pairs.append((gt.upper() + "!", gt))
        eval_pairs.append(("Cannot determine from the premises.", gt))

    def _run_eval(qm):
        acc = 0
        for r, g in eval_pairs:
            if qm(r, g) == 1.0:
                acc += 1
        return acc

    h_med, h_iqr, _, _ = _bench(lambda: _run_eval(head_quick_match), runs=runs)
    a_med, a_iqr, _, _ = _bench(lambda: _run_eval(after_quick_match), runs=runs)
    print(
        f"2. evaluator._quick_match (2,700 response/ground_truth pairs)\n"
        f"   HEAD : median={h_med:7.3f} ms  IQR={h_iqr:6.3f} ms\n"
        f"   AFTER: median={a_med:7.3f} ms  IQR={a_iqr:6.3f} ms\n"
        f"   Speedup: {h_med / a_med:.2f}x  "
        f"(Limiter: str.translate + set tokenization; soundness guards add O(1) set checks)\n"
    )

    # 3. JSON extractor (_extract_json on 900 payloads)
    head_extract_json = _load_head_extract_json()
    payloads = []
    for i, p in enumerate(all_probs):
        obj = json.dumps({"conclusion": p.ground_truth, "reasoning": f"Applied {p.rule_id}."})
        if i % 3 == 0:
            payloads.append(obj)
        elif i % 3 == 1:
            payloads.append(f"Here is the JSON:\n```json\n{obj}\n```")
        else:
            payloads.append(f"Reasoning complete. Result: {obj} End.")

    h_med, h_iqr, _, _ = _bench(lambda: [head_extract_json(s) for s in payloads], runs=runs)
    a_med, a_iqr, _, _ = _bench(lambda: [after_extract_json(s) for s in payloads], runs=runs)
    print(
        f"3. llm_client._extract_json (900 clean/fenced/prose payloads)\n"
        f"   HEAD : median={h_med:7.3f} ms  IQR={h_iqr:6.3f} ms\n"
        f"   AFTER: median={a_med:7.3f} ms  IQR={a_iqr:6.3f} ms\n"
        f"   Speedup: {h_med / a_med:.2f}x  "
        f"(Limiter: json.loads/raw_decode validation for correctness vs HEAD's unvalidated rfind)\n"
    )

    # 4. Metric aggregation (9,000 rows = 10x full experiment)
    rng = random.Random(42)
    rows = []
    for rep in range(10):
        for p in a_banks["tier1"].problems:
            rule_idx = int(p.rule_id[1:]) - 1
            rule = RULES[rule_idx]
            for cond in ("declarative", "procedural", "primed"):
                rows.append({
                    "rule_id": p.rule_id,
                    "rule_name": rule.name,
                    "complexity": rule.complexity,
                    "condition": cond,
                    "score": rng.choice((0.0, 0.5, 1.0)),
                })

    assert _head_style_multipass_metrics(rows) == compute_rule_metrics(rows)
    h_med, h_iqr, _, _ = _bench(lambda: _head_style_multipass_metrics(rows), runs=runs)
    a_med, a_iqr, _, _ = _bench(lambda: compute_rule_metrics(rows), runs=runs)
    print(
        f"4. analysis.compute_rule_metrics (9,000 rows, single-pass vs multi-pass per-rule filter)\n"
        f"   HEAD-style: median={h_med:7.3f} ms  IQR={h_iqr:6.3f} ms\n"
        f"   AFTER     : median={a_med:7.3f} ms  IQR={a_iqr:6.3f} ms\n"
        f"   Speedup: {h_med / a_med:.2f}x  "
        f"(Limiter: Python dict lookup & loop dispatch over 9,000 row dicts)\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
