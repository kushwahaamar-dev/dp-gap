"""
Main experiment runner for the D-P Gap study.

For each problem, runs three conditions:
  A. Declarative — ask the LLM to explain the rule
  B. Procedural — ask the LLM to apply the rule (without naming it)
  C. Primed     — remind the LLM of the rule, then ask it to apply

Usage:
    python -m src.experiment                       # full run
    python -m src.experiment --rules R01 R02       # subset
    python -m src.experiment --max-problems 5      # quick smoke test
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .evaluator import score_declarative, score_procedural
from .llm_client import LLMClient
from .models import Condition, DeclarativeResponse, ExperimentResult, ProceduralResponse
from .problems import load_problem_bank
from .prompts import DEC_SYSTEM, DEC_USER, PRI_SYSTEM, PRI_USER, PRO_SYSTEM, PRO_USER
from .rules import RULES_BY_ID

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


def _default_model() -> str:
    """Default model: mistral:7b when using Ollama, else gpt-4o-mini."""
    return "mistral:7b" if os.getenv("OLLAMA_BASE_URL", "").strip() else "gpt-4o-mini"


def _run_condition(
    *,
    rule_id: str,
    problem_id: str,
    condition: Condition,
    system_prompt: str,
    user_prompt: str,
    response_model: type[DeclarativeResponse] | type[ProceduralResponse],
    llm: LLMClient,
    score_fn,
) -> ExperimentResult:
    """Shared execution path for Declarative, Procedural, and Primed conditions."""
    rule = RULES_BY_ID[rule_id]
    start = time.time()
    try:
        resp = llm.call(system_prompt, user_prompt, response_model)
        raw = json.dumps(resp.model_dump())
    except Exception as e:
        raw = str(e)
    elapsed = time.time() - start
    verdict = score_fn(raw)
    return ExperimentResult(
        problem_id=problem_id,
        rule_id=rule_id,
        rule_name=rule.name,
        complexity=rule.complexity,
        condition=condition,
        raw_response=raw,
        score=verdict.score,
        tokens_used=llm.total_tokens_used,
        latency_seconds=elapsed,
    )


def run_declarative(
    rule_id: str,
    problem_id: str,
    llm: LLMClient,
    eval_llm: LLMClient,
) -> ExperimentResult:
    """Condition A: ask the model to explain the rule."""
    rule = RULES_BY_ID[rule_id]
    return _run_condition(
        rule_id=rule_id,
        problem_id=problem_id,
        condition=Condition.DECLARATIVE,
        system_prompt=DEC_SYSTEM,
        user_prompt=DEC_USER.format(rule_name=rule.name),
        response_model=DeclarativeResponse,
        llm=llm,
        score_fn=lambda raw: score_declarative(rule_id, raw, eval_llm),
    )


def run_procedural(
    rule_id: str,
    problem_id: str,
    problem_text: str,
    ground_truth: str,
    llm: LLMClient,
    eval_llm: LLMClient,
) -> ExperimentResult:
    """Condition B: solve the problem without being told the rule."""
    return _run_condition(
        rule_id=rule_id,
        problem_id=problem_id,
        condition=Condition.PROCEDURAL,
        system_prompt=PRO_SYSTEM,
        user_prompt=PRO_USER.format(problem_text=problem_text),
        response_model=ProceduralResponse,
        llm=llm,
        score_fn=lambda raw: score_procedural(problem_text, ground_truth, raw, eval_llm),
    )


def run_primed(
    rule_id: str,
    problem_id: str,
    problem_text: str,
    ground_truth: str,
    llm: LLMClient,
    eval_llm: LLMClient,
) -> ExperimentResult:
    """Condition C: remind the model of the rule, then solve."""
    rule = RULES_BY_ID[rule_id]
    return _run_condition(
        rule_id=rule_id,
        problem_id=problem_id,
        condition=Condition.PRIMED,
        system_prompt=PRI_SYSTEM,
        user_prompt=PRI_USER.format(
            rule_name=rule.name,
            rule_description=rule.description,
            rule_formal=rule.formal,
            problem_text=problem_text,
        ),
        response_model=ProceduralResponse,
        llm=llm,
        score_fn=lambda raw: score_procedural(problem_text, ground_truth, raw, eval_llm),
    )


def _load_completed(output_path: Path) -> set[str]:
    """Load already-completed (problem_id, condition) pairs from an existing CSV."""
    if not output_path.exists():
        return set()
    try:
        import pandas as pd
        df = pd.read_csv(output_path, usecols=["problem_id", "condition"])
        return {f"{pid}_{cond}" for pid, cond in zip(df["problem_id"], df["condition"])}
    except Exception:
        return set()


def _append_rows(output_path: Path, rows: list[dict[str, Any]]) -> None:
    """Append rows to CSV, creating header if file doesn't exist."""
    import pandas as pd
    df = pd.DataFrame(rows)
    write_header = not output_path.exists() or output_path.stat().st_size == 0
    df.to_csv(output_path, mode="a", header=write_header, index=False)


def run_experiment(
    rules: list[str] | None = None,
    max_problems_per_rule: int | None = None,
    model: str | None = None,
    output_dir: Path = Path("results"),
    problem_bank_path: Path | None = None,
) -> pd.DataFrame:
    """Run the full 3-condition experiment with incremental saves."""
    import pandas as pd
    from tqdm import tqdm

    model = model or _default_model()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "experiment_results.csv"
    bank = load_problem_bank(problem_bank_path)

    completed = _load_completed(output_path)
    if completed:
        logger.info("Resuming: found %d already-completed data points", len(completed))

    llm = LLMClient(model=model, temperature=0.0)
    eval_llm = LLMClient(model=model, temperature=0.0)

    rule_filter = set(rules) if rules else None
    problems_by_rule: dict[str, list] = {}
    for prob in bank.problems:
        if rule_filter is None or prob.rule_id in rule_filter:
            problems_by_rule.setdefault(prob.rule_id, []).append(prob)

    total = sum(
        min(len(ps), max_problems_per_rule or len(ps))
        for ps in problems_by_rule.values()
    )
    pbar = tqdm(total=total * 3, desc="Running experiment")

    skip_count = 0
    buffer: list[dict[str, Any]] = []
    flush_every = 30

    for rule_id in sorted(problems_by_rule):
        probs = problems_by_rule[rule_id][:max_problems_per_rule]
        for prob in probs:
            dispatch = (
                ("declarative", lambda: run_declarative(prob.rule_id, prob.id, llm, eval_llm)),
                ("procedural", lambda: run_procedural(prob.rule_id, prob.id, prob.text, prob.ground_truth, llm, eval_llm)),
                ("primed", lambda: run_primed(prob.rule_id, prob.id, prob.text, prob.ground_truth, llm, eval_llm)),
            )
            for condition_name, runner in dispatch:
                if f"{prob.id}_{condition_name}" in completed:
                    skip_count += 1
                    pbar.update(1)
                    continue

                llm.reset_tracking()
                try:
                    buffer.append(runner().model_dump())
                except Exception as e:
                    logger.error("Failed %s %s: %s", prob.id, condition_name, e)
                    rule = RULES_BY_ID[prob.rule_id]
                    buffer.append(ExperimentResult(
                        problem_id=prob.id,
                        rule_id=prob.rule_id,
                        rule_name=rule.name,
                        complexity=rule.complexity,
                        condition=Condition(condition_name),
                        raw_response=f"ERROR: {e}",
                    ).model_dump())

                pbar.update(1)
                if len(buffer) >= flush_every:
                    _append_rows(output_path, buffer)
                    buffer.clear()

    if buffer:
        _append_rows(output_path, buffer)
        buffer.clear()

    pbar.close()
    if skip_count:
        logger.info("Skipped %d already-completed data points", skip_count)

    df = pd.read_csv(output_path)
    logger.info("Saved %d results to %s", len(df), output_path)
    print(f"\n✓ Experiment complete: {len(df)} data points saved to {output_path}")
    print(f"  Generation API usage: {llm.usage_summary}")
    print(f"  Evaluator  API usage: {eval_llm.usage_summary}")
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Run D-P Gap experiment")
    parser.add_argument("--rules", nargs="+", default=None, help="Rule IDs to test (e.g. R01 R05)")
    parser.add_argument("--max-problems", type=int, default=None, help="Max problems per rule")
    parser.add_argument(
        "--model",
        default=None,
        help="Model name (default: mistral:7b if OLLAMA_BASE_URL set, else gpt-4o-mini)",
    )
    parser.add_argument("--output-dir", default="results", help="Output directory")
    args = parser.parse_args()
    run_experiment(
        rules=args.rules,
        max_problems_per_rule=args.max_problems,
        model=args.model if args.model is not None else _default_model(),
        output_dir=Path(args.output_dir),
    )
