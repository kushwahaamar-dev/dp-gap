"""
Scoring engine for D-P Gap experiment responses.

Two modes:
  1. LLM-based evaluation (uses a separate OpenAI/Ollama call to grade)
  2. Keyword-based fast matching (for CI / offline scoring)

Usage:
    python -m src.evaluator --input results/raw_responses.csv --output results/scored_results.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

from .models import Condition, EvaluatorVerdict
from .prompts import EVAL_DEC_SYSTEM, EVAL_DEC_USER, EVAL_PRO_SYSTEM, EVAL_PRO_USER
from .rules import RULES_BY_ID

if TYPE_CHECKING:
    import pandas as pd
    from .llm_client import LLMClient

logger = logging.getLogger(__name__)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9 ]")
_ASCII_TABLE = {
    c: (chr(c) if (48 <= c <= 57 or 97 <= c <= 122 or c == 32) else None)
    for c in range(128)
}
_LOGIC_SYM_RE = re.compile(r"[¬∧∨→↔∀∃⊥⊢≡]")
_RELATION_SYM_RE = re.compile(r"[<>=]")
_NEGATION_WORDS = frozenset({
    "not", "no", "never", "neither", "nor", "false", "cannot", "cant",
    "dont", "doesnt", "didnt", "isnt", "arent", "wasnt", "werent", "wont", "wouldnt",
})
_ORDER_SENSITIVE_WORDS = frozenset({
    "than", "greater", "less", "older", "younger", "taller", "shorter",
    "faster", "slower", "heavier", "lighter", "before", "after", "implies",
    "if", "then", "only", "unless", "because", "above", "below", "more", "fewer",
})


def _normalise(s: str) -> str:
    """Lowercase, strip punctuation and whitespace for fuzzy matching."""
    low = s.lower()
    if low.isascii():
        return low.translate(_ASCII_TABLE).strip()
    return _NON_ALNUM_RE.sub("", low).strip()


def _quick_match(response: str, ground_truth: str) -> float | None:
    """Fast keyword match — returns 1.0 / 0.0 or None if unsure.

    Stricter & soundness-preserving:
      - Symbolic formulas (¬, ∧, ∨, →, ↔, …) only auto-match on exact strip equality.
      - Complex answers (>8 ground-truth words) fall back to LLM-as-judge.
      - Negation-parity mismatches or order-sensitive comparisons fall back to LLM-as-judge.
    """
    if not isinstance(response, str) or not isinstance(ground_truth, str):
        return None
    if (not ground_truth.isascii() and _LOGIC_SYM_RE.search(ground_truth)) or (
        not response.isascii() and _LOGIC_SYM_RE.search(response)
    ):
        return 1.0 if response.strip() == ground_truth.strip() else None

    if _RELATION_SYM_RE.search(response) or _RELATION_SYM_RE.search(ground_truth):
        same = response.strip().rstrip(".").strip() == ground_truth.strip().rstrip(".").strip()
        return 1.0 if same else None

    r, g = _normalise(response), _normalise(ground_truth)
    if not r or not g:
        return None

    gt_tokens = g.split()
    gt_words = set(gt_tokens)
    if len(gt_words) > 8:
        return None

    if r == g:
        return 1.0

    resp_words = set(r.split())
    # Never auto-accept when negation polarity differs or order-sensitive relations appear
    gt_neg = bool(gt_words & _NEGATION_WORDS)
    resp_neg = bool(resp_words & _NEGATION_WORDS)

    overlap = len(gt_words & resp_words) / len(gt_words)
    if overlap < 0.20:
        return 0.0
    if gt_neg or resp_neg or (gt_words & _ORDER_SENSITIVE_WORDS):
        return None
    if overlap > 0.90 and len(resp_words) <= len(gt_words) + 3:
        return 1.0
    return None  # uncertain → fall back to LLM


def _extract_conclusion(raw_response: str) -> str:
    """Safely extract string conclusion from JSON or raw text."""
    try:
        parsed = json.loads(raw_response)
        if isinstance(parsed, dict) and "conclusion" in parsed:
            val = parsed["conclusion"]
            return val if isinstance(val, str) else ("" if val is None else str(val))
    except (json.JSONDecodeError, TypeError):
        pass
    return raw_response


def score_declarative(
    rule_id: str,
    raw_response: str,
    llm: LLMClient,
) -> EvaluatorVerdict:
    """Score a DECLARATIVE condition response."""
    rule = RULES_BY_ID[rule_id]
    prompt = EVAL_DEC_USER.format(
        rule_name=rule.name,
        rule_formal=rule.formal,
        rule_description=rule.description,
        response=raw_response,
    )
    return llm.call(EVAL_DEC_SYSTEM, prompt, EvaluatorVerdict)


def score_procedural(
    problem_text: str,
    ground_truth: str,
    raw_response: str,
    llm: LLMClient,
) -> EvaluatorVerdict:
    """Score a PROCEDURAL or PRIMED condition response."""
    conclusion = _extract_conclusion(raw_response)

    quick = _quick_match(conclusion, ground_truth)
    if quick is not None:
        return EvaluatorVerdict(score=quick, feedback="Auto-scored via keyword match.")

    prompt = EVAL_PRO_USER.format(
        problem_text=problem_text,
        ground_truth=ground_truth,
        conclusion=conclusion,
    )
    return llm.call(EVAL_PRO_SYSTEM, prompt, EvaluatorVerdict)


def score_results_csv(
    input_path: Path,
    output_path: Path,
    model: str = "gpt-4o-mini",
) -> pd.DataFrame:
    """Score all rows in a raw_responses CSV and save scored results."""
    import pandas as pd
    from tqdm import tqdm
    from .llm_client import LLMClient
    from .problems import load_problem_bank

    df = pd.read_csv(input_path)
    llm = LLMClient(model=model)
    problems_by_id = {p.id: p for p in load_problem_bank().problems}

    scores: list[float] = []
    feedbacks: list[str] = []
    failed: list[int] = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Scoring"):
        condition = row["condition"]
        raw = str(row.get("raw_response", ""))
        try:
            if condition == Condition.DECLARATIVE.value:
                verdict = score_declarative(row["rule_id"], raw, llm)
            else:
                prob = problems_by_id.get(row["problem_id"])
                verdict = score_procedural(
                    prob.text if prob else "",
                    prob.ground_truth if prob else "",
                    raw,
                    llm,
                )
        except Exception as e:
            logger.warning("Judge failed for %s/%s, row left unscored: %s", row["problem_id"], condition, e)
            failed.append(idx)
            continue
        scores.append(verdict.score)
        feedbacks.append(verdict.feedback)

    df = df.drop(index=failed)
    df["score"] = scores
    df["feedback"] = feedbacks
    df.to_csv(output_path, index=False)
    logger.info("Saved scored results to %s", output_path)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Score D-P Gap responses")
    parser.add_argument("--input", required=True, help="Path to raw_responses.csv")
    parser.add_argument("--output", required=True, help="Path for scored_results.csv")
    parser.add_argument(
        "--model",
        default=None,
        help="Model for judge (default: mistral:7b if OLLAMA_BASE_URL set, else gpt-4o-mini)",
    )
    args = parser.parse_args()
    from .experiment import _default_model

    model = args.model or _default_model()
    score_results_csv(Path(args.input), Path(args.output), model=model)
