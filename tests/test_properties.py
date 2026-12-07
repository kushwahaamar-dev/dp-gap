"""Hypothesis property-based tests and regression tests for dp-gap.

Git history note:
  Repository history contains 1 commit (da582c3, initial commit; 0 bug-fix commits).
  Properties below cover core logical inference soundness, D-P gap metric bounds
  and partition conservation, parser/grader soundness (including regressions for
  converse and negation-scope auto-scoring bugs discovered during formal
  verification), and dataset invariants.
"""

from __future__ import annotations

import json
import math
import string
import sys
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis import compute_rule_metrics, summarize_outcome_partition
from src.evaluator import _extract_conclusion, _normalise, _quick_match
from src.llm_client import _extract_json
from src.models import (
    Condition,
    DeclarativeResponse,
    EvaluatorVerdict,
    ExperimentResult,
    LogicalRule,
    Problem,
    ProblemBank,
    ProceduralResponse,
)
from src.problems import build_problem_bank
from src.problems_tiered import build_tiered_problem_bank
from src.rules import RULES, RULES_BY_ID


# ── 1. Logical Inference Rule Soundness ──────────────────────────────────────

def _imp(a: bool, b: bool) -> bool:
    return (not a) or b


@given(p=st.booleans(), q=st.booleans(), r=st.booleans(), s=st.booleans())
def test_propositional_rules_soundness(p: bool, q: bool, r: bool, s: bool) -> None:
    """Truth-table soundness for all propositional rules R01-R08, R10, R12-R15."""
    # R01 Modus Ponens
    if _imp(p, q) and p:
        assert q
    # R02 Modus Tollens
    if _imp(p, q) and (not q):
        assert not p
    # R03 Hypothetical Syllogism
    if _imp(p, q) and _imp(q, r):
        assert _imp(p, r)
    # R04 Disjunctive Syllogism
    if (p or q) and (not p):
        assert q
    # R05 Contrapositive
    assert _imp(p, q) == _imp(not q, not p)
    # R06 De Morgan I
    assert (not (p and q)) == ((not p) or (not q))
    # R07 De Morgan II
    assert (not (p or q)) == ((not p) and (not q))
    # R08 Double Negation
    assert (not (not p)) == p
    # R10 Proof by Contradiction
    if _imp(not p, False):
        assert p
    # R12 Biconditional Elimination
    assert (p == q) == (_imp(p, q) and _imp(q, p))
    # R13 Constructive Dilemma
    if _imp(p, q) and _imp(r, s) and (p or r):
        assert q or s
    # R14 Absorption
    if _imp(p, q):
        assert _imp(p, p and q)
    # R15 Material Implication
    assert _imp(p, q) == ((not p) or q)


@given(
    a=st.floats(allow_nan=False, allow_infinity=False),
    b=st.floats(allow_nan=False, allow_infinity=False),
    c=st.floats(allow_nan=False, allow_infinity=False),
)
def test_r09_transitivity_soundness(a: float, b: float, c: float) -> None:
    """R09 Transitivity holds for all finite reals."""
    if a > b and b > c:
        assert a > c


def test_rules_catalogue_integrity() -> None:
    """All 15 rules R01..R15 exist, are unique, and map 1-to-1 in RULES_BY_ID."""
    assert len(RULES) == 15
    expected_ids = [f"R{i:02d}" for i in range(1, 16)]
    assert [r.id for r in RULES] == expected_ids
    assert set(RULES_BY_ID.keys()) == set(expected_ids)
    for r in RULES:
        assert 1 <= r.complexity <= 5
        assert r.name and r.formal and r.description and r.example


# ── 2. D-P Gap Metrics & Outcome Partition Conservation ──────────────────────

_unit_score = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
_discrete_score = st.sampled_from([0.0, 0.5, 1.0])


@given(
    rule_scores=st.dictionaries(
        keys=st.sampled_from([r.id for r in RULES]),
        values=st.tuples(
            st.lists(_unit_score, min_size=1, max_size=15),
            st.lists(_unit_score, min_size=1, max_size=15),
            st.lists(_unit_score, min_size=1, max_size=15),
        ),
        min_size=1,
        max_size=15,
    )
)
@settings(max_examples=150)
def test_compute_rule_metrics_bounds_and_identities(rule_scores) -> None:
    """DA, PA, PrA in [0,1]; DP_Gap and Priming_Effect in [-1,1]; exact identities."""
    rows = []
    for rid, (da_list, pa_list, pra_list) in rule_scores.items():
        rule = RULES_BY_ID[rid]
        for cond, scores in (
            ("declarative", da_list),
            ("procedural", pa_list),
            ("primed", pra_list),
        ):
            for sc in scores:
                rows.append({
                    "rule_id": rid,
                    "rule_name": rule.name,
                    "complexity": rule.complexity,
                    "condition": cond,
                    "score": sc,
                })

    metrics = compute_rule_metrics(rows)
    assert [m["rule_id"] for m in metrics] == sorted(rule_scores.keys())

    for m in metrics:
        assert 0.0 <= m["DA"] <= 1.0
        assert 0.0 <= m["PA"] <= 1.0
        assert 0.0 <= m["PrA"] <= 1.0
        assert -1.0 <= m["DP_Gap"] <= 1.0
        assert -1.0 <= m["Priming_Effect"] <= 1.0
        assert math.isclose(m["DP_Gap"], m["DA"] - m["PA"], abs_tol=1e-12)
        assert math.isclose(m["Priming_Effect"], m["PrA"] - m["PA"], abs_tol=1e-12)
        assert math.isclose(
            m["DP_Gap"] - m["Priming_Effect"],
            m["DA"] - m["PrA"],
            abs_tol=1e-12,
        )


@given(scores=st.lists(_unit_score, min_size=0, max_size=50))
def test_outcome_partition_conservation(scores: list[float]) -> None:
    """Partition counts conserve total and sandwich mean_score."""
    summary = summarize_outcome_partition(scores)
    n_c = summary["n_correct"]
    n_p = summary["n_partial"]
    n_i = summary["n_incorrect"]
    n_t = summary["n_total"]

    assert n_t == len(scores)
    assert n_c + n_p + n_i == n_t
    assert n_c >= 0 and n_p >= 0 and n_i >= 0

    if n_t == 0:
        assert math.isnan(summary["mean_score"])
    else:
        mean = summary["mean_score"]
        assert 0.0 <= mean <= 1.0
        assert n_c / n_t - 1e-12 <= mean <= (n_c + n_p) / n_t + 1e-12


@given(scores=st.lists(_discrete_score, min_size=1, max_size=50))
def test_outcome_partition_discrete_rubric_exact(scores: list[float]) -> None:
    """For discrete rubric {0.0, 0.5, 1.0}, mean_score == (n_correct + 0.5*n_partial)/n_total."""
    summary = summarize_outcome_partition(scores)
    expected = (summary["n_correct"] + 0.5 * summary["n_partial"]) / summary["n_total"]
    assert math.isclose(summary["mean_score"], expected, abs_tol=1e-12)


@pytest.mark.parametrize("bad_score", [-0.01, 1.01, float("nan"), float("inf"), float("-inf")])
def test_outcome_partition_rejects_invalid_scores(bad_score: float) -> None:
    """Out-of-range or non-finite scores raise ValueError instead of corrupting counts."""
    with pytest.raises(ValueError):
        summarize_outcome_partition([0.5, bad_score])


# ── 3. Parser & Grader Edge Cases ────────────────────────────────────────────

_SAFE_WORD = st.text(
    alphabet=string.ascii_lowercase,
    min_size=2,
    max_size=8,
).filter(
    lambda w: w not in {
        "not", "no", "never", "neither", "nor", "false", "cannot", "cant",
        "dont", "doesnt", "didnt", "isnt", "arent", "wasnt", "werent", "wont", "wouldnt",
        "than", "greater", "less", "older", "younger", "taller", "shorter",
        "faster", "slower", "heavier", "lighter", "before", "after", "implies",
        "if", "then", "only", "unless", "because", "above", "below", "more", "fewer",
    }
)


@given(s=st.text(max_size=100))
def test_normalise_idempotent(s: str) -> None:
    """_normalise is idempotent and never raises on arbitrary Unicode."""
    once = _normalise(s)
    twice = _normalise(once)
    assert once == twice
    assert once == once.strip()


@given(r=st.text(max_size=80), g=st.text(max_size=80))
def test_quick_match_output_domain(r: str, g: str) -> None:
    """_quick_match always returns None, 0.0, or 1.0."""
    res = _quick_match(r, g)
    assert res in (None, 0.0, 1.0)


@given(words=st.lists(_SAFE_WORD, min_size=1, max_size=8))
def test_quick_match_exact_identity(words: list[str]) -> None:
    """Identical short non-symbolic strings always score 1.0."""
    text = " ".join(words)
    assert _quick_match(text, text) == 1.0
    assert _quick_match(text.upper() + "!", text) == 1.0


@given(p=_SAFE_WORD, q=_SAFE_WORD)
def test_quick_match_rejects_converse_and_negation_scope_swap(p: str, q: str) -> None:
    """Regression: converse ('if Q then P') and negation-scope swap never auto-accept."""
    if p == q:
        return
    assert _quick_match(f"If {q} then {p}", f"If {p} then {q}") is None
    assert _quick_match(f"{p} or not {q}", f"not {p} or {q}") is None
    assert _quick_match(f"not {p}", p) is None
    assert _quick_match(f"{q} is taller than {p}", f"{p} is taller than {q}") is None


@given(
    sym=st.sampled_from(list("¬∧∨→↔∀∃⊥⊢≡")),
    left=_SAFE_WORD,
    right=_SAFE_WORD,
)
def test_quick_match_symbolic_strict(sym: str, left: str, right: str) -> None:
    """Symbolic formulas auto-accept only on exact strip equality."""
    formula = f"{left} {sym} {right}"
    assert _quick_match(f"  {formula}  ", formula) == 1.0
    if left != right:
        assert _quick_match(f"{right} {sym} {left}", formula) is None


@given(
    val=st.one_of(
        st.text(max_size=50),
        st.integers(),
        st.none(),
        st.lists(st.integers(), max_size=3),
    )
)
def test_extract_conclusion_json_types(val) -> None:
    """_extract_conclusion always returns a str for JSON payloads."""
    raw = json.dumps({"conclusion": val, "reasoning": "step 1"})
    out = _extract_conclusion(raw)
    assert isinstance(out, str)
    if val is None:
        assert out == ""
    elif isinstance(val, str):
        assert out == val
    else:
        assert out == str(val)


@given(raw=st.text(max_size=80))
def test_extract_conclusion_arbitrary_text(raw: str) -> None:
    """_extract_conclusion never crashes on arbitrary malformed input."""
    out = _extract_conclusion(raw)
    assert isinstance(out, str)


@given(
    payload=st.fixed_dictionaries({
        "conclusion": st.text(max_size=40),
        "reasoning": st.text(max_size=40),
    }),
    prefix=st.text(alphabet=string.ascii_letters + " \n:", max_size=20),
    suffix=st.text(alphabet=string.ascii_letters + " \n.", max_size=20),
)
def test_extract_json_roundtrip(payload: dict, prefix: str, suffix: str) -> None:
    """_extract_json recovers valid JSON from clean, fenced, and prose-wrapped text."""
    encoded = json.dumps(payload)
    assert json.loads(_extract_json(encoded)) == payload
    fenced = f"{prefix}\n```json\n{encoded}\n```\n{suffix}"
    assert json.loads(_extract_json(fenced)) == payload
    wrapped = f"{prefix} {encoded} {suffix}"
    assert json.loads(_extract_json(wrapped)) == payload


@given(raw=st.text(max_size=100))
def test_extract_json_never_crashes(raw: str) -> None:
    """_extract_json always returns a str on arbitrary input."""
    assert isinstance(_extract_json(raw), str)


# ── 4. Model Validation & Serialization Round-Trips ──────────────────────────

@given(score=_unit_score, feedback=st.text(max_size=40))
def test_evaluator_verdict_roundtrip(score: float, feedback: str) -> None:
    v = EvaluatorVerdict(score=score, feedback=feedback)
    v2 = EvaluatorVerdict.model_validate_json(v.model_dump_json())
    assert v2 == v


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan"), float("inf")])
def test_evaluator_verdict_rejects_invalid_score(bad: float) -> None:
    with pytest.raises(ValueError):
        EvaluatorVerdict(score=bad)


def test_models_validation_boundaries() -> None:
    with pytest.raises(ValueError):
        LogicalRule(id="R99", name="X", formal="P", description="d", example="e", complexity=0)
    with pytest.raises(ValueError):
        LogicalRule(id="R99", name="X", formal="P", description="d", example="e", complexity=6)
    with pytest.raises(ValueError):
        LogicalRule(id="R99", name="X", formal="P", description="d", example="e", complexity=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Problem(id="P1", rule_id="R01", text="too short", ground_truth="x")

    er = ExperimentResult(
        problem_id="R01_P01",
        rule_id="R01",
        rule_name="Modus Ponens",
        complexity=1,
        condition="declarative",  # type: ignore[arg-type]
        score=1.0,
    )
    assert er.condition is Condition.DECLARATIVE
    assert ExperimentResult.model_validate_json(er.model_dump_json()) == er

    dec = DeclarativeResponse(definition="P -> Q, P |- Q", example="rain")
    assert DeclarativeResponse.model_validate_json(dec.model_dump_json()) == dec
    pro = ProceduralResponse(conclusion="wet")
    assert ProceduralResponse.model_validate_json(pro.model_dump_json()) == pro


# ── 5. Dataset & Tiered Problem Bank Invariants ──────────────────────────────

def test_problem_bank_and_tiered_invariants() -> None:
    bank = build_problem_bank()
    assert len(bank.problems) == 300
    assert len({p.id for p in bank.problems}) == 300
    assert all(p.rule_id in RULES_BY_ID for p in bank.problems)

    banks_a = build_tiered_problem_bank(seed=42)
    banks_b = build_tiered_problem_bank(seed=42)
    assert set(banks_a.keys()) == {"tier1", "tier2", "tier3"}
    for tier in ("tier1", "tier2", "tier3"):
        assert len(banks_a[tier].problems) == 300
        assert banks_a[tier].model_dump() == banks_b[tier].model_dump()
        assert len({p.id for p in banks_a[tier].problems}) == 300

    # Tier 3 wraps each Tier 2 problem text with adversarial distractors
    for p2, p3 in zip(banks_a["tier2"].problems, banks_a["tier3"].problems):
        assert p2.rule_id == p3.rule_id
        assert p2.ground_truth == p3.ground_truth
        assert p2.text in p3.text
        assert len(p3.text) > len(p2.text)

    # ProblemBank round-trip
    small = ProblemBank(problems=bank.problems[:5])
    assert ProblemBank.model_validate_json(small.model_dump_json()) == small
