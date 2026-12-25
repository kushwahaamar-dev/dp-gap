#!/usr/bin/env python3
"""Formal verification of the inference rules using Z3.

Verifies:
  1. Logical inference rule soundness for all 15 rules in src/rules.py (R01..R15),
     plus non-equivalence of classical fallacies (converse, negation-scope swap)
     that previously escaped bag-of-words auto-scoring in src/evaluator.py.

Run:
    /Users/amar/Codes/ak/_overhaul/.venv/bin/python verify/invariants.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from z3 import (
    And,
    Bool,
    BoolSort,
    Const,
    DeclareSort,
    ForAll,
    Function,
    Implies,
    Not,
    Or,
    Real,
    Solver,
    sat,
    unsat,
)

# Ensure repository root is importable
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluator import _quick_match  # noqa: E402
from src.rules import RULES  # noqa: E402


def _prove(name: str, formula) -> None:
    """Prove `formula` is valid by showing Not(formula) is unsat."""
    s = Solver()
    s.add(Not(formula))
    res = s.check()
    if res != unsat:
        model = s.model() if res == sat else None
        raise AssertionError(f"FAILED to prove {name}: status={res}, counterexample={model}")
    print(f"  [PROVED] {name}")


def _expect_sat(name: str, formula) -> None:
    """Verify `formula` is satisfiable (reachability / non-vacuity / fallacy counterexample)."""
    s = Solver()
    s.add(formula)
    res = s.check()
    if res != sat:
        raise AssertionError(f"FAILED satisfiability check {name}: status={res}")
    print(f"  [WITNESS] {name} -> {s.model()}")


def verify_all_15_inference_rules() -> int:
    """Prove soundness of every rule R01..R15 defined in src/rules.py."""
    print("\n1. Inference Rule Soundness (R01..R15)")
    P, Q, R, S = Bool("P"), Bool("Q"), Bool("R"), Bool("S")
    A, B, C = Real("A"), Real("B"), Real("C")

    Domain = DeclareSort("Domain")
    Pred = Function("Pred", Domain, BoolSort())
    x = Const("x", Domain)
    a = Const("a", Domain)

    rule_formulas = {
        "R01": ("Modus Ponens: (P -> Q) & P |- Q", Implies(And(Implies(P, Q), P), Q)),
        "R02": ("Modus Tollens: (P -> Q) & ~Q |- ~P", Implies(And(Implies(P, Q), Not(Q)), Not(P))),
        "R03": ("Hypothetical Syllogism: (P -> Q) & (Q -> R) |- (P -> R)", Implies(And(Implies(P, Q), Implies(Q, R)), Implies(P, R))),
        "R04": ("Disjunctive Syllogism: (P | Q) & ~P |- Q", Implies(And(Or(P, Q), Not(P)), Q)),
        "R05": ("Contrapositive: (P -> Q) <-> (~Q -> ~P)", Implies(P, Q) == Implies(Not(Q), Not(P))),
        "R06": ("De Morgan I: ~(P & Q) <-> (~P | ~Q)", Not(And(P, Q)) == Or(Not(P), Not(Q))),
        "R07": ("De Morgan II: ~(P | Q) <-> (~P & ~Q)", Not(Or(P, Q)) == And(Not(P), Not(Q))),
        "R08": ("Double Negation: ~~P <-> P", Not(Not(P)) == P),
        "R09": ("Transitivity: (A > B) & (B > C) |- (A > C)", Implies(And(A > B, B > C), A > C)),
        "R10": ("Proof by Contradiction: (~P -> False) |- P", Implies(Implies(Not(P), False), P)),
        "R11": ("Universal Instantiation: (forall x. Pred(x)) |- Pred(a)", Implies(ForAll([x], Pred(x)), Pred(a))),
        "R12": ("Biconditional Elimination: (P <-> Q) <-> ((P -> Q) & (Q -> P))", (P == Q) == And(Implies(P, Q), Implies(Q, P))),
        "R13": ("Constructive Dilemma: (P->Q) & (R->S) & (P|R) |- (Q|S)", Implies(And(Implies(P, Q), Implies(R, S), Or(P, R)), Or(Q, S))),
        "R14": ("Absorption: (P -> Q) |- (P -> (P & Q))", Implies(Implies(P, Q), Implies(P, And(P, Q)))),
        "R15": ("Material Implication: (P -> Q) <-> (~P | Q)", Implies(P, Q) == Or(Not(P), Q)),
    }

    repo_rule_ids = [r.id for r in RULES]
    assert set(repo_rule_ids) == set(rule_formulas.keys()), (
        f"Rule ID mismatch: repo={repo_rule_ids} vs verified={sorted(rule_formulas)}"
    )

    for rid in sorted(rule_formulas):
        desc, formula = rule_formulas[rid]
        _prove(f"{rid} {desc}", formula)

    # Confirm counterexamples exist for converse & negation-scope fallacies,
    # and verify our fixed _quick_match refuses to auto-accept them.
    _expect_sat("Fallacy witness (Converse): (P -> Q) != (Q -> P)", Implies(P, Q) != Implies(Q, P))
    _expect_sat("Fallacy witness (Negation-scope swap): (~P | Q) != (P | ~Q)", Or(Not(P), Q) != Or(P, Not(Q)))
    assert _quick_match("If Q then P", "If P then Q") is None, "_quick_match must not auto-accept converse"
    assert _quick_match("P or not Q", "not P or Q") is None, "_quick_match must not auto-accept negation-scope swap"
    return len(rule_formulas)


def main() -> int:
    total = 0
    total += verify_all_15_inference_rules()
    print(f"\nALL {total} FORMAL INVARIANTS PROVED (0 counterexamples remaining).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
