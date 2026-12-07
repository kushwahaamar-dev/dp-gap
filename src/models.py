"""Data models for the D-P Gap experiment (stdlib dataclasses, Pydantic-v2 API compatible)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Self


class Condition(str, Enum):
    DECLARATIVE = "declarative"
    PROCEDURAL = "procedural"
    PRIMED = "primed"


class _Model:
    """Minimal Pydantic-v2-compatible serialization/validation mixin."""

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)  # type: ignore[arg-type]

    def model_dump_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.model_dump(), indent=indent)

    @classmethod
    def model_validate(cls, data: Any) -> Self:
        if isinstance(data, cls):
            return data
        if not isinstance(data, dict):
            raise ValueError(f"Expected dict for {cls.__name__}, got {type(data).__name__}")
        return cls(**data)

    @classmethod
    def model_validate_json(cls, raw: str | bytes) -> Self:
        return cls.model_validate(json.loads(raw))


@dataclass(slots=True)
class LogicalRule(_Model):
    """One of the 15 logical inference rules under study."""
    id: str
    name: str
    formal: str
    description: str
    example: str
    complexity: int

    def __post_init__(self) -> None:
        if not isinstance(self.complexity, int) or isinstance(self.complexity, bool) or not (1 <= self.complexity <= 5):
            raise ValueError(f"complexity must be an int in [1, 5], got {self.complexity!r}")


@dataclass(slots=True)
class Problem(_Model):
    """A single test problem targeting one rule."""
    id: str
    rule_id: str
    text: str
    ground_truth: str
    distractors: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if len(self.text) < 10:
            raise ValueError(f"text must have length >= 10, got {len(self.text)}")


@dataclass(slots=True)
class ProblemBank(_Model):
    """The full collection of problems."""
    problems: list[Problem]

    def __post_init__(self) -> None:
        self.problems = [
            p if isinstance(p, Problem) else Problem.model_validate(p)
            for p in self.problems
        ]


@dataclass(slots=True)
class DeclarativeResponse(_Model):
    """LLM output for the DECLARATIVE condition."""
    definition: str
    example: str


@dataclass(slots=True)
class ProceduralResponse(_Model):
    """LLM output for PROCEDURAL / PRIMED conditions."""
    conclusion: str
    reasoning: str = ""


@dataclass(slots=True)
class EvaluatorVerdict(_Model):
    """LLM evaluator output for scoring."""
    score: float
    feedback: str = ""

    def __post_init__(self) -> None:
        self.score = float(self.score)
        if not (0.0 <= self.score <= 1.0):
            raise ValueError(f"score must be in [0.0, 1.0], got {self.score!r}")


@dataclass(slots=True)
class ExperimentResult(_Model):
    """One row in the results CSV."""
    problem_id: str
    rule_id: str
    rule_name: str
    complexity: int
    condition: Condition
    raw_response: str = ""
    score: float = 0.0
    tokens_used: int = 0
    latency_seconds: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.condition, Condition):
            self.condition = Condition(self.condition)
