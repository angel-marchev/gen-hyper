"""Shared types and report objects."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

TaskType = Literal["classification", "regression"]
MetricDirection = Literal["maximize", "minimize"]
SelectionStrategy = Literal["tournament"]


@dataclass(slots=True)
class GeneSpec:
    """A normalized gene definition."""

    name: str
    gene_type: str
    min_value: float | int | None = None
    max_value: float | int | None = None
    values: tuple[Any, ...] = ()
    scale: str | None = None
    optional: bool = False


@dataclass(slots=True)
class EvaluationResult:
    """One model evaluation result."""

    score: float
    fitness: float
    params: dict[str, Any] = field(default_factory=dict)
    feature_mask: list[bool] = field(default_factory=list)
    error: str | None = None
    estimator: Any | None = None


@dataclass(slots=True)
class EvaluatedIndividual:
    """A genome with an attached evaluation result."""

    genome: dict[str, Any]
    score: float
    fitness: float
    feature_mask: list[bool]
    params: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    estimator: Any | None = None


@dataclass(slots=True)
class OptimizationHistoryEntry:
    """Summary for one generation."""

    generation: int
    best_score: float
    mean_score: float
    best_fitness: float
    n_evaluated: int
    n_invalid: int
    feature_count: int
    best_params: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class OptimizationReport:
    """Final optimization report."""

    best_params: dict[str, Any]
    best_score: float
    history: list[OptimizationHistoryEntry]
    stop_reason: str
    best_generation: int
    n_evaluations: int
    population_size: int
    task: str
    metric: str
    feature_mask: list[bool]
    selected_features: list[str] = field(default_factory=list)
    fitted_estimator: Any | None = None

    def as_dict(self) -> dict[str, Any]:
        """Serialize the report into JSON-friendly primitives."""

        return {
            "best_params": self.best_params,
            "best_score": self.best_score,
            "history": [asdict(entry) for entry in self.history],
            "stop_reason": self.stop_reason,
            "best_generation": self.best_generation,
            "n_evaluations": self.n_evaluations,
            "population_size": self.population_size,
            "task": self.task,
            "metric": self.metric,
            "feature_mask": self.feature_mask,
            "selected_features": self.selected_features,
        }
