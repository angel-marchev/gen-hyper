"""gen_hyper public API."""

from .exceptions import ConfigurationError, EvaluationError, GenHyperError, InvalidSearchSpaceError
from .optimizer import GeneticXGBOptimizer, optimize_xgb
from .types import EvaluationResult, GeneSpec, OptimizationHistoryEntry, OptimizationReport
from .xgb_adapter import DEFAULT_XGB_SEARCH_SPACE

__all__ = [
    "ConfigurationError",
    "EvaluationError",
    "EvaluationResult",
    "DEFAULT_XGB_SEARCH_SPACE",
    "GeneSpec",
    "GenHyperError",
    "GeneticXGBOptimizer",
    "InvalidSearchSpaceError",
    "OptimizationHistoryEntry",
    "OptimizationReport",
    "optimize_xgb",
]
