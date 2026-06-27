"""Public optimizer API."""

from __future__ import annotations

from dataclasses import asdict
from math import isfinite
from typing import Any

from .exceptions import ConfigurationError, EvaluationError
from .features import apply_feature_mask, selected_feature_names
from .ga import GeneticAlgorithm, repair_genome
from .splits import normalize_split
from .types import OptimizationReport
from .xgb_adapter import (
    DEFAULT_XGB_SEARCH_SPACE,
    build_estimator,
    evaluate_candidate,
    normalize_search_space,
)

SUPPORTED_METRICS = {"auc", "accuracy", "logloss", "rmse", "mae", "r2"}


class GeneticXGBOptimizer:
    """Genetic hyperparameter optimizer for XGBoost models."""

    def __init__(
        self,
        *,
        search_space: dict[str, dict[str, Any]] | None = None,
        population_size: int = 40,
        top_k: int = 8,
        selection_strategy: str = "tournament",
        tournament_size: int = 3,
        crossover_rate: float = 0.9,
        dominance: float = 0.5,
        mutation_genes: int = 3,
        mutation_intensity: float = 0.2,
        feature_selection: bool = True,
        feature_mutation_rate: float = 0.1,
        max_generations: int = 25,
        max_evals: int = 500,
        patience: int = 7,
        fitness_metric: str = "auc",
        task: str = "classification",
        objective: str | None = None,
        refit: bool = True,
        random_state: int | None = None,
        n_jobs: int = 1,
        device: str = "cpu",
        verbosity: int = 0,
        validate_parameters: bool = True,
        use_gpu: bool = False,
        gpu_id: int | None = None,
        early_stop: bool = False,
    ) -> None:
        self.search_space = search_space
        self.population_size = population_size
        self.top_k = top_k
        self.selection_strategy = selection_strategy
        self.tournament_size = tournament_size
        self.crossover_rate = crossover_rate
        self.dominance = dominance
        self.mutation_genes = mutation_genes
        self.mutation_intensity = mutation_intensity
        self.feature_selection = feature_selection
        self.feature_mutation_rate = feature_mutation_rate
        self.max_generations = max_generations
        self.max_evals = max_evals
        self.patience = patience
        self.fitness_metric = fitness_metric
        self.task = task
        self.objective = objective
        self.refit = refit
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.device = device
        self.verbosity = verbosity
        self.validate_parameters = validate_parameters
        self.use_gpu = use_gpu
        self.gpu_id = gpu_id
        self.early_stop = early_stop
        self.best_params_: dict[str, Any] | None = None
        self.best_score_: float | None = None
        self.best_estimator_: Any | None = None
        self.history_: list[dict[str, Any]] = []
        self.feature_mask_: list[bool] | None = None
        self.selected_features_: list[str] = []
        self.stop_reason_: str | None = None
        self.best_generation_: int | None = None
        self.n_evaluations_: int | None = None
        self.report_: OptimizationReport | None = None
        self._feature_names: list[str] | None = None
        self._init_params = {
            "search_space": search_space,
            "population_size": population_size,
            "top_k": top_k,
            "selection_strategy": selection_strategy,
            "tournament_size": tournament_size,
            "crossover_rate": crossover_rate,
            "dominance": dominance,
            "mutation_genes": mutation_genes,
            "mutation_intensity": mutation_intensity,
            "feature_selection": feature_selection,
            "feature_mutation_rate": feature_mutation_rate,
            "max_generations": max_generations,
            "max_evals": max_evals,
            "patience": patience,
            "fitness_metric": fitness_metric,
            "task": task,
            "objective": objective,
            "refit": refit,
            "random_state": random_state,
            "n_jobs": n_jobs,
            "device": device,
            "verbosity": verbosity,
            "validate_parameters": validate_parameters,
            "use_gpu": use_gpu,
            "gpu_id": gpu_id,
            "early_stop": early_stop,
        }

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return dict(self._init_params)

    def set_params(self, **params: Any) -> "GeneticXGBOptimizer":
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"unknown parameter: {key}")
            setattr(self, key, value)
            self._init_params[key] = value
        return self

    def _validate(self) -> None:
        if self.selection_strategy != "tournament":
            raise ConfigurationError("only tournament selection is implemented")
        if self.fitness_metric.lower() not in SUPPORTED_METRICS:
            raise ConfigurationError(f"unsupported metric: {self.fitness_metric!r}")
        if self.task not in {"classification", "regression"}:
            raise ConfigurationError("task must be classification or regression")
        if self.population_size < 1:
            raise ConfigurationError("population_size must be positive")
        if self.top_k < 1:
            raise ConfigurationError("top_k must be positive")
        if self.tournament_size < 1:
            raise ConfigurationError("tournament_size must be positive")
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ConfigurationError("crossover_rate must be between 0 and 1")
        if not 0.0 <= self.dominance <= 1.0:
            raise ConfigurationError("dominance must be between 0 and 1")
        if self.mutation_genes < 0:
            raise ConfigurationError("mutation_genes must be non-negative")
        if not 0.0 <= self.mutation_intensity <= 1.0:
            raise ConfigurationError("mutation_intensity must be between 0 and 1")
        if not 0.0 <= self.feature_mutation_rate <= 1.0:
            raise ConfigurationError("feature_mutation_rate must be between 0 and 1")
        if self.max_generations < 1:
            raise ConfigurationError("max_generations must be positive")
        if self.max_evals < 1:
            raise ConfigurationError("max_evals must be positive")

    def fit(
        self,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        y_test: Any,
        feature_names: list[str] | None = None,
    ) -> "GeneticXGBOptimizer":
        self._validate()
        X_train, y_train, X_test, y_test = normalize_split(X_train, y_train, X_test, y_test)

        if hasattr(X_train, "columns"):
            feature_names = list(feature_names or X_train.columns)
            n_columns = len(X_train.columns)
        else:
            n_columns = len(X_train[0])
            if feature_names is None:
                feature_names = [str(index) for index in range(n_columns)]
        if len(feature_names) != n_columns:
            raise ConfigurationError("feature_names must match the number of input columns")
        self._feature_names = feature_names
        n_features = n_columns

        gene_specs = normalize_search_space(self.search_space or DEFAULT_XGB_SEARCH_SPACE)

        feature_mutation_rate = self.feature_mutation_rate if self.feature_selection else 0.0

        ga = GeneticAlgorithm(
            gene_specs=gene_specs,
            population_size=self.population_size,
            top_k=self.top_k,
            tournament_size=self.tournament_size,
            crossover_rate=self.crossover_rate,
            dominance=self.dominance,
            mutation_genes=self.mutation_genes,
            mutation_intensity=self.mutation_intensity,
            feature_mutation_rate=feature_mutation_rate,
            max_generations=self.max_generations,
            max_evals=self.max_evals,
            patience=self.patience,
            random_state=self.random_state,
        )

        def evaluator(genome: dict[str, Any]):
            genome = repair_genome(genome, gene_specs, n_features)
            if not self.feature_selection:
                genome["feature_mask"] = [True] * n_features
            return evaluate_candidate(
                genome,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                task=self.task,
                metric=self.fitness_metric,
                objective=self.objective,
                n_jobs=self.n_jobs,
                device=self.device,
                verbosity=self.verbosity,
                validate_parameters=self.validate_parameters,
                random_state=self.random_state,
                use_gpu=self.use_gpu,
                gpu_id=self.gpu_id,
                feature_names=feature_names,
            )

        result = ga.run(n_features=n_features, evaluator=evaluator)

        if not isfinite(result.best.fitness):
            raise EvaluationError("all evaluated candidates failed to score successfully")

        self.best_params_ = dict(result.best.params)
        self.best_score_ = result.best.score
        self.feature_mask_ = list(result.best.feature_mask)
        self.selected_features_ = selected_feature_names(self.feature_mask_, feature_names)
        self.stop_reason_ = result.stop_reason
        self.best_generation_ = result.best_generation
        self.n_evaluations_ = result.n_evaluations
        self.history_ = [asdict(entry) for entry in result.history]

        if self.refit:
            self.best_estimator_ = build_estimator(
                task=self.task,
                params=self.best_params_,
                objective=self.objective,
                n_jobs=self.n_jobs,
                device=self.device,
                verbosity=self.verbosity,
                validate_parameters=self.validate_parameters,
                random_state=self.random_state,
                use_gpu=self.use_gpu,
                gpu_id=self.gpu_id,
            )
            X_train_sel = apply_feature_mask(X_train, self.feature_mask_, feature_names)
            self.best_estimator_.fit(X_train_sel, y_train)
        else:
            self.best_estimator_ = result.best.estimator

        self.report_ = OptimizationReport(
            best_params=self.best_params_,
            best_score=self.best_score_,
            history=result.history,
            stop_reason=self.stop_reason_,
            best_generation=self.best_generation_,
            n_evaluations=self.n_evaluations_,
            population_size=self.population_size,
            task=self.task,
            metric=self.fitness_metric,
            feature_mask=self.feature_mask_,
            selected_features=self.selected_features_,
            fitted_estimator=self.best_estimator_,
        )
        return self

    def _require_fitted(self) -> None:
        if self.best_estimator_ is None or self.feature_mask_ is None:
            raise ConfigurationError("call fit before predict")

    def predict(self, X: Any):
        self._require_fitted()
        X_selected = apply_feature_mask(X, self.feature_mask_, self._feature_names)
        return self.best_estimator_.predict(X_selected)

    def predict_proba(self, X: Any):
        self._require_fitted()
        if self.task != "classification":
            raise ConfigurationError("predict_proba is only available for classification")
        X_selected = apply_feature_mask(X, self.feature_mask_, self._feature_names)
        return self.best_estimator_.predict_proba(X_selected)


def optimize_xgb(
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    **kwargs: Any,
) -> OptimizationReport:
    """Functional wrapper around :class:`GeneticXGBOptimizer`."""

    feature_names = kwargs.pop("feature_names", None)
    optimizer = GeneticXGBOptimizer(**kwargs)
    optimizer.fit(X_train, y_train, X_test, y_test, feature_names=feature_names)
    if optimizer.report_ is None:  # pragma: no cover - defensive
        raise ConfigurationError("optimization did not produce a report")
    return optimizer.report_
