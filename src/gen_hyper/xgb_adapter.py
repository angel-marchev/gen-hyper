"""XGBoost-specific model building and scoring."""

from __future__ import annotations

from math import inf
from typing import Any

from .exceptions import ConfigurationError, InvalidSearchSpaceError
from .features import apply_feature_mask, selected_feature_names
from .types import EvaluationResult, GeneSpec, TaskType

DEFAULT_XGB_SEARCH_SPACE: dict[str, dict[str, Any]] = {
    "n_estimators": {"type": "int", "min": 100, "max": 1000},
    "learning_rate": {"type": "float", "min": 0.01, "max": 0.3, "scale": "log"},
    "max_depth": {"type": "int", "min": 2, "max": 12},
    "min_child_weight": {"type": "float", "min": 1.0, "max": 20.0},
    "gamma": {"type": "float", "min": 0.0, "max": 10.0},
    "subsample": {"type": "float", "min": 0.5, "max": 1.0},
    "colsample_bytree": {"type": "float", "min": 0.5, "max": 1.0},
    "colsample_bylevel": {"type": "float", "min": 0.5, "max": 1.0},
    "colsample_bynode": {"type": "float", "min": 0.5, "max": 1.0},
    "reg_alpha": {"type": "float", "min": 1e-8, "max": 10.0, "scale": "log"},
    "reg_lambda": {"type": "float", "min": 1e-3, "max": 100.0, "scale": "log"},
    "max_delta_step": {"type": "int", "min": 0, "max": 10},
    "tree_method": {"type": "categorical", "values": ["hist", "approx", "exact"]},
    "grow_policy": {"type": "categorical", "values": ["depthwise", "lossguide"]},
    "max_leaves": {"type": "int", "min": 16, "max": 512},
    "max_bin": {"type": "int", "min": 64, "max": 512},
    "sampling_method": {"type": "categorical", "values": ["uniform", "gradient_based"]},
    "device": {"type": "categorical", "values": ["cpu", "cuda"]},
    "scale_pos_weight": {"type": "float", "min": 0.5, "max": 50.0},
    "max_cat_to_onehot": {"type": "int", "min": 2, "max": 32, "optional": True},
    "max_cat_threshold": {"type": "int", "min": 1, "max": 64, "optional": True},
    "num_parallel_tree": {"type": "int", "min": 1, "max": 20, "optional": True},
    "max_cached_hist_node": {"type": "int", "min": 1024, "max": 131072, "optional": True},
}

ALIASES = {
    "eta": "learning_rate",
    "lambda": "reg_lambda",
    "alpha": "reg_alpha",
    "min_split_loss": "gamma",
}


def normalize_search_space(search_space: dict[str, dict[str, Any]] | None) -> list[GeneSpec]:
    """Convert a user search-space mapping into normalized gene specs."""

    space = DEFAULT_XGB_SEARCH_SPACE if search_space is None else search_space
    specs: list[GeneSpec] = []
    for raw_name, raw_spec in space.items():
        name = ALIASES.get(raw_name, raw_name)
        spec = dict(raw_spec)
        gene_type = str(spec.get("type") or spec.get("kind") or "").lower()
        if gene_type not in {"int", "float", "categorical"}:
            raise InvalidSearchSpaceError(f"unsupported gene type for {raw_name!r}: {gene_type!r}")
        values = tuple(spec.get("values") or ())
        if gene_type == "categorical" and not values:
            raise InvalidSearchSpaceError(f"categorical gene {raw_name!r} requires values")
        min_value = spec.get("min")
        max_value = spec.get("max")
        if gene_type in {"int", "float"}:
            if min_value is None or max_value is None:
                raise InvalidSearchSpaceError(f"numeric gene {raw_name!r} requires min and max")
            if float(min_value) > float(max_value):
                raise InvalidSearchSpaceError(f"numeric gene {raw_name!r} has inverted bounds")
            if gene_type == "float" and spec.get("scale") == "log" and float(min_value) <= 0:
                raise InvalidSearchSpaceError(
                    f"log-scaled gene {raw_name!r} requires a strictly positive minimum"
                )
        scale = spec.get("scale")
        optional = bool(spec.get("optional", False))
        specs.append(
            GeneSpec(
                name=name,
                gene_type=gene_type,
                min_value=min_value,
                max_value=max_value,
                values=values,
                scale=scale,
                optional=optional,
            )
        )
    return specs


def metric_direction(metric: str) -> str:
    """Return whether a metric should be maximized or minimized."""

    normalized = metric.lower()
    if normalized in {"auc", "accuracy", "f1", "precision", "recall", "r2"}:
        return "maximize"
    return "minimize"


def metric_worst_value(direction: str) -> float:
    return -inf if direction == "maximize" else inf


def _import_xgb():
    try:
        import xgboost as xgb
    except Exception as exc:  # pragma: no cover - depends on runtime environment
        raise ConfigurationError(
            "xgboost is required to fit models; install project dependencies first"
        ) from exc
    return xgb


def _import_sklearn_metrics():
    try:
        import numpy as np
        from sklearn.metrics import (
            accuracy_score,
            log_loss,
            mean_absolute_error,
            mean_squared_error,
            r2_score,
            roc_auc_score,
        )
    except Exception as exc:  # pragma: no cover - depends on runtime environment
        raise ConfigurationError("scikit-learn and numpy are required to score models") from exc
    return {
        "np": np,
        "accuracy_score": accuracy_score,
        "log_loss": log_loss,
        "mean_absolute_error": mean_absolute_error,
        "mean_squared_error": mean_squared_error,
        "r2_score": r2_score,
        "roc_auc_score": roc_auc_score,
    }


def infer_objective(task: TaskType, objective: str | None) -> str:
    if objective:
        return objective
    if task == "classification":
        return "binary:logistic"
    return "reg:squarederror"


def sanitize_params(
    params: dict[str, Any],
    *,
    device: str,
    use_gpu: bool,
) -> dict[str, Any]:
    """Remove combinations that are known to be incompatible with the tree method."""

    sanitized = dict(params)

    if not use_gpu:
        sanitized["device"] = "cpu"
    else:
        sanitized["device"] = device

    tree_method = str(sanitized.get("tree_method", "hist"))
    grow_policy = str(sanitized.get("grow_policy", "depthwise"))

    if tree_method != "hist":
        sanitized.pop("sampling_method", None)
        sanitized.pop("max_bin", None)
        sanitized.pop("max_cached_hist_node", None)
        sanitized.pop("colsample_bynode", None)
        sanitized["grow_policy"] = "depthwise"
        sanitized.pop("max_leaves", None)

    if grow_policy != "lossguide":
        sanitized.pop("max_leaves", None)

    if sanitized.get("device") == "cpu":
        sanitized.pop("sampling_method", None)

    return sanitized


def build_estimator(
    *,
    task: TaskType,
    params: dict[str, Any],
    objective: str | None,
    n_jobs: int,
    device: str,
    verbosity: int,
    validate_parameters: bool,
    random_state: int | None,
    use_gpu: bool,
    gpu_id: int | None,
) -> Any:
    """Build a fitted-capable XGBoost sklearn estimator."""

    xgb = _import_xgb()
    base_params = sanitize_params(params, device=device, use_gpu=use_gpu)
    runtime_device = device
    if use_gpu:
        runtime_device = f"cuda:{gpu_id}" if gpu_id is not None else "cuda"
    base_params["device"] = base_params.get("device", runtime_device)
    base_params["n_jobs"] = n_jobs
    base_params["verbosity"] = verbosity
    base_params["validate_parameters"] = validate_parameters
    base_params["random_state"] = random_state
    base_params["disable_default_eval_metric"] = True
    base_params["objective"] = infer_objective(task, objective)

    if task == "classification":
        return xgb.XGBClassifier(**base_params)
    return xgb.XGBRegressor(**base_params)


def score_predictions(
    metric: str,
    task: TaskType,
    y_true: Any,
    y_pred: Any,
    y_proba: Any | None = None,
) -> float:
    """Score predictions using a small curated metric set."""

    metrics = _import_sklearn_metrics()
    np = metrics["np"]
    normalized = metric.lower()
    if task == "classification":
        if normalized == "auc":
            if y_proba is None:
                raise ConfigurationError("auc requires probabilities")
            return float(metrics["roc_auc_score"](y_true, y_proba))
        if normalized == "accuracy":
            return float(metrics["accuracy_score"](y_true, y_pred))
        if normalized == "logloss":
            if y_proba is None:
                raise ConfigurationError("logloss requires probabilities")
            return float(metrics["log_loss"](y_true, y_proba))
        raise ConfigurationError(f"unsupported classification metric: {metric!r}")

    if normalized == "rmse":
        return float(np.sqrt(metrics["mean_squared_error"](y_true, y_pred)))
    if normalized == "mae":
        return float(metrics["mean_absolute_error"](y_true, y_pred))
    if normalized == "r2":
        return float(metrics["r2_score"](y_true, y_pred))
    raise ConfigurationError(f"unsupported regression metric: {metric!r}")


def evaluate_candidate(
    genome: dict[str, Any],
    *,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    task: TaskType,
    metric: str,
    objective: str | None,
    n_jobs: int,
    device: str,
    verbosity: int,
    validate_parameters: bool,
    random_state: int | None,
    use_gpu: bool,
    gpu_id: int | None,
    feature_names: list[str] | None = None,
) -> EvaluationResult:
    """Fit one genome on train and score it on test."""

    direction = metric_direction(metric)
    worst = metric_worst_value(direction)
    feature_mask = genome.get("feature_mask") or []
    params = {key: value for key, value in genome.items() if key != "feature_mask"}
    try:
        sanitized_params = sanitize_params(params, device=device, use_gpu=use_gpu)
        xgb_model = build_estimator(
            task=task,
            params=sanitized_params,
            objective=objective,
            n_jobs=n_jobs,
            device=device,
            verbosity=verbosity,
            validate_parameters=validate_parameters,
            random_state=random_state,
            use_gpu=use_gpu,
            gpu_id=gpu_id,
        )
        X_train_sel = apply_feature_mask(X_train, feature_mask, feature_names)
        X_test_sel = apply_feature_mask(X_test, feature_mask, feature_names)
        xgb_model.fit(X_train_sel, y_train)
        y_pred = xgb_model.predict(X_test_sel)
        y_proba = None
        if task == "classification" and hasattr(xgb_model, "predict_proba"):
            raw_proba = xgb_model.predict_proba(X_test_sel)
            y_proba = raw_proba[:, 1] if getattr(raw_proba, "ndim", 1) == 2 else raw_proba
        score = score_predictions(metric, task, y_test, y_pred, y_proba)
        fitness = score if direction == "maximize" else -score
        return EvaluationResult(
            score=score,
            fitness=fitness,
            params=params,
            feature_mask=list(feature_mask),
            estimator=xgb_model,
        )
    except Exception as exc:
        return EvaluationResult(
            score=worst,
            fitness=-inf,
            params=params,
            feature_mask=list(feature_mask),
            error=str(exc),
        )


def genome_feature_names(
    mask: list[bool],
    feature_names: list[str] | None,
) -> list[str]:
    return selected_feature_names(mask, feature_names)
