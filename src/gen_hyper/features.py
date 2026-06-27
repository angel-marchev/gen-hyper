"""Feature-mask genome helpers."""

from __future__ import annotations

from typing import Any

from .exceptions import ConfigurationError


def _to_bool_list(mask: Any) -> list[bool]:
    return [bool(value) for value in list(mask)]


def ensure_feature_mask(mask: Any, min_active: int = 1) -> list[bool]:
    values = _to_bool_list(mask)
    if not values:
        raise ConfigurationError("feature mask cannot be empty")
    if sum(values) < min_active:
        values[0] = True
    return values


def sample_feature_mask(
    n_features: int,
    rng,
    active_probability: float = 0.5,
) -> list[bool]:
    mask = [rng.random() < active_probability for _ in range(n_features)]
    if not any(mask):
        mask[rng.randrange(n_features)] = True
    return mask


def crossover_feature_mask(
    left: list[bool],
    right: list[bool],
    rng,
    dominance: float = 0.5,
) -> list[bool]:
    mask = [
        left[idx] if rng.random() < dominance else right[idx]
        for idx in range(len(left))
    ]
    if not any(mask):
        mask[rng.randrange(len(mask))] = True
    return mask


def mutate_feature_mask(
    mask: list[bool],
    rng,
    mutation_rate: float,
) -> list[bool]:
    mutated = []
    for value in mask:
        if rng.random() < mutation_rate:
            mutated.append(not value)
        else:
            mutated.append(value)
    if not any(mutated):
        mutated[rng.randrange(len(mutated))] = True
    return mutated


def apply_feature_mask(X: Any, mask: list[bool], feature_names: list[str] | None = None) -> Any:
    """Return X restricted to the selected features."""

    active = [index for index, enabled in enumerate(mask) if enabled]
    if not active:
        raise ConfigurationError("feature mask must select at least one feature")

    try:
        import numpy as np
    except Exception as exc:  # pragma: no cover - numpy is a runtime dependency
        raise ConfigurationError("numpy is required") from exc

    if hasattr(X, "iloc"):
        return X.iloc[:, active]
    if hasattr(X, "loc") and feature_names is not None:
        selected = [feature_names[index] for index in active]
        return X.loc[:, selected]

    array = np.asarray(X)
    if array.ndim != 2:
        raise ConfigurationError("expected a 2D feature matrix")
    return array[:, active]


def selected_feature_names(
    mask: list[bool],
    feature_names: list[str] | None,
) -> list[str]:
    if feature_names is None:
        return [str(index) for index, enabled in enumerate(mask) if enabled]
    return [name for name, enabled in zip(feature_names, mask) if enabled]

