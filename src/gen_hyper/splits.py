"""Split helpers for explicit train/test evaluation."""

from __future__ import annotations

from typing import Any


def normalize_split(
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
) -> tuple[Any, Any, Any, Any]:
    """Return the explicit train/test split unchanged after basic validation."""

    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must have the same length")
    if len(X_test) != len(y_test):
        raise ValueError("X_test and y_test must have the same length")
    return X_train, y_train, X_test, y_test

