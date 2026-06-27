"""Reusable seeded test data."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(scope="session")
def classification_split():
    X, y = make_classification(
        n_samples=160,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        n_repeated=0,
        random_state=42,
    )
    return train_test_split(X, y, test_size=0.25, random_state=7, stratify=y)


@pytest.fixture(scope="session")
def regression_split():
    X, y = make_regression(
        n_samples=160,
        n_features=8,
        n_informative=5,
        noise=0.15,
        random_state=42,
    )
    return train_test_split(X, y, test_size=0.25, random_state=7)


@pytest.fixture(scope="session")
def feature_names():
    return [f"f{i}" for i in range(8)]

