from __future__ import annotations

import pytest

from gen_hyper.exceptions import ConfigurationError
from gen_hyper.optimizer import GeneticXGBOptimizer


@pytest.mark.parametrize(
    "overrides",
    [
        {"selection_strategy": "roulette"},
        {"fitness_metric": "made_up"},
        {"task": "ranking"},
        {"population_size": 0},
        {"top_k": 0},
        {"tournament_size": 0},
        {"crossover_rate": 1.5},
        {"dominance": -0.1},
        {"mutation_genes": -1},
        {"mutation_intensity": 1.5},
        {"feature_mutation_rate": 1.2},
        {"max_generations": 0},
        {"max_evals": 0},
    ],
)
def test_optimizer_validation_errors(overrides):
    optimizer = GeneticXGBOptimizer(**overrides)
    with pytest.raises(ConfigurationError):
        optimizer.fit([[1, 2], [3, 4]], [0, 1], [[5, 6]], [1])


def test_optimizer_get_set_params_and_refit_false(classification_split):
    X_train, X_test, y_train, y_test = classification_split
    optimizer = GeneticXGBOptimizer(
        population_size=3,
        top_k=1,
        tournament_size=2,
        max_generations=1,
        max_evals=3,
        patience=1,
        mutation_genes=1,
        mutation_intensity=0.1,
        feature_mutation_rate=0.1,
        fitness_metric="accuracy",
        random_state=0,
        n_jobs=1,
        refit=False,
    )
    params = optimizer.get_params()
    assert params["population_size"] == 3
    optimizer.set_params(population_size=4)
    assert optimizer.population_size == 4
    with pytest.raises(ValueError):
        optimizer.set_params(does_not_exist=1)
    optimizer.fit(X_train, y_train, X_test, y_test)
    assert optimizer.best_estimator_ is not None
    assert optimizer.predict(X_test).shape[0] == len(y_test)


def test_optimizer_feature_name_mismatch_raises(classification_split):
    X_train, X_test, y_train, y_test = classification_split
    optimizer = GeneticXGBOptimizer(
        population_size=3,
        top_k=1,
        tournament_size=2,
        max_generations=1,
        max_evals=3,
        patience=1,
        mutation_genes=1,
        mutation_intensity=0.1,
        feature_mutation_rate=0.1,
        fitness_metric="accuracy",
        random_state=0,
        n_jobs=1,
    )
    with pytest.raises(ConfigurationError):
        optimizer.fit(X_train, y_train, X_test, y_test, feature_names=["a"])


def test_regression_predict_proba_errors(regression_split):
    X_train, X_test, y_train, y_test = regression_split
    optimizer = GeneticXGBOptimizer(
        population_size=3,
        top_k=1,
        tournament_size=2,
        max_generations=1,
        max_evals=3,
        patience=1,
        mutation_genes=1,
        mutation_intensity=0.1,
        feature_mutation_rate=0.1,
        fitness_metric="rmse",
        task="regression",
        random_state=0,
        n_jobs=1,
    )
    optimizer.fit(X_train, y_train, X_test, y_test)
    with pytest.raises(ConfigurationError):
        optimizer.predict_proba(X_test)
