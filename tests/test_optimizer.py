from __future__ import annotations

from gen_hyper.optimizer import GeneticXGBOptimizer, optimize_xgb


def test_optimizer_fits_classification(classification_split):
    X_train, X_test, y_train, y_test = classification_split
    optimizer = GeneticXGBOptimizer(
        population_size=4,
        top_k=2,
        tournament_size=2,
        max_generations=2,
        max_evals=8,
        patience=2,
        mutation_genes=2,
        mutation_intensity=0.2,
        feature_mutation_rate=0.2,
        fitness_metric="accuracy",
        random_state=0,
        n_jobs=1,
        verbosity=0,
    )
    optimizer.fit(X_train, y_train, X_test, y_test)
    assert optimizer.best_estimator_ is not None
    assert optimizer.best_params_
    assert optimizer.best_score_ is not None
    assert optimizer.feature_mask_ is not None
    assert optimizer.predict(X_test).shape[0] == len(y_test)
    assert optimizer.predict_proba(X_test).shape[0] == len(y_test)


def test_optimizer_fits_regression(regression_split):
    X_train, X_test, y_train, y_test = regression_split
    optimizer = GeneticXGBOptimizer(
        population_size=4,
        top_k=2,
        tournament_size=2,
        max_generations=2,
        max_evals=8,
        patience=2,
        mutation_genes=2,
        mutation_intensity=0.2,
        feature_mutation_rate=0.2,
        fitness_metric="rmse",
        task="regression",
        random_state=0,
        n_jobs=1,
        verbosity=0,
    )
    optimizer.fit(X_train, y_train, X_test, y_test)
    assert optimizer.best_estimator_ is not None
    assert optimizer.best_score_ is not None
    assert optimizer.predict(X_test).shape[0] == len(y_test)


def test_functional_wrapper_returns_report(classification_split):
    X_train, X_test, y_train, y_test = classification_split
    report = optimize_xgb(
        X_train,
        y_train,
        X_test,
        y_test,
        population_size=4,
        top_k=2,
        tournament_size=2,
        max_generations=1,
        max_evals=4,
        patience=1,
        mutation_genes=1,
        mutation_intensity=0.1,
        feature_mutation_rate=0.1,
        fitness_metric="accuracy",
        random_state=0,
    )
    assert report.best_params
    assert report.history
    assert report.stop_reason in {"max_generations", "max_evals", "patience"}

