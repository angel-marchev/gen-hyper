from __future__ import annotations

from gen_hyper import GeneticXGBOptimizer


def test_smoke_classification_fit(classification_split):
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
    optimizer.fit(X_train, y_train, X_test, y_test)
    assert optimizer.best_score_ is not None

