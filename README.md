# gen-hyper

Genetic hyperparameter optimization for XGBoost.

## Usage

```python
from gen_hyper import GeneticXGBOptimizer

optimizer = GeneticXGBOptimizer(
    population_size=8,
    top_k=2,
    max_generations=3,
    max_evals=16,
    fitness_metric="accuracy",
)

optimizer.fit(X_train, y_train, X_test, y_test)
predictions = optimizer.predict(X_test)
probabilities = optimizer.predict_proba(X_test)
```

## Development

- `pytest`
- `ruff check .`
- `ruff format --check .`

