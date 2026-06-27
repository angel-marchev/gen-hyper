from __future__ import annotations

from gen_hyper.ga import GeneticAlgorithm, repair_genome
from gen_hyper.types import EvaluationResult, GeneSpec


def test_ga_runs_with_deterministic_evaluator():
    specs = [
        GeneSpec(name="a", gene_type="int", min_value=0, max_value=10),
        GeneSpec(name="b", gene_type="float", min_value=0.0, max_value=1.0),
        GeneSpec(name="c", gene_type="categorical", values=("x", "y")),
    ]

    def evaluator(genome):
        score = (
            genome["a"]
            + genome["b"]
            + (1.0 if genome["c"] == "x" else 0.0)
            + sum(genome["feature_mask"])
        )
        return EvaluationResult(
            score=score,
            fitness=score,
            params=dict(genome),
            feature_mask=list(genome["feature_mask"]),
        )

    ga = GeneticAlgorithm(
        gene_specs=specs,
        population_size=6,
        top_k=2,
        tournament_size=2,
        crossover_rate=0.9,
        dominance=0.7,
        mutation_genes=2,
        mutation_intensity=0.3,
        feature_mutation_rate=0.2,
        max_generations=4,
        max_evals=40,
        patience=3,
        random_state=1,
    )

    result = ga.run(n_features=4, evaluator=evaluator)
    assert result.best.score >= 0
    assert result.history
    assert result.n_evaluations > 0
    assert result.stop_reason in {"max_generations", "max_evals", "patience"}


def test_repair_genome_repairs_mask_length():
    specs = [GeneSpec(name="a", gene_type="int", min_value=0, max_value=1)]
    genome = repair_genome({"a": 2, "feature_mask": [False]}, specs, 3)
    assert genome["a"] == 1
    assert len(genome["feature_mask"]) == 3
    assert any(genome["feature_mask"])
