"""Reusable genetic algorithm engine."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from statistics import mean
from typing import Any

from .features import crossover_feature_mask, mutate_feature_mask, sample_feature_mask
from .types import EvaluatedIndividual, EvaluationResult, GeneSpec, OptimizationHistoryEntry


def _sample_gene(spec: GeneSpec, rng: random.Random) -> Any:
    if spec.gene_type == "int":
        return rng.randint(int(spec.min_value), int(spec.max_value))
    if spec.gene_type == "float":
        low = float(spec.min_value)
        high = float(spec.max_value)
        if spec.scale == "log":
            low = math.log(low)
            high = math.log(high)
            return float(math.exp(rng.uniform(low, high)))
        return float(rng.uniform(low, high))
    if spec.gene_type == "categorical":
        return rng.choice(list(spec.values))
    raise ValueError(f"unsupported gene type: {spec.gene_type}")


def _repair_gene(spec: GeneSpec, value: Any) -> Any:
    if spec.gene_type == "int":
        repaired = int(round(float(value)))
        return max(int(spec.min_value), min(int(spec.max_value), repaired))
    if spec.gene_type == "float":
        repaired = float(value)
        low = float(spec.min_value)
        high = float(spec.max_value)
        if spec.scale == "log":
            repaired = max(low, min(high, repaired))
            return float(repaired)
        return max(low, min(high, repaired))
    if spec.gene_type == "categorical":
        if value in spec.values:
            return value
        return spec.values[0]
    raise ValueError(f"unsupported gene type: {spec.gene_type}")


def sample_genome(
    specs: list[GeneSpec],
    n_features: int,
    rng: random.Random,
    feature_active_probability: float = 0.5,
) -> dict[str, Any]:
    genome = {spec.name: _sample_gene(spec, rng) for spec in specs}
    genome["feature_mask"] = sample_feature_mask(n_features, rng, feature_active_probability)
    return genome


def repair_genome(
    genome: dict[str, Any],
    specs: list[GeneSpec],
    n_features: int,
) -> dict[str, Any]:
    repaired = dict(genome)
    for spec in specs:
        repaired[spec.name] = _repair_gene(spec, repaired.get(spec.name))
    mask = list(repaired.get("feature_mask") or [])
    if len(mask) != n_features:
        mask = [True] * n_features
    if not any(mask):
        mask[0] = True
    repaired["feature_mask"] = mask
    return repaired


def crossover_genomes(
    left: dict[str, Any],
    right: dict[str, Any],
    specs: list[GeneSpec],
    rng: random.Random,
    crossover_rate: float,
    dominance: float,
) -> dict[str, Any]:
    if rng.random() >= crossover_rate:
        chosen = dict(left if rng.random() < 0.5 else right)
    else:
        chosen = {}
        for spec in specs:
            chosen[spec.name] = left[spec.name] if rng.random() < dominance else right[spec.name]
        chosen["feature_mask"] = crossover_feature_mask(
            list(left["feature_mask"]),
            list(right["feature_mask"]),
            rng,
            dominance=dominance,
        )
    return chosen


def mutate_genome(
    genome: dict[str, Any],
    specs: list[GeneSpec],
    rng: random.Random,
    mutation_genes: int,
    mutation_intensity: float,
    feature_mutation_rate: float,
) -> dict[str, Any]:
    mutated = dict(genome)
    if specs:
        count = min(max(0, mutation_genes), len(specs))
        for spec in rng.sample(specs, count):
            current = mutated[spec.name]
            if spec.gene_type == "int":
                low = int(spec.min_value)
                high = int(spec.max_value)
                span = max(1, int(round((high - low) * mutation_intensity)))
                mutated[spec.name] = max(low, min(high, current + rng.randint(-span, span)))
            elif spec.gene_type == "float":
                low = float(spec.min_value)
                high = float(spec.max_value)
                if spec.scale == "log":
                    factor = math.exp(rng.uniform(-mutation_intensity, mutation_intensity))
                    mutated_value = float(current) * factor
                else:
                    span = (high - low) * mutation_intensity
                    mutated_value = float(current) + rng.uniform(-span, span)
                mutated[spec.name] = max(low, min(high, mutated_value))
            elif spec.gene_type == "categorical":
                choices = [value for value in spec.values if value != current] or list(spec.values)
                mutated[spec.name] = rng.choice(choices)

    mutated["feature_mask"] = mutate_feature_mask(
        list(mutated["feature_mask"]),
        rng,
        feature_mutation_rate,
    )
    return mutated


@dataclass(slots=True)
class GeneticAlgorithmResult:
    best: EvaluatedIndividual
    history: list[OptimizationHistoryEntry]
    n_evaluations: int
    stop_reason: str
    best_generation: int


class GeneticAlgorithm:
    """Simple generational GA with elitism and tournament selection."""

    def __init__(
        self,
        *,
        gene_specs: list[GeneSpec],
        population_size: int,
        top_k: int,
        tournament_size: int,
        crossover_rate: float,
        dominance: float,
        mutation_genes: int,
        mutation_intensity: float,
        feature_mutation_rate: float,
        max_generations: int,
        max_evals: int,
        patience: int,
        random_state: int | None,
    ) -> None:
        self.gene_specs = gene_specs
        self.population_size = max(1, population_size)
        self.top_k = max(1, min(top_k, self.population_size))
        self.tournament_size = max(2, min(tournament_size, self.population_size))
        self.crossover_rate = crossover_rate
        self.dominance = dominance
        self.mutation_genes = mutation_genes
        self.mutation_intensity = mutation_intensity
        self.feature_mutation_rate = feature_mutation_rate
        self.max_generations = max(1, max_generations)
        self.max_evals = max(1, max_evals)
        self.patience = max(1, patience)
        self.random = random.Random(random_state)

    def _tournament_select(self, population: list[EvaluatedIndividual]) -> EvaluatedIndividual:
        contenders = self.random.sample(population, self.tournament_size)
        return max(contenders, key=lambda individual: individual.fitness)

    def _evaluate_population(
        self,
        population: list[dict[str, Any]],
        evaluator: Callable[[dict[str, Any]], EvaluationResult],
    ) -> tuple[list[EvaluatedIndividual], int]:
        evaluated: list[EvaluatedIndividual] = []
        invalid = 0
        for genome in population:
            result = evaluator(genome)
            if result.error or not math.isfinite(result.fitness):
                invalid += 1
            evaluated.append(
                EvaluatedIndividual(
                    genome=genome,
                    score=result.score,
                    fitness=result.fitness,
                    feature_mask=list(result.feature_mask or genome.get("feature_mask", [])),
                    params=dict(result.params),
                    error=result.error,
                    estimator=result.estimator,
                )
            )
        return evaluated, invalid

    def run(
        self,
        *,
        n_features: int,
        evaluator: Callable[[dict[str, Any]], EvaluationResult],
    ) -> GeneticAlgorithmResult:
        effective_population = min(self.population_size, self.max_evals)
        if effective_population < 1:
            raise ValueError("population size must be positive")

        seed_population = [
            sample_genome(self.gene_specs, n_features, self.random)
            for _ in range(effective_population)
        ]
        evaluated_population, invalid = self._evaluate_population(seed_population, evaluator)
        n_evaluations = len(evaluated_population)

        best = max(evaluated_population, key=lambda individual: individual.fitness)
        best_generation = 0
        history: list[OptimizationHistoryEntry] = []
        patience_left = self.patience
        stop_reason = "max_generations"

        for generation in range(self.max_generations):
            scores = [item.score for item in evaluated_population if math.isfinite(item.score)]
            mean_score = mean(scores) if scores else float("nan")
            history.append(
                OptimizationHistoryEntry(
                    generation=generation,
                    best_score=best.score,
                    mean_score=mean_score,
                    best_fitness=best.fitness,
                    n_evaluated=n_evaluations,
                    n_invalid=invalid,
                    feature_count=sum(best.feature_mask),
                    best_params=dict(best.params),
                )
            )

            if n_evaluations >= self.max_evals:
                stop_reason = "max_evals"
                break

            current_best = max(evaluated_population, key=lambda individual: individual.fitness)
            if current_best.fitness > best.fitness:
                best = current_best
                best_generation = generation
                patience_left = self.patience
            else:
                patience_left -= 1
                if patience_left <= 0:
                    stop_reason = "patience"
                    break

            elites = sorted(evaluated_population, key=lambda item: item.fitness, reverse=True)[
                : self.top_k
            ]
            next_population = list(elites)

            while len(next_population) < effective_population and n_evaluations < self.max_evals:
                parent_left = self._tournament_select(evaluated_population)
                parent_right = self._tournament_select(evaluated_population)
                child = crossover_genomes(
                    parent_left.genome,
                    parent_right.genome,
                    self.gene_specs,
                    self.random,
                    self.crossover_rate,
                    self.dominance,
                )
                child = mutate_genome(
                    child,
                    self.gene_specs,
                    self.random,
                    self.mutation_genes,
                    self.mutation_intensity,
                    self.feature_mutation_rate,
                )
                result = evaluator(child)
                if result.error or not math.isfinite(result.fitness):
                    invalid += 1
                next_population.append(
                    EvaluatedIndividual(
                        genome=child,
                        score=result.score,
                        fitness=result.fitness,
                        feature_mask=list(result.feature_mask or child.get("feature_mask", [])),
                        params=dict(result.params),
                        error=result.error,
                        estimator=result.estimator,
                    )
                )
                n_evaluations += 1

            evaluated_population = next_population
            post_best = max(evaluated_population, key=lambda individual: individual.fitness)
            if post_best.fitness > best.fitness:
                best = post_best
                best_generation = generation + 1
                patience_left = self.patience

            if n_evaluations >= self.max_evals and generation < self.max_generations - 1:
                stop_reason = "max_evals"
                break

        if best is None:
            raise RuntimeError("genetic algorithm did not evaluate any candidates")

        return GeneticAlgorithmResult(
            best=best,
            history=history,
            n_evaluations=n_evaluations,
            stop_reason=stop_reason,
            best_generation=best_generation,
        )
