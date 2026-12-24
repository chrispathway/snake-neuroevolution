"""Genetic algorithm: keep the elite, mix them, mutate the children. No gradients."""

from __future__ import annotations

import numpy as np

from snake.network import PARAM_COUNT, Network

POPULATION_SIZE = 100
ELITE_COUNT = 10
MUTATION_RATE = 0.08
MUTATION_SCALE = 0.25


def random_population(rng: np.random.Generator, size: int = POPULATION_SIZE) -> list[np.ndarray]:
    return [Network(rng=rng).get_params() for _ in range(size)]


def crossover(rng: np.random.Generator, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    mask = rng.random(PARAM_COUNT) < 0.5
    child = np.where(mask, a, b)
    return child.astype(np.float64, copy=False)


def mutate(
    rng: np.random.Generator,
    genome: np.ndarray,
    rate: float = MUTATION_RATE,
    scale: float = MUTATION_SCALE,
) -> np.ndarray:
    child = np.array(genome, dtype=np.float64, copy=True)
    flips = rng.random(PARAM_COUNT) < rate
    if np.any(flips):
        child[flips] += rng.normal(0.0, scale, size=int(np.count_nonzero(flips)))
    return child


def next_generation(
    rng: np.random.Generator,
    ranked: list[np.ndarray],
    population_size: int = POPULATION_SIZE,
    elite_count: int = ELITE_COUNT,
) -> list[np.ndarray]:
    """`ranked` is best-first. Elites survive unchanged; the rest are mixed and mutated."""
    if len(ranked) < elite_count:
        raise ValueError("need at least elite_count genomes")
    elites = [np.array(g, dtype=np.float64, copy=True) for g in ranked[:elite_count]]
    children = list(elites)
    while len(children) < population_size:
        i, j = rng.integers(0, elite_count, size=2)
        child = crossover(rng, elites[int(i)], elites[int(j)])
        children.append(mutate(rng, child))
    return children
