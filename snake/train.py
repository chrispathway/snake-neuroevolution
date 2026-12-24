"""Evolve Snake networks on every CPU core. Logs scores live and writes a CSV."""

from __future__ import annotations

import argparse
import csv
import os
import time
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np

from snake.game import GRID_SIZE
from snake.genetic import ELITE_COUNT, POPULATION_SIZE, next_generation, random_population
from snake.network import Network
from snake.play import evaluate_params

DEFAULT_SEED = 42
DEFAULT_GENERATIONS = 1000
CHECKPOINT_GENERATIONS = (1, 10, 100, 1000)
BAR_WIDTH = 20


def _format_elapsed(seconds: float) -> str:
    whole = int(seconds)
    hours, rem = divmod(whole, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


def _progress_bar(done: int, total: int, width: int = BAR_WIDTH) -> str:
    filled = int(width * done / total) if total else width
    filled = min(width, max(0, filled))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _game_seed(seed: int, generation: int) -> int:
    # Same food layout for every network in a generation, different across generations.
    return int(seed + generation * 1009)


def evaluate_population(
    population: list[np.ndarray],
    seed: int,
    generation: int,
    workers: int,
    size: int = GRID_SIZE,
) -> list[dict]:
    game_seed = _game_seed(seed, generation)
    jobs = [(genome, game_seed, size) for genome in population]
    if workers <= 1:
        results = [evaluate_params(job) for job in jobs]
    else:
        with Pool(processes=workers) as pool:
            results = pool.map(evaluate_params, jobs)
    return results


def train(
    generations: int = DEFAULT_GENERATIONS,
    seed: int = DEFAULT_SEED,
    population_size: int = POPULATION_SIZE,
    elite_count: int = ELITE_COUNT,
    workers: int | None = None,
    out_dir: str | Path = "runs",
    size: int = GRID_SIZE,
) -> Path:
    out_dir = Path(out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "scores.csv"

    workers = cpu_count() if workers is None else max(1, workers)
    rng = np.random.default_rng(seed)
    population = random_population(rng, population_size)
    save_at = {g for g in CHECKPOINT_GENERATIONS if g <= generations}

    print(
        f"Training {population_size} networks for {generations} generations "
        f"on {workers} CPU cores (seed={seed}, grid={size}x{size}).",
        flush=True,
    )
    started = time.perf_counter()

    with csv_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["generation", "best_score", "avg_score", "best_fitness", "avg_fitness"])

        for generation in range(1, generations + 1):
            results = evaluate_population(population, seed, generation, workers, size=size)
            results.sort(key=lambda row: (row["fitness"], row["score"], row["steps"]), reverse=True)

            scores = np.array([row["score"] for row in results], dtype=np.float64)
            fitnesses = np.array([row["fitness"] for row in results], dtype=np.float64)
            best_score = int(scores.max())
            avg_score = float(scores.mean())
            best_fitness = float(fitnesses.max())
            avg_fitness = float(fitnesses.mean())

            writer.writerow(
                [generation, best_score, f"{avg_score:.4f}", f"{best_fitness:.4f}", f"{avg_fitness:.4f}"]
            )
            fh.flush()

            if generation in save_at:
                best_net = Network(weights=results[0]["params"])
                path = ckpt_dir / f"best_gen_{generation:04d}.npz"
                best_net.save(path)

            elapsed = time.perf_counter() - started
            print(
                f"gen {generation:4d}/{generations}  "
                f"best {best_score:3d}  avg {avg_score:6.2f}  "
                f"elapsed {_format_elapsed(elapsed)}  {_progress_bar(generation, generations)}",
                flush=True,
            )

            if generation == generations:
                break

            ranked = [row["params"] for row in results]
            population = next_generation(
                rng, ranked, population_size=population_size, elite_count=elite_count
            )

    print(f"Wrote {csv_path}", flush=True)
    return csv_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evolve a tiny Snake network on the CPU.")
    parser.add_argument("--generations", type=int, default=DEFAULT_GENERATIONS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--population", type=int, default=POPULATION_SIZE)
    parser.add_argument("--elite", type=int, default=ELITE_COUNT)
    parser.add_argument("--workers", type=int, default=None, help="CPU processes (default: all cores)")
    parser.add_argument("--out", type=str, default="runs")
    parser.add_argument("--size", type=int, default=GRID_SIZE)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    # Avoid oversubscribing BLAS threads inside each worker.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    train(
        generations=args.generations,
        seed=args.seed,
        population_size=args.population,
        elite_count=args.elite,
        workers=args.workers,
        out_dir=args.out,
        size=args.size,
    )


if __name__ == "__main__":
    main()
