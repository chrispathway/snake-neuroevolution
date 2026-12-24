"""Score saved networks on new games. Usage: python3 evaluate.py [checkpoint ...]"""

from __future__ import annotations

import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from snake.game import GRID_SIZE, START_LENGTH
from snake.network import Network
from snake.play import play_game

CHECKPOINTS = Path(__file__).resolve().parent / "checkpoints"
FULL_BOARD = GRID_SIZE * GRID_SIZE - START_LENGTH
FIRST_SEED = 5_000_000  # far away from every seed used in training


def _score(params: np.ndarray, seed: int) -> int:
    return play_game(Network(weights=params), seed=seed)["score"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Score saved networks on new games.")
    parser.add_argument("models", nargs="*", type=Path, help="default: everything in checkpoints/")
    parser.add_argument("--games", type=int, default=1000)
    args = parser.parse_args()
    models = args.models or sorted(CHECKPOINTS.glob("*.npz"))
    seeds = range(FIRST_SEED, FIRST_SEED + args.games)

    print(f"{'network':<16}{'average':>9}{'best':>6}{'full board':>12}")
    with Pool() as pool:
        for path in models:
            params = Network.load(path).get_params()
            scores = np.array(pool.map(partial(_score, params), seeds, chunksize=5))
            full = float((scores == FULL_BOARD).mean())
            print(f"{path.stem:<16}{scores.mean():>9.1f}{scores.max():>6}{full:>12.1%}", flush=True)


if __name__ == "__main__":
    main()
