"""Run one network through a headless game and return score / fitness."""

from __future__ import annotations

import numpy as np

from snake.features import observe
from snake.game import SnakeGame
from snake.network import Network


def play_game(
    network: Network,
    seed: int,
    size: int = 12,
    max_steps: int | None = None,
) -> dict:
    game = SnakeGame(size=size, seed=seed)
    limit = max_steps if max_steps is not None else size * size * 100
    while game.alive and game.steps < limit:
        action = network.act(observe(game))
        game.step(action)
    # Prefer apples, then survival, so early random nets still have a ranking.
    fitness = float(game.score) * 1000.0 + float(game.steps)
    return {
        "score": int(game.score),
        "steps": int(game.steps),
        "fitness": fitness,
        "won": bool(game.won),
        "length": int(game.length),
    }


def evaluate_params(payload: tuple[np.ndarray, int, int]) -> dict:
    """Worker entry point: rebuild a network from a flat genome and play."""
    params, seed, size = payload
    network = Network(weights=params)
    result = play_game(network, seed=seed, size=size)
    result["params"] = params
    return result
