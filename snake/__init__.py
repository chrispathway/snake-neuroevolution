"""Tiny neuroevolution Snake: game, network, genetic trainer, and renderer."""

from snake.game import GRID_SIZE, SnakeGame
from snake.network import HIDDEN_SIZE, INPUT_SIZE, OUTPUT_SIZE, PARAM_COUNT, Network

__all__ = [
    "GRID_SIZE",
    "HIDDEN_SIZE",
    "INPUT_SIZE",
    "OUTPUT_SIZE",
    "PARAM_COUNT",
    "Network",
    "SnakeGame",
]
