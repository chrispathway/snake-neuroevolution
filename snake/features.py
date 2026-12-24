"""18 observation values for the policy network.

The vector matches a compact Snake vision encoding:

  0-2   danger ahead, right, left
  3-6   heading right, down, left, up
  7-10  food left, right, up, down
  11-13 free space after moving ahead, right, left (flood fill)
  14-17 tail left, right, up, down
"""

from __future__ import annotations

import numpy as np

from snake.game import DIRS, SnakeGame

INPUT_NAMES = (
    "danger ahead",
    "danger right",
    "danger left",
    "heading right",
    "heading down",
    "heading left",
    "heading up",
    "food left",
    "food right",
    "food up",
    "food down",
    "space ahead",
    "space right",
    "space left",
    "tail left",
    "tail right",
    "tail up",
    "tail down",
)
INPUT_SIZE = len(INPUT_NAMES)


def _blocked(game: SnakeGame, cell: tuple[int, int]) -> bool:
    # Tail is treated as occupied: slightly cautious, and stable for flood fill.
    return (not game.in_bounds(cell)) or cell in game.snake


def _free_space(game: SnakeGame, start: tuple[int, int]) -> float:
    """Share of currently free cells reachable from `start` after a candidate move."""
    if _blocked(game, start):
        return 0.0
    blocked = set(game.snake)
    seen = {start}
    stack = [start]
    while stack:
        x, y = stack.pop()
        for dx, dy in DIRS:
            nxt = (x + dx, y + dy)
            if game.in_bounds(nxt) and nxt not in blocked and nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    free_cells = game.size * game.size - len(blocked)
    if free_cells <= 0:
        return 0.0
    return min(1.0, len(seen) / free_cells)


def observe(game: SnakeGame) -> np.ndarray:
    """Return the 18-float observation for the current board."""
    heading = game.direction
    right = (heading + 1) % 4
    left = (heading - 1) % 4
    hx, hy = game.head
    out = np.zeros(INPUT_SIZE, dtype=np.float32)

    for i, direction in enumerate((heading, right, left)):
        dx, dy = DIRS[direction]
        out[i] = 1.0 if _blocked(game, (hx + dx, hy + dy)) else 0.0

    out[3 + heading] = 1.0

    if game.food is not None:
        fx, fy = game.food
        out[7] = 1.0 if fx < hx else 0.0
        out[8] = 1.0 if fx > hx else 0.0
        out[9] = 1.0 if fy < hy else 0.0
        out[10] = 1.0 if fy > hy else 0.0

    for i, direction in enumerate((heading, right, left)):
        dx, dy = DIRS[direction]
        out[11 + i] = _free_space(game, (hx + dx, hy + dy))

    tx, ty = game.snake[-1]
    out[14] = 1.0 if tx < hx else 0.0
    out[15] = 1.0 if tx > hx else 0.0
    out[16] = 1.0 if ty < hy else 0.0
    out[17] = 1.0 if ty > hy else 0.0
    return out
