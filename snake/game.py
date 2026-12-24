"""Headless Snake on a square grid. Rendering lives in snake.render."""

from __future__ import annotations

from collections import deque

import numpy as np

GRID_SIZE = 12
START_LENGTH = 3

# Clockwise: right, down, left, up. Matches a left/straight/right turn.
DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))

ACTION_LEFT = 0
ACTION_STRAIGHT = 1
ACTION_RIGHT = 2


class SnakeGame:
    """Classic Snake: grow on food, die on a wall or on the body."""

    def __init__(self, size: int = GRID_SIZE, seed: int | None = None):
        self.size = size
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        mid = self.size // 2
        self.direction = 0  # moving right
        self.snake: deque[tuple[int, int]] = deque(
            (mid - i, mid) for i in range(START_LENGTH)
        )
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        self.alive = True
        self.won = False
        self.food: tuple[int, int] | None = None
        self._place_food()

    @property
    def head(self) -> tuple[int, int]:
        return self.snake[0]

    @property
    def length(self) -> int:
        return len(self.snake)

    def occupied(self, include_tail: bool = True) -> set[tuple[int, int]]:
        body = list(self.snake)
        if not include_tail:
            body = body[:-1]
        return set(body)

    def in_bounds(self, cell: tuple[int, int]) -> bool:
        x, y = cell
        return 0 <= x < self.size and 0 <= y < self.size

    def hits_wall_or_body(self, cell: tuple[int, int], grow: bool = False) -> bool:
        if not self.in_bounds(cell):
            return True
        # The tail cell is vacated on a normal move, so it is safe unless the snake grows.
        body = self.snake if grow else list(self.snake)[:-1]
        return cell in body

    def next_cell(self, direction: int | None = None) -> tuple[int, int]:
        dx, dy = DIRS[self.direction if direction is None else direction]
        hx, hy = self.head
        return hx + dx, hy + dy

    def turn(self, action: int) -> None:
        if action == ACTION_LEFT:
            self.direction = (self.direction - 1) % 4
        elif action == ACTION_RIGHT:
            self.direction = (self.direction + 1) % 4
        elif action != ACTION_STRAIGHT:
            raise ValueError(f"unknown action {action}")

    def step(self, action: int) -> bool:
        """Apply a relative move. Returns True while the game is still running."""
        if not self.alive:
            return False

        self.turn(action)
        new_head = self.next_cell()
        self.steps += 1
        self.steps_since_food += 1
        grow = new_head == self.food

        if self.hits_wall_or_body(new_head, grow=grow):
            self.alive = False
            return False

        # Stop endless circling. A snake that never eats cannot stall training.
        if self.steps_since_food > 100 * self.length:
            self.alive = False
            return False

        self.snake.appendleft(new_head)
        if grow:
            self.score += 1
            self.steps_since_food = 0
            if self.length == self.size * self.size:
                self.won = True
                self.alive = False
                self.food = None
                return False
            self._place_food()
        else:
            self.snake.pop()
        return True

    def _place_food(self) -> None:
        taken = set(self.snake)
        free = [
            (x, y)
            for x in range(self.size)
            for y in range(self.size)
            if (x, y) not in taken
        ]
        if not free:
            self.food = None
            return
        self.food = free[int(self.rng.integers(len(free)))]

    def snapshot(self) -> dict:
        return {
            "size": self.size,
            "snake": list(self.snake),
            "food": self.food,
            "direction": self.direction,
            "score": self.score,
            "steps": self.steps,
            "alive": self.alive,
            "won": self.won,
        }
