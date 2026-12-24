"""Tkinter viewer. Training never imports this module, so games stay headless."""

from __future__ import annotations

import argparse
import tkinter as tk
from pathlib import Path

from snake.features import observe
from snake.game import GRID_SIZE, SnakeGame
from snake.network import Network

CELL = 28
PAD = 16
TICK_MS = 80
DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "checkpoints" / "best_gen_1000.npz"
BG = "#111418"
GRID = "#1c232b"
SNAKE = "#3ddc84"
HEAD = "#b6ffd4"
FOOD = "#ff5d5d"
TEXT = "#e8eef4"


class SnakeWindow:
    def __init__(
        self, network: Network | None, seed: int = 0, size: int = GRID_SIZE, speed: int = 1
    ):
        self.network = network
        self.speed = max(1, speed)
        self.seed = seed
        self.size = size
        self.game = SnakeGame(size=size, seed=seed)
        self.root = tk.Tk()
        self.root.title("Snake")
        self.root.configure(bg=BG)
        width = PAD * 2 + CELL * size
        height = PAD * 2 + CELL * size + 28
        self.canvas = tk.Canvas(
            self.root, width=width, height=height, bg=BG, highlightthickness=0
        )
        self.canvas.pack()
        self.root.bind("<space>", self._toggle)
        self.root.bind("r", self._restart)
        self.root.bind("<Escape>", lambda _e: self.root.destroy())
        self.paused = False
        self._draw()
        self.root.after(TICK_MS, self._tick)

    def _toggle(self, _event=None) -> None:
        self.paused = not self.paused

    def _restart(self, _event=None) -> None:
        self.seed += 1
        self.game = SnakeGame(size=self.size, seed=self.seed)
        self.paused = False
        self._draw()

    def _tick(self) -> None:
        if not self.paused and self.game.alive:
            for _ in range(self.speed):
                if not self.game.alive:
                    break
                if self.network is None:
                    action = int(self.game.rng.integers(0, 3))
                else:
                    action = self.network.act(observe(self.game))
                self.game.step(action)
            self._draw()
        self.root.after(TICK_MS, self._tick)

    def _draw(self) -> None:
        self.canvas.delete("all")
        for y in range(self.size):
            for x in range(self.size):
                x0 = PAD + x * CELL
                y0 = PAD + y * CELL
                self.canvas.create_rectangle(
                    x0, y0, x0 + CELL - 1, y0 + CELL - 1, fill=GRID, outline=BG
                )
        if self.game.food is not None:
            fx, fy = self.game.food
            self._cell(fx, fy, FOOD)
        for i, (x, y) in enumerate(self.game.snake):
            self._cell(x, y, HEAD if i == 0 else SNAKE)
        status = "won" if self.game.won else ("alive" if self.game.alive else "dead")
        self.canvas.create_text(
            PAD,
            PAD + CELL * self.size + 14,
            anchor="w",
            fill=TEXT,
            font=("Menlo", 12),
            text=f"score {self.game.score}   steps {self.game.steps}   {status}   [space] pause  [r] restart",
        )

    def _cell(self, x: int, y: int, color: str) -> None:
        x0 = PAD + x * CELL + 2
        y0 = PAD + y * CELL + 2
        self.canvas.create_rectangle(x0, y0, x0 + CELL - 5, y0 + CELL - 5, fill=color, outline=color)

    def run(self) -> None:
        self.root.mainloop()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Watch a Snake network play.")
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL, help="path to a .npz checkpoint"
    )
    parser.add_argument("--random", action="store_true", help="random moves instead of a network")
    parser.add_argument("--speed", type=int, default=1, help="moves per frame, e.g. 10")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=GRID_SIZE)
    args = parser.parse_args(argv)
    if not args.random and not args.model.exists():
        raise SystemExit(f"model not found: {args.model}")
    network = None if args.random else Network.load(args.model)
    SnakeWindow(network, seed=args.seed, size=args.size, speed=args.speed).run()


if __name__ == "__main__":
    main()
