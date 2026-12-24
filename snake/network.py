"""Feed-forward policy: 18 inputs, 20 tanh hidden units, 3 action scores."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from snake.features import INPUT_SIZE

HIDDEN_SIZE = 20
OUTPUT_SIZE = 3
# 18*20 weights + 20 hidden biases + 20*3 weights + 3 output biases
PARAM_COUNT = INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + HIDDEN_SIZE * OUTPUT_SIZE + OUTPUT_SIZE

ACTION_NAMES = ("left", "straight", "right")


class Network:
    def __init__(
        self,
        rng: np.random.Generator | None = None,
        weights: np.ndarray | None = None,
    ):
        self.rng = rng if rng is not None else np.random.default_rng()
        if weights is None:
            self.w1 = self.rng.normal(0.0, np.sqrt(1.0 / INPUT_SIZE), (INPUT_SIZE, HIDDEN_SIZE))
            self.b1 = np.zeros(HIDDEN_SIZE, dtype=np.float64)
            self.w2 = self.rng.normal(0.0, np.sqrt(1.0 / HIDDEN_SIZE), (HIDDEN_SIZE, OUTPUT_SIZE))
            self.b2 = np.zeros(OUTPUT_SIZE, dtype=np.float64)
        else:
            self.set_params(weights)

    def parameter_count(self) -> int:
        return int(self.w1.size + self.b1.size + self.w2.size + self.b2.size)

    def get_params(self) -> np.ndarray:
        return np.concatenate(
            [self.w1.ravel(), self.b1.ravel(), self.w2.ravel(), self.b2.ravel()]
        ).astype(np.float64, copy=False)

    def set_params(self, weights: np.ndarray) -> None:
        flat = np.asarray(weights, dtype=np.float64).ravel()
        if flat.size != PARAM_COUNT:
            raise ValueError(f"expected {PARAM_COUNT} parameters, got {flat.size}")
        i = 0
        n = INPUT_SIZE * HIDDEN_SIZE
        self.w1 = flat[i : i + n].reshape(INPUT_SIZE, HIDDEN_SIZE).copy()
        i += n
        self.b1 = flat[i : i + HIDDEN_SIZE].copy()
        i += HIDDEN_SIZE
        n = HIDDEN_SIZE * OUTPUT_SIZE
        self.w2 = flat[i : i + n].reshape(HIDDEN_SIZE, OUTPUT_SIZE).copy()
        i += n
        self.b2 = flat[i : i + OUTPUT_SIZE].copy()

    def forward(self, x: np.ndarray) -> np.ndarray:
        hidden = np.tanh(np.asarray(x, dtype=np.float64) @ self.w1 + self.b1)
        return hidden @ self.w2 + self.b2

    def act(self, x: np.ndarray) -> int:
        return int(np.argmax(self.forward(x)))

    def copy(self) -> Network:
        clone = Network.__new__(Network)
        clone.rng = self.rng
        clone.w1 = self.w1.copy()
        clone.b1 = self.b1.copy()
        clone.w2 = self.w2.copy()
        clone.b2 = self.b2.copy()
        return clone

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
            params=self.get_params(),
        )

    @classmethod
    def load(cls, path: str | Path) -> Network:
        data = np.load(path)
        net = cls(weights=data["params"] if "params" in data.files else None)
        if "params" not in data.files:
            net.w1 = np.array(data["w1"], dtype=np.float64)
            net.b1 = np.array(data["b1"], dtype=np.float64)
            net.w2 = np.array(data["w2"], dtype=np.float64)
            net.b2 = np.array(data["b2"], dtype=np.float64)
        return net
