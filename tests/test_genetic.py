import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from snake.genetic import ELITE_COUNT, POPULATION_SIZE, next_generation, random_population
from snake.network import PARAM_COUNT
from snake.play import play_game
from snake.network import Network
from snake.train import train


class GeneticTests(unittest.TestCase):
    def test_population_and_elitism(self):
        rng = np.random.default_rng(0)
        pop = random_population(rng, POPULATION_SIZE)
        self.assertEqual(len(pop), 100)
        self.assertTrue(all(g.size == PARAM_COUNT for g in pop))
        ranked = sorted(pop, key=lambda g: float(g[0]), reverse=True)
        nxt = next_generation(rng, ranked, POPULATION_SIZE, ELITE_COUNT)
        self.assertEqual(len(nxt), 100)
        for elite, kept in zip(ranked[:ELITE_COUNT], nxt[:ELITE_COUNT]):
            np.testing.assert_array_equal(elite, kept)

    def test_play_game_returns_score(self):
        net = Network(rng=np.random.default_rng(4))
        result = play_game(net, seed=4)
        self.assertGreaterEqual(result["score"], 0)
        self.assertGreater(result["steps"], 0)

    def test_short_train_writes_csv_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = train(
                generations=1,
                seed=7,
                population_size=8,
                elite_count=2,
                workers=2,
                out_dir=tmp,
            )
            self.assertTrue(Path(csv_path).exists())
            with open(csv_path, newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["generation"], "1")
            self.assertIn("best_score", rows[0])
            self.assertIn("avg_score", rows[0])
            ckpt = Path(tmp) / "checkpoints" / "best_gen_0001.npz"
            self.assertTrue(ckpt.exists())
            loaded = Network.load(ckpt)
            self.assertEqual(loaded.parameter_count(), 443)


if __name__ == "__main__":
    unittest.main()
