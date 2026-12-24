import unittest

import numpy as np

from snake.features import INPUT_SIZE, observe
from snake.game import SnakeGame
from snake.network import HIDDEN_SIZE, OUTPUT_SIZE, PARAM_COUNT, Network


class NetworkTests(unittest.TestCase):
    def test_parameter_count_is_exactly_443(self):
        net = Network(rng=np.random.default_rng(0))
        self.assertEqual(INPUT_SIZE, 18)
        self.assertEqual(HIDDEN_SIZE, 20)
        self.assertEqual(OUTPUT_SIZE, 3)
        self.assertEqual(PARAM_COUNT, 443)
        self.assertEqual(net.parameter_count(), 443)
        self.assertEqual(net.get_params().size, 443)
        expected = 18 * 20 + 20 + 20 * 3 + 3
        self.assertEqual(expected, 443)

    def test_forward_and_action(self):
        net = Network(rng=np.random.default_rng(1))
        game = SnakeGame(seed=1)
        x = observe(game)
        self.assertEqual(x.shape, (18,))
        scores = net.forward(x)
        self.assertEqual(scores.shape, (3,))
        self.assertIn(net.act(x), (0, 1, 2))

    def test_roundtrip_params_and_save(self):
        net = Network(rng=np.random.default_rng(2))
        clone = Network(weights=net.get_params())
        np.testing.assert_allclose(clone.get_params(), net.get_params())
        path = self._tmp_path()
        net.save(path)
        loaded = Network.load(path)
        np.testing.assert_allclose(loaded.get_params(), net.get_params())

    def _tmp_path(self):
        from tempfile import NamedTemporaryFile

        handle = NamedTemporaryFile(suffix=".npz", delete=False)
        handle.close()
        return handle.name


if __name__ == "__main__":
    unittest.main()
