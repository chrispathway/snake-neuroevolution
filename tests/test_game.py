import unittest

from snake.features import INPUT_SIZE, observe
from snake.game import ACTION_LEFT, ACTION_RIGHT, ACTION_STRAIGHT, GRID_SIZE, SnakeGame


class GameTests(unittest.TestCase):
    def test_starts_on_12x12_with_length_three(self):
        game = SnakeGame(seed=0)
        self.assertEqual(game.size, GRID_SIZE)
        self.assertEqual(GRID_SIZE, 12)
        self.assertEqual(game.length, 3)
        self.assertTrue(game.alive)
        self.assertIsNotNone(game.food)
        self.assertNotIn(game.food, game.snake)

    def test_moves_forward_without_growing(self):
        game = SnakeGame(seed=0)
        head = game.head
        game.step(ACTION_STRAIGHT)
        self.assertEqual(game.length, 3)
        self.assertEqual(game.head, (head[0] + 1, head[1]))
        self.assertTrue(game.alive)

    def test_eating_food_grows_and_scores(self):
        game = SnakeGame(seed=0)
        hx, hy = game.head
        game.food = (hx + 1, hy)
        game.step(ACTION_STRAIGHT)
        self.assertEqual(game.score, 1)
        self.assertEqual(game.length, 4)
        self.assertTrue(game.alive)

    def test_wall_collision_ends_game(self):
        game = SnakeGame(seed=0)
        game.snake.clear()
        game.snake.extend([(11, 6), (10, 6), (9, 6)])
        game.direction = 0
        game.food = (0, 0)
        alive = game.step(ACTION_STRAIGHT)
        self.assertFalse(alive)
        self.assertFalse(game.alive)

    def test_body_collision_ends_game(self):
        game = SnakeGame(seed=0)
        # Head at (5,5) facing right; body loops so a left turn hits the body.
        game.snake.clear()
        game.snake.extend([(5, 5), (5, 6), (4, 6), (4, 5), (5, 4), (6, 4)])
        game.direction = 0
        game.food = (0, 0)
        alive = game.step(ACTION_LEFT)  # now facing up, into (5, 4)
        self.assertFalse(alive)

    def test_observation_has_18_inputs(self):
        game = SnakeGame(seed=3)
        x = observe(game)
        self.assertEqual(x.shape, (INPUT_SIZE,))
        self.assertEqual(INPUT_SIZE, 18)
        self.assertTrue(((x >= 0.0) & (x <= 1.0)).all())

    def test_seed_makes_food_reproducible(self):
        a = SnakeGame(seed=99)
        b = SnakeGame(seed=99)
        self.assertEqual(a.food, b.food)
        a.step(ACTION_RIGHT)
        b.step(ACTION_RIGHT)
        self.assertEqual(list(a.snake), list(b.snake))


if __name__ == "__main__":
    unittest.main()
