# Snake Neuroevolution

A neural network with just **443 parameters** that taught itself to play Snake. No backpropagation, no GPU, no cloud: 1,000 generations of evolution in 46 minutes on my laptop.

The game, the network and the training were built with [Grok Build](https://grok.com/product/build).

![Generations 1, 10, 100 and 1,000 playing side by side](docs/replay.gif)

*Real games by the networks in this repo. The bottom two are sped up.*

## Quick start

You need Python 3.10 or newer.

```bash
git clone https://github.com/chrispathway/snake-neuroevolution.git
cd snake-neuroevolution
python3 -m pip install -r requirements.txt
python3 play.py --speed 5
```

That opens a window with the trained network playing. No training needed, the networks are included.

| Command | What you see |
|---|---|
| `python3 play.py` | Generation 1,000 at normal speed |
| `python3 play.py --speed 20 --seed 900005` | A game that fills the entire board |
| `python3 play.py --model checkpoints/best_gen_0100.npz` | Generation 100, which traps itself |
| `python3 play.py --random` | Random moves, for comparison |

Space pauses, `r` starts a new game and Escape closes the window.

If you get an error about `tkinter` on a Mac with Homebrew Python, run `brew install python-tk`.

## Results

Each network played 1,000 new games on a 12x12 board. The maximum score is 141, because the snake starts with a length of 3.

| Generation | Average score | Best score | Full board |
|---|---|---|---|
| 1 | 0.1 | 2 | 0% |
| 10 | 0.5 | 4 | 0% |
| 100 | 38.7 | 64 | 0% |
| 1,000 | **122.3** | **141** | **45.1%** |

Check it yourself with `python3 evaluate.py` (takes a few minutes).

![Best and average score per generation](docs/training.png)

## How it works

**The network.** 18 inputs, 20 hidden neurons (tanh) and 3 outputs: left, straight or right. The highest output wins.

<img src="docs/network.png" alt="The network with its trained connections" width="480">

| Input | Count | Value | Meaning |
|---|---|---|---|
| danger | 3 | 0 or 1 | Is the next square blocked? Ahead, right, left |
| heading | 4 | 0 or 1 | Which way the snake is moving |
| food | 4 | 0 or 1 | Which direction the apple is in |
| free space | 3 | 0 to 1 | Share of the free squares it can still reach after each move |
| tail | 4 | 0 or 1 | Which direction its tail is in |

At 4 bytes per parameter, the whole network is 1.8 KB.

**The training.** A genetic algorithm, repeated for 1,000 generations:

1. **Play:** 100 networks play one game each and get ranked. An apple gives 1,000 points, every step survived gives 1.
2. **Select:** the best 10 survive unchanged.
3. **Mix:** two of them are picked at random, and each weight comes from one or the other.
4. **Mutate:** about 8% of the weights get a small random change. This repeats until there are 100 networks again.

## Train it yourself

```bash
python3 train.py
```

This runs all 1,000 generations on every CPU core and writes to `runs/`. The seed is fixed, so you should get the same scores as in [`results/scores.csv`](results/scores.csv). For a quick try, use `--generations 100`. For a different run, change `--seed`.

## Files

```
snake/          game, network, inputs, genetic algorithm and viewer
checkpoints/    trained networks from generations 1, 10, 100 and 1,000
results/        best and average score of every generation
tests/          13 tests, run with: python3 -m unittest discover -s tests
train.py        run the evolution
play.py         watch a network play
evaluate.py     score the networks on new games
```

## Ideas to try

- A bigger board, for example `--size 16`. Can the same network handle it?
- Fewer hidden neurons. How small can it get?
- Remove one of the input groups and see what it can't do without.

---

Made by [@chrispathway](https://instagram.com/chrispathway). If you build something with it, tag me!
