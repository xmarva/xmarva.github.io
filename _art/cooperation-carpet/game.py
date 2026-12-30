"""The spatial prisoner's dilemma of Nowak and May (1992, https://doi.org/10.1038/359826a0).

Players stand on the squares of a board. Some always cooperate, the others always defect, and nobody remembers
anything. In every generation each player plays one round with the eight neighbours and with a copy of itself: two
cooperators get 10 points each, a defector takes 19 from a cooperator, every other meeting brings nothing. Then every
square goes to the strategy of the best scorer among its owner and the eight neighbours, on the whole board at once.

    uv run --python 3.13 --with numpy --with scipy python _art/cooperation-carpet/game.py     # the numbers in the post
"""

import random

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter

REWARD, TEMPTATION = 10, 19


def scores(coop, temptation=TEMPTATION, mode="wrap"):
    partners = np.rint(uniform_filter(coop.astype(float), 3, mode=mode) * 9).astype(int)  # cooperators in the 3 x 3 block
    return partners * np.where(coop, REWARD, temptation)


def step(coop, temptation=TEMPTATION, mode="wrap"):
    score = scores(coop, temptation, mode)
    kind = maximum_filter(np.where(coop, score, -1), 3, mode=mode)
    mean = maximum_filter(np.where(coop, -1, score), 3, mode=mode)
    return np.where(kind == mean, coop, kind > mean)


def carpet(generations, half):
    """One defector in the middle of a board of cooperators: the boards of all generations, True for a cooperator."""
    board = np.ones((2 * half + 1, 2 * half + 1), bool)
    board[half, half] = False
    boards = [board]
    for _ in range(generations):
        boards.append(step(boards[-1], mode="nearest"))
    return np.array(boards)


def one_by_one(size, sweeps, seed, temptation=TEMPTATION, start=0.9):
    """The same game when the squares change hands one at a time, in a random order. The share of cooperators."""
    rng = random.Random(seed)
    coop = [[rng.random() < start for _ in range(size)] for _ in range(size)]
    near = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]

    def score(r, c):
        partners = sum(coop[(r + i) % size][(c + j) % size] for i, j in near)
        return partners * (REWARD if coop[r][c] else temptation)

    shares = []
    for _ in range(sweeps):
        for _ in range(size * size):
            r, c = rng.randrange(size), rng.randrange(size)
            best = max(near, key=lambda d: score((r + d[0]) % size, (c + d[1]) % size))
            coop[r][c] = coop[(r + best[0]) % size][(c + best[1]) % size]
        shares.append(sum(map(sum, coop)) / size**2)
    return shares


if __name__ == "__main__":
    for start in (0.9, 0.5):
        rng = np.random.default_rng(0)
        board, shares = rng.random((400, 400)) < start, []
        for _ in range(1000):
            board = step(board)
            shares.append(board.mean())
        print(f"400 x 400 board, {start:.0%} cooperators at first: on average {np.mean(shares[200:]):.3f} cooperate")
    boards = carpet(100, 110)
    for t in (0, 1, 2, 10, 50, 100):
        b = boards[t]
        assert all((b == other).all() for other in (b[::-1], b[:, ::-1], b.T)), "the carpet is not symmetric"
        print(f"one defector, generation {t}: {(~b).sum()} defectors, {np.abs(np.argwhere(~b) - 110).max()} squares from the centre")
    for temptation in (19, 17):
        share = one_by_one(50, 60, seed=0, temptation=temptation)[-1]
        print(f"squares change hands one by one, temptation {temptation}: {share:.3f} cooperate after 60 rounds")
