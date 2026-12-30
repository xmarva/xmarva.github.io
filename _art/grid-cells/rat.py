"""A model of the experiment of Hafting and colleagues (2005): a rat runs in a box, three grid cells answer.

The run is random. A cell's rate is the sum of three waves at 60 degrees, the usual idealised picture of a grid cell, and
its spikes are random with that rate. Lengths are in metres, times in seconds.

    uv run --python 3.13 --with numpy python _art/grid-cells/rat.py      # the numbers behind the film
"""

import numpy as np

BOX, STEP, TILT = 1.5, 0.42, np.radians(9)  # the side of the box, the distance between fields, the turn of the grid
HZ = 120  # steps of the model in a second
PEAK = 22.0  # spikes in a second in the middle of a field

# Two sides of the grid's triangle, and where the three cells have one of their fields
A, B = (STEP * np.array([np.cos(a), np.sin(a)]) for a in (TILT, TILT + np.pi / 3))
FIELDS = [np.array([0.74, 0.77]) + k * (A + B) / 3 for k in range(3)]


def run(seconds, seed):
    """The path of the nose: the rat steers to one random place after another."""
    rng, n = np.random.default_rng(seed), int(seconds * HZ)
    path, place, heading, speed = np.empty((n, 2)), np.array([0.35, 0.3]), 0.6, 0.25
    target, left = np.array([1.1, 0.8]), 4.0
    for i in range(n):
        way = target - place
        if np.hypot(*way) < 0.06 or left < 0:
            target, left = 0.03 + (BOX - 0.06) * rng.beta(0.6, 0.6, 2), 6.0
        turn = (np.arctan2(way[1], way[0]) - heading + np.pi) % (2 * np.pi) - np.pi
        heading += np.clip(3.0 * turn, -2.6, 2.6) / HZ
        speed += (0.27 - speed) / HZ + 0.10 * rng.normal() / np.sqrt(HZ)
        speed = np.clip(speed, 0.14, 0.42)
        place = np.clip(place + speed / HZ * np.array([np.cos(heading), np.sin(heading)]), 0.02, BOX - 0.02)
        path[i], left = place, left - 1 / HZ
    # round off the sharp turns at the walls
    soft = np.exp(-(np.linspace(-3, 3, HZ + 1) ** 2) / 2)
    return np.stack([np.convolve(np.pad(p, HZ // 2, "edge"), soft / soft.sum(), "valid") for p in path.T], -1)


def rate(places, cell):
    """Spikes in a second at these places: 1.0 of the peak in the middle of a field."""
    waves = [np.array([np.cos(a), np.sin(a)]) * 4 * np.pi / (np.sqrt(3) * STEP) for a in TILT + np.radians([30, 90, 150])]
    total = sum(np.cos((places - FIELDS[cell]) @ k) for k in waves)
    return PEAK * np.exp((total - 3) / 0.6)


def spikes(path, cell, seed):
    """The steps at which the cell fires."""
    return np.nonzero(np.random.default_rng([seed, cell]).random(len(path)) < rate(path, cell) / HZ)[0]


def centres(cell, margin=0.0):
    """The middles of the cell's fields inside the box."""
    all_ = np.array([FIELDS[cell] + i * A + j * B for i in range(-6, 7) for j in range(-6, 7)])
    return all_[((all_ > -margin) & (all_ < BOX + margin)).all(1)]


if __name__ == "__main__":
    path = run(600, 0)
    print(f"the rat runs {np.hypot(*np.diff(path, axis=0).T).sum():.0f} m in 10 minutes")
    seen = np.histogram2d(*path.T, bins=10, range=[[0, BOX]] * 2)[0] / HZ
    print(f"time in a square of 15 cm: from {seen.min():.1f} to {seen.max():.1f} s, on average {seen.mean():.1f}")
    for cell in range(3):
        at = path[spikes(path, cell, 0)]
        near = np.hypot(*(at[:, None] - centres(cell, 0.2)[None]).transpose(2, 0, 1)).min(1)
        print(f"cell {cell}: {len(centres(cell))} fields, {len(at)} spikes, {np.mean(near < STEP / 4):.0%} within a quarter of a step")
