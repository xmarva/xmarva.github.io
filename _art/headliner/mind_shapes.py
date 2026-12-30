"""The shapes one cloud of particles takes in film.py.

Every shape answers at(t) with view-space points and two brightness channels,
ink (grey-white) and red (the signal). t is in seconds, 0 in the middle of its hold.
"""

import numpy as np
from scipy.ndimage import map_coordinates

N = 160_000


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def turn(x=0.0, y=0.0, z=0.0):
    """Rotation matrix: about y first, then x, then z."""
    (cx, cy, cz), (sx, sy, sz) = np.cos([x, y, z]), np.sin([x, y, z])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ rx @ ry


class Field:
    """Random 3D field whose bumps and folds have one typical size."""

    def __init__(self, size, seed, sharpness=0.22, n=128, extent=8.0):
        k = np.fft.fftfreq(n) * n
        radius = np.sqrt(sum(a**2 for a in np.meshgrid(k, k, k, indexing="ij")))
        band = np.exp(-(((radius * size / extent - 1) / sharpness) ** 2))
        noise = np.random.default_rng(seed).standard_normal((n, n, n))
        values = np.fft.ifftn(np.fft.fftn(noise) * band).real
        self.values, self.scale = values / values.std(), n / extent

    def __call__(self, p):
        return map_coordinates(self.values, p.T * self.scale, order=1, mode="grid-wrap")


def pick(rng, weights, n):
    return rng.choice(len(weights), n, p=weights / weights.sum())


class Neuron:
    """A pyramidal cell lying on its side: signals run from the dendrites to the axon."""

    def __init__(self, seed=5):
        rng = self.rng = np.random.default_rng(seed)
        self.parts = []  # start, end, radius, distance to the soma, pulse offset, basal?
        soma = np.array([2.3, 0, 0])

        trunk = self.grow(soma, [-1, 0.03, 0], 4.3, 0.10, 0, 0.0, wander=0.05, taper=0.55)
        for i in np.linspace(5, len(trunk) - 6, 11).astype(int):
            p, d, s = trunk[i]
            side = unit(rng.normal(size=3) * [0.25, 1, 1])
            self.grow(p, unit(side - 0.45 * np.array([1, 0, 0])), rng.uniform(0.5, 0.95), 0.032, s,
                      rng.uniform(0, 3), depth=1, spread=0.55)
        p, d, s = trunk[-1]
        for _ in range(4):
            self.grow(p, unit(d + rng.normal(0, 0.55, 3)), 0.62, 0.042, s, rng.uniform(0, 3), depth=3, spread=0.5)
        for k in range(8):
            a = 2 * np.pi * k / 8 + rng.uniform(-0.25, 0.25)
            d = unit(np.array([rng.uniform(0.1, 0.8), np.cos(a), np.sin(a)]))
            self.grow(soma + 0.2 * d, d, 0.62, 0.05, 0.2, rng.uniform(0, 3), depth=3, spread=0.5, basal=1)
        axon = self.grow(soma + [0.25, 0, 0], [1, -0.12, 0.1], 3.4, 0.028, -0.2, 0.0, wander=0.09, taper=0.9, sign=-1)
        p, d, s = axon[-1]
        for _ in range(3):
            self.grow(p, unit(d + rng.normal(0, 0.6, 3)), 0.4, 0.02, s, 0.0, depth=2, spread=0.6, sign=-1)

        a, b, r, s, off, basal = (np.array(c) for c in zip(*self.parts))
        n_soma = 9000
        i = pick(rng, np.linalg.norm(b - a, axis=1) * (r + 0.022), N - n_soma)
        along = rng.random((len(i), 1))
        tube = a[i] * (1 - along) + b[i] * along + unit(rng.normal(size=(len(i), 3))) * r[i, None]
        ball = unit(rng.normal(size=(n_soma, 3))) * rng.random((n_soma, 1)) ** 0.2
        cone = np.interp(ball[:, 0], [-1, 1], [0.35, 1.0])[:, None]
        body = soma + ball * [0.5, 0.34, 0.34] * np.where([[False, True, True]], cone, 1)
        self.p = np.vstack([tube, body]) * 0.88
        self.s = np.concatenate([s[i], np.zeros(n_soma)])
        self.off = np.concatenate([off[i], np.zeros(n_soma)])
        self.basal = np.concatenate([basal[i], np.zeros(n_soma)])
        self.base = np.concatenate([np.full(len(i), 0.62), np.full(n_soma, 0.5)])

    def grow(self, p, d, length, radius, s, off, depth=0, spread=0.5, wander=0.16, taper=0.6, sign=1, basal=0):
        step, path = 0.09, []
        n = max(3, int(length / step))
        p, d = np.array(p, float), unit(np.array(d, float))
        for k in range(n):
            d = unit(d + self.rng.normal(0, wander, 3))
            q = p + d * step
            r = radius * (1 - (1 - taper) * k / n)
            self.parts.append((p, q, r, s, off, basal))
            path.append((q, d, s))
            p, s = q, s + sign * step
        if depth:
            for _ in range(2):
                self.grow(p, unit(d + self.rng.normal(0, spread, 3)), length * self.rng.uniform(0.7, 1.05),
                          radius * 0.7, s, off, depth - 1, spread, wander, taper, sign, basal)
        return path

    def at(self, t):
        gap = np.mod(self.s + self.off + 2.6 * t, 3.0)
        # A sharp front with a short tail behind it
        pulse = np.exp(-((gap / 0.24) ** 2)) + np.exp(-(((gap - 3.0) / 0.10) ** 2))
        view = turn(x=0.5 + 0.3 * t, y=0.0) @ np.eye(3)
        tilt = turn(y=-0.16 + 0.03 * t, z=-0.10)
        p = self.p @ view.T @ tilt.T + [-0.25, 0.6, 0]
        return p, self.base * (1 - 0.35 * self.basal), 0.10 * self.basal + 1.5 * pulse


class Network:
    """Layers of units joined by weights, with activity sweeping through."""

    LAYERS = [(-4.6, 3), (-2.3, 5), (0.0, 6), (2.3, 5), (4.6, 3)]

    def __init__(self, seed=11):
        rng = np.random.default_rng(seed)
        layers = []
        for x, k in self.LAYERS:
            g = (np.arange(k) - (k - 1) / 2) * 0.82
            layers.append(np.array([(x, y, z) for y in g for z in g]))
        nodes = np.vstack(layers)

        a, b, weight = [], [], []
        for left, right in zip(layers, layers[1:]):
            for p in left:
                for j in rng.choice(len(right), min(len(right), 7), replace=False):
                    a.append(p), b.append(right[j]), weight.append(rng.random() ** 2.5)
        a, b, weight = np.array(a), np.array(b), np.array(weight)

        n_nodes = 48_000
        i = rng.integers(0, len(nodes), n_nodes)
        ball = nodes[i] + unit(rng.normal(size=(n_nodes, 3))) * 0.105 * rng.random((n_nodes, 1)) ** 0.25
        j = pick(rng, 0.12 + weight, N - n_nodes)
        along = rng.random((len(j), 1))
        wire = a[j] * (1 - along) + b[j] * along + rng.normal(0, 0.006, (len(j), 3))

        self.p = np.vstack([ball, wire])
        self.x = np.concatenate([nodes[i, 0], wire[:, 0]])
        self.base = np.concatenate([np.full(n_nodes, 0.55), 0.14 + 0.32 * weight[j]])
        fires = rng.random(len(nodes)) < 0.55
        self.gain = np.concatenate([1.7 * fires[i], 2.4 * (weight[j] > 0.35)])

    def at(self, t):
        gap = np.mod(self.x - 3.4 * t + 2.6, 5.2) - 2.6
        pulse = np.exp(-((gap / 0.34) ** 2)) * self.gain
        p = self.p @ turn(x=0.30, y=-0.62 + 0.16 * t).T + [0, 0.70, 0]
        return p, self.base * np.exp(-0.5 * pulse), pulse


class Landscape:
    """Free energy as terrain: every guess about the world slides to a minimum."""

    HILLS = [(-1.7, 1.7, 0.5, 1.5), (-1.0, -2.3, -1.0, 1.1), (1.05, -0.4, 1.1, 1.0), (0.9, -4.0, 1.6, 1.4),
             (0.8, 4.0, -1.8, 1.5), (-0.55, 4.3, 1.9, 0.9), (0.6, 0.4, -2.6, 1.2)]

    def energy(self, x, z):
        h = 0.018 * x**2 + 0.035 * z**2
        for height, cx, cz, width in self.HILLS:
            h = h + height * np.exp(-((x - cx) ** 2 + (z - cz) ** 2) / width)
        return h

    def __init__(self, seed=3):
        rng = np.random.default_rng(seed)
        n_paths, steps = 90, 260
        angle, away = rng.uniform(0, 2 * np.pi, n_paths), 0.74 * np.sqrt(rng.random(n_paths))
        x, z = 6.4 * away * np.cos(angle), 4.4 * away * np.sin(angle)
        trail, e = [], 1e-3
        for _ in range(steps):
            trail.append((x, self.energy(x, z), z))
            gx = (self.energy(x + e, z) - self.energy(x - e, z)) / (2 * e)
            gz = (self.energy(x, z + e) - self.energy(x, z - e)) / (2 * e)
            x, z = x - 0.05 * gx, z - 0.05 * gz
        trail = np.array(trail).transpose(2, 0, 1)  # path, step, xyz

        n_flow = 36_000
        path = rng.integers(0, n_paths, n_flow)
        when = rng.random(n_flow) ** 1.3 * (steps - 2)
        k, f = when.astype(int), (when % 1)[:, None]
        flow = trail[path, k] * (1 - f) + trail[path, k + 1] * f + [0, 0.035, 0]

        x, z = rng.uniform(-6.4, 6.4, 12 * N), rng.uniform(-4.4, 4.4, 12 * N)
        h = self.energy(x, z)
        level = np.abs(np.mod(h / 0.17, 1) - 0.5) * 2  # 1 on a contour line
        rim = 1 - smoothstep(0.72, 1.0, np.sqrt((x / 6.4) ** 2 + (z / 4.4) ** 2))
        keep = rng.random(len(x)) < rim * (0.07 + 0.93 * smoothstep(0.80, 0.93, level))
        x, h, z = (c[keep][: N - n_flow] for c in (x, h, z))

        self.p = np.vstack([np.stack([x, h, z], axis=1), flow])
        self.is_flow = np.arange(N) >= N - n_flow
        self.when = np.concatenate([np.zeros(N - n_flow), when / steps])
        self.off = np.concatenate([np.zeros(N - n_flow), rng.random(n_paths)[path]])
        self.base = np.where(self.is_flow, 0.0, 0.42 + 0.16 * np.clip(self.p[:, 1], -1, 1.5))

    def at(self, t):
        gap = np.mod(self.when - self.off - 0.42 * t + 0.5, 1) - 0.5
        red = self.is_flow * (0.20 + 2.6 * np.exp(-((gap / 0.045) ** 2)))
        p = self.p @ turn(x=0.62, y=0.35 + 0.10 * t).T + [0.1, 0.85, 0]
        return p, self.base, red


class Brain:
    """Cortex, cerebellum and brainstem, with patches of activity as in fMRI."""

    def __init__(self, seed=8):
        rng = np.random.default_rng(seed)
        folds, warp = Field(0.70, seed, 0.16), Field(1.8, seed + 1)
        parts = []  # centre, radii, share of particles, kind
        for side in (1, -1):
            parts.append(((0, 0.30, 0.74 * side), (2.75, 1.75, 1.26), 1.0, "cortex"))
            parts.append(((0.50, -0.62, 1.22 * side), (1.62, 0.66, 0.74), 0.30, "cortex"))
            parts.append(((-1.75, -0.98, 0.55 * side), (1.00, 0.62, 0.95), 0.22, "cerebellum"))
        parts.append(((-0.85, -1.65, 0), (0.33, 1.10, 0.33), 0.05, "stem"))

        p_all, n_all, tone_all = [], [], []
        share = np.array([part[2] for part in parts])
        counts = (share / share.sum() * N * 4).astype(int)
        for index, ((centre, radii, _, kind), count) in enumerate(zip(parts, counts)):
            centre, radii = np.array(centre), np.array(radii)
            d = unit(rng.normal(size=(count, 3)))
            normal, p = unit(d / radii), centre + d * radii
            if kind == "cortex":
                f = folds(p + 0.16 * warp(p)[:, None])
                gyrus = smoothstep(0.05, 0.62, np.abs(f))  # thin dark furrows between wide folds
                p = p + normal * 0.10 * (gyrus - 0.6)[:, None]
                tone = 0.05 + 0.95 * gyrus
            elif kind == "cerebellum":
                f = np.sin(30 * p[:, 1] + 6 * p[:, 0] + 1.2 * warp(p))
                tone = 0.12 + 0.60 * smoothstep(-0.3, 0.6, f)
            else:
                tone = np.full(count, 0.45) * smoothstep(-2.75, -1.9, p[:, 1])
            for other, (c, r, _, _) in enumerate(parts):
                if other != index:  # drop what is buried, darken the clefts between lobes
                    depth = (((p - np.array(c)) / np.array(r)) ** 2).sum(axis=1)
                    tone = tone * smoothstep(0.93, 1.22, depth)
            keep = rng.random(count) < tone + 0.02
            p_all.append(p[keep]), n_all.append(normal[keep]), tone_all.append(tone[keep])
        p, normal, tone = np.vstack(p_all), np.vstack(n_all), np.concatenate(tone_all)
        keep = rng.choice(len(p), N, replace=len(p) < N)
        p, self.normal, self.tone = p[keep], normal[keep], 0.35 + 0.65 * tone[keep]
        self.maps = [Field(2.1, seed + 2 + k, 0.4)(p) for k in range(2)]

        # A flatter underside, a narrower front, the back of the head a little lower
        belly = (p[:, 0] > -0.4) & (p[:, 1] < -0.55) & (p[:, 1] > -1.4)
        p[belly, 1] = -0.55 + 0.72 * (p[belly, 1] + 0.55)
        p[:, 2] *= 1 - 0.13 * smoothstep(0, 2.7, p[:, 0])
        p[:, 1] -= 0.10 * smoothstep(-1.0, -2.8, p[:, 0])
        self.p = p * 1.18

    def at(self, t):
        view = turn(x=0.20, y=0.10 + 0.21 * t)
        p, n = self.p @ view.T, self.normal @ view.T

        # Hide what lies behind the nearest surface: a coarse depth buffer
        cell = ((p[:, 1] + 5) / 0.075).astype(int) * 200 + ((p[:, 0] + 5) / 0.075).astype(int)
        front = np.full(200 * 200, -9.0)
        np.maximum.at(front, cell, np.where(n[:, 2] > 0, p[:, 2], -9.0))
        seen = smoothstep(-0.55, -0.25, p[:, 2] - front[cell]) * smoothstep(-0.02, 0.25, n[:, 2])

        light = np.clip(n @ unit(np.array([-0.40, 0.75, 0.55])), 0, 1)
        rim = (1 - np.clip(n[:, 2], 0, 1)) ** 3
        ink = seen * self.tone * (0.24 + 0.85 * light + 0.35 * rim)
        a = 1.25 * t
        active = smoothstep(1.0, 1.9, self.maps[0] * np.cos(a) + self.maps[1] * np.sin(a))
        return p + [0.1, 0.62, 0], 1.25 * ink * (1 - 0.7 * active), 1.7 * seen * active * self.tone


class Flat:
    """Particles spread over the opaque parts of two masks: ink and red."""

    def __init__(self, ink, red, frame_height=8.0, seed=2):
        rng = np.random.default_rng(seed)
        h, w = ink.shape
        i = pick(rng, (ink * 1.0 + red * 0.55).ravel(), N)
        row, col = np.divmod(i, w)
        scale = frame_height / h
        x = (col + rng.random(N) - w / 2) * scale
        y = (h / 2 - row - rng.random(N)) * scale
        self.p = np.stack([x, y, 0 * x], axis=1)
        is_red = red.ravel()[i] > ink.ravel()[i]
        self.ink, self.red = 0.75 * ~is_red, 0.75 * is_red

    def at(self, t):
        return self.p, self.ink, self.red
