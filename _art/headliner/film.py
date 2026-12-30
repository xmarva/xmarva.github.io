"""The film on the about page, in the site's languages and themes.

One cloud of particles becomes a neuron, a network, a free energy landscape and a brain, then settles into the logo
and the name of the blog. The last frame runs into the first one, so it plays in a loop like a GIF.

    uv run --python 3.13 --with manim --with typst python _art/headliner/film.py     # every film, about two minutes

writes assets/video/headliner-<language>-<theme>.mp4 and the first frame of each as a .webp poster. Needs ffmpeg.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # the work is spread over processes, not threads

import subprocess
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from manim import DOWN, LEFT, ORIGIN, RIGHT, UP, Camera, Circle, Dot, Line, Typst, VGroup, config
from PIL import Image
from scipy.ndimage import gaussian_filter

from mind_shapes import Brain, Field, Flat, Landscape, N, Network, Neuron, smoothstep

OUT = Path(__file__).resolve().parents[2] / "assets" / "video"
FPS = 30
config.pixel_width, config.pixel_height = 1280, 720

# The tagline, then a kicker and a question for every act
WORDS = {
    "en": ("a blog on machine learning and the mind", [
        ("Neurons", "How much can one neuron compute?"),
        ("Neural networks", "What does a network learn?"),
        ("Free energy", "Why does a brain predict?"),
        ("Mind", "What would it take to build one?"),
    ]),
    "ru": ("блог о машинном обучении и сознании", [
        ("Нейроны", "На что способен один нейрон?"),
        ("Нейросети", "Чему учится сеть?"),
        ("Свободная энергия", "Зачем мозгу предсказывать?"),
        ("Разум", "Что нужно, чтобы его построить?"),
    ]),
    "es": ("un blog sobre machine learning y la mente", [
        ("Neuronas", "¿De qué es capaz una sola neurona?"),
        ("Redes neuronales", "¿Qué aprende una red?"),
        ("Energía libre", "¿Por qué predice el cerebro?"),
        ("Mente", "¿Qué haría falta para construir una?"),
    ]),
}

# The page's own colours (_sass/_design.scss). Only the paper is a shade darker than the dark page (#111419) and lighter
# than the light one (#fbf9f4): browsers round a video's colours in their own ways, and the page lays the film over its
# background with mix-blend-mode, lighten or darken, which leaves exactly the page's colour around the drawing
THEMES = {
    "dark": dict(paper="#0b0e13", ink="#e7eaf0", muted="#9aa3b2", red="#ff4848", grid=0.18, halo=1.0, core=0.55, gain=1.0, crf=28),
    "light": dict(paper="#fffefa", ink="#1d2430", muted="#5b6575", red="#d63030", grid=0.07, halo=0.3, core=0.0, gain=1.6, crf=31),
}
LOGO_RED, LOGO_CREAM = "#b71c1c", "#f6ecdc"

# When every act starts to form, is complete and dissolves, in seconds
ACTS = [("neuron", 2.0, 3.8, 7.2), ("network", 7.2, 8.8, 12.0), ("landscape", 12.0, 13.6, 16.8), ("brain", 16.8, 18.4, 22.2)]
TITLE_FORMS, TITLE_DONE, LENGTH = 22.2, 24.2, 26.0


def rgb(code):
    return np.array([int(code[i : i + 2], 16) for i in (1, 3, 5)], np.float32)


def text(body, size, color, **style):
    settings = ", ".join(f"{k}: {v}" for k, v in style.items())
    fonts = '#set text(font: ("Inter", "Helvetica Neue", "Arial"))\n'
    return Typst(f"{fonts}#text({settings})[{body}]", font_size=size, color=color)


def logo(radius):
    """assets/img/logo.svg: a radial network of 1 + 8 + 16 units."""

    def ring(count, r, start):
        a = np.radians(start + np.arange(count) * 360 / count)
        return [np.array([np.cos(b), np.sin(b), 0]) * r for b in a]

    inner, outer = ring(8, 89.76, 0), ring(16, 159.12, 11.25)
    s, line = radius / 230, dict(color=LOGO_CREAM)
    marks = VGroup(Circle(201, stroke_width=1300 * s, **line))
    marks.add(*[Line(ORIGIN, p, stroke_width=500 * s, **line) for p in inner])
    for k, p in enumerate(inner):
        marks.add(*[Line(p, outer[(2 * k + j) % 16], stroke_width=320 * s, **line) for j in (-2, -1, 0, 1)])
    for p, r in [(ORIGIN, 29)] + [(p, 14) for p in inner] + [(p, 10) for p in outer]:
        marks.add(Dot(p, radius=r, color=LOGO_CREAM))
    return VGroup(Circle(230, stroke_width=0, fill_color=LOGO_RED, fill_opacity=1), marks).scale(s)


def pixels(mobject):
    """A drawing on a transparent ground: colours already multiplied by the opacity, and the opacity."""
    camera = Camera(background_opacity=0)
    camera.capture_mobjects([mobject])
    drawn = camera.pixel_array.astype(np.float32)
    return drawn[..., :3], drawn[..., 3:] / 255


class Layer:
    """A drawing that is laid over the film with a changing visibility."""

    def __init__(self, mobject):
        color, alpha = pixels(mobject)
        rows, cols = np.nonzero(alpha[..., 0].any(1))[0], np.nonzero(alpha[..., 0].any(0))[0]
        self.box = np.s_[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        self.color, self.alpha = color[self.box], alpha[self.box]

    def over(self, frame, visible):
        if visible > 0:
            frame[self.box] = frame[self.box] * (1 - self.alpha * visible) + self.color * visible


def title(theme, tagline):
    c = THEMES[theme]
    mark = logo(1.45).move_to(UP * 1.05)
    name = text('Models#text(weight: "light")[ of Mind]', 92, c["ink"], weight='"bold"', tracking="-0.02em")
    line = text(tagline, 38, c["muted"]).move_to(DOWN * 2.35)
    return mark, name.move_to(DOWN * 1.35), line


def caption(theme, kicker, question):
    c = THEMES[theme]
    line = text(question, 58, c["ink"], weight='"bold"', tracking="-0.015em").move_to([-6.25, -3.15, 0], aligned_edge=LEFT)
    head = text(kicker.upper(), 29, c["muted"], weight='"medium"', tracking="0.12em")
    head.next_to(line, UP, buff=0.26).align_to(line, LEFT).shift(RIGHT * 0.32)
    return VGroup(Dot([line.get_left()[0] + 0.08, head.get_y(), 0], radius=0.08, color=c["red"]), head, line)


def title_shown(t):
    """1 while the drawn title stands in for the particles, at both ends of the loop."""
    return 1 - smoothstep(1.5, 2.1, t) + smoothstep(TITLE_DONE - 0.35, TITLE_DONE + 0.35, t)


def caption_shown(t, done, leaves):
    return smoothstep(done - 0.6, done, t) * (1 - smoothstep(leaves - 0.1, leaves + 0.35, t))


class Cloud:
    """Moves the particles through the acts and turns them into light, or into ink on paper."""

    def __init__(self):
        mark, name, _ = title("dark", "-")
        marks, disc = (pixels(m)[1][..., 0].astype(float) for m in (VGroup(mark[1], name), mark[0]))
        self.shapes = dict(title=Flat(marks, disc * (1 - marks)), neuron=Neuron(), network=Network(),
                           landscape=Landscape(), brain=Brain())
        self.keys = [("title", 0.0, 0.0, ACTS[0][1]), *ACTS, ("title", TITLE_FORMS, TITLE_DONE, LENGTH)]
        self.pair_up()

        self.W, self.H = config.pixel_width, config.pixel_height
        self.scale = self.H / 1080
        y, x = np.mgrid[0 : self.H, 0 : self.W] / self.scale
        dots = np.hypot((x + 24) % 48 - 24, (y + 12) % 48 - 24) < 1.3
        away = np.hypot((x - 960) / 960, (y - 540) / 540)
        self.grid = (dots * (1 - smoothstep(0.45, 1.05, away))).astype(np.float32)

    def clock(self, k, t):
        """Time inside act k, zero in the middle of its hold."""
        _, _, done, leaves = self.keys[k]
        return t - (done + leaves) / 2

    def pair_up(self):
        """Decide which particle becomes which: neighbours travel together."""
        rng = np.random.default_rng(4)
        gusts = [Field(2.6, 40 + k, 0.5, n=64) for k in range(3)]

        def order(p):
            columns = np.empty(N, int)
            columns[np.argsort(p[:, 0], kind="stable")] = np.arange(N) * 160 // N
            return np.lexsort((p[:, 1], columns))

        self.index, self.delay, self.gust = [np.arange(N)], [None], [None]
        for k in range(1, len(self.keys)):
            moment = self.keys[k][1]
            before = self.shapes[self.keys[k - 1][0]].at(self.clock(k - 1, moment))[0][self.index[-1]]
            after = self.shapes[self.keys[k][0]].at(self.clock(k, moment))[0]
            index = np.empty(N, int)
            index[order(before)] = order(after)
            middle = (before + after[index]) / 2
            self.index.append(index)
            sweep = np.argsort(np.argsort(before[:, 0])) / N
            self.delay.append(0.6 * sweep + 0.4 * rng.random(N))
            self.gust.append(np.stack([g(middle) for g in gusts], axis=1) * [0.7, 0.8, 1.1])

    def particles(self, t):
        k = max(i for i, key in enumerate(self.keys) if t >= key[1])
        name, forms, done, _ = self.keys[k]
        p, ink, red = (c[self.index[k]] for c in self.shapes[name].at(self.clock(k, t)))
        if t < done:
            old = self.shapes[self.keys[k - 1][0]].at(self.clock(k - 1, t))
            q, ink0, red0 = (c[self.index[k - 1]] for c in old)
            e = smoothstep(0, 1, (t - forms) / (done - forms) * 1.7 - 0.7 * self.delay[k])
            air = 4 * e * (1 - e)
            p = q + (p - q) * e[:, None] + self.gust[k] * air[:, None]
            ink = (ink0 + (ink - ink0) * e) * (1 - 0.35 * air)
            red = red0 + (red - red0) * e + 0.11 * air
        return p, ink, red

    def splat(self, x, y, weight):
        col, row = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        fx, fy = x - col, y - row
        ok = (col >= 0) & (col < self.W - 1) & (row >= 0) & (row < self.H - 1) & (weight > 1e-3)
        col, row, fx, fy, weight = col[ok], row[ok], fx[ok], fy[ok], weight[ok]
        light = np.zeros(self.W * self.H)
        corners = ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy))
        for dx, dy, part in corners:
            light += np.bincount((row + dy) * self.W + col + dx, part * weight, minlength=light.size)
        sharp = gaussian_filter(light.reshape(self.H, self.W).astype(np.float32), 0.85 * self.scale)

        small = sharp.reshape(self.H // 4, 4, self.W // 4, 4).mean(axis=(1, 3))
        halo = 0.55 * gaussian_filter(small, 3 * self.scale) + 0.75 * gaussian_filter(small, 11 * self.scale)
        return sharp, np.asarray(Image.fromarray(halo).resize((self.W, self.H), Image.BILINEAR))

    def light(self, t):
        p, ink, red = self.particles(t)
        depth = 11 / (11 - p[:, 2])
        x = self.W / 2 + p[:, 0] * depth * self.H / 8
        y = self.H / 2 - p[:, 1] * depth * self.H / 8
        near = 1.9 * np.clip(depth, 0.5, 1.7) ** 2.2 * self.scale**2 * (1 - 0.8 * title_shown(t)) * 80_000 / N
        return self.splat(x, y, ink * near), self.splat(x, y, red * near)

    def paint(self, light, theme):
        (ink, ink_halo), (red, red_halo) = light
        c = THEMES[theme]
        grey = 1 - np.exp(-c["gain"] * (ink + 0.35 * c["halo"] * ink_halo))
        grey = 1 - (1 - grey) * (1 - c["grid"] * self.grid)
        glow = 1 - np.exp(-(1.15 * red + 1.2 * c["halo"] * red_halo))
        frame = rgb(c["paper"]) + grey[..., None] * (rgb(c["ink"]) - rgb(c["paper"]))
        frame += glow[..., None] * (rgb(c["red"]) - frame)
        if c["core"]:
            frame += (1 - np.exp(-0.22 * red))[..., None] * (255 - frame) * c["core"]  # white-hot centres
        return frame


class Film:
    def __init__(self):
        self.cloud = Cloud()
        self.titles = {(l, th): Layer(VGroup(*title(th, WORDS[l][0]))) for l in WORDS for th in THEMES}
        self.captions = {(l, th): [Layer(caption(th, *w)) for w in WORDS[l][1]] for l in WORDS for th in THEMES}

    def frames(self, t):
        """The frame at the time t of every film, by (language, theme)."""
        light, out = self.cloud.light(t), {}
        for theme in THEMES:
            picture = self.cloud.paint(light, theme)
            for lang in WORDS:
                frame = picture.copy()
                self.titles[lang, theme].over(frame, title_shown(t))
                for layer, (_, _, done, leaves) in zip(self.captions[lang, theme], ACTS):
                    layer.over(frame, caption_shown(t, done, leaves))
                out[lang, theme] = np.clip(frame + 0.5, 0, 255).astype(np.uint8)
        return out


def encoder(path, crf):
    size = f"{config.pixel_width}x{config.pixel_height}"
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size, "-r", str(FPS), "-i", "-"]
    command += ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "slow"]
    command += ["-threads", "1", "-crf", str(crf), "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
    return subprocess.Popen([*command, str(path)], stdin=subprocess.PIPE)


def draw(job):
    """One piece of the timeline, encoded for every language and theme."""
    piece, frames, folder = job
    config.media_dir = folder / f"manim-{piece}"  # a folder of its own for every process
    film = Film()
    encoders = {(l, th): encoder(folder / f"{l}-{th}-{piece}.mp4", THEMES[th]["crf"]) for l in WORDS for th in THEMES}
    for i in frames:
        for (lang, theme), frame in film.frames(i / FPS).items():
            encoders[lang, theme].stdin.write(frame.tobytes())
            if i == 0:
                Image.fromarray(frame).save(OUT / f"headliner-{lang}-{theme}.webp", quality=82, method=6)
    for process in encoders.values():
        process.stdin.close()
        assert process.wait() == 0


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pieces = max(1, os.cpu_count() - 1)
    with tempfile.TemporaryDirectory() as folder, Pool(pieces) as pool:
        folder = Path(folder)
        pool.map(draw, [(k, list(f), folder) for k, f in enumerate(np.array_split(np.arange(round(LENGTH * FPS)), pieces))])
        for name in (f"{lang}-{theme}" for lang in WORDS for theme in THEMES):
            (folder / "list.txt").write_text("".join(f"file '{name}-{k}.mp4'\n" for k in range(pieces)))
            join = ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-i", str(folder / "list.txt"), "-c", "copy"]
            subprocess.run([*join, "-movflags", "+faststart", str(OUT / f"headliner-{name}.mp4")], check=True)
