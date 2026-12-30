"""The film in the post on game theory: one defector in a field of cooperators grows into a carpet.

    uv run --python 3.13 --with manim --with scipy python _art/cooperation-carpet/film.py

writes assets/posts/game-theory-ethics/carpet-<theme>.mp4 and a .webp poster next to each. Needs ffmpeg. The film has
numbers and no words, so all the languages share it. The last frame is the first one, for a loop without a seam.

The film starts by itself, so it must not flash (https://www.w3.org/TR/WCAG22/#three-flashes-or-below-threshold). At this
pace less than 1% of the picture changes from light to dark and back more than three times in any second. What flashes
is large squares while the camera backs away, so do not hurry the first thirty generations.
"""

import subprocess
import tempfile
from multiprocessing import Process
from pathlib import Path

import numpy as np
from manim import BOLD, FadeIn, FadeOut, ImageMobject, Scene, Text, ValueTracker, VGroup, linear, smooth, tempconfig
from PIL import Image

from game import carpet, scores

OUT = Path(__file__).resolve().parents[2] / "assets" / "posts" / "game-theory-ethics"
SIZE, FPS = 780, 30  # one and a half times the width in the post
LAST = 60  # the generation the film ends with
NEAR = 3.0  # squares from the centre to the edge at the closest

# The colours of the post's figures: a square that still cooperates, still defects, has just defected, has just come
# back to cooperation; the gap between the squares; the numbers on cooperators, on defectors and on new defectors
THEMES = {
    "dark": ("#17423c", "#c94a60", "#f0b04a", "#6fe0d0", "#1a1f26", "#d5f2ed", "#ffffff", "#1d2430"),
    "light": ("#cfe9e4", "#d23f57", "#f0b04a", "#0f8c7e", "#ffffff", "#1d2430", "#ffffff", "#1d2430"),
}


def rgb(code):
    return np.array([int(code[i : i + 2], 16) for i in (1, 3, 5)], np.float32)


def smoothstep(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def edge(generation):
    """Squares from the centre to the edge of the picture: the camera backs away as the carpet grows.

    It stops at 65, where a square takes exactly six pixels and the grid stays sharp."""
    return (NEAR**6 + (65 / (LAST + 0.5) * (generation + 0.5)) ** 6) ** (1 / 6)


class Carpet(Scene):
    theme = "dark"

    def setup(self):
        self.half = LAST + 8
        self.boards = carpet(LAST, self.half)
        self.colors = np.stack([rgb(c) for c in THEMES[self.theme]])
        self.generation, self.edge, self.reset = ValueTracker(LAST), ValueTracker(edge(LAST)), ValueTracker(0)
        self.follow = False

    def kinds(self, k):
        """What every square does in the generation k: 0 still cooperates, 1 still defects, 2 and 3 have just changed."""
        now, before = self.boards[k], self.boards[max(k - 1, 0)]
        return np.where(now, np.where(before, 0, 3), np.where(before, 2, 1))

    def paint(self):
        generation, reset = self.generation.get_value(), self.reset.get_value()
        edge_now = edge(generation) if self.follow else self.edge.get_value()
        k = min(int(generation + 1e-6), LAST)
        old, new = self.kinds(k), self.kinds(min(k + 1, LAST))
        e = smoothstep(0, 0.6, generation - k)
        colors = self.colors[old] * (1 - e) + self.colors[new] * e
        # a changing square shrinks a little, but only at first: at full speed that would double the flashing
        turned = (self.boards[k] != self.boards[min(k + 1, LAST)]) * np.sin(np.pi * e) * (generation < 3)
        if reset:
            colors += (self.colors[self.kinds(0)] - colors) * reset

        x = ((np.arange(SIZE) + 0.5) / SIZE * 2 - 1) * edge_now
        square = np.rint(x).astype(int)
        inside, square = np.abs(x - square), square + self.half
        size = 0.44 - 0.09 * turned[np.ix_(square, square)]
        corner = 0.14
        qx, qy = inside[None, :] - size + corner, inside[:, None] - size + corner
        distance = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - corner
        cover = np.clip(0.5 - distance * SIZE / (2 * edge_now), 0, 1)[..., None]
        picture = self.colors[4] + (colors[np.ix_(square, square)] - self.colors[4]) * cover
        return np.dstack([np.clip(picture + 0.5, 0, 255), np.full((SIZE, SIZE), 255)]).astype(np.uint8)

    def points(self, k):
        """The points of the 5 x 5 squares in the middle, in the generation k."""
        board, kinds, unit, labels = self.boards[k], self.kinds(k), 4 / self.edge.get_value(), VGroup()
        points = scores(board, mode="nearest")
        for row in range(-2, 3):
            for col in range(-2, 3):
                at = self.half + row, self.half + col
                color = THEMES[self.theme][{0: 5, 1: 6, 2: 7}[kinds[at]]]
                label = Text(str(points[at]), font="Helvetica Neue", weight=BOLD, font_size=38, color=color)
                labels.add(label.move_to([col * unit, -row * unit, 0]))
        return labels

    def grow(self, until, run_time, rate_func=linear):
        self.play(self.generation.animate.set_value(until), run_time=run_time, rate_func=rate_func)

    def construct(self):
        picture = ImageMobject(self.paint())
        picture.height = 8
        picture.add_updater(lambda p: setattr(p, "pixel_array", self.paint()))
        self.add(picture)

        self.wait(1)
        self.play(self.reset.animate.set_value(1), run_time=1)
        self.generation.set_value(0)
        self.reset.set_value(0)
        self.play(self.edge.animate.set_value(edge(0)), run_time=1.8, rate_func=smooth)

        for k, pause in ((0, 1.9), (1, 1.6)):
            self.edge.set_value(edge(k))
            points = self.points(k)
            self.play(FadeIn(points), run_time=0.4)
            self.wait(pause)
            self.play(FadeOut(points), run_time=0.3)
            if k == 0:
                self.grow(1, 0.7)

        # from here on the camera follows the carpet; the generations go faster when the squares have become small
        self.follow = True
        k = np.arange(LAST - 1)
        steps = np.maximum(np.interp(k, [20, 32], [0.45, 0.2]), 0.75 * 0.86**k)
        times = np.concatenate([[0], np.cumsum(steps)]) / steps.sum()
        self.grow(LAST, steps.sum(), lambda a: (np.interp(a, times, np.arange(1, LAST + 1)) - 1) / (LAST - 1))
        picture.update()
        self.wait(1)


def film(theme):
    with tempfile.TemporaryDirectory() as folder:
        settings = dict(pixel_width=SIZE, pixel_height=SIZE, frame_width=8, frame_height=8, frame_rate=FPS, media_dir=folder)
        with tempconfig(settings | dict(output_file="carpet", verbosity="ERROR", progress_bar="none")):
            scene = type("Film", (Carpet,), {"theme": theme})()
            scene.setup()
            Image.fromarray(scene.paint()[..., :3]).save(OUT / f"carpet-{theme}.webp", quality=82, method=6)
            scene.render()
            made = str(scene.renderer.file_writer.movie_file_path)
        name = str(OUT / f"carpet-{theme}")
        ffmpeg = ["ffmpeg", "-v", "error", "-y", "-i", made]
        colors = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
        code = ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", "30"]
        subprocess.run([*ffmpeg, *code, *colors, "-movflags", "+faststart", name + ".mp4"], check=True)


if __name__ == "__main__":
    films = [Process(target=film, args=(theme,)) for theme in THEMES]
    for process in films:
        process.start()
    for process in films:
        process.join()
    assert not any(process.exitcode for process in films)
