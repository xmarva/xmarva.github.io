"""The film on grid cells: a rat runs in a box, and one nerve cell of its brain draws a grid of triangles.

    uv run --python 3.13 --with numpy --with pycairo --with pillow --with typst python _art/grid-cells/film.py [folder [seconds …]]

writes grid-cells-<language>-<theme>.mp4 and a .webp poster into the folder; with seconds, only a sheet of those
frames. Needs ffmpeg. Every scene has a sentence or two that say what is going on, so the film explains itself.
"""

import io
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import cairo
import numpy as np
import typst
from PIL import Image

import rat

OUT = Path(__file__).resolve().parents[2] / "assets" / "video"
W, H, FPS = 1080, 1170, 30
X, Y, ROOM = 130, 196, 820  # the box in the picture
SCALE = ROOM / rat.BOX
SEED = 59  # a run where every scene has something to show and the whole floor is visited

WORDS = {
    "ru": dict(
        run="Крыса бегает по комнате.\nМы смотрим на неё сверху.",
        cell="Мы записываем одну клетку её мозга. Когда\nона срабатывает, ставим точку под крысой.",
        few="Точек пока мало,\nи порядка в них не видно.",
        fast="Ускорим запись. За десять минут\nкрыса обежит всю комнату.",
        spots="Точки собрались в пятна.\nМежду пятнами клетка почти молчит.",
        grid="Соединим соседние пятна. Получилась\nсетка из одинаковых треугольников.",
        brain="В самой комнате такой сетки нет.\nЕё строит мозг крысы.",
        more="Рядом в мозге есть другие клетки.\nСетки у них такие же, но сдвинутые.",
        where="Крыса бежит дальше, и срабатывает\nта клетка, чьё пятно под ней.",
        know="Считается, что по сигналам многих таких\nклеток мозг узнаёт, где сейчас крыса.",
        passed="прошло",
        signals="сигналы клетки, последние 4 секунды",
    ),
    "en": dict(
        run="A rat runs around a room.\nWe look at it from above.",
        cell="We record one cell in its brain. When the\ncell fires, we put a dot under the rat.",
        few="There are few dots so far,\nand no order can be seen in them.",
        fast="Let us speed up the recording. In ten\nminutes the rat covers the whole room.",
        spots="The dots have gathered into spots. Between\nthe spots the cell is almost silent.",
        grid="We connect the neighbouring spots\nand get a grid of equal triangles.",
        brain="The room itself has no such grid.\nThe rat’s brain makes it.",
        more="There are other cells nearby in the brain.\nTheir grids are the same, but shifted.",
        where="The rat runs on. The cell that fires\nis the one whose spot the rat is crossing.",
        know="It is thought that many such cells\ntogether tell the brain where the rat is.",
        passed="time",
        signals="the cell’s signals, last 4 seconds",
    ),
    "es": dict(
        run="Una rata corre por una habitación.\nLa vemos desde arriba.",
        cell="Registramos una célula de su cerebro. Cuando\nse activa, ponemos un punto bajo la rata.",
        few="Todavía hay pocos puntos\ny no se ve ningún orden en ellos.",
        fast="Aceleramos el registro. En diez minutos\nla rata recorre toda la habitación.",
        spots="Los puntos han formado manchas. Entre\nuna y otra la célula casi no se activa.",
        grid="Unimos las manchas vecinas y obtenemos\nuna rejilla de triángulos iguales.",
        brain="En la habitación no existe esa rejilla.\nLa construye el cerebro de la rata.",
        more="Cerca, en el cerebro, hay otras células. Sus\nrejillas son iguales, pero están desplazadas.",
        where="La rata sigue corriendo y se activa\nla célula cuya mancha está pisando.",
        know="Se cree que las señales de muchas células\nasí le dicen al cerebro dónde está la rata.",
        passed="tiempo",
        signals="señales de la célula, últimos 4 segundos",
    ),
}
# Seconds of the film at which every scene begins
SCENES = dict(run=0.0, cell=4.0, few=13.0, fast=17.0, spots=26.0, grid=31.0, brain=37.5, more=42.5, where=50.5, know=56.5)
FADE, LENGTH = 62.5, 64.0

# The card is a shade darker than the dark page (#111419) and lighter than the light one (#fbf9f4): the page lays the film
# over itself with mix-blend-mode, lighten or darken, which leaves exactly the page's colour around the box.
# The card, the floor, the wall, the text, the quiet text, the path, the rat, its ears, the grid, the three cells
THEMES = {
    "dark": dict(card="#0b0e13", floor="#1c222c", wall="#424c60", ink="#eef1f6", muted="#9aa3b2", path="#7d8aa3", rat="#d9dde6",
                 ear="#e3a3a8", grid="#ffffff", cells=("#ff5d5d", "#f0b04a", "#4fc9ba")),
    "light": dict(card="#fffefa", floor="#f3eee3", wall="#b9b3a4", ink="#1d2430", muted="#5b6575", path="#8c93a1", rat="#5b6270",
                  ear="#d98f95", grid="#1d2430", cells=("#d63030", "#d98e14", "#0f8c7e")),
}

# The film's clock and the rat's clock. The recording starts when the scene "cell" does
START = 5.0
TEN = START + 600


def smooth(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def seconds():
    """What the rat's clock shows in every frame."""
    t = np.arange(int(LENGTH * FPS)) / FPS
    first = 1.25 * t
    end = START + 1.25 * (SCENES["fast"] - SCENES["cell"])
    fast = smooth(0, 1, np.clip((t - SCENES["fast"] - 0.6) / (SCENES["spots"] - 0.9 - SCENES["fast"]), 0, 1))
    clock = np.where(t < SCENES["fast"], first, end + (TEN - end) * fast)
    return np.where(t < SCENES["where"], clock, TEN + 1.25 * (t - SCENES["where"]))


def rgb(code):
    return np.array([int(code[i : i + 2], 16) for i in (1, 3, 5)], np.float32) / 255


def text(body, size, color, weight=400):
    """Words on a transparent ground, as a cairo picture."""
    lines = "\\ ".join(body.split("\n"))
    page = f'#set page(width: auto, height: auto, margin: 3pt, fill: none)\n#set text(font: "Helvetica Neue", size: {size}pt, weight: {weight}, bottom-edge: "descender", fill: rgb("{color}"))\n'
    png = typst.compile((page + f"#set par(leading: 0.28em)\n#align(center)[{lines}]").encode(), format="png", ppi=72)
    drawn = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA")).astype(np.float32)
    drawn[..., :3] *= drawn[..., 3:] / 255
    data = np.ascontiguousarray(drawn[..., [2, 1, 0, 3]].round().astype(np.uint8))
    return cairo.ImageSurface.create_for_data(data, cairo.FORMAT_ARGB32, data.shape[1], data.shape[0])


class Words:
    """What the film says in one language."""

    def __init__(self, language, c):
        words = WORDS[language]
        self.captions = {k: text(words[k], 43, c["ink"], 500) for k in SCENES}
        self.passed, self.signals = (text(words[k], size, c["muted"]) for k, size in (("passed", 30), ("signals", 26)))
        assert max(p.get_width() for p in self.captions.values()) < W - 40, language
        assert self.signals.get_width() < 520, language

    def over(self, picture, t):
        sheet = cairo.ImageSurface.create_for_data(bytearray(picture), cairo.FORMAT_ARGB32, W, H)
        g = cairo.Context(sheet)

        def put(words, x, y, shown):
            if shown > 0:
                g.set_source_surface(words, round(x), round(y)); g.paint_with_alpha(shown)

        starts = [*SCENES.values(), FADE + 0.6]
        for i, caption in enumerate(self.captions.values()):
            shown = smooth(starts[i], starts[i] + 0.45, t) * (1 - smooth(starts[i + 1] - 0.4, starts[i + 1], t))
            put(caption, (W - caption.get_width()) / 2, 104 - caption.get_height() / 2, shown)
        put(self.passed, X + ROOM - self.passed.get_width() + 2, 1040, single(t))
        put(self.signals, X + 110, 1036, single(t) * (1 - smooth(SCENES["fast"] - 0.2, SCENES["fast"] + 0.5, t)))
        sheet.flush()
        return np.ndarray((H, W, 4), np.uint8, sheet.get_data())[..., 2::-1].tobytes()


def single(t):
    """How well the record of the first cell and the clock are seen."""
    return smooth(SCENES["cell"], SCENES["cell"] + 0.6, t) * (1 - smooth(SCENES["more"] - 0.2, SCENES["more"] + 0.4, t))


class Film:
    def __init__(self, theme):
        self.c = THEMES[theme]
        self.dark = theme == "dark"
        self.path = rat.run(TEN + 20, SEED)
        self.spikes = [rat.spikes(self.path, cell, SEED) for cell in range(3)]
        self.length = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(self.path, axis=0).T))])
        self.clock = seconds()
        self.digits = {d: text(d, 46, self.c["ink"], 500) for d in "0123456789:"}
        self.y, self.x = np.mgrid[0:ROOM, 0:ROOM] + 0.5
        self.last = None, None  # the floor changes only in some scenes, so the last one is kept
        self.seen, self.drawn = 0, [0, 0, 0]  # steps of the path and spikes that are already in the layers
        self.trail = np.zeros((ROOM, ROOM), np.float32)
        self.dots = [np.zeros((ROOM, ROOM), np.float32) for _ in range(3)]

    def spot(self, layer, place, radius, strength):
        """Put a round spot with a soft edge into a layer of the floor."""
        cx, cy = place * SCALE
        box = np.s_[max(int(cy - radius - 2), 0) : int(cy + radius + 3), max(int(cx - radius - 2), 0) : int(cx + radius + 3)]
        cover = np.clip(radius + 0.5 - np.hypot(self.x[box] - cx, self.y[box] - cy), 0, 1) * strength
        layer[box] = 1 - (1 - layer[box]) * (1 - cover)

    def floor(self, t, now):
        """The floor with the path and the dots, up to this moment."""
        stop = min(int(min(now, TEN) * rat.HZ), len(self.path))
        fast = smooth(START + 14, START + 60, now)
        if SCENES["fast"] + 1 < t < SCENES["fast"] + 3:
            self.trail *= 0.93  # the first turns fade, the path of ten minutes covers the floor evenly
        while self.seen < stop:
            self.spot(self.trail, self.path[self.seen], 2.0, 0.6 * (1 - fast) + 0.06 * fast)
            self.seen += 2
        for cell in range(3):
            fired = self.spikes[cell]
            while self.drawn[cell] < len(fired) and fired[self.drawn[cell]] < stop:
                k = fired[self.drawn[cell]]
                if k >= START * rat.HZ:
                    self.spot(self.dots[cell], self.path[k], 6.5, 0.85)
                self.drawn[cell] += 1
        last = smooth(SCENES["where"], SCENES["where"] + 1, t)
        bare = smooth(SCENES["brain"], SCENES["brain"] + 0.8, t) * (1 - smooth(SCENES["more"], SCENES["more"] + 0.8, t))
        second, third = (smooth(SCENES["more"] + s, SCENES["more"] + s + 1.0, t) for s in (1.8, 4.8))
        gone = 1 - smooth(FADE, LENGTH - 0.3, t)
        # the path steps back when the dots make their spots
        path = (0.75 - 0.6 * smooth(SCENES["spots"], SCENES["spots"] + 1.2, t)) * (1 - smooth(SCENES["brain"], SCENES["brain"] + 0.8, t)) * gone
        visible = [shown * (1 - 0.5 * last) * gone for shown in (1.0 - bare, second, third)]
        state = (self.seen, *self.drawn, path, *visible, SCENES["fast"] < t < SCENES["spots"])
        if state == self.last[0]:
            return self.last[1]
        picture = np.broadcast_to(rgb(self.c["floor"]), (ROOM, ROOM, 3)).copy()
        picture += (rgb(self.c["path"]) - picture) * (self.trail * path)[..., None]
        for cell, shown in enumerate(visible):
            if shown > 0:
                picture += (rgb(self.c["cells"][cell]) - picture) * (self.dots[cell] * shown)[..., None]
        self.last = state, (np.clip(picture, 0, 1) * 255 + 0.5).astype(np.uint8)[..., ::-1]
        return self.last[1]

    def at(self, now, back):
        """Where the rat's path was `back` metres ago, and the direction there."""
        i = now * rat.HZ
        here = np.interp(i, np.arange(len(self.length)), self.length) - np.asarray(back, float)
        point = lambda s: np.stack([np.interp(s, self.length, self.path[:, k]) for k in (0, 1)], -1)
        ahead = point(here + 0.02) - point(here - 0.02)
        return point(here) * SCALE, ahead / np.maximum(np.hypot(*ahead.T)[..., None], 1e-6)

    def animal(self, g, now, shown):
        """The rat bends along its own path: a body with a tail, two ears and two eyes."""
        if shown <= 0:
            return
        g.push_group()
        back = np.linspace(0, 0.20, 40)
        spine, way = self.at(now, back)
        side = np.stack([-way[:, 1], way[:, 0]], -1)
        u = back / 0.20
        wide = 0.040 * SCALE * (np.sqrt(np.clip(1 - ((u - 0.62) / 0.40) ** 2, 0, 1)) * (u > 0.62) + (u <= 0.62) * (0.10 + 0.90 * np.sin(np.pi / 2 * u / 0.62) ** 0.85))
        tail, _ = self.at(now, np.linspace(0.19, 0.40, 40))
        g.set_line_cap(cairo.LINE_CAP_ROUND)
        g.set_source_rgb(*rgb(self.c["ear"]))
        for k in range(39):
            g.set_line_width(7.5 - 5.5 * k / 39)
            g.move_to(*tail[k]); g.line_to(*tail[k + 1]); g.stroke()
        for sign in (-1, 1):
            g.arc(*(spine[12] + sign * side[12] * wide[12] * 0.95), 8.5, 0, 7)
            g.set_source_rgb(*rgb(self.c["ear"])); g.fill_preserve()
            g.set_source_rgb(*rgb(self.c["rat"])); g.set_line_width(3); g.stroke()
        outline = np.concatenate([spine + side * wide[:, None], (spine - side * wide[:, None])[::-1]])
        g.move_to(*outline[0])
        for p in outline[1:]:
            g.line_to(*p)
        g.close_path()
        g.set_source_rgb(*rgb(self.c["rat"])); g.fill_preserve()
        g.set_line_width(2.5); g.set_line_join(cairo.LINE_JOIN_ROUND); g.set_source_rgb(*rgb(self.c["floor"])); g.stroke()
        for sign in (-1, 1):
            g.arc(*(spine[6] + sign * side[6] * wide[6] * 0.55), 2.6, 0, 7)
            g.set_source_rgb(*rgb(self.c["floor"])); g.fill()
        g.pop_group_to_source()
        g.paint_with_alpha(shown)

    def flashes(self, g, now, cells, shown):
        """A ring runs from every new dot."""
        for cell in cells:
            fired = self.spikes[cell] / rat.HZ
            for s in fired[(fired > max(now - 0.55, START)) & (fired <= now)]:
                age, place = (now - s) / 0.55, self.path[int(round(s * rat.HZ))] * SCALE
                g.set_source_rgba(*rgb(self.c["cells"][cell]), (1 - age) * 0.8 * shown)
                g.arc(*place, 7 + 26 * age, 0, 7); g.set_line_width(3); g.stroke()
                g.set_source_rgba(*rgb(self.c["cells"][cell]), (1 - age) * shown)
                g.arc(*place, 7.5, 0, 7); g.fill()

    def lines(self, g, t):
        """The sides of the triangles grow from the middle of the box. Then a copy slides to the place of every neighbour."""
        gone = 1 - smooth(FADE, LENGTH - 0.3, t)
        if t < SCENES["grid"] or t > SCENES["where"] + 1:
            return
        turned = smooth(SCENES["more"], SCENES["more"] + 0.8, t)  # the white grid takes the colour of its cell
        dim = 1 - smooth(SCENES["where"], SCENES["where"] + 1, t)  # the last scene has the dots alone, to follow the rat
        quiet = lambda start: 1 - 0.6 * smooth(SCENES["more"] + start, SCENES["more"] + start + 0.6, t)
        for cell, start in ((2, 4.0), (1, 1.0)):
            moved = smooth(SCENES["more"] + start, SCENES["more"] + start + 1.4, t)
            if moved > 0:
                shift = (rat.FIELDS[cell] - rat.FIELDS[0]) * moved
                spots = rat.centres(0, 0.8)
                g.set_source_rgba(*rgb(self.c["cells"][cell]), min(moved * 4, 1) * quiet(start + 1.8) * dim * gone); g.set_line_width(4)
                for i, p in enumerate(spots):
                    for q in spots[:i]:
                        if np.hypot(*(p - q)) < rat.STEP * 1.05:
                            g.move_to(*((p + shift) * SCALE)); g.line_to(*((q + shift) * SCALE))
                g.stroke()
        dim *= 1 - smooth(SCENES["brain"] + 0.5, SCENES["brain"] + 1.2, t) + smooth(SCENES["brain"] + 2.2, SCENES["brain"] + 3.2, t)
        color = rgb(self.c["grid"]) * (1 - turned) + rgb(self.c["cells"][0]) * turned
        spots = rat.centres(0, 0.6)
        middle = spots[np.hypot(*(spots - rat.BOX / 2).T).argmin()]
        far = np.hypot(*(spots - middle).T)
        g.set_line_cap(cairo.LINE_CAP_ROUND)
        for i, p in enumerate(spots):
            for j, q in enumerate(spots):
                if np.hypot(*(p - q)) < rat.STEP * 1.05 and (far[i], i) < (far[j], j):
                    born = SCENES["grid"] + 0.4 + 2.6 * min(far[i], far[j]) / 1.1
                    grown = smooth(born, born + 0.9, t)
                    if grown > 0:
                        g.set_source_rgba(*color, (0.85 + 0.15 * turned) * quiet(2.0) * dim * gone); g.set_line_width(4.5)
                        g.move_to(*(p * SCALE)); g.line_to(*((p + (q - p) * grown) * SCALE)); g.stroke()
        for i, p in enumerate(spots):
            shown = smooth(SCENES["grid"] + 0.2 + 2.6 * far[i] / 1.1, SCENES["grid"] + 0.7 + 2.6 * far[i] / 1.1, t)
            g.set_source_rgba(*color, shown * dim * gone * (1 - turned))
            g.arc(*(p * SCALE), 10 * shown, 0, 7); g.fill()

    def cell(self, g, x, y, size, color, glow):
        """A nerve cell: a body with short branches. It lights up when it fires."""
        for k in range(7):
            a = k * 2 * np.pi / 7 + 0.3
            g.set_source_rgb(*color); g.set_line_width(size * 0.16); g.set_line_cap(cairo.LINE_CAP_ROUND)
            p = np.array([x, y]) + size * 0.95 * np.array([np.cos(a), np.sin(a)])
            g.move_to(x, y); g.line_to(*p); g.stroke()
            for turn in (-0.5, 0.5):
                q = p + size * 0.38 * np.array([np.cos(a + turn), np.sin(a + turn)])
                g.set_line_width(size * 0.10); g.move_to(*p); g.line_to(*q); g.stroke()
        g.arc(x, y, size * (0.46 + 0.10 * glow), 0, 7); g.set_source_rgb(*color); g.fill()
        g.arc(x, y, size * 0.40, 0, 7); g.set_source_rgba(*rgb(self.c["ink" if self.dark else "card"]), 0.9 * glow); g.fill()

    def record(self, g, t, now):
        """Under the box: the cells, the recent spikes of each and the clock."""
        gone = 1 - smooth(FADE, LENGTH - 0.3, t)
        alone = single(t)
        triple = smooth(SCENES["more"] + 0.5, SCENES["more"] + 1.2, t) * gone
        rows = [(0, 1098, 30, 44, alone)] + [(k, 1050 + 41 * k, 15, 30, triple * smooth(SCENES["more"] + s, SCENES["more"] + s + 0.6, t)) for k, s in enumerate((0, 1.0, 4.0))]
        for cell, y, size, tall, shown in rows:
            if shown <= 0:
                continue
            g.push_group()
            color = rgb(self.c["cells"][cell])
            fired = self.spikes[cell] / rat.HZ
            running = t < SCENES["fast"] + 0.6 or t > SCENES["where"]
            recent = fired[(fired > max(now - 0.6, START)) & (fired <= now)] if running else []
            glow = 1 - np.prod([1 - 0.45 * np.exp(-(now - s) / 0.25) for s in recent])
            self.cell(g, X + 45, y, size, color, glow)
            # the last four seconds, the newest on the right; it is of no use while the time is rushing
            line = (1 - smooth(SCENES["fast"] - 0.2, SCENES["fast"] + 0.5, t)) if t < SCENES["more"] else smooth(SCENES["where"], SCENES["where"] + 0.8, t)
            left, right = X + 110, X + 600 if size == 30 else X + ROOM
            if line > 0:
                g.set_source_rgba(*color, 0.45 * line); g.set_line_width(2.5); g.move_to(left, y + tall / 2); g.line_to(right, y + tall / 2); g.stroke()
                begin = START if t < SCENES["more"] else TEN
                for s in fired[(fired > max(now - 4, begin)) & (fired <= now)]:
                    x = right - (now - s) / 4 * (right - left)
                    g.set_source_rgba(*color, line * smooth(left, left + 40, x)); g.set_line_width(4)
                    g.move_to(x, y + tall / 2); g.line_to(x, y - tall / 2); g.stroke()
            g.pop_group_to_source(); g.paint_with_alpha(shown)
        if alone > 0:
            s = int(np.clip(now - START, 0, 600) + 1e-6)
            clock = f"{s // 60}:{s % 60:02d}"
            width = sum(self.digits["0"].get_width() - 6 if d != ":" else 16 for d in clock)
            x = X + ROOM - width
            for d in clock:
                step = self.digits["0"].get_width() - 6 if d != ":" else 16
                g.set_source_surface(self.digits[d], round(x + (step - self.digits[d].get_width()) / 2), 1080); g.paint_with_alpha(alone); x += step

    def frame(self, k):
        t, now = k / FPS, self.clock[k]
        c = self.c
        room = np.empty((ROOM, ROOM, 4), np.uint8)
        room[..., :3] = self.floor(t, now)
        room[..., 3] = 255
        sheet = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        g = cairo.Context(sheet)
        g.set_source_rgb(*rgb(c["card"])); g.paint()
        g.save()
        g.translate(X, Y); g.rectangle(0, 0, ROOM, ROOM); g.clip()
        g.set_source_surface(cairo.ImageSurface.create_for_data(room, cairo.FORMAT_ARGB32, ROOM, ROOM), 0, 0); g.paint()
        self.lines(g, t)
        early = smooth(0, 0.6, t) * (1 - smooth(SCENES["fast"] + 0.4, SCENES["fast"] + 1.2, t))
        late = smooth(SCENES["where"], SCENES["where"] + 0.8, t) * (1 - smooth(FADE, LENGTH - 0.3, t))
        cells = [0] if t < SCENES["more"] else [0, 1, 2]
        self.animal(g, now, max(early, late))
        self.flashes(g, now, cells, max(early, late) if t > SCENES["cell"] else 0)
        g.restore()
        g.rectangle(X - 3, Y - 3, ROOM + 6, ROOM + 6); g.set_source_rgb(*rgb(c["wall"])); g.set_line_width(6); g.stroke()
        self.record(g, t, now)
        sheet.flush()
        return bytes(sheet.get_data())


def films(job):
    """The films of one theme in every language."""
    theme, out = job
    drawing, words = Film(theme), {language: Words(language, THEMES[theme]) for language in WORDS}
    code = ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", "28"]
    colors = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart"]
    raw = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-"]
    names = {language: str(out / f"grid-cells-{language}-{theme}") for language in WORDS}
    pipes = {k: subprocess.Popen(["ffmpeg", "-v", "error", "-y", *raw, *code, *colors, n + ".mp4"], stdin=subprocess.PIPE) for k, n in names.items()}
    for k in range(len(drawing.clock)):
        picture = drawing.frame(k)
        for language, pipe in pipes.items():
            frame = words[language].over(picture, k / FPS)
            pipe.stdin.write(frame)
            if k == int((SCENES["brain"] - 0.6) * FPS):  # the poster is the grid of the first cell
                Image.frombytes("RGB", (W, H), frame).save(names[language] + ".webp", quality=84, method=6)
    for pipe in pipes.values():
        pipe.stdin.close()
        assert pipe.wait() == 0


def sheet(job):
    """Some moments of the film side by side, a row for every language."""
    theme, out, moments = job
    drawing, words = Film(theme), [Words(language, THEMES[theme]) for language in WORDS]
    page = Image.new("RGB", (len(moments) * (W // 2 + 8), len(words) * (H // 2 + 8)), "#777")
    for i, t in enumerate(moments):
        picture = drawing.frame(int(t * FPS))
        for j, one in enumerate(words):
            frame = Image.frombytes("RGB", (W, H), one.over(picture, t))
            page.paste(frame.resize((W // 2, H // 2), Image.LANCZOS), (i * (W // 2 + 8), j * (H // 2 + 8)))
    page.save(out / f"sheet-{theme}.png")


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else OUT)
    out.mkdir(parents=True, exist_ok=True)
    moments = [float(a) for a in sys.argv[2:]]
    with Pool(2) as pool:
        pool.map(sheet if moments else films, [(theme, out, moments) if moments else (theme, out) for theme in THEMES])
