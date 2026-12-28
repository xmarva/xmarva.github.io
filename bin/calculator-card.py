"""Draw the link-preview pictures of /tools/kv-cache-calculator/ in the style of the course cards (bin/course-card.py):
the title on the left, and on the right three graphics cards filled with a model's packed weights and with its cache,
conversation by conversation. The sizes are the real ones, from _data/kv_models.json.

    uv run --with pillow --with pyyaml python bin/calculator-card.py --fonts <folder with IBM Plex>
"""

import argparse
import importlib.util
import json
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("course_card", ROOT / "bin" / "course-card.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

GREY = "#8A95A5"
# model, graphics card, its bytes, conversations of 8,192 tokens
ROWS = [("Qwen3 8B", "RTX 3060", 12288, 3), ("Gemma 4 31B", "RTX 4090", 24564, 2), ("Llama 3.3 70B", "H100", 81559, 7)]


def one_conversation(model, tokens=8192, size=2):
    kinds = model["spec"]["kinds"]
    total = 0
    for k in model["spec"]["order"]:
        kind = kinds[int(k, 36)]
        total += (kind.get("per", 0) * tokens + kind.get("near", 0) * min(tokens, kind.get("span", tokens))) * size + kind.get("fixed", 0)
    return total


def draw_card(folder, words, out):
    canvas = Image.new("RGB", (base.W, base.H), base.BG)
    draw = ImageDraw.Draw(canvas)
    for x in range(14, base.W, 28):
        for y in range(14, base.H, 28):
            draw.ellipse((x - 1.8, y - 1.8, x + 1.8, y + 1.8), fill=base.DOT)
    mono, sans, bold = base.font(folder, "Mono-Medium", 30), base.font(folder, "Sans-Regular", 46), base.font(folder, "Sans-SemiBold", 100)
    small = base.font(folder, "Sans-Regular", 36)
    x0 = 130
    draw.rounded_rectangle((x0, 150, x0 + draw.textlength(words["tab"], font=mono) + 88, 214), 14, fill="#1E1F23", outline=base.LINE, width=3)
    draw.ellipse((x0 + 28, 172, x0 + 48, 192), fill=base.RED)
    draw.text((x0 + 64, 182), words["tab"], font=mono, fill="#C9CCD3", anchor="lm")
    y = 300
    for row in base.wrap(draw, words["title"], bold, 960):
        draw.text((x0, y), row, font=bold, fill=base.INK)
        y += 118
    y += 34
    for row in base.wrap(draw, words["line"], sans, 860):
        draw.text((x0, y), row, font=sans, fill=base.MUTED)
        y += 62
    draw.rectangle((x0, base.H - 150, x0 + 56, base.H - 144), fill=base.RED)
    draw.text((x0, base.H - 116), words["address"], font=base.font(folder, "Mono-Regular", 32), fill=base.FAINT)

    models = {m["name"]: m for m in json.loads((ROOT / "_data" / "kv_models.json").read_text())["models"]}
    left, right, high = 1240, 2270, 150
    for i, (name, card, mib, chats) in enumerate(ROWS):
        top = 262 + i * 268
        size = mib * 1048576
        scale = (right - left) / size
        weights = models[name]["params"] * 4.9 / 8
        one = one_conversation(models[name])
        assert weights + chats * one <= 0.9 * size, name
        draw.text((left, top - 20), name, font=small, fill=base.INK, anchor="ls")
        draw.text((right, top - 20), card, font=small, fill=base.MUTED, anchor="rs")
        draw.rectangle((left, top, right, top + high), fill="#1E1F23")
        x = left + weights * scale
        draw.rectangle((left, top, x, top + high), fill=GREY)
        n = 0
        while weights + (n + 1) * one <= 0.9 * size:
            a, b = x + n * one * scale, x + (n + 1) * one * scale
            if n < chats:
                draw.rectangle((a + 5, top, b, top + high), fill=base.RED)
            else:
                draw.line((b, top, b, top + high), fill=base.LINE, width=2)
            n += 1
        draw.rectangle((left, top, right, top + high), outline=base.LINE, width=3)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, optimize=True)
    print(out.relative_to(ROOT), f"{out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fonts", type=Path, default=base.FONTS)
    fonts = parser.parse_args().fonts
    folder = ROOT / "assets" / "img" / "tools"
    draw_card(fonts, {"tab": "calculator", "title": "Will the model fit on your GPU?", "line": "Memory for the weights and the KV cache of any model from Hugging Face",
                      "address": "modelsofmind.com/tools/kv-cache-calculator"}, folder / "kv-cache-calculator.png")
    draw_card(fonts, {"tab": "калькулятор", "title": "Войдёт ли модель в вашу видеокарту?", "line": "Память под веса и KV-кэш любой модели с Hugging Face",
                      "address": "modelsofmind.com/ru/tools/kv-cache-calculator"}, folder / "kv-cache-calculator-ru.png")
    draw_card(fonts, {"tab": "calculadora", "title": "¿Cabe el modelo en su GPU?", "line": "Memoria para los pesos y la caché KV de cualquier modelo de Hugging Face",
                      "address": "modelsofmind.com/es/tools/kv-cache-calculator"}, folder / "kv-cache-calculator-es.png")
