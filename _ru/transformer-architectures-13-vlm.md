---
layout: post
lang: ru
permalink: /ru/blog/2026/transformer-architectures-13-vlm/
title: "Языковые модели учатся видеть, от LLaVA до Qwen2-VL"
date: 2026-11-13 05:00:00
description: "Чтобы языковая модель увидела фотографию, картинку превращают в сотни и тысячи токенов. Чем их больше, тем дороже ответ. Сколько нужно, чтобы прочесть чек?"
tags: [transformer-architectures, vision-language-models, llava, qwen2-vl, multimodal, ocr, document-ai, computer-vision]
categories: machine-learning
thumbnail: /assets/posts/arch/13/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/13/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Архитектуры трансформеров от BERT до диффузии</strong> · урок 13 из 15 · <a href="/teaching/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-13-vision-language">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a13_vlm.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">код на GitHub</a></p>

Сфотографируйте чек, спросите чат-бота, сколько вы потратили, и он, скорее всего, назовёт верную сумму. Но отвечает вам языковая модель, а их обучают на тексте. Значит, что-то превращает фотографию в вид, с которым языковая модель умеет работать. Об этом «что-то» и весь урок.

До 2023 года сильные модели зрения и языка (vision-language models, VLM) стоили дорого. В языковую модель добавляли новые слои и обучали их на десятках миллионов веб-страниц и сотнях миллионов картинок.

В апреле 2023 года в статье из Висконсинского университета и Microsoft описали способ, который по силам и университетской лаборатории. Берём готовый зрительный энкодер, берём готовую языковую модель, а между ними ставим маленькую сеть. Она превращает признаки картинки в векторы, которые языковая модель принимает так, будто это слова<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Liu, H., Li, C., Wu, Q., &amp; Lee, Y. J. (2023). Visual instruction tuning. NeurIPS 2023.">1</a>]</sup>. Модель назвали LLaVA, и большинство открытых VLM с тех пор делают так же, с небольшими поправками.

Поправки в основном касаются одного числа, сколько токенов отдать картинке. Уходят на неё сотни и тысячи, и каждый требует столько же вычислений и памяти, сколько токен текста. Один чек со всеми подробностями может занять больше токенов, чем всё это вступление.

<aside class="tldr" markdown="1">
<p class="tldr-label">Коротко</p>

Модель зрения и языка превращает картинку в векторы, которые языковая модель читает как токены. Чем больше токенов, тем лучше она разбирает мелкий шрифт и тем дороже ответ. Если токены нужно сократить, уменьшайте картинку: примерно при сотне токенов Qwen2-VL верно читает 74 % уменьшенных чеков. А когда лишние токены выбрасывают внутри модели, только 23 %.

<div class="stats">
<div class="stat"><span class="stat-value">576</span><span class="stat-label">токенов на картинку в LLaVA-1.5, какого бы размера она ни была</span></div>
<div class="stat"><span class="stat-value">8721</span><span class="stat-label">токен тратит LLaVA-OneVision на одну фотографию чека самого частого размера</span></div>
<div class="stat"><span class="stat-value">28×28</span><span class="stat-label">пикселей картинки приходится на один токен в Qwen2-VL</span></div>
</div>
</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/ru/hero-light.png" width="760" alt="Картинка превращается в токены, и языковая модель получает их вперемежку со словами. Фотография проходит через зрительный энкодер и становится сеткой векторов. Маленький проектор переводит каждый вектор в тот размер, с каким работает языковая модель. В промпте эти токены изображения встают на место заглушки, между токенами текста, и модель отвечает словами" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/ru/hero-dark.png" width="760" alt="Картинка превращается в токены, и языковая модель получает их вперемежку со словами. Фотография проходит через зрительный энкодер и становится сеткой векторов. Маленький проектор переводит каждый вектор в тот размер, с каким работает языковая модель. В промпте эти токены изображения встают на место заглушки, между токенами текста, и модель отвечает словами" loading="lazy">

**Что мы сделаем**

1. Возьмём 95 настоящих чеков из набора CORD и нарисуем 100 столбчатых диаграмм, на которых знаем каждое число.
2. Проведём один чек через LLaVA-OneVision, от нарезки на плитки до вставки в промпт. Каждый шаг напишем сами и проверим, что оценки всех слов словаря (*логиты*) получаются те же, что у самой модели.
3. Сравним токены изображения с эмбеддингами слов и посмотрим, во что они превращаются от слоя к слою.
4. Узнаем, сколько токенов тратят шесть моделей на картинки четырёх размеров и что остаётся от чека, если тратить всегда одинаково.
5. Воспроизведём две идеи Qwen2-VL: картинка сохраняет свою форму, а позиции отсчитываются в трёх измерениях.
6. Дадим Qwen2-VL прочесть чеки и диаграммы, от 64 до 2048 токенов на картинку.
7. Выбросим часть токенов изображения прямо внутри модели, как делает FastV, и узнаем, что лучше: проредить большую картинку или просто дать маленькую.

**Что понадобится**: видеокарта. В Kaggle её включают в меню *Settings → Accelerator → GPU*, а в Colab в меню *Runtime → Change runtime type → T4 GPU*. Ноутбук скачает LLaVA-OneVision 0.5B (1,8 ГБ), Qwen2-VL 2B (4,4 ГБ) и тестовую часть CORD (234 МБ).

## Подготовка
{: id="setup"}

Маленький пакет `tfs` рисует графики и подсвечивает токены. Ещё он определяет, где запущен ноутбук: в Kaggle, в Colab или у вас на компьютере. Всё, чему учит урок, написано в самом ноутбуке.

```python
import importlib.util
import subprocess
import sys

TFS = "git+https://github.com/mlsamurai/transformers-from-scratch@main"
if importlib.util.find_spec("tfs") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", TFS])

from tfs import env
from tfs.viz import table, token_chips, use_course_style

env.quiet()  # no progress bars or environment warnings in the outputs
SEED = 42
env.seed_everything(SEED)
COLORS = use_course_style()
WORK_DIR = env.work_dir()
```

```python
import io
import json
import math
import random
import re
import time
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from IPython.display import display
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from transformers import AutoProcessor, DynamicCache
from transformers import (
    LlavaOnevisionForConditionalGeneration,
    Qwen2VLForConditionalGeneration,
)

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# images teal, text amber, the language model rose, the projector violet, as in the figures
heat = LinearSegmentedColormap.from_list("heat", ["#FFFFFF", COLORS["enc"]])
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Настоящие чеки и нарисованные диаграммы
{: id="1-receipts-and-charts"}

*Прочесть* текст на фотографии труднее, чем сказать, что на ней изображено. Чтение мы и проверим, на картинках двух видов. Первые настоящие: в [CORD](https://huggingface.co/datasets/naver-clova-ix/cord-v2) около тысячи чеков, сфотографированных в индонезийских магазинах и ресторанах. Набор выпустила компания Naver Clova, и каждое слово в нём обведено рамкой и размечено<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Park, S., Shin, S., Lee, B., et al. (2019). CORD: a consolidated receipt dataset for post-OCR parsing. Document Intelligence Workshop at NeurIPS 2019. Data: naver-clova-ix/cord-v2, CC BY 4.0.">2</a>]</sup>.

В тестовой части 100 чеков, и у 95 из них размечена итоговая сумма. Лицензия у набора [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), так что чеки можно показать прямо здесь.

Бумага мятая, шрифт мелкий, снимали под углом. Размеры тоже какие угодно, от миниатюры в телефоне до четырёх тысяч пикселей в высоту. Вопрос всегда один, сколько нужно заплатить, а ответ — число, и проверить его можно точно.

```python
CORD = hf_hub_download(
    "naver-clova-ix/cord-v2",
    "data/test-00000-of-00001-9c204eb3f4e11791.parquet",
    repo_type="dataset",
)
receipts = []
for index, row in pd.read_parquet(CORD).iterrows():
    truth = json.loads(row["ground_truth"])
    total = (truth["gt_parse"].get("total") or {}).get("total_price")
    if isinstance(total, list):
        total = total[0]
    if not total:
        continue  # five receipts have no labelled total
    words = [w["text"] for line in truth["valid_line"] for w in line["words"]]
    image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
    labelled = truth["meta"]["image_size"]  # the boxes are in these pixels
    sx, sy = image.width / labelled["width"], image.height / labelled["height"]
    corners = [  # every corner of every word on the line with the total
        (w["quad"][f"x{k}"] * sx, w["quad"][f"y{k}"] * sy)
        for line in truth["valid_line"]
        if line["category"] == "total.total_price"
        for w in line["words"]
        for k in range(1, 5)
    ]
    box = None
    if corners:
        xs, ys = zip(*corners)
        box = (min(xs), min(ys), max(xs), max(ys))
    receipts.append(dict(id=index, image=image, total=total, words=words, box=box))
if SMOKE:
    receipts = receipts[:6]
sizes = [r["image"].size for r in receipts]
print(len(receipts), "receipts with a total")
print("width from", min(w for w, h in sizes), "to", max(w for w, h in sizes), "pixels")
print("height from", min(h for w, h in sizes), "to", max(h for w, h in sizes), "pixels")
common, how_many = Counter(sizes).most_common(1)[0]
typical = next(r for r in receipts if r["image"].size == common)  # our running example
print(f"the most common size: {common[0]}×{common[1]}, {how_many} receipts")
```

<pre class="tfs-printed" markdown="0"><code>95 receipts with a total
width from 228 to 3024 pixels
height from 336 to 4096 pixels
the most common size: 864×1296, 39 receipts</code></pre>

А диаграммы мы нарисуем сами. В каждой от пяти до десяти столбцов, над каждым мелким шрифтом подписано его значение, и спрашивать будем об одном из них. Все ответы нам известны, диаграмм можно наделать сколько угодно, и ни одной из них не было в обучающих данных моделей.

```python
CITIES = [
    "Lisbon",
    "Oslo",
    "Quito",
    "Hanoi",
    "Accra",
    "Lima",
    "Tbilisi",
    "Bergen",
    "Porto",
    "Kyoto",
    "Cusco",
    "Dakar",
]


def make_chart(seed):
    rng = random.Random(seed)
    labels = rng.sample(CITIES, rng.randint(5, 10))
    values = [rng.randint(12, 980) for _ in labels]
    with plt.style.context("default"):  # an ordinary chart, not the course's style
        fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
        bars = ax.bar(labels, values, color="#4c72b0")
        for bar, value in zip(bars, values):
            x = bar.get_x() + bar.get_width() / 2
            ax.text(
                x,
                value,
                str(value),
                ha="center",
                va="bottom",
                fontsize=rng.choice([7, 8, 9, 10]),
            )
        ax.set_title(f"Visitors per day, thousands (sample {seed})", fontsize=11)
        ax.tick_params(axis="x", labelsize=8, rotation=30)
        fig.tight_layout()
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png")
        plt.close(fig)
    target = rng.randrange(len(labels))
    image = Image.open(buffer).convert("RGB")
    return dict(image=image, label=labels[target], value=str(values[target]))


charts = [make_chart(seed) for seed in range(6 if SMOKE else 100)]
print(len(charts), "charts of", charts[0]["image"].size, "pixels")
```

<pre class="tfs-printed" markdown="0"><code>100 charts of (800, 500) pixels</code></pre>

```python
fig, axes = plt.subplots(
    1, 4, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1, 1, 2]}
)
for ax, rec in zip(axes[:3], receipts[:3]):
    ax.imshow(rec["image"])
    ax.set_title(f"total {rec['total']}", fontsize=10)
    ax.axis("off")
axes[3].imshow(charts[0]["image"])
axes[3].set_title(
    f"the value for {charts[0]['label']}: {charts[0]['value']}", fontsize=10
)
axes[3].axis("off")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/13/ru/output-01.png" alt="На трёх чеках и диаграмме модели предстоит найти нужное число. Итоговые суммы на чеках 60.000, 91000 и 28,000, а на столбчатой диаграмме с восемью городами спрашивают о значении для Dakar, и оно равно 300" loading="lazy">

*Чеки: CORD (Naver Clova), CC BY 4.0. Диаграмма нарисована в этом ноутбуке.*

## 2. Три способа показать языковой модели картинку
{: id="2-three-ways-to-give-a-language-model-an-image"}

В любой модели зрения и языка есть зрительный энкодер и есть языковая модель. Вопрос в том, как их соединить, и отвечали на него по-разному.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/ru/designs-light.png" width="760" alt="Зрительный энкодер соединяют с языковой моделью тремя способами. При перекрёстном внимании, как в Flamingo и Llama 3.2 Vision, к признакам картинки обращаются добавочные слои внутри языковой модели. В ресэмплере, как в BLIP-2 и первой Qwen-VL, данные о картинке собирает постоянный набор выученных запросов, и токенов всегда 32 или 256. С проектором, как в LLaVA и большинстве моделей после неё, токеном последовательности становится каждый вектор патча" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/ru/designs-dark.png" width="760" alt="Зрительный энкодер соединяют с языковой моделью тремя способами. При перекрёстном внимании, как в Flamingo и Llama 3.2 Vision, к признакам картинки обращаются добавочные слои внутри языковой модели. В ресэмплере, как в BLIP-2 и первой Qwen-VL, данные о картинке собирает постоянный набор выученных запросов, и токенов всегда 32 или 256. С проектором, как в LLaVA и большинстве моделей после неё, токеном последовательности становится каждый вектор патча" loading="lazy">

**Перекрёстное внимание.** Для Flamingo в DeepMind заморозили языковую модель на 70 млрд параметров, а между её блоками вставили новые слои. Через них модель обращается к признакам картинки, как в трансформере для перевода декодер обращается к энкодеру<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Alayrac, J.-B., Donahue, J., Luc, P., et al. (2022). Flamingo: a visual language model for few-shot learning. NeurIPS 2022.">3</a>]</sup>.

Токенов на картинку здесь не уходит вообще. Зато у каждого нового слоя свои веса, и обучать их приходится на огромной смеси веб-страниц и пар из картинки и текста. Так устроена и Llama 3.2 Vision от Meta<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Llama Team, AI @ Meta (2024). The Llama 3 herd of models. arXiv.">4</a>]</sup>.

**Ресэмплер (resampler).** В BLIP-2 от Salesforce заморозили и энкодер, и языковую модель, а между ними поставили маленький трансформер, Q-Former. В нём 32 выученных вектора-запроса. Через внимание они собирают данные о картинке, и получается 32 токена для языковой модели<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Li, J., Li, D., Savarese, S., &amp; Hoi, S. (2023). BLIP-2: bootstrapping language-image pre-training with frozen image encoders and large language models. ICML 2023.">5</a>]</sup>.

В первой Qwen-VL то же самое делал один слой перекрёстного внимания с 256 запросами<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Bai, J., Bai, S., Yang, S., et al. (2023). Qwen-VL: a versatile vision-language model for understanding, localization, text reading, and beyond. arXiv.">6</a>]</sup>. Токенов на картинку уходит немного и всегда одинаково, но и подробностей после такого сжатия остаётся мало.

**Проектор.** В LLaVA поступили проще всего. Энкодер выдаёт по вектору на каждый патч, квадратный кусочек картинки. Линейное отображение переводит этот вектор в размер, с которым работает языковая модель, и его ставят в последовательность как обычный токен<sup class="cite">[<a href="#ref-1" id="cite-7" data-ref="1" aria-label="Источник 1: Liu, H., Li, C., Wu, Q., &amp; Lee, Y. J. (2023). Visual instruction tuning. NeurIPS 2023.">1</a>]</sup>.

Идея не новая. Энкодер изображений под замороженную языковую модель обучили ещё создатели Frozen<sup class="cite">[<a href="#ref-7" id="cite-8" data-ref="7" aria-label="Источник 7: Tsimpoukelli, M., Menick, J., Cabi, S., Eslami, S. M. A., Vinyals, O., &amp; Hill, F. (2021). Multimodal few-shot learning with frozen language models. NeurIPS 2021.">7</a>]</sup>, а Мерулло с коллегами показали, что для связи с ней хватает одного линейного отображения<sup class="cite">[<a href="#ref-8" id="cite-9" data-ref="8" aria-label="Источник 8: Merullo, J., Castricato, L., Eickhoff, C., &amp; Pavlick, E. (2022). Linearly mapping from image to text space. ICLR 2023.">8</a>]</sup>. В LLaVA зато нашли, на чём это отображение учить.

Сначала обучали один проектор, на 595 тысячах картинок с подписями, чтобы языковая модель могла принимать его векторы вместо слов. Потом проектор и языковую модель вместе учили отвечать на вопросы, на 158 тысячах бесед о фотографиях. Беседы сочинила GPT-4. Причём самих снимков ей не дали, только подписи и рамки вокруг предметов<sup class="cite">[<a href="#ref-9" id="cite-10" data-ref="9" aria-label="Источник 9: Datasets of the LLaVA line: LLaVA-Pretrain, LLaVA-Instruct-150K, LLaVA-OneVision-Data. PixMo: allenai/pixmo-cap, ODC-BY 1.0.">9</a>]</sup>.

Через полгода вышла LLaVA-1.5. Линейное отображение в ней заменили двухслойным MLP, картинки взяли крупнее, а к беседам добавили задачи из академических наборов. Всё обучение заняло около суток на одной машине с восемью A100<sup class="cite">[<a href="#ref-10" id="cite-11" data-ref="10" aria-label="Источник 10: Liu, H., Li, C., Li, Y., &amp; Lee, Y. J. (2024). Improved baselines with visual instruction tuning. CVPR 2024.">10</a>]</sup>. И этого хватило, чтобы догнать или обойти модели, которые учились на куда большем объёме данных. С тех пор большинство открытых моделей берёт проектор.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Проектор дёшево обучить, потому что самое трудное уже сделано до него. Энкодер умеет описать картинку вектором, языковая модель умеет писать текст. Проектору остаётся перевести векторы первого в такие, с которыми работает вторая.
</div>

Дальше модели с проектором различаются тем, что делать с большой картинкой. В семействе LLaVA её режут на плитки того размера, на котором обучали энкодер. А в семействе Qwen переделали сам энкодер, чтобы он принимал картинки любой формы.

## 3. Путь чека через LLaVA-OneVision
{: id="3-a-receipt-through-llava-onevision-step-by-step"}

LLaVA-OneVision вышла в августе 2024 года<sup class="cite">[<a href="#ref-11" id="cite-12" data-ref="11" aria-label="Источник 11: Li, B., Zhang, Y., Guo, D., et al. (2024). LLaVA-OneVision: easy visual task transfer. arXiv.">11</a>]</sup>. В самой маленькой её версии стоит энкодер SigLIP So400m, того же семейства, что модель из урока 12, только крупнее. Двухслойный проектор соединяет его с языковой моделью Qwen2 на 0,5 млрд параметров, а всего параметров около 0,9 млрд. Проведём через неё один чек и каждый шаг напишем сами.

```python
OV = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"
ov_processor = AutoProcessor.from_pretrained(OV)
ov = LlavaOnevisionForConditionalGeneration.from_pretrained(OV, dtype=torch.float32)
ov = ov.to(device).eval()
ov_config = ov.config
vision_config, text_config = ov_config.vision_config, ov_config.text_config
side, patch = vision_config.image_size, vision_config.patch_size
grid = side // patch
print(
    "vision encoder:",
    vision_config.num_hidden_layers,
    "blocks of",
    vision_config.hidden_size,
)
print(
    f"one tile: {side}×{side} pixels in {grid}×{grid} = {grid * grid} patches of {patch}"
)
print(
    "language model:",
    text_config.num_hidden_layers,
    "blocks of",
    text_config.hidden_size,
)
print("candidate grids of tiles:", len(ov_config.image_grid_pinpoints))

rec = receipts[0]
question = (
    "What is the total amount to pay on this receipt? Answer with the number only."
)
conversation = [
    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}
]
ov_prompt = ov_processor.apply_chat_template(conversation, add_generation_prompt=True)
print("the receipt:", rec["image"].size, "pixels, total", rec["total"])
```

<pre class="tfs-printed" markdown="0"><code>vision encoder: 26 blocks of 1152
one tile: 384×384 pixels in 27×27 = 729 patches of 14
language model: 24 blocks of 896
candidate grids of tiles: 36
the receipt: (432, 648) pixels, total 60.000</code></pre>

**Шаг 1. Сетка плиток.** SigLIP обучали на квадратах со стороной 384 пикселя. А чек высокий, узкий и порой во много раз больше такого квадрата.

В семействе LLaVA, начиная с LLaVA-NeXT, для этого есть приём *AnyRes*. Заранее составлен список сеток из плиток (tiles) по 384 пикселя, у нашей модели их 36. Картинку подгоняют под размер сетки и смотрят, сколько пикселей потеряется. Берут ту сетку, где потери меньше всего, а среди равных ту, где меньше места уйдёт на дополнение (padding)<sup class="cite">[<a href="#ref-12" id="cite-13" data-ref="12" aria-label="Источник 12: Liu, H., Li, C., Li, Y., et al. (2024). LLaVA-NeXT: improved reasoning, OCR, and world knowledge. Blog post.">12</a>]</sup>.

```python
def best_grid(height, width, pinpoints):
    best, best_kept, best_waste = None, 0, float("inf")
    for h, w in pinpoints:
        scale = min(w / width, h / height)
        kept = min(int(width * scale) * int(height * scale), width * height)
        waste = w * h - kept
        if kept > best_kept or (kept == best_kept and waste < best_waste):
            best, best_kept, best_waste = (h, w), kept, waste
    return best


best = best_grid(
    rec["image"].height, rec["image"].width, ov_config.image_grid_pinpoints
)
rows, cols = best[0] // side, best[1] // side
print(f"chosen canvas: {best[1]}×{best[0]} pixels, {cols} tiles wide and {rows} high")

ov_inputs = ov_processor(images=rec["image"], text=ov_prompt, return_tensors="pt").to(
    device
)
print(
    "pixel_values:",
    tuple(ov_inputs["pixel_values"].shape),
    "(image, tiles, channels, height, width)",
)
print("tiles: 1 thumbnail of the whole receipt +", rows * cols, "pieces of the grid")
```

<pre class="tfs-printed" markdown="0"><code>chosen canvas: 768×768 pixels, 2 tiles wide and 2 high
pixel_values: (1, 5, 3, 384, 384) (image, tiles, channels, height, width)
tiles: 1 thumbnail of the whole receipt + 4 pieces of the grid</code></pre>

Процессором здесь называется код, который готовит вход для модели. Плиток он сделал на одну больше, чем есть в сетке. Первой идёт миниатюра, то есть весь чек, сжатый в один квадрат со стороной 384 пикселя, чтобы у модели был и его общий вид.

```python
tiles = ov_inputs["pixel_values"][0][: 1 + rows * cols].float().cpu()
tiles = (tiles * 0.5 + 0.5).clamp(0, 1)  # undo the normalisation to (x - 0.5) / 0.5
fig = plt.figure(figsize=(1.6 * (rows + cols) + 0.4, 1.6 * rows + 0.5))
layout = fig.add_gridspec(rows, rows + cols, wspace=0.05, hspace=0.05)
ax = fig.add_subplot(layout[:, :rows])
ax.imshow(tiles[0].permute(1, 2, 0))
ax.set_title("thumbnail", fontsize=10)
ax.axis("off")
for k in range(rows * cols):
    r, c = divmod(k, cols)
    ax = fig.add_subplot(layout[r, rows + c])
    ax.imshow(tiles[1 + k].permute(1, 2, 0))
    ax.axis("off")
fig.suptitle(
    f"what SigLIP sees: a thumbnail and {rows * cols} tiles of {side} px", fontsize=11
)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/13/ru/output-02.png" alt="Один чек превратился для SigLIP в пять картинок. Слева миниатюра всего чека, справа четыре плитки по 384 пикселя, на которые его разрезала сетка два на два. Чёрные полосы по бокам плиток пришлось добавить, чтобы заполнить сетку" loading="lazy">

**Шаг 2. Энкодер.** Каждая плитка проходит через SigLIP отдельно от других, как в уроке 12, и превращается в сетку векторов, по одному на патч. LLaVA-OneVision берёт выход последнего блока целиком. Выбрасывать из него нечего, ведь токена класса у SigLIP нет.

Последний блок здесь 26-й, хотя в SigLIP So400m их 27. Двадцать седьмой в коде LLaVA удалён, потому что его признаки приспособлены к контрастивной функции потерь из урока 12 больше, чем к описанию патчей. Примерно так же LLaVA-1.5 брала у CLIP предпоследний слой.

```python
with torch.no_grad():
    hidden = ov.model.vision_tower(
        ov_inputs["pixel_values"][0][: 1 + rows * cols], output_hidden_states=True
    )
    features = hidden.hidden_states[ov_config.vision_feature_layer]
print("encoder output:", tuple(features.shape), "(tiles, patches, width)")
```

<pre class="tfs-printed" markdown="0"><code>encoder output: (5, 729, 1152) (tiles, patches, width)</code></pre>

**Шаг 3. Проектор.** Это два линейных слоя с GELU между ними. Они переводят каждый вектор патча из ширины SigLIP, 1152 чисел, в ширину языковой модели, 896.

```python
projector = ov.model.multi_modal_projector
with torch.no_grad():
    projected = F.linear(
        F.gelu(F.linear(features, projector.linear_1.weight, projector.linear_1.bias)),
        projector.linear_2.weight,
        projector.linear_2.bias,
    )
    reference = projector(features)
print("projected:", tuple(projected.shape), "(tiles, patches, the LLM's width)")
print(
    "largest difference from the model's projector:",
    (projected - reference).abs().max().item(),
)
```

<pre class="tfs-printed" markdown="0"><code>projected: (5, 729, 896) (tiles, patches, the LLM&#x27;s width)
largest difference from the model&#x27;s projector: 0.0</code></pre>

**Шаг 4. Одна карта, без дополнения и с переводом строки в каждом ряду.** Плитки сетки складываем обратно бок о бок, и получается одна карта из векторов патчей. Дальше обрабатываем её точно так же, как это делали при обучении модели.

Сначала отрезаем ряды или столбцы, где нет ничего, кроме дополнения. Если векторов в карте и после этого заметно больше, чем дали бы девять плиток, её сжимают билинейной интерполяцией. Это и значит `anyres_max_9` в конфигурации.

И последнее: в конец каждого ряда дописывают выученный вектор, *перевод строки* (newline). Языковая модель получает сплошную последовательность, и только по нему можно понять, где кончился один ряд картинки и начался следующий.

```python
H, W = rec["image"].height, rec["image"].width
with torch.no_grad():
    thumbnail, pieces = projected[0], projected[1:]
    mapped = pieces.view(rows, cols, grid, grid, -1).permute(4, 0, 2, 1, 3)
    mapped = mapped.flatten(1, 2).flatten(2, 3)  # (width, rows * grid, cols * grid)
    print("joined map:", tuple(mapped.shape[1:]), "patch positions")
    mh, mw = mapped.shape[1:]
    if W / H > mw / mh:  # the receipt is wider than the canvas: padding above and below
        pad = (mh - int(round(H * mw / W, 7))) // 2
        mapped = mapped[:, pad : mh - pad, :]
    else:  # taller: padding left and right
        pad = (mw - int(round(W * mh / H, 7))) // 2
        mapped = mapped[:, :, pad : mw - pad]
    print("without the padding:", tuple(mapped.shape[1:]))
    ratio = math.sqrt(mapped.shape[1] * mapped.shape[2] / (9 * grid * grid))
    if ratio > 1.1:
        size = [int(mapped.shape[1] // ratio), int(mapped.shape[2] // ratio)]
        mapped = F.interpolate(mapped[None], size, mode="bilinear")[0]
        print("shrunk to nine tiles' worth:", tuple(mapped.shape[1:]))
    newline = ov.model.image_newline[:, None, None].expand(
        mapped.shape[0], mapped.shape[1], 1
    )
    mapped = torch.cat([mapped, newline], dim=-1)
    image_tokens = torch.cat([thumbnail, mapped.flatten(1, 2).T], dim=0)
print(
    "image tokens:",
    image_tokens.shape[0],
    "=",
    grid * grid,
    "thumbnail +",
    mapped.shape[1],
    "rows ×",
    mapped.shape[2],
    "(with the newline)",
)
```

<pre class="tfs-printed" markdown="0"><code>joined map: (54, 54) patch positions
without the padding: (54, 36)
image tokens: 2727 = 729 thumbnail + 54 rows × 37 (with the newline)</code></pre>

Наш чек небольшой, сжимать карту не понадобилось. На рисунке те же шаги для картинки побольше:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/ru/anyres-light.png" width="760" alt="LLaVA-OneVision режет картинку на плитки и собирает их признаки в одну карту. Изображение 768 на 1024 пикселя вписано в сетку из 2 плиток в ширину и 3 в высоту, рядом миниатюра. Каждая плитка даёт 27 на 27 векторов. От общей карты отрезают дополнение, слишком большую сжимают до девяти плиток, и в конце каждого ряда ставят перевод строки. Всего 4744 токена: 729 за миниатюру и 73 ряда по 55, где 54 вектора картинки и один перевод строки" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/ru/anyres-dark.png" width="760" alt="LLaVA-OneVision режет картинку на плитки и собирает их признаки в одну карту. Изображение 768 на 1024 пикселя вписано в сетку из 2 плиток в ширину и 3 в высоту, рядом миниатюра. Каждая плитка даёт 27 на 27 векторов. От общей карты отрезают дополнение, слишком большую сжимают до девяти плиток, и в конце каждого ряда ставят перевод строки. Всего 4744 токена: 729 за миниатюру и 73 ряда по 55, где 54 вектора картинки и один перевод строки" loading="lazy">

**Шаг 5. Вставка в промпт.** Процессор уже написал в промпте по токену-заглушке на каждый токен изображения. Проверим, что заглушек ровно столько же, сколько токенов получилось у нас.

Токены промпта, как обычно, превращаются в эмбеддинги. На место заглушек ставим наши векторы картинки и отдаём всё вместе языковой модели. Если мы нигде не ошиблись, логиты будут те же, что у самой LLaVA-OneVision.

```python
ids = ov_inputs["input_ids"]
image_token = getattr(ov_config, "image_token_id", None) or ov_config.image_token_index
print(
    "placeholders in the prompt:",
    int((ids == image_token).sum()),
    "| our image tokens:",
    image_tokens.shape[0],
)
print("text tokens around them:", int((ids != image_token).sum()))
with torch.no_grad():
    embedded = ov.get_input_embeddings()(ids).clone()
    embedded[ids == image_token] = image_tokens.to(embedded.dtype)
    out = ov.model.language_model(
        inputs_embeds=embedded, attention_mask=ov_inputs["attention_mask"]
    )
    ours = ov.lm_head(out.last_hidden_state)
    theirs = ov(**ov_inputs).logits
print(
    "largest difference from LLaVA-OneVision's logits:",
    (ours - theirs).abs().max().item(),
)
with torch.no_grad():
    generated = ov.generate(**ov_inputs, max_new_tokens=20, do_sample=False)
print(
    "answer:",
    ov_processor.decode(generated[0, ids.shape[1] :], skip_special_tokens=True),
)
print("truth: ", rec["total"])
```

<pre class="tfs-printed" markdown="0"><code>placeholders in the prompt: 2727 | our image tokens: 2727
text tokens around them: 25
largest difference from LLaVA-OneVision&#x27;s logits: 0.0
answer: 60.00
truth:  60.000</code></pre>

Разница с логитами модели равна нулю. То есть токены изображения мы собрали точно такие же, какие она делает сама, и ничего другого между энкодером и языковой моделью нет.

А вот ответ неверный. На чеке написано *60.000*, и в Индонезии это шестьдесят тысяч рупий: точкой там отделяют тысячи. Модель ответила *60.00*. Цифры она прочла, но записала их как цену с центами, видимо, потому что в обучающих текстах чаще встречались такие. И чек подешевел в тысячу раз.

<p class="takeaway" markdown="1">Картинка заняла здесь 2727 токенов, а текст всего 25.</p>

## 4. Похожи ли токены изображения на слова
{: id="4-what-an-image-token-looks-like-to-the-language-model"}

Проектор обучали выдавать такие векторы, которыми языковая модель сумеет воспользоваться. Может, он просто переводит картинку во что-то вроде слов? Тогда патч, на котором напечатано *TOTAL* («итого»), должен оказаться рядом с эмбеддингом слова «total».

Это можно проверить. Входные эмбеддинги языковой модели собраны в таблицу из 152 тысяч векторов, по одному на каждый токен словаря. С ними и сравним токены изображения.

```python
with torch.no_grad():
    vocab = ov.get_input_embeddings().weight.float()
    text_ids = ids[0][ids[0] != image_token]
    words_in_prompt = vocab[text_ids]
    vocab_unit = F.normalize(vocab, dim=-1)
    image_nearest = (
        (F.normalize(image_tokens.float(), dim=-1) @ vocab_unit.T).max(-1).values
    )
    text_nearest = (
        (F.normalize(words_in_prompt, dim=-1) @ vocab_unit.T)
        .topk(2, dim=-1)
        .values[:, 1]
    )
rows_space = [
    {
        "vectors": "image tokens",
        "average length": image_tokens.float().norm(dim=-1).mean().item(),
        "cosine with the nearest vocabulary token": image_nearest.mean().item(),
    },
    {
        "vectors": "the prompt's word tokens",
        "average length": words_in_prompt.norm(dim=-1).mean().item(),
        "cosine with the nearest vocabulary token": text_nearest.mean().item(),
    },
]
table(pd.DataFrame(rows_space), digits=2)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">vectors</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">average length</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">cosine with the nearest vocabulary token</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">image tokens</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31.34</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the prompt&#x27;s word tokens</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.46</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.69</td></tr></tbody></table></div>

Нет, на слова они не похожи. Вектор токена изображения примерно в семьдесят раз длиннее эмбеддинга слова, и даже ближайшее из 152 тысяч слов от него далеко: косинус между ними всего 0,17. А у слова из промпта с его ближайшим соседом 0,69.

Токены изображения занимают отдельную область пространства, далеко от начала координат. Примерно так же, двумя отдельными облаками, лежали картинки и подписи в уроке 12, где мы говорили о разрыве между модальностями (modality gap).

И так не только у нашей модели. Сара Шветтман с коллегами проверили проектор, который передавал картинки в GPT-J, и слова, ближайшие к векторам картинок, оказались не осмысленнее ближайших к случайным векторам<sup class="cite">[<a href="#ref-13" id="cite-14" data-ref="13" aria-label="Источник 13: Schwettmann, S., Chowdhury, N., Klein, S., Bau, D., &amp; Torralba, A. (2023). Multimodal neurons in pretrained text-only transformers. ICCV 2023 Workshops.">13</a>]</sup>. То же разделение нашли и внутри нескольких других мультимодальных моделей<sup class="cite">[<a href="#ref-14" id="cite-15" data-ref="14" aria-label="Источник 14: Shukor, M., &amp; Cord, M. (2024). Implicit multimodal alignment: on the generalization of frozen LLMs to multimodal inputs. NeurIPS 2024.">14</a>]</sup>.

И всё-таки языковая модель эти токены как-то использует. Что с ними происходит от слоя к слою, покажет *логит-линза* (logit lens). Берём скрытое состояние на любом слое и пропускаем его через последнюю нормализацию и выходную голову, словно слой был последним. Получается слово, которое модель предсказала бы на этом месте<sup class="cite">[<a href="#ref-15" id="cite-16" data-ref="15" aria-label="Источник 15: nostalgebraist (2020). Interpreting GPT: the logit lens. LessWrong.">15</a>]</sup>.

Нео с коллегами проверили так LLaVA, и в поздних слоях на местах картинки линза выдавала названия предметов<sup class="cite">[<a href="#ref-16" id="cite-17" data-ref="16" aria-label="Источник 16: Neo, C., Ong, L., Torr, P., Geva, M., Krueger, D., &amp; Barez, F. (2024). Towards interpreting visual information processing in vision-language models. arXiv.">16</a>]</sup>. А выдаст ли она на токенах чека слова, которые на нём напечатаны?

Возьмём десять чеков и посчитаем слой за слоем, у какой доли токенов изображения линза показывает одно из слов этого самого чека. Берём слова от трёх букв, а что на чеке напечатано, мы знаем из CORD. Случайный уровень — это доля таких слов во всём словаре.

Чтобы последовательности поместились в память T4, чеки уменьшим: ни одна сторона не должна быть длиннее 864 пикселей.

```python
ov = ov.half()  # long sequences of hidden states: half precision is plenty for a lens
vocab_text = [
    ov_processor.tokenizer.decode([t]).strip().lower()
    for t in range(len(ov_processor.tokenizer))
]
lens_rows = []
for rec_lens in receipts[: 2 if SMOKE else 10]:
    small = rec_lens["image"].copy()
    small.thumbnail((864, 864))  # keeps the shape, fits both sides in 864 pixels
    inputs = ov_processor(images=small, text=ov_prompt, return_tensors="pt").to(device)
    inputs["pixel_values"] = inputs["pixel_values"].half()
    words = {w.lower().strip(".,:;()") for w in rec_lens["words"]}
    words = {
        w
        for w in words
        if len(w) >= 3 and not w.replace(".", "").replace(",", "").isdigit()
    }
    chance = sum(1 for v in vocab_text if len(v) >= 3 and v in words) / len(vocab_text)
    with torch.no_grad():
        out = ov.model(**inputs, output_hidden_states=True)
        states = (*out.hidden_states[:-1], out.last_hidden_state)  # the last one normed
        where = (inputs["input_ids"][0] == image_token).nonzero().flatten()
        for layer, state in enumerate(states):
            x = state[0, where]
            if (
                layer < len(states) - 1
            ):  # the lens: the final norm, then the output head
                x = ov.model.language_model.norm(x)
            top = [  # in chunks: 152 thousand logits per token add up
                t for c in x.split(1024) for t in ov.lm_head(c).argmax(-1).tolist()
            ]
            found = [
                vocab_text[t]
                for t in top
                if t < len(vocab_text) and vocab_text[t] in words
            ]
            lens_rows.append(
                dict(
                    receipt=rec_lens["id"],
                    layer=layer,
                    share=len(found) / len(top),
                    chance=chance,
                    found=sorted(set(found)),
                )
            )
    del out, states
    torch.cuda.empty_cache()
lens = pd.DataFrame(lens_rows)
by_layer = lens.groupby("layer")[["share", "chance"]].mean().reset_index()

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(
    by_layer["layer"],
    100 * by_layer["share"],
    color=COLORS["enc"],
    marker="o",
    ms=3,
    label="image tokens whose lens word is on the receipt",
)
ax.plot(
    by_layer["layer"],
    100 * by_layer["chance"],
    color=COLORS["muted"],
    ls="--",
    label="chance",
)
ax.set_xlabel("layer of the language model (0: the input)")
ax.set_ylabel("% of image tokens")
ax.set_title("The logit lens at a receipt's image tokens, layer by layer")
ax.legend(frameon=False, fontsize=9)
plt.show()
peak = by_layer.loc[by_layer["share"].idxmax()]
print(
    f"peak at layer {int(peak['layer'])}: {100 * peak['share']:.2f}% of image tokens, "
    f"{peak['share'] / max(peak['chance'], 1e-9):.0f} times the chance level"
)
print(
    "words found at the peak, first receipt:",
    lens[lens.layer == int(peak["layer"])]["found"].iloc[0][:15],
)
```

<img class="tfs-output" src="/assets/posts/arch/13/ru/output-03.png" alt="Токены изображения превращаются в слова с чека только во второй половине модели. Слева направо идут слои языковой модели, снизу вверх растёт доля токенов изображения, на которых логит-линза показывает слово с чека. До слоя 11 эта доля держится у случайного уровня, потом растёт, на слое 22 достигает 5,4 %, а в двух последних слоях снижается" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>peak at layer 22: 5.39% of image tokens, 320 times the chance level
words found at the peak, first receipt: [&#x27;tax&#x27;, &#x27;total&#x27;]</code></pre>

На слое 22 из 24 примерно каждый двадцатый токен изображения превращается в слово, напечатанное на том же чеке. Это в сотни раз чаще случайного. У первого чека среди них *tax* («налог») и *total* («итого»), подписи строк как раз там, где ответ на наш вопрос. В двух последних слоях доля падает, видимо, потому что скрытое состояние там уже готовит предсказание следующего токена.

Пять процентов — это мало? Но и считали мы строго: токен засчитан, только если самое вероятное для него слово в точности совпало со словом на чеке. А большая часть токенов изображения приходится на поля, тени и стол под бумагой, никаких слов там нет.

## 5. Сколько токенов стоит картинка
{: id="5-the-price-of-a-picture"}

Каждый токен изображения — это лишняя строка в каждой матрице внимания, место в KV-кэше каждого слоя и вычисления в каждом блоке. Поэтому, когда берёте новую модель зрения и языка, первым делом узнайте, сколько токенов она тратит на картинку.

Проверим на самих процессорах. Дадим им пустые картинки четырёх размеров, как у маленькой квадратной фотографии, снимка экрана, большой фотографии и чека самого частого в CORD размера.

```python
PROCESSORS = {
    "LLaVA-1.5": "llava-hf/llava-1.5-7b-hf",
    "LLaVA-NeXT": "llava-hf/llava-v1.6-mistral-7b-hf",
    "LLaVA-OneVision": OV,
    "Qwen2-VL": "Qwen/Qwen2-VL-2B-Instruct",
    "Qwen2.5-VL": "Qwen/Qwen2.5-VL-3B-Instruct",
    "SmolVLM": "HuggingFaceTB/SmolVLM-256M-Instruct",
}
SIZES = [(448, 448), (768, 1024), (1536, 2048), common[::-1]]  # (height, width)
counts = []
for name, repo in PROCESSORS.items():
    processor = ov_processor if repo == OV else AutoProcessor.from_pretrained(repo)
    talk = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Hi"}]}
    ]
    prompt = processor.apply_chat_template(talk, add_generation_prompt=True)
    token = getattr(processor, "image_token_id", None)
    if token is None:
        token = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
    row = {"model": name}
    for h, w in SIZES:
        blank = Image.new("RGB", (w, h), (200, 200, 200))
        row[f"{w}×{h}"] = int(
            (
                processor(images=blank, text=prompt, return_tensors="pt")["input_ids"]
                == token
            ).sum()
        )
    counts.append(row)
counts = pd.DataFrame(counts)
display(table(counts, digits=0))

fig, ax = plt.subplots(figsize=(9, 3.8))
x = np.arange(len(counts))
for k, (h, w) in enumerate(SIZES):
    ax.bar(
        x + (k - 1.5) * 0.21,
        counts[f"{w}×{h}"],
        width=0.19,
        color=heat(0.3 + 0.7 * k / (len(SIZES) - 1)),
        label=f"{w}×{h} px" + (" (a receipt)" if (h, w) == common[::-1] else ""),
    )
ax.set_xticks(x, counts["model"], fontsize=9)
ax.set_ylabel("image tokens")
ax.set_title("The same image costs a different number of tokens in each model")
ax.legend(frameon=False, fontsize=9)
plt.show()
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">448×448</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">1024×768</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">2048×1536</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">864×1296</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">LLaVA-1.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">576</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">576</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">576</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">576</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">LLaVA-NeXT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,928</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,340</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,340</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,160</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">LLaVA-OneVision</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3,699</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,725</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7,309</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8,721</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen2-VL</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">999</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,015</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,426</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen2.5-VL</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">999</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,015</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,426</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">SmolVLM</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,088</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">832</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">832</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">832</td></tr></tbody></table></div>

<img class="tfs-output" src="/assets/posts/arch/13/ru/output-04.png" alt="На одну и ту же картинку разные модели тратят разное число токенов. LLaVA-1.5 на любую тратит 576. Больше всех тратит LLaVA-OneVision, на чек 8721. У Qwen2-VL и Qwen2.5-VL число токенов зависит от площади, от 256 до 4015 токенов" loading="lazy">

LLaVA-1.5 тратит 576 токенов хоть на миниатюру, хоть на плакат. LLaVA-NeXT и LLaVA-OneVision режут картинку на плитки, и у OneVision токенов больше всех при любом размере. Даже на маленький квадрат уходит 3699, потому что процессор растягивает его на сетку в две плитки на две.

Больше всего токенов она потратила на чек, хотя большая фотография крупнее. Высокий чек занимает сетку в четыре плитки высотой и три шириной и чуть-чуть не дотягивает до порога, за которым OneVision сжимает карту. Большая фотография порог переходит, и её ужимают до девяти плиток.

У Qwen2-VL и Qwen2.5-VL всё зависит от площади: 256 токенов на маленький квадрат, около четырёх тысяч на большую фотографию.

А у LLaVA-NeXT и SmolVLM маленький квадрат дороже большой фотографии. Обе приводят длинную сторону всех четырёх картинок к одной и той же длине, и самым большим тогда получается квадрат. SmolVLM, например, растягивает или сжимает её до 2048 пикселей и режет картинку на плитки по 512.

Когда токенов всегда поровну, приходится чем-то жертвовать. Процессор LLaVA-1.5, каким его настроили при переносе на Hugging Face, приводит короткую сторону картинки к 336 пикселям и вырезает квадрат из середины. Всё, что за его краями, модель вообще не получит.

В CORD записано, где на каждом чеке напечатан итог, так что можно посчитать, как часто он в этот квадрат не попадает.

```python
def crop_square(image):
    """The middle square that a short-side resize and a centre crop keep: x, y, side."""
    w, h = image.size
    side = min(w, h)
    return (w - side) / 2, (h - side) / 2, side


def total_seen(rec):
    left, top, side = crop_square(rec["image"])
    x0, y0, x1, y1 = rec["box"]
    return left <= x0 and x1 <= left + side and top <= y0 and y1 <= top + side


boxed = [r for r in receipts if r["box"]]
lost = [r for r in boxed if not total_seen(r)]
print(
    f"totals wholly or partly outside the square: {len(lost)} of {len(boxed)} receipts"
)


def overshoot(rec):  # how far the total sticks out of the square, in pixels
    left, top, side = crop_square(rec["image"])
    x0, y0, x1, y1 = rec["box"]
    return max(left - x0, top - y0, x1 - left - side, y1 - top - side)


shown = max(lost, key=overshoot) if lost else typical
llava15 = AutoProcessor.from_pretrained(PROCESSORS["LLaVA-1.5"]).image_processor
seen = llava15(shown["image"], return_tensors="pt")["pixel_values"][0]
mean = torch.tensor(llava15.image_mean)[:, None, None]
std = torch.tensor(llava15.image_std)[:, None, None]
seen = (seen * std + mean).clamp(0, 1).permute(1, 2, 0)
w, h = shown["image"].size
left, top, side = crop_square(shown["image"])
x0, y0, x1, y1 = shown["box"]
fig, axes = plt.subplots(
    1, 2, figsize=(8, 4.6), gridspec_kw={"width_ratios": [w / h, 1]}
)
axes[0].imshow(shown["image"])
axes[0].add_patch(
    plt.Rectangle((left, top), side, side, fill=False, ec=COLORS["dec"], lw=2)
)
axes[0].add_patch(
    plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=COLORS["enc"], lw=2)
)
axes[0].set_title(f"the receipt, {w}×{h} px, total {shown['total']}", fontsize=10)
axes[1].imshow(seen)
axes[1].set_title(
    f"what LLaVA-1.5 gets: {seen.shape[1]}×{seen.shape[0]} px", fontsize=10
)
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>totals wholly or partly outside the square: 14 of 95 receipts</code></pre>

<img class="tfs-output" src="/assets/posts/arch/13/ru/output-05.png" alt="LLaVA-1.5 получает только квадрат из середины чека, и итог в него не попал. Слева чек размером 3024 на 4032 пикселя: малиновой рамкой обведён квадрат, который вырежет процессор, бирюзовой строка с итогом чуть ниже квадрата. Справа то, что получает модель, картинка 336 на 336 пикселей" loading="lazy">

*Чек: CORD (Naver Clova), CC BY 4.0.*

Модели достались все покупки и промежуточная сумма, а сам итог остался за краем. И так у 14 чеков из 95, примерно у каждого седьмого: итог обрезан целиком или частично ещё до того, как модель получила хоть один токен.

Саму LLaVA-1.5 обучали по-другому, на картинках, дополненных до квадрата: чек при этом остаётся целым, но уменьшается. Длинному чеку плохо и так и так: при обрезке пропадут строки, при дополнении не разобрать мелкий шрифт.

Ещё токены занимают память в KV-кэше из урока 8, где у каждого токена в каждом слое хранятся ключ и значение. Для языковой модели внутри Qwen2-VL 2B получается вот что:

```python
QV = "Qwen/Qwen2-VL-2B-Instruct"
qv_config = json.load(open(hf_hub_download(QV, "config.json")))
q_text = qv_config.get("text_config", qv_config)
head_dim = q_text["hidden_size"] // q_text["num_attention_heads"]
per_token = (
    2 * q_text["num_hidden_layers"] * q_text["num_key_value_heads"] * head_dim * 2
)  # K and V, fp16
layers, kv_heads = q_text["num_hidden_layers"], q_text["num_key_value_heads"]
print(
    f"KV cache per token: 2 × {layers} layers × {kv_heads} KV heads × {head_dim} × 2 bytes"
    f" = {per_token / 1024:.0f} KB"
)
for h, w in SIZES:
    n = int(counts.loc[counts.model == "Qwen2-VL", f"{w}×{h}"].iloc[0])
    print(f"  a {w}×{h} image: {n} tokens, {n * per_token / 2**20:.1f} MB of cache")
```

<pre class="tfs-printed" markdown="0"><code>KV cache per token: 2 × 28 layers × 2 KV heads × 128 × 2 bytes = 28 KB
  a 448×448 image: 256 tokens, 7.0 MB of cache
  a 1024×768 image: 999 tokens, 27.3 MB of cache
  a 2048×1536 image: 4015 tokens, 109.8 MB of cache
  a 864×1296 image: 1426 tokens, 39.0 MB of cache</code></pre>

Один токен занимает 28 КБ, чек самого частого размера 39 МБ. Для видеокарты с 16 ГБ это немного. Но возьмите PDF из пятидесяти сканированных страниц, хотя бы по тысяче токенов на каждую. Это уже пятьдесят тысяч токенов и около 1,4 ГБ кэша у нашей модели на 2 млрд параметров, а у крупной во много раз больше. И внимание дорожает как квадрат числа токенов.

## 6. Qwen2-VL принимает картинки любой формы
{: id="6-qwen2-vl-an-image-that-keeps-its-shape"}

В Qwen2-VL сделали иначе<sup class="cite">[<a href="#ref-17" id="cite-18" data-ref="17" aria-label="Источник 17: Wang, P., Bai, S., Tan, S., et al. (2024). Qwen2-VL: enhancing vision-language model&#x27;s perception of the world at any resolution. arXiv.">17</a>]</sup>. Резать картинку на квадратные плитки не стали, а обучили собственный зрительный трансформер на 675 млн параметров, который принимает картинку любой формы. Воспроизведём обе его идеи.

**Картинка сохраняет форму.** Процессор округляет каждую сторону до числа, кратного 28 пикселям, а потом меняет масштаб всей картинки так, чтобы её площадь осталась между двумя границами, `min_pixels` и `max_pixels`. В новых версиях Transformers они называются `shortest_edge` и `longest_edge`, «короткая сторона» и «длинная сторона». Только задают они по-прежнему площадь.

Энкодер режет картинку на патчи по 14 пикселей. После его последнего блока *модуль слияния* (merger) соединяет каждый квадрат из 2×2 соседних патчей в один вектор, поэтому один токен покрывает 28×28 пикселей. Число токенов равно площади, делённой на 28², а площадь выбираем мы сами.

```python
del ov  # LLaVA-OneVision's part is over: free the GPU for Qwen2-VL
torch.cuda.empty_cache()
qv_processor = AutoProcessor.from_pretrained(QV)
qv = Qwen2VLForConditionalGeneration.from_pretrained(
    QV, dtype=torch.float16, attn_implementation="sdpa"
)
qv = qv.to(device).eval()
limits = qv_processor.image_processor  # the defaults, before qwen_inputs changes them
default_min = getattr(limits, "min_pixels", None) or limits.size["shortest_edge"]
default_max = getattr(limits, "max_pixels", None) or limits.size["longest_edge"]
eos = qv.generation_config.eos_token_id
stop_ids = set(eos if isinstance(eos, list) else [eos])
stop_ids.add(qv_processor.tokenizer.convert_tokens_to_ids("<|im_end|>"))


def smart_resize(height, width, max_pixels, min_pixels=56 * 56, factor=28):
    h, w = (
        max(factor, round(height / factor) * factor),
        max(factor, round(width / factor) * factor),
    )
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h, w = (
            math.floor(height / beta / factor) * factor,
            math.floor(width / beta / factor) * factor,
        )
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h, w = (
            math.ceil(height * beta / factor) * factor,
            math.ceil(width * beta / factor) * factor,
        )
    return h, w


def qwen_inputs(image, text, budget):
    """Inputs for one image and a question, at most `budget` image tokens."""
    images = qv_processor.image_processor
    images.size = {
        "shortest_edge": min(budget, 16) * 28 * 28,
        "longest_edge": budget * 28 * 28,
    }
    talk = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}
    ]
    prompt = qv_processor.apply_chat_template(talk, add_generation_prompt=True)
    return qv_processor(images=image, text=prompt, return_tensors="pt").to(device)


budget = 1024
q_inputs = qwen_inputs(typical["image"], question, budget)
t, gh, gw = q_inputs["image_grid_thw"][0].tolist()
ours_h, ours_w = smart_resize(
    typical["image"].height,
    typical["image"].width,
    budget * 28 * 28,
    min(budget, 16) * 28 * 28,
)
print(
    "the receipt:",
    typical["image"].size,
    "→ ours:",
    (ours_w, ours_h),
    "| processor:",
    (gw * 14, gh * 14),
)
print(
    "patches of 14:",
    gh,
    "×",
    gw,
    "| after the 2×2 merger:",
    gh // 2,
    "×",
    gw // 2,
    "=",
    gh * gw // 4,
    "tokens",
)
print(
    "pixel_values:",
    tuple(q_inputs["pixel_values"].shape),
    "(patches, 3 channels × 2 frames × 14 × 14)",
)
cost = sorted(
    (h // 28) * (w // 28)
    for h, w in (
        smart_resize(r["image"].height, r["image"].width, default_max, default_min)
        for r in receipts
    )
)
print(
    f"with the default limits, {default_min:,} to {default_max:,} pixels, the receipts"
)
print(
    f"would cost {cost[0]:,} to {cost[-1]:,} tokens each, {cost[len(cost) // 2]:,} median"
)
```

<pre class="tfs-printed" markdown="0"><code>the receipt: (864, 1296) → ours: (728, 1092) | processor: (728, 1092)
patches of 14: 78 × 52 | after the 2×2 merger: 39 × 26 = 1014 tokens
pixel_values: (4056, 1176) (patches, 3 channels × 2 frames × 14 × 14)
with the default limits, 3,136 to 12,845,056 pixels, the receipts
would cost 96 to 15,552 tokens each, 1,426 median</code></pre>

Наш расчёт размера совпал с процессором. Патчи идут плоским списком, и каждый вытянут в 1176 чисел: три канала, 14×14 пикселей и два кадра. Откуда два кадра? Это для видео, там соседние кадры складывают в один патч, а неподвижную картинку просто повторяют дважды.

С границами по умолчанию наши чеки заняли бы от 96 до 15 552 токенов каждый. Поэтому задавайте бюджет сами, то есть решайте, сколько токенов можно потратить на картинку. До конца урока мы так и будем делать.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/ru/dynres-light.png" width="760" alt="Qwen2-VL сохраняет пропорции картинки, а число токенов зависит от бюджета, который мы задали. Энкодер режет картинку на патчи по 14 пикселей, модуль слияния соединяет каждые 2 на 2 патча в один токен. Чек 864 на 1296 при бюджете 256 токенов уменьшается до 364 на 532 пикселя и занимает 247 токенов, при бюджете 1024 до 728 на 1092 и занимает 1014" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/ru/dynres-dark.png" width="760" alt="Qwen2-VL сохраняет пропорции картинки, а число токенов зависит от бюджета, который мы задали. Энкодер режет картинку на патчи по 14 пикселей, модуль слияния соединяет каждые 2 на 2 патча в один токен. Чек 864 на 1296 при бюджете 256 токенов уменьшается до 364 на 532 пикселя и занимает 247 токенов, при бюджете 1024 до 728 на 1092 и занимает 1014" loading="lazy">

**Позиции в трёх измерениях.** Трансформер с вращательными позициями (урок 6) определяет место токена по одному-единственному числу. Картинке это не подходит: два соседних токена, один над другим, оказались бы на расстоянии в целый ряд токенов.

*M-RoPE* в Qwen2-VL даёт каждому токену три позиции: время, ряд и столбец. Вращательные позиции, напомню, поворачивают пары чисел в запросах и ключах. Здесь эти пары поделены на три группы: одну поворачивают по времени, другую по ряду, третью по столбцу. У токенов текста все три числа одинаковы, поэтому для текста ничего не меняется.

```python
def mrope_positions(input_ids, image_token, grid_h, grid_w):
    """Three positions per token, (time, row, column), for one image of grid_h × grid_w."""
    n = len(input_ids)
    start = int((input_ids == image_token).nonzero()[0])
    positions = torch.zeros(3, n, dtype=torch.long)
    positions[:, :start] = torch.arange(
        start
    )  # text before the image: the same number three times
    image = torch.arange(grid_h * grid_w)
    positions[0, start : start + grid_h * grid_w] = start  # one frame: one time step
    positions[1, start : start + grid_h * grid_w] = start + image // grid_w  # rows
    positions[2, start : start + grid_h * grid_w] = start + image % grid_w  # columns
    resume = start + max(grid_h, grid_w)
    after = n - (start + grid_h * grid_w)
    positions[:, start + grid_h * grid_w :] = resume + torch.arange(after)
    return positions


q_ids = q_inputs["input_ids"][0].cpu()
ours_pos = mrope_positions(q_ids, qv.config.image_token_id, gh // 2, gw // 2)


def rope_index(inputs):
    """Qwen2-VL's own positions, through either of its two signatures across versions."""
    extra = {k: inputs[k] for k in ("mm_token_type_ids",) if k in inputs}
    try:
        return qv.model.get_rope_index(
            inputs["input_ids"],
            image_grid_thw=inputs["image_grid_thw"],
            attention_mask=inputs["attention_mask"],
            **extra,
        )[0]
    except TypeError:
        return qv.model.get_rope_index(
            inputs["input_ids"],
            inputs.get("mm_token_type_ids"),
            inputs["image_grid_thw"],
            None,
            inputs["attention_mask"],
        )[0]


theirs_pos = rope_index(q_inputs)
print("positions equal to Qwen2-VL's:", torch.equal(ours_pos, theirs_pos[:, 0].cpu()))
print("tokens in the sequence:", len(q_ids), "| largest position:", int(ours_pos.max()))
```

<pre class="tfs-printed" markdown="0"><code>positions equal to Qwen2-VL&#x27;s: True
tokens in the sequence: 1052 | largest position: 76</code></pre>

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/ru/mrope-light.png" width="760" alt="Каждый токен в Qwen2-VL получает три позиции: время, ряд и столбец. У 4 токенов текста перед картинкой все три числа растут вместе, от 0 до 3. У картинки размером 3 на 4 токена время остаётся равным 4, ряды идут от 4 до 6, столбцы от 4 до 7. Текст после картинки продолжает счёт с 8, хотя токенов в ней 12" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/ru/mrope-dark.png" width="760" alt="Каждый токен в Qwen2-VL получает три позиции: время, ряд и столбец. У 4 токенов текста перед картинкой все три числа растут вместе, от 0 до 3. У картинки размером 3 на 4 токена время остаётся равным 4, ряды идут от 4 до 6, столбцы от 4 до 7. Текст после картинки продолжает счёт с 8, хотя токенов в ней 12" loading="lazy">

Наши три позиции совпали с позициями Qwen2-VL до последнего токена. В последовательности 1052 токена, а самая большая позиция всего 76. Дело в том, что чек занял 1014 токенов изображения, но счётчик позиций продвинул только на 39, по большей стороне их сетки.

То есть во внимании и в памяти картинка занимает тысячу мест, а на шкале позиций несколько десятков. Поэтому даже в длинном документе, где много изображений, текст не доходит до больших позиций, которые при обучении встречались редко.

## 7. Сколько токенов нужно, чтобы прочесть чек
{: id="7-reading-under-a-budget"}

В Qwen2-VL мы сами решаем, сколько токенов потратить на картинку. Вот и зададим о чеках и диаграммах одни и те же вопросы при бюджете от 64 до 2048 токенов и посмотрим, насколько точнее становятся ответы. При 64 токенах чек превращается в миниатюру в пару сотен пикселей, при 2048 разборчив даже мелкий шрифт.

Ответы сверяем с правильными цифра за цифрой, поэтому «60,000», «60.000» и «Rp 60.000» одинаково засчитываются как 60000. А вот потерянный ноль, как в разделе 3, — это ошибка.

```python
def digits(text):
    return re.sub(r"\D", "", text or "")


def answer(inputs, max_new_tokens=14):
    with torch.no_grad():
        out = qv.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return qv_processor.decode(
        out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )


def chart_question(chart):
    return f"What is the value shown for {chart['label']}? Answer with the number only."


BUDGETS = [64, 256] if SMOKE else [64, 128, 256, 512, 1024, 2048]
budget_rows, examples = [], []
for budget in BUDGETS:
    for kind, items in (("receipts", receipts), ("charts", charts)):
        right, tokens, seconds = 0, [], []
        for item in items:
            text = question if kind == "receipts" else chart_question(item)
            truth = item["total"] if kind == "receipts" else item["value"]
            inputs = qwen_inputs(item["image"], text, budget)
            start = time.time()
            said = answer(inputs)
            seconds.append(time.time() - start)
            right += digits(said) == digits(truth)
            tokens.append(int((inputs["input_ids"] == qv.config.image_token_id).sum()))
            if item is typical:
                examples.append((budget, said))
        budget_rows.append(
            dict(
                kind=kind,
                budget=budget,
                tokens=np.mean(tokens),
                accuracy=right / len(items),
                seconds=np.mean(seconds),
            )
        )
budgets = pd.DataFrame(budget_rows)
display(table(budgets, digits=2))

fig, ax = plt.subplots(figsize=(8, 3.8))
for kind, color in (("receipts", COLORS["enc"]), ("charts", COLORS["data"])):
    part = budgets[budgets.kind == kind]
    ax.plot(part["tokens"], 100 * part["accuracy"], marker="o", color=color, label=kind)
ax.set_xscale("log", base=2)
ax.set_xticks(BUDGETS[:-1], [f"{b:,}" for b in BUDGETS[:-1]], minor=False)
ax.minorticks_off()
ax.set_xlabel("image tokens actually used (log scale)")
ax.set_ylabel("% answered exactly")
ax.set_title("Qwen2-VL 2B reading receipts and charts under a token budget")
ax.legend(frameon=False)
plt.show()
print("our receipt, answer by budget:", examples, "| truth:", typical["total"])
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">kind</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">budget</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">accuracy</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">seconds</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">55.48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.36</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.19</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.21</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">117.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.74</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.36</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">112.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">245.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.82</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.44</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">240.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.30</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">470.35</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.86</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.63</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">476.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.48</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">888.16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.88</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.09</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">522.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,324.11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.88</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.83</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">522.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td></tr></tbody></table></div>

<img class="tfs-output" src="/assets/posts/arch/13/ru/output-06.png" alt="Диаграммы Qwen2-VL 2B безошибочно читает уже при 240 токенах, а с чеками не поднимается выше 88 %. Слева направо растёт число токенов изображения, потраченных на самом деле (шкала логарифмическая), снизу вверх доля точных ответов. При самом малом бюджете верны 38 % ответов о чеках и 19 % ответов о диаграммах" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>our receipt, answer by budget: [(64, &#x27;100&#x27;), (128, &#x27;20000&#x27;), (256, &#x27;100,000&#x27;), (512, &#x27;100,000&#x27;), (1024, &#x27;72,000&#x27;), (2048, &#x27;100,000&#x27;)] | truth: 28,000</code></pre>

Диаграммам хватает бюджета в 256 токенов. Числа на них набраны ровным шрифтом на картинке шириной 800 пикселей, и, как только на один токен приходится всего несколько знаков, модель разбирает каждую подпись. Больше 522 токенов диаграмма не займёт, такой у неё размер. А увеличивать картинку, чтобы потратить весь бюджет, процессор не станет.

С чеками точность быстро растёт до 256 токенов, а дальше медленно: 82 % примерно при 250 токенах, 88 % примерно при 900 и столько же при бюджете в 2048. Правда, средний чек и там занимает всего 1324 токена, потому что многие чеки меньше бюджета. А ждать ответа приходится дольше: при наименьшем бюджете около трети секунды, при наибольшем почти две.

<p class="takeaway" markdown="1">Прежде чем увеличивать бюджет, проверьте, на каком числе токенов точность перестаёт расти. У Qwen2-VL 2B это примерно 900 для наших чеков и 250 для диаграмм.</p>

Под графиком напечатаны ответы об одном чеке, третьем из показанных в разделе 1. Вот строки вокруг его итога, как они выглядят при трёх бюджетах:

```python
W, H = typical["image"].size
x0, y0, x1, y1 = typical["box"]
line = y1 - y0  # one printed line, from CORD's box of the total
region = (0, max(0, round(y0 - 3.2 * line)), W, min(H, round(y1 + 4.6 * line)))
fig, axes = plt.subplots(3, 1, figsize=(9, 7.4))
for ax, b in zip(axes, [64, 256, 1024]):
    h, w = smart_resize(H, W, b * 28 * 28, min(b, 16) * 28 * 28)
    seen = typical["image"].resize((w, h), Image.BICUBIC).resize((W, H), Image.NEAREST)
    ax.imshow(seen.crop(region))
    tokens = (h // 28) * (w // 28)
    ax.set_title(f"budget {b}: the receipt at {w}×{h} px, {tokens} tokens", loc="left")
    ax.axis("off")
plt.suptitle("The lines around the total, as the encoder sees them", fontsize=11)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/13/ru/output-07.png" alt="При 64 токенах цифры на чеке расплываются, при 256 читаются. Показаны строки вокруг итога при трёх бюджетах. При 64 токенах весь чек сжат до 168 на 252 пикселя, при 256 до 364 на 532, при 1024 до 728 на 1092" loading="lazy">

*Чек: CORD (Naver Clova), CC BY 4.0.*

Уже при 256 токенах можно разобрать каждую строку, даже *TOTAL SALES* («всего продаж») с числом 28 000. И всё-таки на этом чеке модель ошибается при любом бюджете.

При 256, 512 и 2048 токенах она называет 100 000, это деньги, которые отдал покупатель. А при 1024 называет 72 000, его сдачу. Сами числа она прочла, но взяла не из той строки, и больший бюджет тут не помог.

## 8. Что будет, если проредить картинку
{: id="8-dropping-image-tokens-inside-the-model"}

Нужны ли модели все эти токены до самого последнего слоя? Чэнь с коллегами измерили, куда уходит внимание LLaVA-1.5, и обнаружили, что после второго слоя токенам изображения его достаётся совсем мало. Поэтому они придумали FastV. На слое 2 он упорядочивает токены изображения по тому, сколько внимания они получают, и отбрасывает нижнюю половину, а через остальные слои идёт только то, что осталось<sup class="cite">[<a href="#ref-18" id="cite-19" data-ref="18" aria-label="Источник 18: Chen, L., Zhao, H., Liu, T., et al. (2024). An image is worth 1/2 tokens after layer 2: plug-and-play inference acceleration for large vision-language models. ECCV 2024.">18</a>]</sup>.

По их данным, LLaVA-1.5 13B после этого тратит на 45 % меньше вычислений (FLOPs), а на тестах, которые они взяли, ничего не теряет.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/ru/pruning-light.png" width="760" alt="FastV отбрасывает часть токенов изображения после второго слоя. Токены, которым досталось больше внимания, нарисованы ярко и идут дальше вместе со всеми токенами текста, бледные отброшены. Для контроля столько же токенов отбрасывают наугад" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/ru/pruning-dark.png" width="760" alt="FastV отбрасывает часть токенов изображения после второго слоя. Токены, которым досталось больше внимания, нарисованы ярко и идут дальше вместе со всеми токенами текста, бледные отброшены. Для контроля столько же токенов отбрасывают наугад" loading="lazy">

Правда, эти тесты в основном спрашивали о том, что изображено на фотографии. С чтением может быть иначе: итог напечатан на одном-единственном патче, и на слое 2 внимания ему может достаться мало. Чтобы это проверить, нужен собственный цикл по слоям Qwen2-VL, потому что отбрасывать токены придётся посреди прямого прохода.

Сравним три правила отбора. `fastv` считает, сколько внимания токен изображения в среднем получает от всех токенов, которым он доступен. `last` учитывает внимание одного только последнего токена промпта. А `random` берёт столько же токенов наугад, это контроль.

```python
from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_rotary_pos_emb


def attention_at(layer, hidden, positions, rotary):
    """The attention weights of one layer, averaged over heads: (queries, keys)."""
    attn = layer.self_attn
    x = layer.input_layernorm(hidden)
    n = x.shape[1]
    cos, sin = rotary(x, positions)
    q = attn.q_proj(x).view(1, n, -1, attn.head_dim).transpose(1, 2)
    k = attn.k_proj(x).view(1, n, -1, attn.head_dim).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    k = k.repeat_interleave(
        q.shape[1] // k.shape[1], dim=1
    )  # grouped-query attention, lesson 6
    scores = (q @ k.transpose(-1, -2)).float() * attn.scaling
    scores = scores + torch.full((n, n), float("-inf"), device=scores.device).triu(1)
    return torch.softmax(scores, -1)[0].mean(0)


def embed(inputs):
    """Prompt embeddings with the image spliced in, the 3D positions, the image mask."""
    ids = inputs["input_ids"]
    hidden = qv.get_input_embeddings()(ids).clone()
    image = qv.model.get_image_features(
        inputs["pixel_values"], inputs["image_grid_thw"]
    ).pooler_output
    is_image = ids[0] == qv.config.image_token_id
    hidden[0, is_image] = torch.cat(list(image), 0).to(hidden.dtype)
    return hidden, rope_index(inputs), is_image


def choose(rule, n_keep, where, layer, hidden, positions, seed=0):
    """The image tokens a rule keeps at this layer, as positions in the sequence."""
    if rule == "random":
        order = torch.randperm(
            len(where), generator=torch.Generator().manual_seed(seed)
        )
        return where[order[:n_keep].to(where.device)]
    att = attention_at(layer, hidden, positions, qv.model.language_model.rotary_emb)
    if rule == "fastv":  # received from all the tokens that can see it, on average
        received = att.sum(0) / torch.arange(att.shape[0], 0, -1, device=att.device)
    else:  # "last": received from the prompt's last token only
        received = att[-1]
    return where[received[where].topk(n_keep).indices]


def generate_pruned(
    inputs, keep=1.0, rule="fastv", layer_k=2, max_new_tokens=14, seed=0
):
    lm = qv.model.language_model
    with torch.no_grad():
        hidden, positions, is_image = embed(inputs)
        cache = (
            DynamicCache(config=lm.config)
            if "config" in DynamicCache.__init__.__code__.co_varnames
            else DynamicCache()
        )
        for index, layer in enumerate(lm.layers):
            if index == layer_k and keep < 1.0:
                where = is_image.nonzero().flatten()
                n_keep = max(1, round(len(where) * keep))
                chosen = choose(rule, n_keep, where, layer, hidden, positions, seed)
                kept = ~is_image.clone()
                kept[chosen] = True
                hidden, positions = hidden[:, kept], positions[:, :, kept]
            cos, sin = lm.rotary_emb(hidden, positions)
            hidden = layer(
                hidden,
                position_ids=positions,
                past_key_values=cache,
                use_cache=True,
                position_embeddings=(cos, sin),
            )
        logits = qv.lm_head(lm.norm(hidden[:, -1:]))
        out, nxt = [], int(positions.max()) + 1
        for step in range(max_new_tokens):
            token = int(logits[0, -1].argmax())
            if token in stop_ids:
                break
            out.append(token)
            x = qv.get_input_embeddings()(torch.tensor([[token]], device=device))
            p = torch.full((3, 1, 1), nxt + step, device=device, dtype=torch.long)
            cos, sin = lm.rotary_emb(x, p)
            for layer in lm.layers:
                x = layer(
                    x,
                    position_ids=p,
                    past_key_values=cache,
                    use_cache=True,
                    position_embeddings=(cos, sin),
                )
            logits = qv.lm_head(lm.norm(x))
    return qv_processor.tokenizer.decode(out, skip_special_tokens=True)


check = qwen_inputs(typical["image"], question, 1024)
print("our loop:          ", generate_pruned(check))
print("Qwen2-VL's generate:", answer(check))
```

<pre class="tfs-printed" markdown="0"><code>our loop:           72,000
Qwen2-VL&#x27;s generate: 72,000</code></pre>

Когда ничего не отброшено, наш цикл отвечает то же, что библиотечный `generate`. Можно начинать: при бюджете в 1024 токена оставляем половину, четверть и десятую часть токенов изображения.

```python
KEEPS = [1.0, 0.25] if SMOKE else [1.0, 0.5, 0.25, 0.1]
prune_rows = []
for kind, items in (("receipts", receipts), ("charts", charts)):
    for rule in ("fastv", "last", "random"):
        for keep in KEEPS:
            if keep == 1.0 and rule != "fastv":
                continue  # nothing dropped: the same for every rule
            right, seconds, tokens = 0, [], []
            for j, item in enumerate(items):
                text = question if kind == "receipts" else chart_question(item)
                truth = item["total"] if kind == "receipts" else item["value"]
                inputs = qwen_inputs(item["image"], text, 1024)
                n_image = int((inputs["input_ids"] == qv.config.image_token_id).sum())
                tokens.append(max(1, round(n_image * keep)))
                start = time.time()
                said = generate_pruned(inputs, keep=keep, rule=rule, seed=j)
                seconds.append(time.time() - start)
                right += digits(said) == digits(truth)
            prune_rows.append(
                dict(
                    kind=kind,
                    rule="all kept" if keep == 1.0 else rule,
                    keep=keep,
                    tokens=np.mean(tokens),
                    accuracy=right / len(items),
                    seconds=np.mean(seconds),
                )
            )
pruned = pd.DataFrame(prune_rows)
display(table(pruned, digits=2))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, kind in zip(axes, ("receipts", "charts")):
    part = pruned[pruned.kind == kind]
    full = part[part.keep == 1.0]["accuracy"].iloc[0]
    for rule, color, label in (
        ("fastv", COLORS["att"], "FastV (average received)"),
        ("last", COLORS["dec"], "attention from the last token"),
        ("random", COLORS["muted"], "random"),
    ):
        r = part[part.rule == rule].sort_values("keep")
        ax.plot(
            [*r["keep"], 1.0],
            [*(100 * r["accuracy"]), 100 * full],
            marker="o",
            color=color,
            label=label,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(KEEPS, [f"{k:.0%}" for k in KEEPS])
    ax.minorticks_off()
    ax.set_xlabel("share of image tokens kept after layer 2")
    ax.set_title(kind)
axes[0].set_ylabel("% answered exactly")
axes[1].legend(frameon=False, fontsize=9)
plt.suptitle("Which image tokens can a reading model lose?", fontsize=12)
plt.tight_layout()
plt.show()
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">kind</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">rule</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">keep</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">accuracy</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">seconds</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all kept</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">888.16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.88</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.08</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">fastv</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">444.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.74</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.95</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">fastv</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">222.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.88</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">fastv</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.83</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">last</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">444.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.47</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.92</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">last</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">222.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.81</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">last</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.75</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">444.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.66</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.95</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">222.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.88</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.83</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all kept</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">522.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">fastv</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">261.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.49</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">fastv</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">130.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.41</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.46</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">fastv</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.02</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.41</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">last</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">261.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.49</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">last</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">130.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.45</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">last</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.42</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">261.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.75</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.48</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">130.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.46</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.45</td></tr></tbody></table></div>

<img class="tfs-output" src="/assets/posts/arch/13/ru/output-08.png" alt="Чем больше токенов изображения отброшено, тем меньше верных ответов, при любом правиле отбора. Слева направо растёт доля токенов изображения, оставленных после слоя 2, снизу вверх доля точных ответов, на левом графике о чеках, на правом о диаграммах. Ниже всех идёт кривая последнего токена" loading="lazy">

Правило последнего токена хуже даже выбора наугад. А когда остаётся десятая часть токенов, верных ответов с ним нет ни одного.

FastV на чеках лучше случайного выбора при любой доле, хотя и ненамного: 74 % верных ответов против 66 %, когда остаётся половина токенов, 23 % против 18 %, когда остаётся десятая часть. На диаграммах он впереди только при половине, 90 % против 75 %. При четверти он уже отстаёт, а при десятой части почти ничего не может прочесть, 2 % против 14 %.

Точности полной модели не сохраняет ни одно правило, даже при половине токенов. У авторов FastV половина обходилась без потерь, но на обычной фотографии об одном и том же говорит множество патчей. А итог на чеке напечатан один раз.

Да и времени экономится немного, около одной восьмой при половине токенов. Ответ состоит из нескольких токенов, а зрительный энкодер всё равно обрабатывает картинку целиком, ещё до прореживания.

Почему правила так расходятся? Это видно по тому, какие токены каждое оставляет. Вот диаграмма и наш чек, от которых осталось по четверти токенов изображения.

```python
def kept_grid(inputs, rule, keep, layer_k=2):
    """Which image tokens a rule keeps, as a grid of the image's shape."""
    lm = qv.model.language_model
    with torch.no_grad():
        hidden, positions, is_image = embed(inputs)
        for layer in lm.layers[:layer_k]:
            cos, sin = lm.rotary_emb(hidden, positions)
            hidden = layer(
                hidden, position_ids=positions, position_embeddings=(cos, sin)
            )
        where = is_image.nonzero().flatten()
        n_keep = max(1, round(len(where) * keep))
        chosen = choose(rule, n_keep, where, lm.layers[layer_k], hidden, positions)
    mask = torch.zeros_like(is_image)
    mask[chosen] = True
    _, gh, gw = inputs["image_grid_thw"][0].tolist()
    return mask[where].view(gh // 2, gw // 2).cpu().numpy()


RULES = [("fastv", "FastV"), ("last", "the last token"), ("random", "random")]
shown = [
    (charts[0], qwen_inputs(charts[0]["image"], chart_question(charts[0]), 1024)),
    (typical, qwen_inputs(typical["image"], question, 1024)),
]
shapes = [inputs["image_grid_thw"][0].tolist() for _, inputs in shown]
fig, axes = plt.subplots(
    2,
    3,
    figsize=(11, 8.4),
    gridspec_kw={"height_ratios": [h / w for _, h, w in shapes]},
)
for row, (item, inputs) in enumerate(shown):
    _, gh, gw = inputs["image_grid_thw"][0].tolist()
    picture = item["image"].resize((gw * 14, gh * 14), Image.BICUBIC)
    for ax, (rule, name) in zip(axes[row], RULES):
        mask = kept_grid(inputs, rule, 0.25)
        veil = np.zeros((*mask.shape, 4))
        veil[~mask] = [1, 1, 1, 0.8]  # dropped tokens: faded
        ax.imshow(picture)
        ax.imshow(veil, extent=(0, gw * 14, gh * 14, 0), interpolation="nearest")
        ax.set_title(f"{name} keeps {int(mask.sum())} of {mask.size}", fontsize=10)
        ax.axis("off")
plt.suptitle(
    "A quarter of the image tokens, chosen at layer 2 by each rule", fontsize=12
)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/13/ru/output-09.png" alt="Каждое правило оставляет свою четверть токенов изображения. Вверху диаграмма, внизу чек, отброшенные токены нарисованы бледно. На диаграмме оставлено 130 токенов из 522, на чеке 254 из 1014" loading="lazy">

*Чек: CORD (Naver Clova), CC BY 4.0. Диаграмма нарисована в этом ноутбуке.*

Внимание последнего токена на слое 2 в основном достаётся пустоте: чёрным краям фотографии, ровной серой полосе внизу, сплошной заливке столбцов. FastV сохраняет верхушки высоких столбцов и часть текста на чеке, но и у него многое уходит на тёмную кайму и серую полосу. А случайный выбор берёт отовсюду понемногу, и в нём есть кусочек почти каждой строки чека.

Внимание, которое собирается на пустых местах, встречали и раньше. Зрительные трансформеры складывают данные обо всей картинке в несколько фоновых патчей с необычно большой нормой<sup class="cite">[<a href="#ref-19" id="cite-20" data-ref="19" aria-label="Источник 19: Darcet, T., Oquab, M., Mairal, J., &amp; Bojanowski, P. (2024). Vision Transformers need registers. ICLR 2024.">19</a>]</sup>. А в языковых моделях внимание скапливается на нескольких токенах, которые мало что значат, их называют *стоками внимания* (attention sinks)<sup class="cite">[<a href="#ref-20" id="cite-21" data-ref="20" aria-label="Источник 20: Xiao, G., Tian, Y., Chen, B., Han, S., &amp; Lewis, M. (2024). Efficient streaming language models with attention sinks. ICLR 2024.">20</a>]</sup>. Если отбирать токены по полученному вниманию, такие места окажутся первыми.

Но потратить меньше токенов можно и проще, просто дать картинку поменьше. И мы это уже измерили. В таблице рядом с каждым прореженным запуском FastV стоит запуск из раздела 7, ближайший к нему по числу токенов изображения.

```python
pairs = []
for kind in ("receipts", "charts"):
    sized = budgets[budgets.kind == kind]
    for _, run in pruned[(pruned.kind == kind) & (pruned.rule == "fastv")].iterrows():
        if run["keep"] == 1.0:
            continue
        near = sized.iloc[(sized["tokens"] - run["tokens"]).abs().argmin()]
        pairs.append(
            {
                "images": kind,
                "FastV: tokens kept": run["tokens"],
                "FastV: accuracy": run["accuracy"],
                "smaller image: tokens": near["tokens"],
                "smaller image: accuracy": near["accuracy"],
            }
        )
display(table(pd.DataFrame(pairs), digits=2))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">images</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">FastV: tokens kept</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">FastV: accuracy</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">smaller image: tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">smaller image: accuracy</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">444.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.74</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">470.35</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.86</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">222.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">245.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.82</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">117.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.74</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">261.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">240.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">130.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.41</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">112.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.67</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.02</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.19</td></tr></tbody></table></div>

Маленькая картинка выигрывает в каждой паре. Самая большая разница на чеках при сотне токенов: уменьшенный чек прочитан верно в 74 % случаев, а полноразмерный, прореженный до близкого числа, в 23 %.

В большинстве пар на уменьшенную картинку приходилось больше токенов, в этой 117 против 89. Но такую разницу этим не объяснить: уменьшенный чек и при 55 токенах прочитан верно в 38 % случаев.

Когда мы уменьшаем картинку, подробности теряются повсюду, но каждая строка остаётся. При прореживании в оставленных токенах сохраняются все подробности, а остального просто нет. И отброшенная строка может оказаться той самой, единственной нужной. К тому же с маленькой картинкой и у энкодера меньше работы.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Осторожно</p>

Метод, который отбрасывает токены, надо сравнивать сразу с двумя вещами: со случайным выбором стольких же токенов и с той же моделью, которой дали картинку поменьше. Маленькую картинку FastV у нас не обошёл ни разу.
</div>

## 9. Модели зрения и языка сегодня
{: id="9-where-vision-language-models-are-today"}

**Семейство Qwen.** Qwen2.5-VL сохранила переменное разрешение и удешевила его: из 32 блоков энкодера вся картинка целиком доступна только в четырёх, а в остальных внимание ограничено окнами 112×112 пикселей<sup class="cite">[<a href="#ref-21" id="cite-22" data-ref="21" aria-label="Источник 21: Bai, S., Chen, K., Liu, X., et al. (2025). Qwen2.5-VL technical report. arXiv.">21</a>]</sup>. Qwen3-VL осенью 2025 года перешла на патчи по 16 пикселей, и один токен стал покрывать 32×32<sup class="cite">[<a href="#ref-22" id="cite-23" data-ref="22" aria-label="Источник 22: Qwen Team (2025). Qwen3-VL technical report. arXiv.">22</a>]</sup>. А отдельной модели Qwen3.5-VL нет: начиная с Qwen3.5, выпущенной в феврале 2026 года, основные модели Qwen с самого начала обучают на картинках и тексте вместе<sup class="cite">[<a href="#ref-23" id="cite-24" data-ref="23" aria-label="Источник 23: Qwen Team (2026). Qwen3.5 model card. Hugging Face.">23</a>]</sup>.

**Другие открытые семейства.** InternVL и SmolVLM тоже режут картинку на плитки, но соседние векторы объединяют в один. У InternVL это квадраты 2×2, и плитка со стороной 448 пикселей превращается в 256 токенов вместо 1024<sup class="cite">[<a href="#ref-24" id="cite-25" data-ref="24" aria-label="Источник 24: Chen, Z., Wang, W., Tian, H., et al. (2024). How far are we to GPT-4V? Closing the gap to commercial multimodal models with open-source suites. arXiv.">24</a>]</sup>. У SmolVLM квадраты 4×4, и на плитку в 512 пикселей уходит 64 токена<sup class="cite">[<a href="#ref-25" id="cite-26" data-ref="25" aria-label="Источник 25: Marafioti, A., Zohar, O., Farré, M., et al. (2025). SmolVLM: redefining small and efficient multimodal models. arXiv.">25</a>]</sup>. А Gemma 3 снова тратит на всё одинаково: любую картинку приводит к размеру 896×896 и сжимает до 256 токенов<sup class="cite">[<a href="#ref-26" id="cite-27" data-ref="26" aria-label="Источник 26: Gemma Team (2025). Gemma 3 technical report. arXiv.">26</a>]</sup>.

**Откуда берутся данные.** Многое из того, на чём обучали открытые модели, написали закрытые. Для ShareGPT4V подробные описания 100 тысяч картинок составила GPT-4V, на них обучили отдельную модель, и та описала ещё 1,2 млн<sup class="cite">[<a href="#ref-27" id="cite-28" data-ref="27" aria-label="Источник 27: Chen, L., Li, J., Dong, X., et al. (2023). ShareGPT4V: improving large multi-modal models with better captions. arXiv. Data: Lin-Chen/ShareGPT4V, CC BY-NC 4.0.">27</a>]</sup>.

А в Allen AI решили обойтись без чужих моделей зрения и языка. Для их Molmo люди около минуты описывали каждую картинку вслух, а чисто языковая модель превращала расшифровки в подписи<sup class="cite">[<a href="#ref-28" id="cite-29" data-ref="28" aria-label="Источник 28: Deitke, M., Clark, C., Lee, S., et al. (2024). Molmo and PixMo: open weights and open data for state-of-the-art vision-language models. arXiv.">28</a>, <a href="#ref-9" id="cite-30" data-ref="9" aria-label="Источник 9: Datasets of the LLaVA line: LLaVA-Pretrain, LLaVA-Instruct-150K, LLaVA-OneVision-Data. PixMo: allenai/pixmo-cap, ODC-BY 1.0.">9</a>]</sup>.

**На чём их проверяют.** Чтение проверяют тремя тестами. [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) спрашивает о диаграммах<sup class="cite">[<a href="#ref-29" id="cite-31" data-ref="29" aria-label="Источник 29: Masry, A., Long, D. X., Tan, J. Q., Joty, S., &amp; Hoque, E. (2022). ChartQA: a benchmark for question answering about charts with visual and logical reasoning. Findings of ACL 2022.">29</a>]</sup>, [DocVQA](https://www.docvqa.org/datasets/docvqa) о сканированных документах<sup class="cite">[<a href="#ref-30" id="cite-32" data-ref="30" aria-label="Источник 30: Mathew, M., Karatzas, D., &amp; Jawahar, C. V. (2021). DocVQA: a dataset for VQA on document images. WACV 2021.">30</a>]</sup>, [TextVQA](https://huggingface.co/datasets/facebook/textvqa) о тексте на фотографиях<sup class="cite">[<a href="#ref-31" id="cite-33" data-ref="31" aria-label="Источник 31: Singh, A., Natarajan, V., Shah, M., et al. (2019). Towards VQA models that can read. CVPR 2019. Data: facebook/textvqa.">31</a>]</sup>. А [POPE](https://github.com/RUCAIBox/POPE) спрашивает, есть ли на снимке тот или иной предмет, и ранние модели отвечали «да» и о предметах, которых там не было. Это *галлюцинации*, известная беда моделей зрения и языка<sup class="cite">[<a href="#ref-32" id="cite-34" data-ref="32" aria-label="Источник 32: Li, Y., Du, Y., Zhou, K., et al. (2023). Evaluating object hallucination in large vision-language models. EMNLP 2023.">32</a>]</sup>.

**Лицензии.** Проверьте их, прежде чем строить что-нибудь на чужой модели. Qwen2-VL 2B, Qwen3-VL 2B, порт LLaVA-OneVision на Hugging Face и SmolVLM распространяются под Apache 2.0. У Qwen2.5-VL 3B исследовательская лицензия, только для некоммерческого использования. А лицензия Llama 3.2 не даёт прав на её мультимодальные модели людям и компаниям из Европейского союза.

У данных условия свои: [LLaVA-OneVision-Data](https://huggingface.co/datasets/lmms-lab/LLaVA-OneVision-Data) предназначена только для исследований и образования, подписи ShareGPT4V только для некоммерческих целей.

Если вы собираетесь читать такой моделью документы, задайте бюджет токенов сами и проверьте на своих картинках, где точность перестаёт расти. А в ответе сверяйте и цифры, и строку, из которой они взяты. Наша модель верно прочла число с чека, только это была сдача.

И коротко всё о LLaVA-OneVision 0.5B, через которую прошёл наш первый чек:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/ru/passport-light.png" width="760" alt="Главное о LLaVA-OneVision 0.5B в одной таблице. Модель опубликовала в августе 2024 года команда LLaVA, порт на Hugging Face распространяется под Apache 2.0. Зрительный энкодер, двухслойный проектор MLP и языковая модель-декодер, всего около 0,9 млрд параметров. Зрение: SigLIP So400m, плитки по 384 пикселя, в каждой 729 токенов. Язык: Qwen2 0.5B, 24 блока. Картинки: AnyRes, миниатюра и сетка плиток, в конце каждого ряда перевод строки. Обучение в три приёма: сначала проектор, потом одиночные картинки, потом смесь one-vision. Хороша для описания фотографий и коротких ответов на небольших устройствах. Не годится для плотных документов, для счёта и для фактов, которых не видно на картинке" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/ru/passport-dark.png" width="760" alt="Главное о LLaVA-OneVision 0.5B в одной таблице. Модель опубликовала в августе 2024 года команда LLaVA, порт на Hugging Face распространяется под Apache 2.0. Зрительный энкодер, двухслойный проектор MLP и языковая модель-декодер, всего около 0,9 млрд параметров. Зрение: SigLIP So400m, плитки по 384 пикселя, в каждой 729 токенов. Язык: Qwen2 0.5B, 24 блока. Картинки: AnyRes, миниатюра и сетка плиток, в конце каждого ряда перевод строки. Обучение в три приёма: сначала проектор, потом одиночные картинки, потом смесь one-vision. Хороша для описания фотографий и коротких ответов на небольших устройствах. Не годится для плотных документов, для счёта и для фактов, которых не видно на картинке" loading="lazy">

## Источники
{: id="references"}

1. {:#ref-1} Liu, H., Li, C., Wu, Q., & Lee, Y. J. (2023). [Visual instruction tuning](https://arxiv.org/abs/2304.08485). *NeurIPS 2023*. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Park, S., Shin, S., Lee, B., et al. (2019). [CORD: a consolidated receipt dataset for post-OCR parsing](https://openreview.net/forum?id=SJl3z659UH). *Document Intelligence Workshop at NeurIPS 2019*. Данные: [naver-clova-ix/cord-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2), CC BY 4.0. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Alayrac, J.-B., Donahue, J., Luc, P., et al. (2022). [Flamingo: a visual language model for few-shot learning](https://arxiv.org/abs/2204.14198). *NeurIPS 2022*. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Llama Team, AI @ Meta (2024). [The Llama 3 herd of models](https://arxiv.org/abs/2407.21783). *arXiv*. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Li, J., Li, D., Savarese, S., & Hoi, S. (2023). [BLIP-2: bootstrapping language-image pre-training with frozen image encoders and large language models](https://arxiv.org/abs/2301.12597). *ICML 2023*. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Bai, J., Bai, S., Yang, S., et al. (2023). [Qwen-VL: a versatile vision-language model for understanding, localization, text reading, and beyond](https://arxiv.org/abs/2308.12966). *arXiv*. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Tsimpoukelli, M., Menick, J., Cabi, S., Eslami, S. M. A., Vinyals, O., & Hill, F. (2021). [Multimodal few-shot learning with frozen language models](https://arxiv.org/abs/2106.13884). *NeurIPS 2021*. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Merullo, J., Castricato, L., Eickhoff, C., & Pavlick, E. (2022). [Linearly mapping from image to text space](https://arxiv.org/abs/2209.15162). *ICLR 2023*. <a class="ref-back" href="#cite-9" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Наборы данных линии LLaVA: [LLaVA-Pretrain](https://huggingface.co/datasets/liuhaotian/LLaVA-Pretrain), [LLaVA-Instruct-150K](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K), [LLaVA-OneVision-Data](https://huggingface.co/datasets/lmms-lab/LLaVA-OneVision-Data). PixMo: [allenai/pixmo-cap](https://huggingface.co/datasets/allenai/pixmo-cap), ODC-BY 1.0. <a class="ref-back" href="#cite-10" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} Liu, H., Li, C., Li, Y., & Lee, Y. J. (2024). [Improved baselines with visual instruction tuning](https://arxiv.org/abs/2310.03744). *CVPR 2024*. <a class="ref-back" href="#cite-11" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} Li, B., Zhang, Y., Guo, D., et al. (2024). [LLaVA-OneVision: easy visual task transfer](https://arxiv.org/abs/2408.03326). *arXiv*. <a class="ref-back" href="#cite-12" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Liu, H., Li, C., Li, Y., et al. (2024). [LLaVA-NeXT: improved reasoning, OCR, and world knowledge](https://llava-vl.github.io/blog/2024-01-30-llava-next/). Запись в блоге. <a class="ref-back" href="#cite-13" aria-label="Вернуться к тексту">&#8617;</a>
13. {:#ref-13} Schwettmann, S., Chowdhury, N., Klein, S., Bau, D., & Torralba, A. (2023). [Multimodal neurons in pretrained text-only transformers](https://arxiv.org/abs/2308.01544). *ICCV 2023 Workshops*. <a class="ref-back" href="#cite-14" aria-label="Вернуться к тексту">&#8617;</a>
14. {:#ref-14} Shukor, M., & Cord, M. (2024). [Implicit multimodal alignment: on the generalization of frozen LLMs to multimodal inputs](https://arxiv.org/abs/2405.16700). *NeurIPS 2024*. <a class="ref-back" href="#cite-15" aria-label="Вернуться к тексту">&#8617;</a>
15. {:#ref-15} nostalgebraist (2020). [Interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens). *LessWrong*. <a class="ref-back" href="#cite-16" aria-label="Вернуться к тексту">&#8617;</a>
16. {:#ref-16} Neo, C., Ong, L., Torr, P., Geva, M., Krueger, D., & Barez, F. (2024). [Towards interpreting visual information processing in vision-language models](https://arxiv.org/abs/2410.07149). *arXiv*. <a class="ref-back" href="#cite-17" aria-label="Вернуться к тексту">&#8617;</a>
17. {:#ref-17} Wang, P., Bai, S., Tan, S., et al. (2024). [Qwen2-VL: enhancing vision-language model's perception of the world at any resolution](https://arxiv.org/abs/2409.12191). *arXiv*. <a class="ref-back" href="#cite-18" aria-label="Вернуться к тексту">&#8617;</a>
18. {:#ref-18} Chen, L., Zhao, H., Liu, T., et al. (2024). [An image is worth 1/2 tokens after layer 2: plug-and-play inference acceleration for large vision-language models](https://arxiv.org/abs/2403.06764). *ECCV 2024*. <a class="ref-back" href="#cite-19" aria-label="Вернуться к тексту">&#8617;</a>
19. {:#ref-19} Darcet, T., Oquab, M., Mairal, J., & Bojanowski, P. (2024). [Vision Transformers need registers](https://arxiv.org/abs/2309.16588). *ICLR 2024*. <a class="ref-back" href="#cite-20" aria-label="Вернуться к тексту">&#8617;</a>
20. {:#ref-20} Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). [Efficient streaming language models with attention sinks](https://arxiv.org/abs/2309.17453). *ICLR 2024*. <a class="ref-back" href="#cite-21" aria-label="Вернуться к тексту">&#8617;</a>
21. {:#ref-21} Bai, S., Chen, K., Liu, X., et al. (2025). [Qwen2.5-VL technical report](https://arxiv.org/abs/2502.13923). *arXiv*. <a class="ref-back" href="#cite-22" aria-label="Вернуться к тексту">&#8617;</a>
22. {:#ref-22} Qwen Team (2025). [Qwen3-VL technical report](https://arxiv.org/abs/2511.21631). *arXiv*. <a class="ref-back" href="#cite-23" aria-label="Вернуться к тексту">&#8617;</a>
23. {:#ref-23} Qwen Team (2026). [Qwen3.5 model card](https://huggingface.co/Qwen/Qwen3.5-0.8B). *Hugging Face*. <a class="ref-back" href="#cite-24" aria-label="Вернуться к тексту">&#8617;</a>
24. {:#ref-24} Chen, Z., Wang, W., Tian, H., et al. (2024). [How far are we to GPT-4V? Closing the gap to commercial multimodal models with open-source suites](https://arxiv.org/abs/2404.16821). *arXiv*. <a class="ref-back" href="#cite-25" aria-label="Вернуться к тексту">&#8617;</a>
25. {:#ref-25} Marafioti, A., Zohar, O., Farré, M., et al. (2025). [SmolVLM: redefining small and efficient multimodal models](https://arxiv.org/abs/2504.05299). *arXiv*. <a class="ref-back" href="#cite-26" aria-label="Вернуться к тексту">&#8617;</a>
26. {:#ref-26} Gemma Team (2025). [Gemma 3 technical report](https://arxiv.org/abs/2503.19786). *arXiv*. <a class="ref-back" href="#cite-27" aria-label="Вернуться к тексту">&#8617;</a>
27. {:#ref-27} Chen, L., Li, J., Dong, X., et al. (2023). [ShareGPT4V: improving large multi-modal models with better captions](https://arxiv.org/abs/2311.12793). *arXiv*. Данные: [Lin-Chen/ShareGPT4V](https://huggingface.co/datasets/Lin-Chen/ShareGPT4V), CC BY-NC 4.0. <a class="ref-back" href="#cite-28" aria-label="Вернуться к тексту">&#8617;</a>
28. {:#ref-28} Deitke, M., Clark, C., Lee, S., et al. (2024). [Molmo and PixMo: open weights and open data for state-of-the-art vision-language models](https://arxiv.org/abs/2409.17146). *arXiv*. <a class="ref-back" href="#cite-29" aria-label="Вернуться к тексту">&#8617;</a>
29. {:#ref-29} Masry, A., Long, D. X., Tan, J. Q., Joty, S., & Hoque, E. (2022). [ChartQA: a benchmark for question answering about charts with visual and logical reasoning](https://arxiv.org/abs/2203.10244). *Findings of ACL 2022*. <a class="ref-back" href="#cite-31" aria-label="Вернуться к тексту">&#8617;</a>
30. {:#ref-30} Mathew, M., Karatzas, D., & Jawahar, C. V. (2021). [DocVQA: a dataset for VQA on document images](https://arxiv.org/abs/2007.00398). *WACV 2021*. <a class="ref-back" href="#cite-32" aria-label="Вернуться к тексту">&#8617;</a>
31. {:#ref-31} Singh, A., Natarajan, V., Shah, M., et al. (2019). [Towards VQA models that can read](https://arxiv.org/abs/1904.08920). *CVPR 2019*. Данные: [facebook/textvqa](https://huggingface.co/datasets/facebook/textvqa). <a class="ref-back" href="#cite-33" aria-label="Вернуться к тексту">&#8617;</a>
32. {:#ref-32} Li, Y., Du, Y., Zhou, K., et al. (2023). [Evaluating object hallucination in large vision-language models](https://arxiv.org/abs/2305.10355). *EMNLP 2023*. <a class="ref-back" href="#cite-34" aria-label="Вернуться к тексту">&#8617;</a>
{: .tfs-refs}

{% endraw %}
