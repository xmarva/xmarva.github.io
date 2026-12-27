---
layout: post
lang: ru
permalink: /ru/blog/2026/transformer-architectures-13-vlm/
title: "Как языковые модели читают картинки, от LLaVA до Qwen2-VL"
date: 2026-11-13 05:00:00
description: "Как VLM превращает картинку в токены: LLaVA-OneVision шаг за шагом, цена изображения в шести моделях, Qwen2-VL, чтение чеков и диаграмм при разном бюджете."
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

Сфотографируйте чек, спросите у чат-бота, сколько вы потратили, и он ответит числом из нижней строки. Отвечает языковая модель, а всё, что она знает, она узнала из текста.

Пока её обучали, она не видела ни одного пикселя, и всё-таки чек она читает. Значит, что-то превратило фотографию в вид, доступный языковой модели, и об этом «что-то» весь сегодняшний урок.

До 2023 года сильные модели зрения и языка (vision-language models, VLM) были большими стройками. Внутрь языковой модели вживляли новые слои и обучали их на десятках миллионов веб-страниц и сотнях миллионов картинок.

В апреле 2023 года статья из Висконсина и Microsoft свела всё это к рецепту, который университетская лаборатория могла повторить за день. Берём готовый зрительный энкодер, берём готовую языковую модель, а между ними ставим маленькую сеть: она превращает признаки картинки в векторы, которые языковая модель принимает, словно это слова<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Liu, H., Li, C., Wu, Q., &amp; Lee, Y. J. (2023). Visual instruction tuning. NeurIPS 2023.">1</a>]</sup>.

Модель назвали LLaVA, и большинство открытых VLM, вышедших с тех пор, повторяют её рецепт с вариациями. Среди них Qwen2-VL, InternVL, Gemma 3 и SmolVLM.

Почти все эти вариации вертятся вокруг одного числа. Картинка превращается в сотни или тысячи токенов, и каждый из них требует от языковой модели столько же вычислений и памяти, сколько слово.

Чек, прочитанный во всех подробностях, может занять больше токенов, чем всё это вступление. Всё, что вы сегодня увидите, придумано, чтобы потратить этот бюджет с толком: и плитки, и слитые вместе кусочки картинки (патчи), и позиции в трёх измерениях, и токены, которые выбрасывают прямо внутри модели.

<aside class="tldr" markdown="1">
<p class="tldr-label">Коротко</p>

Модель зрения и языка превращает картинку в векторы, которые языковая модель читает как токены. По рецепту LLaVA для этого нужен только проектор между предобученным энкодером и предобученной LLM. Вся остальная инженерия решает, во сколько токенов позволено обойтись картинке и какие из них оставить.

<div class="stats">
<div class="stat"><span class="stat-value">576</span><span class="stat-label">токенов на картинку в LLaVA-1.5, какого бы размера она ни была</span></div>
<div class="stat"><span class="stat-value">8721</span><span class="stat-label">токен тратит LLaVA-OneVision на одну фотографию чека самого частого размера</span></div>
<div class="stat"><span class="stat-value">28</span><span class="stat-label">пикселей в стороне квадрата, который в Qwen2-VL приходится на один токен</span></div>
</div>
</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/ru/hero-light.png" width="760" alt="Картинка превращается в токены, и языковая модель читает их вперемежку со словами. Фотография проходит через зрительный энкодер и становится сеткой векторов, по одному на патч. Маленький проектор приводит каждый вектор к ширине языковой модели. Эти токены изображения встают в промпт на место заглушки, между токенами текста, а языковая модель читает всю последовательность и отвечает словами" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/ru/hero-dark.png" width="760" alt="Картинка превращается в токены, и языковая модель читает их вперемежку со словами. Фотография проходит через зрительный энкодер и становится сеткой векторов, по одному на патч. Маленький проектор приводит каждый вектор к ширине языковой модели. Эти токены изображения встают в промпт на место заглушки, между токенами текста, а языковая модель читает всю последовательность и отвечает словами" loading="lazy">

**Что мы сделаем**

1. Возьмём 95 настоящих чеков из набора CORD и 100 столбчатых диаграмм, которые нарисуем сами и потому знаем на них каждое значение.
2. Проведём один чек через LLaVA-OneVision шаг за шагом: выбор плиток, энкодер, проектор, токены перевода строки и вставка в промпт. Всё это напишем с нуля и сверим с логитами самой модели.
3. Посмотрим на токены изображения глазами языковой модели: на что они похожи и во что превращаются от слоя к слою.
4. Узнаем цену картинки: сколько токенов тратят шесть моделей на одно и то же изображение четырёх размеров, чего это стоит и что видит на чеке модель, у которой цена постоянна.
5. Воспроизведём две идеи Qwen2-VL: картинка сохраняет свою форму, а позиции отсчитываются в трёх измерениях. Обе сверим с самой моделью.
6. Прочтём чеки и диаграммы с помощью Qwen2-VL, отпуская ей от 64 до 2048 токенов на картинку.
7. Выбросим часть токенов изображения прямо внутри модели, как делает FastV, проверим, лучше ли оставленные токены, чем взятые наугад, и выясним, что выгоднее: проредить большую картинку или просто прислать картинку поменьше.

**Что понадобится**: видеокарта. В Kaggle её включают через *Settings → Accelerator → GPU*, в Colab через *Runtime → Change runtime type → T4 GPU*. Ноутбук скачивает LLaVA-OneVision 0.5B (1,8 ГБ), Qwen2-VL 2B (4,4 ГБ) и тестовую часть CORD (234 МБ).

## Подготовка
{: id="setup"}

Маленький вспомогательный пакет `tfs` рисует графики и плашки с токенами и знает, где запущен ноутбук, в Kaggle, в Colab или у вас на компьютере. Всё, чему учит урок, написано в самом ноутбуке.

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

## 1. Чеки и диаграммы
{: id="1-receipts-and-charts"}

*Читать* труднее, чем узнавать, что изображено на фотографии, и это умение мы проверим на картинках двух видов. Первые из них настоящие. [CORD](https://huggingface.co/datasets/naver-clova-ix/cord-v2) содержит около тысячи чеков, сфотографированных в индонезийских магазинах и ресторанах. Набор выпустила компания Naver Clova, и каждое слово в нём обведено рамкой и размечено<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Park, S., Shin, S., Lee, B., et al. (2019). CORD: a consolidated receipt dataset for post-OCR parsing. Document Intelligence Workshop at NeurIPS 2019. Data: naver-clova-ix/cord-v2, CC BY 4.0.">2</a>]</sup>.

В тестовой части 100 чеков, и у 95 из них размечена итоговая сумма. Набор опубликован под лицензией [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), поэтому чеки можно показать прямо здесь.

Чеки устроят моделям честный экзамен: мятая бумага, мелкий шрифт, снимки под углом, размеры от миниатюры в телефоне до четырёх тысяч пикселей в высоту. Вопрос всегда один, сколько нужно заплатить, а ответом служит число, которое можно проверить точно.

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

Картинки второго вида мы сделаем сами. Это столбчатые диаграммы, в каждой от пяти до десяти столбцов, над каждым столбцом мелким шрифтом подписано его значение, а спрашиваем мы об одном из них. Раз диаграммы рисуем мы, то и ответы нам известны все до одного, нарисовать их можно сколько угодно, и ни одна модель не встречала их при обучении.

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

<img class="tfs-output" src="/assets/posts/arch/13/ru/output-01.png" alt="Три чека и диаграмма, на которых модели предстоит найти нужное число. На чеках итоговые суммы 60.000, 91000 и 28,000, на столбчатой диаграмме с восемью городами спрашивают о значении для Dakar, и оно равно 300" loading="lazy">

*Чеки: CORD (Naver Clova), CC BY 4.0. Диаграмма нарисована в этом ноутбуке.*

## 2. Три способа показать языковой модели картинку
{: id="2-three-ways-to-give-a-language-model-an-image"}

В любой модели зрения и языка есть зрительный энкодер и есть языковая модель, и весь вопрос в том, где им встретиться. Ответов пробовали три, вот в таком порядке.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/ru/designs-light.png" width="760" alt="Зрительный энкодер соединяют с языковой моделью тремя способами. При перекрёстном внимании, как в Flamingo и Llama 3.2 Vision, картинка в последовательность токенов не попадает, а к её признакам обращаются добавочные слои внутри языковой модели. В ресэмплере, как в BLIP-2 и первой Qwen-VL, картинку читает постоянный набор выученных запросов, и языковая модель получает постоянное число токенов, 32 или 256. С проектором, как в LLaVA и большинстве моделей после неё, токеном последовательности становится каждый вектор патча" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/ru/designs-dark.png" width="760" alt="Зрительный энкодер соединяют с языковой моделью тремя способами. При перекрёстном внимании, как в Flamingo и Llama 3.2 Vision, картинка в последовательность токенов не попадает, а к её признакам обращаются добавочные слои внутри языковой модели. В ресэмплере, как в BLIP-2 и первой Qwen-VL, картинку читает постоянный набор выученных запросов, и языковая модель получает постоянное число токенов, 32 или 256. С проектором, как в LLaVA и большинстве моделей после неё, токеном последовательности становится каждый вектор патча" loading="lazy">

**Перекрёстное внимание.** Для Flamingo в DeepMind заморозили языковую модель на 70 млрд параметров, а между её блоками вставили новые слои, которые обращаются к признакам картинки так же, как декодер переводчика обращается к своему энкодеру <sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Alayrac, J.-B., Donahue, J., Luc, P., et al. (2022). Flamingo: a visual language model for few-shot learning. NeurIPS 2022.">3</a>]</sup>.

Сама картинка в последовательность не попадает и токенов не стоит, зато каждый новый слой приносит новые веса, и обучают их на огромной смеси веб-страниц и пар из картинки и текста. Так до сих пор устроена Llama 3.2 Vision от Meta<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Llama Team, AI @ Meta (2024). The Llama 3 herd of models. arXiv.">4</a>]</sup>.

**Ресэмплер (resampler).** В BLIP-2 от Salesforce между замороженным энкодером и замороженной языковой моделью поставили маленький трансформер, Q-Former: 32 выученных вектора-запроса обращаются к картинке и превращаются в 32 токена для языковой модели<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Li, J., Li, D., Savarese, S., &amp; Hoi, S. (2023). BLIP-2: bootstrapping language-image pre-training with frozen image encoders and large language models. ICML 2023.">5</a>]</sup>.

В первой Qwen-VL ту же работу выполнял один слой перекрёстного внимания с 256 запросами<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Bai, J., Bai, S., Yang, S., et al. (2023). Qwen-VL: a versatile vision-language model for understanding, localization, text reading, and beyond. arXiv.">6</a>]</sup>. Цена картинки получается постоянной и небольшой, и столь же небольшим остаётся запас подробностей, которые переживут такое сжатие.

**Проектор.** В LLaVA поступили проще всего. Энкодер выдаёт по вектору на каждый патч, линейное отображение приводит этот вектор к ширине языковой модели, и он встаёт в последовательность как токен<sup class="cite">[<a href="#ref-1" id="cite-7" data-ref="1" aria-label="Источник 1: Liu, H., Li, C., Wu, Q., &amp; Lee, Y. J. (2023). Visual instruction tuning. NeurIPS 2023.">1</a>]</sup>. Сама мысль была не нова.

Создатели модели Frozen ещё раньше обучили энкодер изображений под языковую модель, которая сама оставалась замороженной <sup class="cite">[<a href="#ref-7" id="cite-8" data-ref="7" aria-label="Источник 7: Tsimpoukelli, M., Menick, J., Cabi, S., Eslami, S. M. A., Vinyals, O., &amp; Hill, F. (2021). Multimodal few-shot learning with frozen language models. NeurIPS 2021.">7</a>]</sup>, а осенью перед выходом LLaVA Мерулло с коллегами показали, что одного линейного отображения довольно, чтобы передать замороженной языковой модели увиденное энкодером<sup class="cite">[<a href="#ref-8" id="cite-9" data-ref="8" aria-label="Источник 8: Merullo, J., Castricato, L., Eickhoff, C., &amp; Pavlick, E. (2022). Linearly mapping from image to text space. ICLR 2023.">8</a>]</sup>.

Заслуга LLaVA в том, что для неё нашли, на чём это отображение учить. Сначала обучали один проектор, на 595 тысячах картинок с подписями, отобранных из набора CC3M, чтобы признаки картинки попадали туда, где языковая модель ждёт слова.

Потом проектор и языковую модель учили вместе на 158 тысячах бесед о фотографиях из COCO. Беседы сочинила GPT-4, причём самих снимков она не видела: ей дали только подписи и рамки вокруг предметов <sup class="cite">[<a href="#ref-9" id="cite-10" data-ref="9" aria-label="Источник 9: Datasets of the LLaVA line: LLaVA-Pretrain, LLaVA-Instruct-150K, LLaVA-OneVision-Data. PixMo: allenai/pixmo-cap, ODC-BY 1.0.">9</a>]</sup>. Подписи учат модель называть то, что она видит, а беседы научили её отвечать на вопросы об увиденном, и так она стала помощником.

Полгода спустя в LLaVA-1.5 линейное отображение сменилось двухслойным MLP, а энкодер стал получать картинки со стороной 336 пикселей. Учили её на 558 тысячах картинок с подписями<sup class="cite">[<a href="#ref-9" id="cite-11" data-ref="9" aria-label="Источник 9: Datasets of the LLaVA line: LLaVA-Pretrain, LLaVA-Instruct-150K, LLaVA-OneVision-Data. PixMo: allenai/pixmo-cap, ODC-BY 1.0.">9</a>]</sup>, а затем на смеси из 665 тысяч примеров. В смесь вошли те же беседы, задачи из академических наборов вроде ответов на вопросы по картинке и чтения текста на фотографиях и около 40 тысяч чисто текстовых бесед, чтобы языковая модель не разучилась разговаривать.

Всё обучение заняло около суток на одной машине с восемью A100<sup class="cite">[<a href="#ref-10" id="cite-12" data-ref="10" aria-label="Источник 10: Liu, H., Li, C., Li, Y., &amp; Lee, Y. J. (2024). Improved baselines with visual instruction tuning. CVPR 2024.">10</a>]</sup>. Модель сравнялась с теми, что учились на куда большем объёме данных, или обошла их, и проектор победил.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Проектор дёшево обучить, потому что самое трудное уже сделано до него. Энкодер знает, что изображено на картинке, языковая модель умеет об этом говорить, и проектору остаётся лишь переводить между двумя пространствами, которые сложились порознь.
</div>

Дальше урок пойдёт за проектором по двум главным линиям. В линии LLaVA большую картинку режут на плитки того размера, на котором обучали энкодер, а в линии Qwen переделали сам энкодер, чтобы он принимал картинки любой формы.

## 3. Чек проходит через LLaVA-OneVision шаг за шагом
{: id="3-a-receipt-through-llava-onevision-step-by-step"}

LLaVA-OneVision вышла в августе 2024 года и продолжает линию LLaVA<sup class="cite">[<a href="#ref-11" id="cite-13" data-ref="11" aria-label="Источник 11: Li, B., Zhang, Y., Guo, D., et al. (2024). LLaVA-OneVision: easy visual task transfer. arXiv.">11</a>]</sup>. В самой маленькой её версии энкодер SigLIP So400m, старший брат модели из урока 12, соединён двухслойным проектором с языковой моделью Qwen2 на 0,5 млрд параметров, а всего параметров около 0,9 млрд. Проведём через неё один чек и каждый шаг напишем сами.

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

**Шаг 1, сетка плиток.** SigLIP обучали на квадратах со стороной 384 пикселя, а чек высокий, узкий и порой во много раз больше такого квадрата.

С этим в линии LLaVA, начиная с LLaVA-NeXT, справляется приём *AnyRes*. Есть список сеток, составленных из плиток (tiles) по 384 пикселя, и из них выбирают ту, в которой картинка, подогнанная под размер сетки, потеряет меньше всего, а среди равных ту, где меньше места уйдёт на дополнение (padding)<sup class="cite">[<a href="#ref-12" id="cite-14" data-ref="12" aria-label="Источник 12: Liu, H., Li, C., Li, Y., et al. (2024). LLaVA-NeXT: improved reasoning, OCR, and world knowledge. Blog post.">12</a>]</sup>. Весь выбор занимает несколько строк.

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

Процессор, то есть код, который готовит вход для модели, сделал на одну плитку больше, чем есть в сетке. Первой идёт миниатюра: весь чек сжат в один квадрат со стороной 384 пикселя, чтобы модель одним взглядом охватила и его общий вид. Вот что она получает.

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

**Шаг 2, энкодер.** Каждая плитка проходит через SigLIP отдельно от других, как в уроке 12, и превращается в сетку векторов, по одному на патч. LLaVA-OneVision берёт выход последнего блока целиком, потому что токена класса, который пришлось бы отбросить, у SigLIP нет.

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

**Шаг 3, проектор.** Два линейных слоя с GELU между ними переводят каждый вектор патча из ширины SigLIP в ширину языковой модели. Вот и весь «перевод».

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

**Шаг 4, одна карта без дополнения и с переводом строки в каждом ряду.** Плитки сетки складываем обратно бок о бок, в одну карту из векторов патчей. Дальше с ней происходят три вещи, к которым модель приучена при обучении.

Ряды или столбцы, где нет ничего, кроме дополнения, отрезаются. Если векторов в карте и после этого заметно больше, чем дали бы девять плиток, она сжимается билинейной интерполяцией: это и означает `anyres_max_9` в конфигурации.

А в конец каждого ряда добавляется выученный вектор, *перевод строки* (newline). Языковая модель читает сплошную цепочку и по нему узнаёт, где кончился один ряд картинки и начался следующий.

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

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/ru/anyres-light.png" width="760" alt="LLaVA-OneVision режет картинку на плитки и собирает их признаки в одну карту. Изображение 768 на 1024 пикселя вписано в лучшую из сеток, 2 плитки в ширину и 3 в высоту по 384 пикселя, рядом миниатюра всего изображения. Каждая плитка даёт 27 на 27 векторов. Признаки плиток складывают в одну карту, отрезают ряды и столбцы, где только дополнение, сжимают слишком большую карту до девяти плиток и закрывают каждый ряд выученным вектором перевода строки. Изображение стоит 4744 токена: 729 за миниатюру и 73 ряда по 54 плюс перевод строки" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/ru/anyres-dark.png" width="760" alt="LLaVA-OneVision режет картинку на плитки и собирает их признаки в одну карту. Изображение 768 на 1024 пикселя вписано в лучшую из сеток, 2 плитки в ширину и 3 в высоту по 384 пикселя, рядом миниатюра всего изображения. Каждая плитка даёт 27 на 27 векторов. Признаки плиток складывают в одну карту, отрезают ряды и столбцы, где только дополнение, сжимают слишком большую карту до девяти плиток и закрывают каждый ряд выученным вектором перевода строки. Изображение стоит 4744 токена: 729 за миниатюру и 73 ряда по 54 плюс перевод строки" loading="lazy">

**Шаг 5, вставка в промпт.** Процессор уже написал в промпте по токену-заглушке на каждый токен изображения, который понадобится модели, и их число должно точно совпасть с нашим.

Токены промпта, как обычно, превращаются в эмбеддинги, на место заглушек встают наши векторы картинки, и языковая модель читает то, что получилось. Если все шаги выше сделаны верно, логиты выйдут те же, что у самой LLaVA-OneVision.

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

Обе разницы равны нулю. Проектор сводится к двум умножениям на матрицу, а токены изображения, собранные нами вручную, плитка за плиткой, ряд за рядом, перевод строки за переводом строки, в точности совпали с теми, что модель делает себе сама. Больше между энкодером и языковой моделью ничего нет.

На ответ стоит взглянуть ещё раз. В чеке написано *60.000*, и в Индонезии это шестьдесят тысяч рупий, а точка отделяет тысячи.

Модель ответила *60.00*. Цифры она прочла, но записала их как цену с центами, в том виде, какой преобладает в текстах, на которых она училась, и по дороге сумма уменьшилась в тысячу раз.

Дальше мы будем сравнивать ответы цифра за цифрой. Такое сравнение простит разделитель, *60,000* или *60.000*, но потерянного нуля не простит. Прочесть число ещё не значит знать, по каким правилам оно записано.

<p class="takeaway" markdown="1">Почти все токены, которые языковая модель здесь читает, пришли из картинки, а на текст остаётся пара дюжин. Вопрос превратился в сноску к изображению, а платить за каждый токен этого изображения приходится в каждом слое.</p>

## 4. Как выглядит токен изображения для языковой модели
{: id="4-what-an-image-token-looks-like-to-the-language-model"}

Проектор обучали помещать признаки картинки туда, где языковая модель сумеет ими воспользоваться. Напрашивается догадка, что он превратил их во что-то вроде слов, а патч, на котором видно *TOTAL* («итого»), оказался рядом с эмбеддингом слова «total».

Это можно проверить. Входные эмбеддинги языковой модели собраны в таблицу из 152 тысяч векторов, по одному на каждый токен словаря. С ними мы и сравним токены изображения.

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

Оба столбца говорят одно и то же. Токен изображения примерно в семьдесят раз длиннее эмбеддинга слова, и даже ближайшее из 152 тысяч слов ему почти чужое: косинус между ними всего 0,17. А слово из промпта находит себе близкого соседа с косинусом 0,69.

Среди слов токены изображения не живут. Они занимают собственную область пространства, далеко от начала координат. Так же, двумя отдельными облаками, держались картинки и подписи в уроке 12, где мы говорили о разрыве между модальностями (modality gap).

Сара Шветтман с коллегами проделали ту же проверку с проектором, который вёл в GPT-J. Слова, ближайшие к векторам картинок, оказались у них не осмысленнее слов, ближайших к случайным векторам<sup class="cite">[<a href="#ref-13" id="cite-15" data-ref="13" aria-label="Источник 13: Schwettmann, S., Chowdhury, N., Klein, S., Bau, D., &amp; Torralba, A. (2023). Multimodal neurons in pretrained text-only transformers. ICCV 2023 Workshops.">13</a>]</sup>. А Мустафа Шукор и Матьё Кор нашли, что внутри нескольких мультимодальных моделей токены картинок и токены текста лежат в разных узких конусах<sup class="cite">[<a href="#ref-14" id="cite-16" data-ref="14" aria-label="Источник 14: Shukor, M., &amp; Cord, M. (2024). Implicit multimodal alignment: on the generalization of frozen LLMs to multimodal inputs. NeurIPS 2024.">14</a>]</sup>.

Отсюда не следует, что языковая модель не способна их прочесть. Следует лишь, что она не читает их как *входные* слова. Точнее будет спросить, чем становится каждый токен изображения, пока поднимается по слоям языковой модели.

Отвечает на это *логит-линза* (logit lens). Берём скрытое состояние на любом слое, пропускаем его через последнюю нормализацию и выходную голову, словно слой был последним, и смотрим, какое слово модель предсказала бы<sup class="cite">[<a href="#ref-15" id="cite-17" data-ref="15" aria-label="Источник 15: nostalgebraist (2020). Interpreting GPT: the logit lens. LessWrong.">15</a>]</sup>.

Нео с коллегами проделали это с LLaVA и увидели, что в поздних слоях на местах картинки проступают названия предметов<sup class="cite">[<a href="#ref-16" id="cite-18" data-ref="16" aria-label="Источник 16: Neo, C., Ong, L., Torr, P., Geva, M., Krueger, D., &amp; Barez, F. (2024). Towards interpreting visual information processing in vision-language models. arXiv.">16</a>]</sup>. Для чеков вопрос звучит так: проступят ли на токенах изображения слова, которые на чеке напечатаны?

Посчитаем слой за слоем, у какой доли токенов изображения линза показывает одно из слов этого самого чека. Годятся слова от трёх букв, а все они известны из CORD. За случайный уровень примем долю таких слов во всём словаре.

Чтобы последовательности поместились в память T4, каждый чек уменьшим: ни одна его сторона не превысит 864 пикселей. На чек самого частого размера и тогда приходится около пяти тысяч токенов изображения.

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

<img class="tfs-output" src="/assets/posts/arch/13/ru/output-03.png" alt="Слова с чека проступают на токенах изображения только во второй половине модели. По горизонтали слой языковой модели, по вертикали доля токенов изображения, на которых логит-линза показывает слово с чека. До слоя 11 эта доля держится у случайного уровня, потом растёт, на слое 22 достигает 5,4 %, а в двух последних слоях снижается" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>peak at layer 22: 5.39% of image tokens, 320 times the chance level
words found at the peak, first receipt: [&#x27;tax&#x27;, &#x27;total&#x27;]</code></pre>

В первой половине модели не видно ничего: слова, которые линза находит на местах картинки, встречаются на чеке не чаще, чем при случайном совпадении.

Со слоя 12 доля растёт, и на слое 22 из 24 примерно каждый двадцатый токен изображения превращается в слово, напечатанное на его собственном чеке. Это в сотни раз чаще случайного.

В двух последних слоях доля снова падает, потому что скрытые состояния уже поворачивают к следующему токену ответа. У первого чека на пике видны слова *tax* («налог») и *total* («итого»), то есть подписи строк из того самого места чека, о котором и задан вопрос.

Пять процентов кажутся мелочью, но счёт здесь строгий. Токен засчитан, только если самое вероятное для него слово в точности совпало со словом на чеке, а большая часть токенов изображения покрывает поля, тени и стол под бумагой, где искать слова бесполезно.

Нео с коллегами, считая названия предметов на фотографиях COCO, получили 23,7 % у LLaVA-1.5 и 6,5 % у Qwen2-VL 2B. Наша модель, у которой в языковой части всего полмиллиарда параметров, на индонезийских чеках оказалась недалеко от последней.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Проектор не переводит пиксели в слова. Он подаёт языковой модели векторы из той области её пространства, где нет ни одного слова, и уже собственные слои модели, в самой её глубине, превращают их в нечто, что выходная голова читает как слова на странице.
</div>

## 5. Цена картинки
{: id="5-the-price-of-a-picture"}

Каждый токен изображения обходится во столько же, во сколько слово: он занимает строку в каждой матрице внимания и место в KV-кэше каждого слоя, а ещё требует своей доли вычислений в каждом блоке. Поэтому о любой модели зрения и языка первым делом стоит узнать, сколько токенов она тратит на картинку.

Процессоры это знают, остаётся их спросить. Дадим им пустые картинки четырёх размеров, как у маленькой квадратной фотографии, снимка экрана, большой фотографии и чека самого частого в CORD размера.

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

<img class="tfs-output" src="/assets/posts/arch/13/ru/output-04.png" alt="Одна и та же картинка стоит в разных моделях разного числа токенов. Для шести моделей показана цена картинки четырёх размеров. У LLaVA-1.5 она всегда 576 токенов, дороже всех LLaVA-OneVision, у которой чек занимает 8721 токен, а Qwen2-VL и Qwen2.5-VL берут за площадь, от 256 до 4015 токенов" loading="lazy">

Перед нами четыре способа назначать цену. LLaVA-1.5 берёт ровно 576 токенов хоть за миниатюру, хоть за плакат.

LLaVA-NeXT и LLaVA-OneVision режут картинку на плитки, и OneVision дороже всех при любом размере. Даже маленький квадрат обходится в 3699 токенов, потому что процессор растягивает его на сетку в две плитки на две. Причём больше всего токенов она потратила на чек, хотя большая фотография крупнее.

Высокий чек ложится на сетку в четыре плитки высотой и три шириной и чуть-чуть не дотягивает до порога, за которым OneVision сжимает карту. Большая фотография порог переходит, и её ужимают до девяти плиток.

Qwen2-VL и Qwen2.5-VL берут за площадь: 256 токенов за маленький квадрат, около четырёх тысяч за большую фотографию. Чуднее всех SmolVLM. Любую картинку она приводит к длинной стороне в 2048 пикселей и режет на плитки по 512, поэтому маленький квадрат, раздутый до 2048 на 2048, обходится дороже большой фотографии.

У постоянной цены есть своя обратная сторона. Процессор LLaVA-1.5, каким его настроили при переносе на Hugging Face, приводит короткую сторону картинки к 336 пикселям и вырезает квадрат из середины. Какой бы формы ни была фотография, модель увидит только центральный квадрат.

CORD сообщает, где на каждом чеке напечатан итог, поэтому мы можем посчитать, как часто он остаётся за бортом.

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

<img class="tfs-output" src="/assets/posts/arch/13/ru/output-05.png" alt="LLaVA-1.5 видит только квадрат из середины чека, и итог в него не попал. Слева чек размером 3024 на 4032 пикселя: малиновой рамкой обведён квадрат, который вырежет процессор, а бирюзовой строка с итогом чуть ниже квадрата. Справа то, что получает модель: картинка 336 на 336 пикселей" loading="lazy">

*Чек: CORD (Naver Clova), CC BY 4.0.*

На этом чеке квадрат кончается чуть выше самой важной строки. Модели достались все покупки и промежуточная сумма, а итог, обведённый бирюзовой рамкой, ей не достался. Итог целиком или частично выпал из квадрата у 14 чеков из 95, примерно у каждого седьмого, и потерян он раньше, чем модель прочла хоть один токен.

Саму LLaVA-1.5 обучали на картинках, дополненных до квадрата: чек при этом сохраняется весь, но уменьшается. А процессор в версии для Hugging Face картинку обрезает. Других выходов постоянная цена и не оставляет, и на длинном чеке у каждого своя потеря: обрезка лишает нас строк, дополнение лишает чёткости.

Сколько же стоит один токен? В памяти это KV-кэш из урока 8, где у каждого токена в каждом слое хранятся ключ и значение. Для языковой модели внутри Qwen2-VL 2B выходит вот что:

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

Для одной картинки это немного: чек занимает 39 МБ кэша на видеокарте с 16 ГБ. Но картинки имеют свойство накапливаться.

Чат с двадцатью фотографиями, PDF из пятидесяти сканированных страниц, минута видео по два кадра в секунду… Если считать по тысяче токенов на картинку, пятьдесят страниц дадут пятьдесят тысяч токенов, то есть около 1,4 ГБ кэша у этой модели на 2 млрд параметров и во много раз больше у крупной. А внимание, которое их читает, дорожает как квадрат их числа.

Каждая конструкция из этого урока по-своему отвечает на вопрос, сколько токенов заслуживает картинка и, главное, какие именно.

## 6. Qwen2-VL сохраняет форму картинки
{: id="6-qwen2-vl-an-image-that-keeps-its-shape"}

Qwen2-VL пошла другой дорогой<sup class="cite">[<a href="#ref-17" id="cite-19" data-ref="17" aria-label="Источник 17: Wang, P., Bai, S., Tan, S., et al. (2024). Qwen2-VL: enhancing vision-language model&#x27;s perception of the world at any resolution. arXiv.">17</a>]</sup>. Её авторы не стали резать картинку на плитки ради энкодера, который признаёт одни квадраты. Они обучили зрительный трансформер на 675 млн параметров, и он принимает картинку любой формы как есть. Держится это на двух идеях, и обе мы воспроизведём.

**Картинка сохраняет форму.** Процессор округляет каждую сторону до числа, кратного 28 пикселям, а потом подгоняет масштаб всей картинки так, чтобы её площадь осталась между двумя границами, `min_pixels` и `max_pixels`.

Энкодер режет её на патчи по 14 пикселей, а после его последнего блока *модуль слияния* (merger) соединяет каждый квадрат из 2×2 соседних патчей в один вектор, так что один токен покрывает 28×28 пикселей. Число токенов равно площади, делённой на 28², а площадь выбираем мы сами.

В новых версиях Transformers обе границы хранятся в настройке процессора `size` под именами `shortest_edge` и `longest_edge`, то есть «самая короткая сторона» и «самая длинная». Имена обманчивы: обе задают площадь в пикселях, и функция `qwen_inputs` ниже именно площадь в них и записывает.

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

Патчи приходят плоским списком, и каждый вытянут в 1176 чисел. Это три канала, 14×14 пикселей и два кадра, потому что тот же энкодер читает и видео, где два соседних кадра делят один патч, а неподвижная картинка просто повторяется дважды.

Границы важнее, чем кажется. С теми, что поставляются вместе с моделью, от 3136 до 12,8 млн пикселей, наши чеки заняли бы от 96 до 15 552 токенов каждый, а медианный 1426.

Дороже всех фотография размером 3024 на 4032 из раздела 5: в полном разрешении один чек занимает пятнадцать тысяч токенов. Поэтому, работая с такой моделью, бюджет задавайте прежде всего остального. Мы до конца урока будем задавать его всегда.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/ru/dynres-light.png" width="760" alt="Qwen2-VL сохраняет пропорции картинки, а сколько в ней будет токенов, решает бюджет. Стороны округляются до числа, кратного 28 пикселям, площадь удерживается в пределах бюджета. Энкодер режет картинку на патчи по 14 пикселей, модуль слияния соединяет каждые 2 на 2 патча в один токен, и токен покрывает 28 на 28 пикселей. Чек 864 на 1296 при бюджете 256 токенов уменьшается до 364 на 532 пикселя и занимает 247 токенов, при бюджете 1024 до 728 на 1092 и занимает 1014" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/ru/dynres-dark.png" width="760" alt="Qwen2-VL сохраняет пропорции картинки, а сколько в ней будет токенов, решает бюджет. Стороны округляются до числа, кратного 28 пикселям, площадь удерживается в пределах бюджета. Энкодер режет картинку на патчи по 14 пикселей, модуль слияния соединяет каждые 2 на 2 патча в один токен, и токен покрывает 28 на 28 пикселей. Чек 864 на 1296 при бюджете 256 токенов уменьшается до 364 на 532 пикселя и занимает 247 токенов, при бюджете 1024 до 728 на 1092 и занимает 1014" loading="lazy">

**Позиции в трёх измерениях.** Трансформер с вращательными позициями (урок 6) узнаёт место токена по одному-единственному числу. Картинке это не подходит: два соприкасающихся токена, один над другим, оказались бы на расстоянии в целый ряд токенов.

*M-RoPE* в Qwen2-VL даёт каждому токену три позиции: время, ряд и столбец. Те измерения каждой головы внимания, в которых происходит вращение, поделены на три группы, и каждая группа поворачивается по своей позиции. У токенов текста все три числа одинаковы, поэтому для текста ничего не меняется. Правило короткое, запишем его целиком.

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

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/ru/mrope-light.png" width="760" alt="Каждый токен в Qwen2-VL получает три позиции: время, ряд и столбец. У 4 токенов текста перед картинкой все три числа растут вместе, от 0 до 3. У картинки размером 3 на 4 токена время остаётся равным 4, ряды идут от 4 до 6, столбцы от 4 до 7, поэтому соседи на картинке остаются соседями и по позициям. Текст после картинки продолжает счёт с 8: к её началу прибавлена большая сторона, хотя токенов в ней 12" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/ru/mrope-dark.png" width="760" alt="Каждый токен в Qwen2-VL получает три позиции: время, ряд и столбец. У 4 токенов текста перед картинкой все три числа растут вместе, от 0 до 3. У картинки размером 3 на 4 токена время остаётся равным 4, ряды идут от 4 до 6, столбцы от 4 до 7, поэтому соседи на картинке остаются соседями и по позициям. Текст после картинки продолжает счёт с 8: к её началу прибавлена большая сторона, хотя токенов в ней 12" loading="lazy">

Наши три позиции совпали с позициями Qwen2-VL токен в токен. Интереснее всего последняя строка: в последовательности 1052 токена, а самая большая позиция равна 76.

Чек занял 1014 токенов изображения, а счётчик позиций продвинул всего на 39, по числу рядов в их сетке. Так вышло потому, что текст после картинки продолжает счёт с её первой позиции, к которой прибавлена большая сторона.

Картинка обходится языковой модели в тысячу мест во внимании и в памяти, но лишь в несколько десятков шагов позиции. Поэтому в длинном документе, полном изображений, текст не уезжает к позициям, которые модель при обучении почти не встречала.

## 7. Чтение по средствам
{: id="7-reading-under-a-budget"}

А теперь опыт, к которому шёл весь урок. В Qwen2-VL мы сами решаем, сколько токенов может стоить картинка. Значит, можно задать о чеках и диаграммах одни и те же вопросы при бюджете от 64 до 2048 токенов и посмотреть, что приносит каждый добавленный токен.

При 64 токенах чек превращается в миниатюру в пару сотен пикселей, при 2048 разборчив даже мелкий шрифт.

Ответы сверяем с правильными цифра за цифрой, поэтому «60,000», «60.000» и «Rp 60.000» одинаково засчитываются как 60000.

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

<img class="tfs-output" src="/assets/posts/arch/13/ru/output-06.png" alt="Диаграммы Qwen2-VL 2B безошибочно читает уже при 240 токенах, а с чеками не поднимается выше 88 %. По горизонтали число токенов изображения, потраченных на самом деле, шкала логарифмическая, по вертикали доля точных ответов. При самом малом бюджете верны 38 % ответов о чеках и 19 % ответов о диаграммах" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>our receipt, answer by budget: [(64, &#x27;100&#x27;), (128, &#x27;20000&#x27;), (256, &#x27;100,000&#x27;), (512, &#x27;100,000&#x27;), (1024, &#x27;72,000&#x27;), (2048, &#x27;100,000&#x27;)] | truth: 28,000</code></pre>

Две кривые рассказывают разное. Между 64 и 256 токенами диаграммы проходят путь от гадания до полной безошибочности и там остаются. Числа на них набраны одним и тем же ровным шрифтом на картинке шириной 800 пикселей, и, как только один токен покрывает всего несколько знаков, каждая подпись становится разборчивой.

К тому же диаграммы не идут дальше 522 токенов, своего собственного размера, потому что процессор никогда не увеличивает картинку ради того, чтобы выбрать весь бюджет.

Чеки круто поднимаются до 256 токенов, а дальше почти выравниваются: 82 % примерно при 250 токенах, 88 % примерно при 900 и ни одного нового верного ответа при 2048. Средний чек, правда, и занимает там всего 1324 токена, потому что многие чеки меньше бюджета.

Последние точки ещё и самые дорогие. При наименьшем бюджете ответ о чеке занимает около трети секунды, при наибольшем почти две.

<p class="takeaway" markdown="1">У Qwen2-VL 2B ответы о чеках перестают улучшаться примерно с тысячи токенов изображения, а ответы о диаграммах примерно с 250. Когда шрифт уже разборчив, лишний бюджет уходит на ожидание и точности не прибавляет.</p>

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

*Чек: CORD (Naver Clova), CC BY 4.0, строки вокруг итога в том разрешении, какое позволяет каждый бюджет.*

При 64 токенах чек занимает 168 на 252 пикселя, и вместо цифр на нём кляксы. При 256 читается каждая строка, в том числе *TOTAL SALES* («всего продаж») с числом 28 000, и всё-таки именно на этом чеке модель ошибается при любом бюджете.

Начиная с 256 токенов она называет 100 000, то есть деньги, которые отдал покупатель, и только при 1024 называет 72 000, то есть сдачу. Числа она читает, но выбирает не ту строку. Чем больше пикселей, тем легче читать, но пиксели не научат модель, какое из чисел в чеке зовётся итогом.

## 8. Прореживаем токены изображения внутри модели
{: id="8-dropping-image-tokens-inside-the-model"}

Если картинка стоит тысячу токенов, то, может быть, после первого взгляда на неё модели нужны уже не все?

Чэнь с коллегами измерили, куда уходит внимание LLaVA-1.5, и обнаружили, что после второго слоя токенам изображения его почти не достаётся. Их метод, FastV, на слое 2 выстраивает токены изображения по тому, сколько внимания они получают, отбрасывает нижнюю половину и ведёт через оставшиеся слои только то, что уцелело<sup class="cite">[<a href="#ref-18" id="cite-20" data-ref="18" aria-label="Источник 18: Chen, L., Zhao, H., Liu, T., et al. (2024). An image is worth 1/2 tokens after layer 2: plug-and-play inference acceleration for large vision-language models. ECCV 2024.">18</a>]</sup>.

По их данным, LLaVA-1.5 13B после этого тратит на 45 % меньше вычислений (FLOPs), а на тестах, которыми они пользовались, ничего не теряет.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/ru/pruning-light.png" width="760" alt="FastV отбрасывает часть токенов изображения после второго слоя. Через первые два слоя проходят все токены. На слое 2 токены изображения выстраивают по вниманию, которое они получают от других токенов, и дальше вместе со всеми токенами текста идут только те, которым его досталось больше всего. Они нарисованы ярко, а бледные отброшены. Для контроля столько же токенов изображения отбрасывают наугад" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/ru/pruning-dark.png" width="760" alt="FastV отбрасывает часть токенов изображения после второго слоя. Через первые два слоя проходят все токены. На слое 2 токены изображения выстраивают по вниманию, которое они получают от других токенов, и дальше вместе со всеми токенами текста идут только те, которым его досталось больше всего. Они нарисованы ярко, а бледные отброшены. Для контроля столько же токенов изображения отбрасывают наугад" loading="lazy">

Эти тесты большей частью спрашивали о том, что изображено на фотографии. С чтением иначе: единственный патч, на котором стоит итог, на слое 2 может и не показаться важным. Чтобы это проверить, нам нужен собственный цикл по слоям Qwen2-VL, потому что прореживание происходит посреди прямого прохода.

Этот цикл пропускает через первые слои всю последовательность, на слое 2 выстраивает токены изображения по важности и отбрасывает лишние, а через остальные слои ведёт уже укороченную последовательность. Потом он пишет ответ токен за токеном, и ранние слои в его кэше помнят все токены, а поздние только оставленные.

Сравним три правила отбора. Первое взято из FastV и смотрит, сколько внимания токен изображения в среднем получает от токенов, которым он виден. Второе проще и учитывает внимание одного лишь последнего токена промпта. Третье берёт столько же токенов наугад и служит контролем: любой метод такого рода обязан его превзойти.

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

Когда не отброшено ничего, наш цикл и библиотечный `generate` дают один и тот же ответ, значит, цикл верен. Теперь сам опыт: при бюджете в 1024 токена оставляем половину, четверть и десятую часть токенов изображения.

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

<img class="tfs-output" src="/assets/posts/arch/13/ru/output-08.png" alt="Прореживание портит чтение при любом правиле отбора. По горизонтали доля токенов изображения, оставленных после слоя 2, по вертикали доля точных ответов, слева о чеках, справа о диаграммах. Хуже всего внимание последнего токена. FastV на чеках держится чуть выше случайного выбора, а на диаграммах выигрывает у него, только пока остаётся половина токенов" loading="lazy">

Бросаются в глаза три вещи. Правило последнего токена везде худшее, оно уступает даже выбору наугад, а когда остаётся десятая часть токенов, верных ответов с ним нет вовсе.

Среднее внимание из FastV, пока остаётся половина, делает то, что обещали его авторы: 74 % верных ответов о чеках против 66 % у случайного выбора и 90 % о диаграммах против 75 %. Но чем больше токенов приходится выбросить, тем меньше толку от такого порядка. На диаграммах при четверти токенов FastV уже уступает случайному выбору, а при десятой части рушится, 2 % против 14 %.

Точности полной модели не сохраняет ни одно правило, даже при половине токенов. FastV на половине ничего не терял, но измеряли это на вопросах о том, что изображено на фотографии, где об одном и том же рассказывает множество патчей. А у итога, один раз напечатанного на чеке, запасной копии нет.

Времени здесь сберегается немного, около одной восьмой при половине токенов. Когда модель на 2 млрд параметров отвечает несколькими токенами, много времени уходит на зрительный энкодер, который отрабатывает целиком ещё до прореживания, и на цикл, где ответ пишется токен за токеном.

Почему правила так расходятся, видно по тому, какие токены каждое оставляет. Вот диаграмма и наш чек, от которых осталось по четверти токенов изображения, а отброшенные токены побледнели.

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

<img class="tfs-output" src="/assets/posts/arch/13/ru/output-09.png" alt="Каждое правило оставляет свою четверть токенов изображения. Вверху диаграмма, внизу чек, отброшенные токены побледнели. FastV сохранил верхушки высоких столбцов и часть текста на чеке, последний токен держится за чёрные края снимка и заливку столбцов, случайный выбор рассыпан ровно по всей картинке. На диаграмме оставлено 130 токенов из 522, на чеке 254 из 1014" loading="lazy">

*Чек: CORD (Naver Clova), CC BY 4.0. Диаграмма нарисована в этом ноутбуке.*

Эти картинки и объясняют кривые. Внимание последнего токена на слое 2 достаётся пустоте: на чеке это чёрные края фотографии и ровная серая полоса внизу, на диаграмме сплошная заливка столбцов.

FastV распоряжается своей четвертью лучше. Он подбирает верхушки высоких столбцов вместе с подписями и часть текста на чеке, но и у него изрядная доля уходит на тёмную кайму и серую полосу.

Случайный выбор оставляет редкую, зато равномерную пробу всего подряд, а в равномерной пробе чека есть кусочек каждой строки.

Известно, что трансформеры склонны собирать внимание на ровных пустых местах. Зрительные трансформеры складывают сведения обо всей картинке в несколько фоновых патчей с необычно большой нормой<sup class="cite">[<a href="#ref-19" id="cite-21" data-ref="19" aria-label="Источник 19: Darcet, T., Oquab, M., Mairal, J., &amp; Bojanowski, P. (2024). Vision Transformers need registers. ICLR 2024.">19</a>]</sup>, а языковые модели сосредоточивают внимание на нескольких токенах, почти лишённых смысла. Их называют *стоками внимания* (attention sinks)<sup class="cite">[<a href="#ref-20" id="cite-22" data-ref="20" aria-label="Источник 20: Xiao, G., Tian, Y., Chen, B., Han, S., &amp; Lewis, M. (2024). Efficient streaming language models with attention sinks. ICLR 2024.">20</a>]</sup>. Правило, которое выстраивает токены по полученному вниманию, находит такие места первыми.

Потратить на картинку меньше токенов можно и проще, и мы это уже измерили: достаточно прислать картинку поменьше. В таблице рядом с каждым прореженным запуском FastV стоит запуск из раздела 7, ближайший к нему по числу токенов изображения.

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

Маленькая картинка побеждает в каждой паре, и с самым большим отрывом там, где это важнее всего. При сотне токенов изображения уменьшенный чек прочитан верно в 74 % случаев, а полноразмерный, прореженный примерно до того же числа, в 23 %.

В большинстве пар на уменьшенную картинку приходилось чуть больше токенов, но такого разрыва это не объясняет. Выше 250 токенов кривая из раздела 7 почти плоская, а внизу, где она крутая, уменьшенный чек и при 55 токенах прочитан верно в 38 % случаев.

Уменьшая картинку, мы теряем подробности повсюду, но сохраняем каждую строку, а энкодер, который видел её целиком, укладывает в каждый токен всё, что может.

Прореживание сохраняет все подробности в оставленных токенах и ничего за их пределами, а отброшенная строка может оказаться единственной нужной. К тому же маленькая картинка и обходится дешевле, потому что сберегает ещё и работу энкодера.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Ловушка</p>

Метод, который отбрасывает токены, обязан обойти сразу двух соперников: случайный выбор стольких же токенов и ту же модель, которой дали картинку поменьше. Первого FastV на чеках обошёл на несколько пунктов, а на диаграммах обходил, только пока оставлял половину токенов. Второго не обошёл ни разу.
</div>

## 9. Модели зрения и языка сегодня
{: id="9-where-vision-language-models-are-today"}

**Линия Qwen.** Qwen2.5-VL сохранила переменное разрешение и удешевила его: из 32 блоков энкодера на всю картинку смотрят только четыре, а остальные ограничены окнами 112×112 пикселей. Время в позициях кадров видео теперь идёт по часам, а раньше его отмеряли числом кадров<sup class="cite">[<a href="#ref-21" id="cite-23" data-ref="21" aria-label="Источник 21: Bai, S., Chen, K., Liu, X., et al. (2025). Qwen2.5-VL technical report. arXiv.">21</a>]</sup>.

Qwen3-VL осенью 2025 года перешла на патчи по 16 пикселей, и один токен стал покрывать 32×32. Три группы M-RoPE в ней перемешаны по частотам вращения, так что и времени, и рядам, и столбцам достаются как быстрые частоты, так и медленные, а прежде каждой группе отводился один сплошной участок. Кроме того, признаки с трёх разных глубин энкодера подаются в первые слои языковой модели, и авторы называют это DeepStack<sup class="cite">[<a href="#ref-22" id="cite-24" data-ref="22" aria-label="Источник 22: Qwen Team (2025). Qwen3-VL technical report. arXiv.">22</a>]</sup>.

На этом отдельная линия кончилась. Начиная с Qwen3.5, выпущенной в феврале 2026 года, основные модели Qwen с самого начала обучают на картинках и тексте вместе, и никакой Qwen3.5-VL скачать нельзя, её не существует <sup class="cite">[<a href="#ref-23" id="cite-25" data-ref="23" aria-label="Источник 23: Qwen Team (2026). Qwen3.5 model card. Hugging Face.">23</a>]</sup>.

**Другие открытые семейства.** InternVL режет картинку на плитки, как LLaVA, только со стороной 448 пикселей, а затем приёмом *pixel shuffle* сворачивает каждый квадрат из 2×2 соседних векторов в один, и плитка обходится в 256 токенов вместо 1024<sup class="cite">[<a href="#ref-24" id="cite-26" data-ref="24" aria-label="Источник 24: Chen, Z., Wang, W., Tian, H., et al. (2024). How far are we to GPT-4V? Closing the gap to commercial multimodal models with open-source suites. arXiv.">24</a>]</sup>.

SmolVLM сворачивает квадраты 4×4 и тратит 64 токена на плитку в 512 пикселей, а самой маленькой её модели, на 256 млн параметров, хватает меньше гигабайта памяти<sup class="cite">[<a href="#ref-25" id="cite-27" data-ref="25" aria-label="Источник 25: Marafioti, A., Zohar, O., Farré, M., et al. (2025). SmolVLM: redefining small and efficient multimodal models. arXiv.">25</a>]</sup>.

Gemma 3 вернулась к постоянной цене. Любую картинку она приводит к размеру 896×896 и сжимает усреднением (pooling) до 256 токенов, а когда важны подробности, большую или вытянутую картинку можно разрезать на части с помощью настройки Pan & Scan<sup class="cite">[<a href="#ref-26" id="cite-28" data-ref="26" aria-label="Источник 26: Gemma Team (2025). Gemma 3 technical report. arXiv.">26</a>]</sup>.

**Откуда берутся данные.** Беседы для LLaVA написала GPT-4 по текстовым описаниям фотографий COCO. Для ShareGPT4V подробные описания 100 тысяч картинок составила GPT-4V, на них обучили отдельную модель, и та описала ещё 1,2 млн<sup class="cite">[<a href="#ref-27" id="cite-29" data-ref="27" aria-label="Источник 27: Chen, L., Li, J., Dong, X., et al. (2023). ShareGPT4V: improving large multi-modal models with better captions. arXiv. Data: Lin-Chen/ShareGPT4V, CC BY-NC 4.0.">27</a>]</sup>.

Более поздние смеси собраны из готовых сборников. The Cauldron объединяет 50 наборов данных о картинках и тексте, на нём учили Idefics2 от Hugging Face<sup class="cite">[<a href="#ref-28" id="cite-30" data-ref="28" aria-label="Источник 28: Laurençon, H., Tronchon, L., Cord, M., &amp; Sanh, V. (2024). What matters when building vision-language models? arXiv. Data: HuggingFaceM4/thecauldron.">28</a>]</sup>, а обучающая смесь LLaVA-OneVision открыта под именем [LLaVA-OneVision-Data](https://huggingface.co/datasets/lmms-lab/LLaVA-OneVision-Data). Многое из того, чему научились открытые модели, написали закрытые.

Molmo от Allen AI строили так, чтобы этого избежать. Для набора PixMo люди около минуты описывали каждую картинку вслух, чисто языковая модель превращала расшифровки в подписи, и ни одна модель зрения и языка к ним руки не приложила<sup class="cite">[<a href="#ref-29" id="cite-31" data-ref="29" aria-label="Источник 29: Deitke, M., Clark, C., Lee, S., et al. (2024). Molmo and PixMo: open weights and open data for state-of-the-art vision-language models. arXiv.">29</a>, <a href="#ref-9" id="cite-32" data-ref="9" aria-label="Источник 9: Datasets of the LLaVA line: LLaVA-Pretrain, LLaVA-Instruct-150K, LLaVA-OneVision-Data. PixMo: allenai/pixmo-cap, ODC-BY 1.0.">9</a>]</sup>.

**На чём их измеряют.** Тесты на чтение спрашивают о том же, о чём спрашивали мы. В [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) 20 882 диаграммы из Statista, Pew, Our World in Data и ОЭСР, а к ним 9 608 вопросов, которые написали люди, и 23 111, порождённых автоматически по текстовым описаниям диаграмм<sup class="cite">[<a href="#ref-30" id="cite-33" data-ref="30" aria-label="Источник 30: Masry, A., Long, D. X., Tan, J. Q., Joty, S., &amp; Hoque, E. (2022). ChartQA: a benchmark for question answering about charts with visual and logical reasoning. Findings of ACL 2022.">30</a>]</sup>.

В [DocVQA](https://www.docvqa.org/datasets/docvqa) 50 000 вопросов по 12 767 сканированным документам из архива UCSF Industry Documents Library<sup class="cite">[<a href="#ref-31" id="cite-34" data-ref="31" aria-label="Источник 31: Mathew, M., Karatzas, D., &amp; Jawahar, C. V. (2021). DocVQA: a dataset for VQA on document images. WACV 2021.">31</a>]</sup>. [TextVQA](https://huggingface.co/datasets/facebook/textvqa) спрашивает о тексте на 28 тысячах фотографий из Open Images<sup class="cite">[<a href="#ref-32" id="cite-35" data-ref="32" aria-label="Источник 32: Singh, A., Natarajan, V., Shah, M., et al. (2019). Towards VQA models that can read. CVPR 2019. Data: facebook/textvqa.">32</a>]</sup>.

[POPE](https://github.com/RUCAIBox/POPE) спрашивает, есть ли на фотографии из COCO тот или иной предмет, и выяснилось, что ранние модели отвечали «да» и о предметах, которых там не было. Так проявляются *галлюцинации*, известная беда моделей зрения и языка<sup class="cite">[<a href="#ref-33" id="cite-36" data-ref="33" aria-label="Источник 33: Li, Y., Du, Y., Zhou, K., et al. (2023). Evaluating object hallucination in large vision-language models. EMNLP 2023.">33</a>]</sup>.

**Лицензии.** Проверьте их прежде, чем строить что-нибудь на чужой модели. Qwen2-VL 2B, Qwen3-VL 2B, порт LLaVA-OneVision на Hugging Face и SmolVLM распространяются под Apache 2.0. У Qwen2.5-VL 3B исследовательская лицензия Qwen, она разрешает только некоммерческое использование.

Лицензия Llama 3.2 не даёт прав на её мультимодальные модели людям и компаниям из Европейского союза. У обучающих данных свои условия: каждая часть смеси сохраняет собственную лицензию, LLaVA-OneVision-Data предназначена только для исследований и образования, а подписи ShareGPT4V только для некоммерческих целей.

Вот паспорт LLaVA-OneVision 0.5B и семейное древо с ветвью этого урока:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/ru/passport-light.png" width="760" alt="Паспорт LLaVA-OneVision 0.5B умещается на такой же карточке. Модель опубликовала в августе 2024 года команда LLaVA, порт на Hugging Face распространяется под Apache 2.0. Зрительный энкодер, двухслойный проектор MLP и языковая модель-декодер, всего около 0,9 млрд параметров. Зрение: SigLIP so400m, плитки по 384 пикселя, в каждой 729 токенов. Язык: Qwen2 0.5B, 24 блока. Картинки: AnyRes, миниатюра и сетка плиток, в конце каждого ряда перевод строки. Обучение в три приёма: сначала проектор, потом одиночные картинки, потом смесь one-vision. Хороша для описания фотографий и коротких ответов на небольших устройствах. Не годится для плотных документов, для счёта и для фактов, которых не видно на картинке" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/ru/passport-dark.png" width="760" alt="Паспорт LLaVA-OneVision 0.5B умещается на такой же карточке. Модель опубликовала в августе 2024 года команда LLaVA, порт на Hugging Face распространяется под Apache 2.0. Зрительный энкодер, двухслойный проектор MLP и языковая модель-декодер, всего около 0,9 млрд параметров. Зрение: SigLIP so400m, плитки по 384 пикселя, в каждой 729 токенов. Язык: Qwen2 0.5B, 24 блока. Картинки: AnyRes, миниатюра и сетка плиток, в конце каждого ряда перевод строки. Обучение в три приёма: сначала проектор, потом одиночные картинки, потом смесь one-vision. Хороша для описания фотографий и коротких ответов на небольших устройствах. Не годится для плотных документов, для счёта и для фактов, которых не видно на картинке" loading="lazy">

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/ru/family-light.png" width="760" alt="На семейном древе выделена ветвь «картинка и язык», тринадцатый урок курса. Уроки с 1 по 12, от BERT до CLIP и SigLIP, уже пройдены, впереди Whisper и диффузия" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/ru/family-dark.png" width="760" alt="На семейном древе выделена ветвь «картинка и язык», тринадцатый урок курса. Уроки с 1 по 12, от BERT до CLIP и SigLIP, уже пройдены, впереди Whisper и диффузия" loading="lazy">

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
10. {:#ref-10} Liu, H., Li, C., Li, Y., & Lee, Y. J. (2024). [Improved baselines with visual instruction tuning](https://arxiv.org/abs/2310.03744). *CVPR 2024*. <a class="ref-back" href="#cite-12" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} Li, B., Zhang, Y., Guo, D., et al. (2024). [LLaVA-OneVision: easy visual task transfer](https://arxiv.org/abs/2408.03326). *arXiv*. <a class="ref-back" href="#cite-13" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Liu, H., Li, C., Li, Y., et al. (2024). [LLaVA-NeXT: improved reasoning, OCR, and world knowledge](https://llava-vl.github.io/blog/2024-01-30-llava-next/). Запись в блоге. <a class="ref-back" href="#cite-14" aria-label="Вернуться к тексту">&#8617;</a>
13. {:#ref-13} Schwettmann, S., Chowdhury, N., Klein, S., Bau, D., & Torralba, A. (2023). [Multimodal neurons in pretrained text-only transformers](https://arxiv.org/abs/2308.01544). *ICCV 2023 Workshops*. <a class="ref-back" href="#cite-15" aria-label="Вернуться к тексту">&#8617;</a>
14. {:#ref-14} Shukor, M., & Cord, M. (2024). [Implicit multimodal alignment: on the generalization of frozen LLMs to multimodal inputs](https://arxiv.org/abs/2405.16700). *NeurIPS 2024*. <a class="ref-back" href="#cite-16" aria-label="Вернуться к тексту">&#8617;</a>
15. {:#ref-15} nostalgebraist (2020). [Interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens). *LessWrong*. <a class="ref-back" href="#cite-17" aria-label="Вернуться к тексту">&#8617;</a>
16. {:#ref-16} Neo, C., Ong, L., Torr, P., Geva, M., Krueger, D., & Barez, F. (2024). [Towards interpreting visual information processing in vision-language models](https://arxiv.org/abs/2410.07149). *arXiv*. <a class="ref-back" href="#cite-18" aria-label="Вернуться к тексту">&#8617;</a>
17. {:#ref-17} Wang, P., Bai, S., Tan, S., et al. (2024). [Qwen2-VL: enhancing vision-language model's perception of the world at any resolution](https://arxiv.org/abs/2409.12191). *arXiv*. <a class="ref-back" href="#cite-19" aria-label="Вернуться к тексту">&#8617;</a>
18. {:#ref-18} Chen, L., Zhao, H., Liu, T., et al. (2024). [An image is worth 1/2 tokens after layer 2: plug-and-play inference acceleration for large vision-language models](https://arxiv.org/abs/2403.06764). *ECCV 2024*. <a class="ref-back" href="#cite-20" aria-label="Вернуться к тексту">&#8617;</a>
19. {:#ref-19} Darcet, T., Oquab, M., Mairal, J., & Bojanowski, P. (2024). [Vision Transformers need registers](https://arxiv.org/abs/2309.16588). *ICLR 2024*. <a class="ref-back" href="#cite-21" aria-label="Вернуться к тексту">&#8617;</a>
20. {:#ref-20} Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). [Efficient streaming language models with attention sinks](https://arxiv.org/abs/2309.17453). *ICLR 2024*. <a class="ref-back" href="#cite-22" aria-label="Вернуться к тексту">&#8617;</a>
21. {:#ref-21} Bai, S., Chen, K., Liu, X., et al. (2025). [Qwen2.5-VL technical report](https://arxiv.org/abs/2502.13923). *arXiv*. <a class="ref-back" href="#cite-23" aria-label="Вернуться к тексту">&#8617;</a>
22. {:#ref-22} Qwen Team (2025). [Qwen3-VL technical report](https://arxiv.org/abs/2511.21631). *arXiv*. <a class="ref-back" href="#cite-24" aria-label="Вернуться к тексту">&#8617;</a>
23. {:#ref-23} Qwen Team (2026). [Qwen3.5 model card](https://huggingface.co/Qwen/Qwen3.5-0.8B). *Hugging Face*. <a class="ref-back" href="#cite-25" aria-label="Вернуться к тексту">&#8617;</a>
24. {:#ref-24} Chen, Z., Wang, W., Tian, H., et al. (2024). [How far are we to GPT-4V? Closing the gap to commercial multimodal models with open-source suites](https://arxiv.org/abs/2404.16821). *arXiv*. <a class="ref-back" href="#cite-26" aria-label="Вернуться к тексту">&#8617;</a>
25. {:#ref-25} Marafioti, A., Zohar, O., Farré, M., et al. (2025). [SmolVLM: redefining small and efficient multimodal models](https://arxiv.org/abs/2504.05299). *arXiv*. <a class="ref-back" href="#cite-27" aria-label="Вернуться к тексту">&#8617;</a>
26. {:#ref-26} Gemma Team (2025). [Gemma 3 technical report](https://arxiv.org/abs/2503.19786). *arXiv*. <a class="ref-back" href="#cite-28" aria-label="Вернуться к тексту">&#8617;</a>
27. {:#ref-27} Chen, L., Li, J., Dong, X., et al. (2023). [ShareGPT4V: improving large multi-modal models with better captions](https://arxiv.org/abs/2311.12793). *arXiv*. Данные: [Lin-Chen/ShareGPT4V](https://huggingface.co/datasets/Lin-Chen/ShareGPT4V), CC BY-NC 4.0. <a class="ref-back" href="#cite-29" aria-label="Вернуться к тексту">&#8617;</a>
28. {:#ref-28} Laurençon, H., Tronchon, L., Cord, M., & Sanh, V. (2024). [What matters when building vision-language models?](https://arxiv.org/abs/2405.02246) *arXiv*. Данные: [HuggingFaceM4/the_cauldron](https://huggingface.co/datasets/HuggingFaceM4/the_cauldron). <a class="ref-back" href="#cite-30" aria-label="Вернуться к тексту">&#8617;</a>
29. {:#ref-29} Deitke, M., Clark, C., Lee, S., et al. (2024). [Molmo and PixMo: open weights and open data for state-of-the-art vision-language models](https://arxiv.org/abs/2409.17146). *arXiv*. <a class="ref-back" href="#cite-31" aria-label="Вернуться к тексту">&#8617;</a>
30. {:#ref-30} Masry, A., Long, D. X., Tan, J. Q., Joty, S., & Hoque, E. (2022). [ChartQA: a benchmark for question answering about charts with visual and logical reasoning](https://arxiv.org/abs/2203.10244). *Findings of ACL 2022*. <a class="ref-back" href="#cite-33" aria-label="Вернуться к тексту">&#8617;</a>
31. {:#ref-31} Mathew, M., Karatzas, D., & Jawahar, C. V. (2021). [DocVQA: a dataset for VQA on document images](https://arxiv.org/abs/2007.00398). *WACV 2021*. <a class="ref-back" href="#cite-34" aria-label="Вернуться к тексту">&#8617;</a>
32. {:#ref-32} Singh, A., Natarajan, V., Shah, M., et al. (2019). [Towards VQA models that can read](https://arxiv.org/abs/1904.08920). *CVPR 2019*. Данные: [facebook/textvqa](https://huggingface.co/datasets/facebook/textvqa). <a class="ref-back" href="#cite-35" aria-label="Вернуться к тексту">&#8617;</a>
33. {:#ref-33} Li, Y., Du, Y., Zhou, K., et al. (2023). [Evaluating object hallucination in large vision-language models](https://arxiv.org/abs/2305.10355). *EMNLP 2023*. <a class="ref-back" href="#cite-36" aria-label="Вернуться к тексту">&#8617;</a>
{: .tfs-refs}

{% endraw %}
