---
layout: post
lang: ru
permalink: /ru/blog/2026/transformer-architectures-11-vit/
title: "Vision Transformer читает картинку по кусочкам"
date: 2026-11-09 20:00:00
last_updated: 2026-11-10
description: "Трансформер придумали для текста, но он работает и с картинками, если разрезать их на квадраты. Правда, пока примеров мало, свёрточная сеть справляется лучше"
tags: [transformer-architectures, vision-transformer, vit, image-classification, dino, dinov2, eurosat, computer-vision]
categories: machine-learning
thumbnail: /assets/posts/arch/11/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/11/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Архитектуры трансформеров от BERT до диффузии</strong> · урок 11 из 15 · <a href="/teaching/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-11-vision-transformer">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a11_vit.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">код на GitHub</a></p>

Восемь лет нейросети распознавали картинки одним и тем же способом. От AlexNet в 2012 году и до 2020-го все серьёзные классификаторы изображений были свёрточными сетями (CNN): маленький фильтр проходит по всей картинке и в каждом месте считает одно и то же.

В такую сеть заранее заложены два допущения. Первое: соседние пиксели связаны между собой. Второе: узор значит одно и то же, где бы он ни был. Для фотографий верно и то и другое, поэтому CNN можно обучить всего на нескольких тысячах снимков.

В октябре 2020 года команда Google Brain обошлась без обоих. Она взяла энкодер трансформера из урока 1, почти такой же, как у BERT, разрезала картинку на квадраты по 16×16 пикселей, *патчи*, и подала их на вход так, будто это слова.

Статья так и называется: «Картинка стоит 16×16 слов». Способ сработал, только картинок для него нужно очень много. Свёрточные сети модель догнала, а потом и обошла, когда её обучили на 303 миллионах картинок из JFT-300M, внутренней коллекции Google.

Назвали модель *Vision Transformer*, или ViT. Картинку она превращает в *последовательность векторов*, такую же, какую слой эмбеддингов делает из текста, и дальше энкодер работает с ней как со словами. Сегодня ViT стоит почти во всех моделях, которые принимают на вход картинки, в том числе в моделях зрения и языка из урока 13.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/11/ru/hero-light.png" width="760" alt="Путь фотографии через ViT, от пикселей до названия класса. Снимок 224 на 224 пикселя режут на сетку 14 на 14 из квадратов по 16 пикселей. Каждый квадрат вытягивают в 768 чисел и переводят в вектор, тоже из 768 чисел, впереди ставят выученный токен класса, к каждому из 197 векторов прибавляют выученный вектор позиции. Последовательность проходит через двенадцать блоков энкодера, а выходной вектор токена класса попадает в линейный классификатор" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/11/ru/hero-dark.png" width="760" alt="Путь фотографии через ViT, от пикселей до названия класса. Снимок 224 на 224 пикселя режут на сетку 14 на 14 из квадратов по 16 пикселей. Каждый квадрат вытягивают в 768 чисел и переводят в вектор, тоже из 768 чисел, впереди ставят выученный токен класса, к каждому из 197 векторов прибавляют выученный вектор позиции. Последовательность проходит через двенадцать блоков энкодера, а выходной вектор токена класса попадает в линейный классификатор" loading="lazy">

**Что мы сделаем**

1. Проведём одну фотографию от пикселей до последовательности из 197 векторов, которую получает энкодер.
2. Напишем ViT на PyTorch, загрузим в него веса ViT-B/16 от Google (B значит base, «базовый», а 16 — сторона патча в пикселях) и сверим результат с Hugging Face.
3. Посмотрим, какие узоры выучил первый слой и что получилось из эмбеддингов позиций. Измерим, на каком расстоянии работает внимание, и узнаем, от каких частей фотографии зависит ответ.
4. Подадим модели картинки покрупнее, а для этого растянем эмбеддинги позиций.
5. Возьмём DINO, это ViT, обученный без единой метки, и посмотрим, как его внимание выделяет предметы на фотографиях.
6. Сравним четыре модели на спутниковых снимках Европы. Размеченных снимков для обучения дадим им от сотни до пятнадцати тысяч.

**Что понадобится**: видеокарта для последнего опыта. В Kaggle её включают в меню *Settings → Accelerator → GPU*, а в Colab в меню *Runtime → Change runtime type → T4 GPU*. Ноутбук скачает ViT-B/16 (346 МБ) в двух версиях и ещё два небольших ViT, обученных без разметки (по 90 МБ каждый). Плюс пять фотографий из общественного достояния и набор снимков EuroSAT (90 МБ).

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
import time
import urllib.request

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Пять фотографий
{: id="1-five-photographs"}

Бурый медведь ловит лосося у водопада Брукс на Аляске. Взлетает шаттл «Дискавери». На вулкане Килауэа бьёт фонтан лавы, у берегов штата Вашингтон выпрыгивает из воды косатка, а в Вайоминге завис у цветов рыжий колибри. Все снимки сделаны для федерального правительства США, поэтому они в общественном достоянии, и пользоваться ими может кто угодно.

```python
PHOTOS = ["bear", "shuttle", "lava", "orca", "hummingbird"]
# 960-pixel copies of the Wikimedia Commons files listed in the References, kept in
# the course's repository because Commons limits how often one address may download
BASE = (
    "https://raw.githubusercontent.com/"
    "mlsamurai/transformer-architectures/main/assets/photos/a11"
)


def fetch_photo(name):
    data = urllib.request.urlopen(f"{BASE}/{name}.jpg").read()
    return Image.open(io.BytesIO(data)).convert("RGB")


photos = {}
for name in PHOTOS:
    photos[name] = fetch_photo(name)

fig, axes = plt.subplots(1, len(photos), figsize=(12, 2.8))
for ax, (key, photo) in zip(axes, photos.items()):
    ax.imshow(photo)
    ax.set_title(f"{key}, {photo.width}×{photo.height}", fontsize=10)
    ax.axis("off")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/ru/output-01.png" alt="Пять фотографий, с которыми мы работаем в этом уроке. Медведь с лососем в пасти, взлетающий шаттл, красный фонтан лавы, косатка в прыжке и колибри у розовых цветов; над каждым снимком стоит его размер в пикселях" loading="lazy">

## 2. Как фотография становится последовательностью
{: id="2-from-pixels-to-a-sequence-step-by-step"}

Возьмём медведя и превратим его в тот самый тензор, который получает энкодер. Размеры будут как у ViT-B/16.

**Шаг 1. Один размер и один масштаб для всех.** Модель обучали на картинках 224×224, поэтому до такого размера сжимают любую фотографию. Пропорции при этом не сохраняют.

У каждого пикселя три целых числа от 0 до 255, для красного, зелёного и синего. Их делят на 255, а потом *нормализуют*: вычитают среднее и делят на стандартное отклонение. У этой модели и среднее, и отклонение равны 0,5 для всех каналов, поэтому значения оказываются между −1 и 1:

$$x_{c,i,j} = \frac{\text{пиксель}_{c,i,j} / 255 - 0{,}5}{0{,}5}.$$

```python
SIZE, PATCH, MEAN, STD = 224, 16, 0.5, 0.5


def to_tensor(photo, size=SIZE, mean=MEAN, std=STD):
    small = photo.resize((size, size), Image.BILINEAR)
    pixels = torch.tensor(np.asarray(small), dtype=torch.float32)  # (height, width, 3)
    pixels = (
        pixels.permute(2, 0, 1) / 255
    )  # channels first: (3, height, width), from 0 to 1
    mean = torch.tensor(mean).reshape(-1, 1, 1)
    std = torch.tensor(std).reshape(-1, 1, 1)
    return (pixels - mean) / std


x = to_tensor(photos["bear"])
print("one photo as a tensor:", tuple(x.shape))
print(f"values from {x.min():.2f} to {x.max():.2f}")

fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), gridspec_kw={"width_ratios": [1, 1, 1.4]})
axes[0].imshow(photos["bear"])
axes[0].set_title(f"original, {photos['bear'].width}×{photos['bear'].height}", fontsize=10)
axes[1].imshow((x.permute(1, 2, 0) * STD + MEAN).clamp(0, 1))
axes[1].set_title("resized to 224×224", fontsize=10)
for channel, color in zip(range(3), [COLORS["dec"], COLORS["enc"], COLORS["att"]]):
    axes[2].hist(
        x[channel].flatten(), bins=60, color=color, alpha=0.6, label="RGB"[channel]
    )
axes[2].set_title("the 3 × 224 × 224 numbers after normalising", fontsize=10)
axes[2].legend(frameon=False)
axes[0].axis("off")
axes[1].axis("off")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>one photo as a tensor: (3, 224, 224)
values from -0.96 to 1.00</code></pre>

<img class="tfs-output" src="/assets/posts/arch/11/ru/output-02.png" alt="Медведь до сжатия, после него и в виде чисел. Слева исходный снимок 960 на 767 пикселей, в середине он же, сжатый до 224 на 224, справа гистограмма нормализованных значений красного, зелёного и синего каналов с высоким пиком у светлого края" loading="lazy">

Медведь немного похудел. Но модель и обучали на таких же сплющенных картинках. Всего на вход идёт 150 528 чисел, а высокий пик у светлого края гистограммы — это белая вода.

**Шаг 2. Режем на патчи.** В картинке 224×224 помещается 14 × 14 = 196 квадратов по 16×16 пикселей. Вычислять тут нечего, надо только переставить числа: разбить высоту на 14 строк, ширину на 14 столбцов и вытянуть каждый квадрат в одну цепочку.

```python
def patchify(x, p=PATCH):
    channels, height, width = x.shape
    x = x.reshape(channels, height // p, p, width // p, p)  # (3, 14, 16, 14, 16)
    x = x.permute(
        1, 3, 0, 2, 4
    )  # (14, 14, 3, 16, 16): grid row, grid column, then the patch
    return x.reshape((height // p) * (width // p), channels * p * p)  # (196, 768)


patches = patchify(x)
print("patches:", tuple(patches.shape))
print("numbers in one patch: 3 × 16 × 16 =", 3 * PATCH * PATCH)
```

<pre class="tfs-printed" markdown="0"><code>patches: (196, 768)
numbers in one patch: 3 × 16 × 16 = 768</code></pre>

Вот эта сетка поверх фотографии:

```python
grid = SIZE // PATCH
shown = (x.permute(1, 2, 0) * STD + MEAN).clamp(0, 1)
fig = plt.figure(figsize=(12, 4.2))
ax = fig.add_axes([0.0, 0.0, 0.32, 1.0])
ax.imshow(shown)
for k in range(1, grid):
    ax.axhline(k * PATCH - 0.5, color="white", linewidth=0.6)
    ax.axvline(k * PATCH - 0.5, color="white", linewidth=0.6)
red = COLORS["dec"]
first_rows = plt.Rectangle((-0.5, -0.5), SIZE, 2 * PATCH, fill=False, color=red, lw=2)
ax.add_patch(first_rows)
ax.set_title("a 14 × 14 grid of 16-pixel squares; the first two rows in red", fontsize=10)
ax.axis("off")
for k in range(2 * grid):
    row, col = divmod(k, grid)
    tile = shown[row * PATCH : (row + 1) * PATCH, col * PATCH : (col + 1) * PATCH]
    tile_ax = fig.add_axes(
        [0.35 + (k % grid) * 0.046, 0.62 - (k // grid) * 0.3, 0.042, 0.25]
    )
    tile_ax.imshow(tile)
    tile_ax.set_xticks([])
    tile_ax.set_yticks([])
    tile_ax.set_title(str(k), fontsize=7)
caption = "patches 0 to 27 of 196, in reading order; the sequence goes on row by row"
fig.text(0.35, 0.05, caption, fontsize=10, color=COLORS["muted"])
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/ru/output-03.png" alt="Фотографию режут на квадраты и читают их подряд, как строки на странице. Поверх медведя лежит сетка 14 × 14, красной рамкой обведены две верхние строки, справа их квадраты выложены в порядке чтения, с 0 по 27" loading="lazy">

В PyTorch такая нарезка уже есть и называется `unfold`. Окно сдвигается по картинке, и если шаг равен его ширине, получаются те же самые патчи в том же порядке:

```python
unfolded = F.unfold(x[None], kernel_size=PATCH, stride=PATCH)[0].T  # (196, 768)
print("unfold against reshape, max difference:", (unfolded - patches).abs().max().item())
```

<pre class="tfs-printed" markdown="0"><code>unfold against reshape, max difference: 0.0</code></pre>

**Шаг 3. Один патч как 768 чисел.** Для нас патч — это маленькая картинка. Модель получает его как один длинный вектор: сначала 256 красных значений, потом 256 зелёных и 256 синих. Вот патч 50, в который попал глаз медведя, и его вектор, нарисованный полосой:

```python
k = 50  # row 3, column 8: the bear's eye
row, col = divmod(k, grid)
tile = shown[row * PATCH : (row + 1) * PATCH, col * PATCH : (col + 1) * PATCH]
fig = plt.figure(figsize=(12, 2.6))
ax = fig.add_axes([0.0, 0.05, 0.16, 0.85])
ax.imshow(tile, interpolation="nearest")
ax.set_title(f"patch {k}: row {row}, column {col}", fontsize=10)
ax.axis("off")
ax = fig.add_axes([0.2, 0.25, 0.79, 0.5])
greys = LinearSegmentedColormap.from_list("greys", [COLORS["ink"], COLORS["card"]])
ax.imshow(patches[k][None], aspect="auto", cmap=greys, interpolation="nearest")
for edge in [256, 512]:
    ax.axvline(edge - 0.5, color=COLORS["dec"], linewidth=1.5)
ax.set_yticks([])
ax.set_xticks([128, 384, 640], ["256 red values", "256 green values", "256 blue values"])
ax.set_title("the same patch as the 768-number vector the model reads", fontsize=10)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/ru/output-04.png" alt="Медвежий глаз, каким его видит человек и каким получает модель. Слева квадрат 16 на 16 пикселей, строка 3, столбец 8, если считать с нуля. Справа те же значения вытянуты в 768 чисел, и две красные линии отделяют друг от друга красный, зелёный и синий каналы" loading="lazy">

**Шаг 4. Эмбеддинг патча.** Слово превращается в вектор через таблицу эмбеддингов: для токена номер 1723 из неё берут строку 1723. У патча номера нет. Зато он уже и сам *вектор* из 768 чисел, поэтому ViT умножает его на выученную матрицу $$E$$ и прибавляет смещение (bias):

$$z_i = E\,p_i + b, \qquad E \in \mathbb{R}^{D \times 768}.$$

Здесь $$D$$ — ширина модели, то есть длина векторов, с которыми работает энкодер. У ViT-B/16 она тоже равна 768, но это просто совпадение. В патче столько чисел, потому что 3 × 16 × 16 = 768, а ширину выбрали авторы. У ViT-B/32 из следующего урока в патче 3072 числа, а $$D$$ по-прежнему 768.

С текстом, если разобраться, почти то же самое. Взять из таблицы строку $$t$$ — всё равно что умножить таблицу на вектор one-hot, в котором одни нули и только на месте $$t$$ единица. ViT тоже умножает матрицу на вектор, просто в этом векторе пиксели.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/11/ru/embedding-light.png" width="760" alt="Слово и патч становятся векторами одним и тем же способом. Наверху номер токена выбирает строку в таблице эмбеддингов. Внизу патч, вытянутый в 768 чисел, умножают на выученную матрицу, прибавляют смещение и получают вектор той же ширины, что и эмбеддинг слова" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/11/ru/embedding-dark.png" width="760" alt="Слово и патч становятся векторами одним и тем же способом. Наверху номер токена выбирает строку в таблице эмбеддингов. Внизу патч, вытянутый в 768 чисел, умножают на выученную матрицу, прибавляют смещение и получают вектор той же ширины, что и эмбеддинг слова" loading="lazy">

В опубликованном коде эта матрица записана как свёртка с 768 фильтрами размером 16×16 и шагом 16. Результат тот же. Каждый фильтр прикладывают к каждому патчу ровно один раз, а это и есть умножение патча на строку матрицы. Проверим на настоящих весах.

```python
from transformers import ViTConfig, ViTForImageClassification

REPO = "google/vit-base-patch16-224"
if SMOKE:  # a small model with random weights stands in for Google's
    small = ViTConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4)
    small.intermediate_size, small.num_labels = 128, 1000
    torch.manual_seed(0)
    reference = ViTForImageClassification(small).eval()
    vit_config = small.to_dict()
    reference.save_pretrained(WORK_DIR / "vit-small")  # saved under the checkpoints' names
    hf_weights = load_file(str(WORK_DIR / "vit-small" / "model.safetensors"))
else:
    reference = ViTForImageClassification.from_pretrained(REPO).eval()
    vit_config = json.load(open(hf_hub_download(REPO, "config.json")))
    hf_weights = load_file(hf_hub_download(REPO, "model.safetensors"))
conv_weight = hf_weights[
    "vit.embeddings.patch_embeddings.projection.weight"
]  # (768, 3, 16, 16)
conv_bias = hf_weights["vit.embeddings.patch_embeddings.projection.bias"]
print("the convolution's weight:", tuple(conv_weight.shape))

E = conv_weight.reshape(
    conv_weight.shape[0], -1
)  # (768, 768): one flattened filter per row
as_matrix = patches @ E.T + conv_bias  # (196, 768)
as_conv = F.conv2d(x[None], conv_weight, conv_bias, stride=PATCH)  # (1, 768, 14, 14)
as_conv = as_conv.flatten(2)[0].T  # (196, 768)
print("patch vectors:", tuple(as_matrix.shape))
print(
    "matrix against convolution, max difference:",
    f"{(as_matrix - as_conv).abs().max():.1e}",
)
```

<pre class="tfs-printed" markdown="0"><code>the convolution&#x27;s weight: (768, 3, 16, 16)
patch vectors: (196, 768)
matrix against convolution, max difference: 9.5e-06</code></pre>

Разница около одной стотысячной, это погрешность округления. Так что свёртка здесь — просто быстрый способ записать умножение на матрицу. В CNN соседние окна перекрываются, а здесь никогда.

**Шаг 5. Токен класса и позиции.** Осталось добавить токен класса и эмбеддинги позиций. И то и другое модель выучила сама.

*Токен класса* — это один выученный вектор, одинаковый для всех картинок, его ставят в начало последовательности. В каждом слое он через внимание получает данные от всех патчей, как токен [CLS] у BERT. По его выходу классификатор и решает, что на картинке.

Потом к каждому из 197 векторов прибавляют выученный *эмбеддинг позиции*, для каждого места свой. Без него внимание не отличит первый патч от последнего.

```python
cls_token = hf_weights["vit.embeddings.cls_token"]  # (1, 1, 768)
positions = hf_weights["vit.embeddings.position_embeddings"]  # (1, 197, 768)
sequence = torch.cat([cls_token[0], as_matrix], dim=0)  # (197, 768)
sequence = sequence + positions[0]
print("class token:", tuple(cls_token.shape), " positions:", tuple(positions.shape))
print("the sequence the encoder reads:", tuple(sequence.shape))

# negative numbers in teal, positive in rose, zero white
ends = [COLORS["enc"], COLORS["card"], COLORS["dec"]]
signed = LinearSegmentedColormap.from_list("signed", ends)
fig, ax = plt.subplots(figsize=(11, 2.6))
ax.imshow(
    sequence.T[:96], aspect="auto", cmap=signed, vmin=-3, vmax=3, interpolation="nearest"
)
ax.set_xlabel("position in the sequence: 0 is the class token, 1 to 196 the patches")
ax.set_ylabel("first 96 of 768")
ax.set_title("The bear, as the encoder sees it: 197 columns of 768 numbers", fontsize=10)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>class token: (1, 1, 768)  positions: (1, 197, 768)
the sequence the encoder reads: (197, 768)</code></pre>

<img class="tfs-output" src="/assets/posts/arch/11/ru/output-05.png" alt="Таким медведя получает энкодер. Столбцов 197, по одному на токен класса и на каждый патч, и в каждом показаны первые 96 чисел из 768. Отрицательные числа бирюзовые, положительные малиновые" loading="lazy">

Дальше работает энкодер, знакомый нам по уроку 1: двенадцать блоков с вниманием и полносвязным слоем (MLP), последняя нормализация и линейный слой, на вход которому идёт выход токена класса.

А правда ли, что без позиций энкодеру всё равно, где лежит патч? Проверим: перемешаем 196 патчей, как будто фотографию разрезали на кусочки и собрали как попало. И сделаем так дважды, с выученными позициями и совсем без них. Но для этого нужен энкодер, поэтому сначала напишем его.

## 3. ViT на PyTorch
{: id="3-the-vit-in-pytorch"}

В блоке энкодера нормализация слоя стоит *перед* вниманием и перед полносвязным слоем, как в GPT-2, а у BERT она стояла после них. Полносвязный слой расширяется до 3072 чисел, и функция активации в нём GELU, как в BERT. Ещё слой может сохранять веса внимания, они понадобятся в разделе 4.

```python
class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads, self.head_dim = heads, d // heads
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(d, d)
        self.value = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.keep = False
        self.weights = None

    def forward(self, x):
        b, n, d = x.shape
        q = self.query(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        if self.keep:  # the slow way, to see the weights
            weights = (q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)).softmax(-1)
            self.weights = weights.detach()
            out = weights @ v
        else:
            out = F.scaled_dot_product_attention(q, k, v)
        return self.out(out.transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    def __init__(self, d, heads, hidden, eps):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, eps=eps)
        self.attn = Attention(d, heads)
        self.norm2 = nn.LayerNorm(d, eps=eps)
        self.fc1 = nn.Linear(d, hidden)
        self.fc2 = nn.Linear(hidden, d)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
```

Модель повторяет пять шагов из раздела 2, а потом идут блоки. Последовательность собирает метод `tokens`, а `encode` пропускает через блоки любую, какую ему дадут, хоть с перемешанными патчами.

```python
class ViT(nn.Module):
    def __init__(self, c, classes, image_size=None):
        super().__init__()
        d, p = c["hidden_size"], c["patch_size"]
        grid = (image_size or c["image_size"]) // p
        eps = c.get("layer_norm_eps", 1e-6)
        self.patch_embed = nn.Conv2d(3, d, kernel_size=p, stride=p)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, grid * grid + 1, d))
        heads, hidden = c["num_attention_heads"], c["intermediate_size"]
        self.blocks = nn.ModuleList(
            [Block(d, heads, hidden, eps) for _ in range(c["num_hidden_layers"])]
        )
        self.norm = nn.LayerNorm(d, eps=eps)
        self.head = nn.Linear(d, classes)

    def tokens(self, pixels):
        x = self.patch_embed(pixels).flatten(2).transpose(1, 2)  # (batch, 196, d)
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], dim=1)  # (batch, 197, d)
        return x + self.pos

    def encode(self, x):
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, pixels):
        return self.head(self.encode(self.tokens(pixels))[:, 0])
```

В файле с весами слои называются не так, как у нас, поэтому напишем функцию, которая переводит одни имена в другие. Она пригодится и для остальных ViT в этом уроке.

```python
def rename(state):
    short = {
        "embeddings.patch_embeddings.projection": "patch_embed",
        "embeddings.cls_token": "cls",
        "embeddings.position_embeddings": "pos",
        "layernorm": "norm",
        "classifier": "head",
    }
    inside = {
        "attention.attention.": "attn.",
        "attention.output.dense": "attn.out",
        "layernorm_before": "norm1",
        "layernorm_after": "norm2",
        "intermediate.dense": "fc1",
        "output.dense": "fc2",
    }
    out = {}
    for key, value in state.items():
        key = key.removeprefix("vit.")
        if key.startswith("pooler."):
            continue  # a layer this checkpoint's classifier never used
        if key.startswith("encoder.layer."):
            number, rest = key.removeprefix("encoder.layer.").split(".", 1)
            for theirs, ours in inside.items():
                rest = rest.replace(theirs, ours)
            out[f"blocks.{number}.{rest}"] = value
            continue
        for theirs, ours in short.items():
            if key.startswith(theirs):
                key = ours + key[len(theirs) :]
        out[key] = value
    return out
```

Сравним нашу модель с моделью Hugging Face сразу на всех пяти фотографиях.

```python
labels = {int(k): v.split(",")[0] for k, v in vit_config["id2label"].items()}
vit = ViT(vit_config, len(labels))
vit.load_state_dict(rename(hf_weights), strict=True)
vit.eval()

batch = torch.stack([to_tensor(photo) for photo in photos.values()])
with torch.no_grad():
    ours = vit(batch)
    theirs = reference(pixel_values=batch).logits
print("batch:", tuple(batch.shape), " logits:", tuple(ours.shape))
print("max difference from Hugging Face:", f"{(ours - theirs).abs().max().item():.1e}")
```

<pre class="tfs-printed" markdown="0"><code>batch: (5, 3, 224, 224)  logits: (5, 1000)
max difference from Hugging Face: 0.0e+00</code></pre>

Разница ноль, совпало до последнего бита. Теперь можно перемешивать патчи. В таблице ответ модели на каждую фотографию и его вероятность.

```python
torch.manual_seed(SEED)
order = torch.randperm(grid * grid)


def predict(with_positions, shuffled):
    x = vit.patch_embed(batch).flatten(2).transpose(1, 2)
    if shuffled:
        x = x[:, order]
    x = torch.cat([vit.cls.expand(len(batch), -1, -1), x], dim=1)
    if with_positions:
        x = x + vit.pos
    with torch.no_grad():
        probs = vit.head(vit.encode(x)[:, 0]).softmax(-1)
    return probs


rows = []
for with_positions in [True, False]:
    for shuffled in [False, True]:
        probs = predict(with_positions, shuffled)
        row = {"positions": "learned" if with_positions else "removed"}
        row["patches"] = "shuffled" if shuffled else "in order"
        for name, p in zip(photos, probs):
            row[name] = f"{labels[p.argmax().item()]} {p.max().item():.0%}"
        rows.append(row)
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">positions</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">patches</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">bear</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">shuttle</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">lava</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">orca</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">hummingbird</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">learned</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">in order</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">brown bear 100%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">space shuttle 100%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">volcano 100%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">killer whale 100%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">hummingbird 100%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">learned</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">shuffled</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">brown bear 83%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">projectile 58%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">volcano 100%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">kite 26%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">hummingbird 28%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">removed</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">in order</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">golden retriever 50%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">honeycomb 65%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">volcano 43%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">black stork 14%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">bulbul 18%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">removed</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">shuffled</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">golden retriever 50%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">honeycomb 65%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">volcano 43%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">black stork 14%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">bulbul 18%</td></tr></tbody></table></div>

Без позиций (`removed`) ответы на патчи по порядку (`in order`) и на перемешанные (`shuffled`) *совпадают* до последней цифры. Для энкодера это просто набор квадратов, и узнать, где какой лежал, ему неоткуда.

Да ещё и ответы неверные на четырёх фотографиях из пяти: модель обучали с позициями, а мы их убрали. Медведя она приняла за золотистого ретривера. А шаттл за пчелиные соты, с вероятностью 65 %.

С позициями (`learned`) перемешивание вредит не всем фотографиям одинаково. Медведя и лаву модель называет верно в любом порядке, колибри тоже, но уже без уверенности. А разрезанный на куски шаттл для неё просто какой-то снаряд (`projectile`), и косатка превратилась в хищную птицу, коршуна (`kite`).

Насир с соавторами в 2021 году писали, что ViT хорошо переносит такое перемешивание. На наших пяти фотографиях это верно только отчасти, для медведя и лавы. Видимо, узор меха или лавы целиком помещается внутри одного патча.

А это по пять самых вероятных ответов на каждую целую фотографию:

```python
probs = ours.softmax(-1)
fig, axes = plt.subplots(
    2, len(photos), figsize=(13, 4.8), gridspec_kw={"height_ratios": [1.2, 1]}
)
for k, photo in enumerate(photos.values()):
    axes[0, k].imshow(photo.resize((SIZE, SIZE)))
    axes[0, k].axis("off")
    top = probs[k].topk(5)
    names = [labels[i.item()][:18] for i in top.indices][::-1]
    axes[1, k].barh(names, top.values.flip(0).numpy(), color=COLORS["att"])
    axes[1, k].set_xlim(0, 1)
    axes[1, k].tick_params(labelsize=8)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/ru/output-06.png" alt="Модель уверена в каждом ответе. Бурый медведь, шаттл, вулкан, косатка и колибри получили вероятность, близкую к единице, а следующие четыре догадки, например барибал или ракета, ничтожную" loading="lazy">

## 4. Чему научилась модель
{: id="4-what-the-model-learned"}

**Первый слой.** В нём 768 фильтров, и каждый можно нарисовать как маленькую картинку, узор, на который этот фильтр отвечает сильнее всего. Рассматривать все 768 долго. Поэтому возьмём, как и авторы статьи о ViT, главные компоненты фильтров, то есть направления, вдоль которых фильтры различаются сильнее всего.

```python
filters = vit.patch_embed.weight.detach().reshape(vit.patch_embed.weight.shape[0], -1)
centered = filters - filters.mean(dim=0)
_, _, directions = torch.linalg.svd(centered, full_matrices=False)
n_show = min(28, directions.shape[0])
fig, axes = plt.subplots(4, 7, figsize=(8.4, 4.8))
for k, ax in enumerate(axes.flat):
    ax.axis("off")
    if k >= n_show:
        continue
    picture = directions[k].reshape(3, PATCH, PATCH).permute(1, 2, 0)
    picture = (picture - picture.min()) / (picture.max() - picture.min())
    ax.imshow(picture, interpolation="nearest")
fig.suptitle("The 28 main directions of ViT-B/16's patch filters", fontsize=11)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/ru/output-07.png" alt="Узоры первого слоя ViT-B/16: цветные пятна, пары противоположных цветов и мелкие детали. Показаны 28 главных направлений, вдоль которых различаются его фильтры; среди узоров есть полоски и точки" loading="lazy">

Похожие узоры бывают и в первом слое CNN, ими удобно описывать маленький квадрат из обычной фотографии.

**Позиции.** О том, что патчи стоят сеткой, модели при обучении никто не говорил. Сравним эмбеддинг каждой позиции со всеми 196 по косинусному сходству и нарисуем результат маленькими картами. Позиции возьмём через одну, иначе карт будет слишком много:

```python
pos = vit.pos[0, 1:].detach()
similarity = F.cosine_similarity(pos[:, None], pos[None], dim=-1)
similarity = similarity.reshape(grid, grid, grid, grid)
step = 2  # every second row and column, so that the maps stay readable
picked = list(range(0, grid, step))
fig, axes = plt.subplots(len(picked), len(picked), figsize=(7.6, 7.6))
for a, i in enumerate(picked):
    for b, j in enumerate(picked):
        axes[a, b].imshow(
            similarity[i, j], cmap=signed, vmin=-1, vmax=1, interpolation="nearest"
        )
        axes[a, b].set_xticks([])
        axes[a, b].set_yticks([])
fig.suptitle(
    "Each map: one grid position against all 196, by cosine similarity", fontsize=11
)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/ru/output-08.png" alt="Каждая позиция сильнее всего похожа на соседей по сетке, по строке и по столбцу. На каждой карте одна позиция сравнивается со всеми 196: малиновым отмечено сходство, бирюзовым его противоположность. Карты стоят в том же порядке, что и сами позиции, поэтому самое яркое место сдвигается от карты к карте вправо и вниз" loading="lazy">

Для модели это был просто список из 196 мест, а она сама выучила, какие из них соседи по строке и по столбцу. Авторы ViT пробовали и эмбеддинги позиций, сразу рассчитанные на два измерения, но выигрыша не нашли. По картинке понятно почему.

**Дальность внимания.** Откуда голова берёт данные, из соседних патчей или со всей картинки? Посчитаем для каждой *среднюю дальность внимания*. Это среднее расстояние в пикселях от патча до всех остальных, и чем больше внимания достаётся патчу, тем больше его вес в этом среднем.

```python
for block in vit.blocks:
    block.attn.keep = True
with torch.no_grad():
    vit(batch)
centres = (
    torch.stack(
        torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij"), dim=-1
    )
    .reshape(-1, 2)
    .float()
    * PATCH
)
pixels_apart = torch.cdist(centres, centres)  # (196, 196)
distance = []
for block in vit.blocks:
    w = block.attn.weights[:, :, 1:, 1:]  # patches to patches, without the class token
    w = w / w.sum(-1, keepdim=True)
    distance.append((w * pixels_apart).sum(-1).mean(dim=(0, 2)))  # one number per head
distance = torch.stack(distance)  # (layers, heads)

fig, ax = plt.subplots(figsize=(7, 3.6))
for layer in range(distance.shape[0]):
    ax.scatter(
        [layer] * distance.shape[1], distance[layer], s=18, color=COLORS["att"], alpha=0.8
    )
ax.set_xlabel("layer")
ax.set_ylabel("mean attention distance, pixels")
ax.set_title("Every dot is one head, averaged over the five photos")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/ru/output-09.png" alt="В последних слоях у всех голов средняя дальность внимания большая. Каждая точка отмечает среднюю дальность внимания одной головы в пикселях, усреднённую по пяти фотографиям. В первых слоях точки разбросаны примерно от 0 до 115, в последнем собрались около 120" loading="lazy">

В первых слоях головы очень разные. У одних почти всё внимание остаётся рядом, на расстоянии одного-двух патчей, как у свёртки. У других оно уже распределено по всей картинке: если раздать его всем патчам поровну, средняя дальность будет около 116 пикселей. CNN так может только через много слоёв.

О том же писали и авторы ViT. В CNN опору на соседние пиксели закладывают заранее, а здесь часть голов выучила её сама.

**От чего зависит ответ.** Можно посмотреть, каким патчам достаётся внимание токена класса. Но по одному слою судить нельзя, ведь слоёв двенадцать, и в каждом токен смешивается с остальными.

Учесть их все помогает *развёртка внимания* (attention rollout, Абнар и Зёйдема, 2020). Матрицы внимания всех слоёв перемножают, а в готовом произведении берут строку токена класса. Но сначала каждую матрицу усредняют по головам и пополам смешивают с единичной, чтобы учесть остаточную связь.

```python
n = batch.shape[0]
rollout = torch.eye(grid * grid + 1).repeat(n, 1, 1)
for block in vit.blocks:
    a = block.attn.weights.mean(dim=1)  # (photos, 197, 197), averaged over heads
    a = 0.5 * a + 0.5 * torch.eye(grid * grid + 1)  # the residual path
    a = a / a.sum(-1, keepdim=True)
    rollout = a @ rollout
    block.attn.keep = False
maps = rollout[:, 0, 1:].reshape(n, grid, grid)

violet = to_rgb(COLORS["att"])
# from clear to violet, laid over the photo
glow = LinearSegmentedColormap.from_list("glow", [(*violet, 0.0), (*violet, 0.9)])
fig, axes = plt.subplots(1, n, figsize=(13, 2.9))
for k, photo in enumerate(photos.values()):
    heat = (maps[k] / maps[k].max()).numpy()
    axes[k].imshow(photo.resize((SIZE, SIZE)).convert("L"), cmap=greys, alpha=0.75)
    axes[k].imshow(
        heat, cmap=glow, extent=(0, SIZE, SIZE, 0), interpolation="bilinear"
    )
    axes[k].set_title(labels[ours[k].argmax().item()], fontsize=10)
    axes[k].axis("off")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/ru/output-10.png" alt="Чем гуще фиолетовый цвет, тем больше внимания токена класса досталось этому месту, если верить развёртке. На чёрно-белых копиях пяти фотографий выделены голова медведя и рыба, корпус шаттла, тело косатки и птица, а у вулкана цвет разлит почти по всему снимку. Над каждой фотографией стоит ответ модели" loading="lazy">

Где на снимке предмет, модели никто не говорил, и всё-таки на четырёх фотографиях из пяти внимание собралось на нём. Огненный шлейф шаттла намного больше корпуса, а внимания ему почти не досталось.

Способ этот грубый: развёртка перемножает усреднённые матрицы, а полносвязные слои вообще не учитывает.

## 5. Растягиваем позиции под картинку побольше
{: id="5-a-bigger-image-and-stretched-positions"}

Чем больше пикселей приходится на предмет, тем лучше, поэтому авторы ViT дообучали свои модели на картинках 384×384. Патчи остаются прежними, сетка вырастает до 24 × 24, и токенов становится 577.

Менять приходится только эмбеддинги позиций, они выучены для сетки 14 × 14. Авторы их *интерполировали*: разложили 196 векторов в картинку 14 × 14 с 768 каналами и растянули её до нужного размера. В уроке 9 мы так же растягивали позиции языковой модели, только там они шли в одну линию.

```python
def stretch_positions(pos, new_grid):
    cls_pos, grid_pos = pos[:, :1], pos[:, 1:]
    old_grid = int(grid_pos.shape[1] ** 0.5)
    d = grid_pos.shape[-1]
    grid_pos = grid_pos.reshape(1, old_grid, old_grid, d).permute(
        0, 3, 1, 2
    )  # (1, d, 14, 14)
    grid_pos = F.interpolate(
        grid_pos, size=(new_grid, new_grid), mode="bicubic", align_corners=False
    )
    grid_pos = grid_pos.permute(0, 2, 3, 1).reshape(1, new_grid * new_grid, d)
    return torch.cat([cls_pos, grid_pos], dim=1)


BIG = 384
big = ViT(vit_config, len(labels), image_size=BIG)
weights = rename(hf_weights)
weights["pos"] = stretch_positions(weights["pos"], BIG // PATCH)
big.load_state_dict(weights, strict=True)
big.eval()
big_batch = torch.stack([to_tensor(photo, size=BIG) for photo in photos.values()])
with torch.no_grad():
    big_probs = big(big_batch).softmax(-1)
print("tokens at 224:", grid * grid + 1, " at 384:", (BIG // PATCH) ** 2 + 1)
for k, name in enumerate(photos):
    small_answer = f"{labels[probs[k].argmax().item()]} {probs[k].max():.0%}"
    big_answer = f"{labels[big_probs[k].argmax().item()]} {big_probs[k].max():.0%}"
    print(f"{name:12} 224: {small_answer:28} 384: {big_answer}")
```

<pre class="tfs-printed" markdown="0"><code>tokens at 224: 197  at 384: 577
bear         224: brown bear 100%              384: brown bear 100%
shuttle      224: space shuttle 100%           384: space shuttle 100%
lava         224: volcano 100%                 384: volcano 100%
orca         224: killer whale 100%            384: killer whale 100%
hummingbird  224: hummingbird 100%             384: hummingbird 100%</code></pre>

Мы не дообучали модель ни одного шага, патчей у неё стало почти втрое больше, а ответы такие же уверенные. Правда, фотографии у нас лёгкие. Растянутые позиции только похожи на те, с которыми модель обучали, поэтому авторы ViT ещё недолго дообучали её на новом размере.

Чем крупнее картинка, тем длиннее последовательность, а стоимость внимания растёт как квадрат этой длины. Посчитаем, сколько миллиардов операций (`GFLOPs`) уходит на одну картинку и какая их доля приходится на внимание (`attention's share`):

```python
cost = []
d, layers = vit_config["hidden_size"], vit_config["num_hidden_layers"]
for size in [224, 384, 512]:
    for p in [32, 16, 14, 8]:
        n_tokens = (size // p) ** 2 + 1
        linear = (
            layers * n_tokens * 12 * d * d * 2
        )  # projections and the MLP, two flops a weight
        attention = layers * 2 * n_tokens * n_tokens * d * 2  # scores and the weighted sum
        cost.append(
            {
                "image": size,
                "patch": p,
                "tokens": n_tokens,
                "GFLOPs": (linear + attention) / 1e9,
                "attention's share": attention / (linear + attention),
            }
        )
table(pd.DataFrame(cost), digits=2)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">image</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">patch</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">GFLOPs</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">attention&#x27;s share</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">224</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">224</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">197</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34.89</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.04</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">224</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">257</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">46.09</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.05</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">224</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">785</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">156.06</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">384</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">145</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25.41</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.03</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">384</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">577</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">110.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.11</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">384</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">730</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">143.65</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">384</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,305</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">587.41</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.33</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">257</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">46.09</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.05</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,025</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">212.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.18</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,297</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">282.33</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.22</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,097</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,314.73</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.47</td></tr></tbody></table></div>

При 224 пикселях и патчах по 16 на внимание уходит 4 % операций, а при 512 пикселях и патчах по 8 уже почти половина. Поэтому в нынешних чат-моделях зрительные энкодеры и не берут патчи меньше 14 или 16 пикселей. Стоит уменьшить сторону патча вдвое, и последовательность станет вчетверо длиннее.

## 6. ViT, обученный без меток
{: id="6-attention-that-finds-objects-without-labels"}

До сих пор модель училась по меткам, то есть по названиям классов ImageNet. А в 2021 году Матильда Карон с коллегами из Facebook AI обучила несколько ViT вообще *без* меток, с помощью самодистилляции.

Сетей в ней две, ученик и учитель. Ученик получает маленький фрагмент фотографии, учитель большой, и ученик учится выдавать на своём то же, что учитель на своём. А откуда взять учителя? Это копия самого ученика, только обновляется она медленно.

Метод назвали DINO, и у него обнаружилось свойство, которого никто не добивался: внимание токена класса в последнем слое выделяло предметы на фотографиях. Обычно этому (задача называется сегментацией) учат отдельно, по размеченным маскам.

Малый ViT от DINO с патчами по 8 пикселей устроен так же, как наш, поэтому его веса загружаются в наш класс. Нормализация у него обычная для ImageNet, среднее и отклонение для каждого канала свои.

```python
DINO = "facebook/dino-vits8"
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
if SMOKE:
    dino_config = {**vit_config, "patch_size": 8, "num_attention_heads": 4}
    dino = ViT(dino_config, 1)
else:
    dino_config = json.load(open(hf_hub_download(DINO, "config.json")))
    dino = ViT(dino_config, 1)
    dino_state = rename(load_file(hf_hub_download(DINO, "model.safetensors")))
    missing = dino.load_state_dict(dino_state, strict=False)
    print("only the classifier is missing:", missing.missing_keys)
dino.eval()

dino_batch = []
for photo in photos.values():
    dino_batch.append(to_tensor(photo, mean=IMAGENET_MEAN, std=IMAGENET_STD))
dino_batch = torch.stack(dino_batch)
last = dino.blocks[-1].attn
last.keep = True
with torch.no_grad():
    dino.encode(dino.tokens(dino_batch))
last.keep = False
side = SIZE // dino_config["patch_size"]
heads = last.weights[:, :, 0, 1:].reshape(
    len(photos), -1, side, side
)  # (photos, heads, 28, 28)
print("one map per head:", tuple(heads.shape))
```

<pre class="tfs-printed" markdown="0"><code>only the classifier is missing: [&#x27;head.weight&#x27;, &#x27;head.bias&#x27;]
one map per head: (5, 6, 28, 28)</code></pre>

Не нашлось только весов классификатора, но он нам и не нужен. Возьмём четыре фотографии и нарисуем внимание токена класса в последнем слое, по карте на каждую из шести голов:

```python
shades = LinearSegmentedColormap.from_list("shades", [COLORS["card"], COLORS["att"]])
show = ["bear", "shuttle", "orca", "hummingbird"]
fig, axes = plt.subplots(len(show), heads.shape[1] + 1, figsize=(13, 2.1 * len(show)))
for r, name in enumerate(show):
    k = list(photos).index(name)
    axes[r, 0].imshow(photos[name].resize((SIZE, SIZE)))
    for h in range(heads.shape[1]):
        axes[r, h + 1].imshow(heads[k, h], cmap=shades, interpolation="nearest")
        if r == 0:
            axes[r, h + 1].set_title(f"head {h}", fontsize=10)
    for ax in axes[r]:
        ax.axis("off")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/ru/output-11.png" alt="Шесть голов последнего слоя DINO выделяют на фотографиях разные части. Слева фотографии медведя, шаттла, косатки и колибри, правее карта внимания каждой головы на сетке 28 на 28. У голов 0 и 3 внимание почти всё на предмете, а у головы 1 и на фоне" loading="lazy">

У большинства голов внимание собралось на предмете, и видно это с точностью до клетки в 8 пикселей: тело и плавники косатки, шаттл и край его шлейфа, голова медведя и рыба. Чтобы сопоставлять фрагменты одной и той же фотографии, полезно отличать предмет от фона, вот внимание этому и научилось.

В 2023 году Meta обучила DINOv2, по той же идее, но уже на 142 миллионах отобранных картинок. Теперь многие системы зрения начинают с её признаков.

## 7. Спутниковые снимки, когда меток мало
{: id="7-land-use-from-orbit-with-few-labels"}

В наборе EuroSAT 27 000 снимков со спутников Sentinel-2 Европейского космического агентства. Каждый снимок, 64×64 пикселя, показывает квадрат со стороной 640 метров.

Классов десять, это виды землепользования. С лесом, реками или шоссе всё понятно. А вот поля делятся на однолетние культуры (например, пшеница) и многолетние (например, фруктовые сады), и отдельно от них идут пастбища и травянистая растительность.

Хельбер с коллегами выложили набор в 2019 году под лицензией MIT. На ImageNet такие снимки совсем не похожи. Поможет ли здесь предобучение?

```python
EUROSAT = "hf://datasets/timm/eurosat-rgb/data/{}-00000-of-00001.parquet"


def load_split(split, limit=None):
    frame = pd.read_parquet(EUROSAT.format(split))
    if limit:
        frame = frame.groupby("label").head(limit)
    images = []
    for record in frame["image"]:
        images.append(np.asarray(Image.open(io.BytesIO(record["bytes"])).convert("RGB")))
    images = torch.tensor(np.stack(images)).permute(0, 3, 1, 2)  # (n, 3, 64, 64), uint8
    names = [i.split("_")[0] for i in frame["image_id"]]
    return images, torch.tensor(frame["label"].values), names


train_images, train_labels, train_names = load_split("train", 30 if SMOKE else None)
test_images, test_labels, _ = load_split("test", 10 if SMOKE else None)
classes = {}
for label, name in zip(train_labels.tolist(), train_names):
    classes[label] = name
classes = [classes[k] for k in sorted(classes)]
print("train:", tuple(train_images.shape), " test:", tuple(test_images.shape))
print("classes:", ", ".join(classes))

fig, axes = plt.subplots(2, 10, figsize=(13, 3))
for c in range(10):
    picks = (train_labels == c).nonzero()[:2, 0]
    for r, i in enumerate(picks.tolist()):
        axes[r, c].imshow(train_images[i].permute(1, 2, 0))
        axes[r, c].axis("off")
    axes[0, c].set_title(classes[c], fontsize=8)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>train: (16200, 3, 64, 64)  test: (5400, 3, 64, 64)
classes: AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake</code></pre>

<img class="tfs-output" src="/assets/posts/arch/11/ru/output-12.png" alt="Так выглядят из космоса десять классов EuroSAT, по два снимка на каждый. Поля разлинованы полосами, лес и вода выглядят ровными пятнами, шоссе пересекает снимок наискосок, а жилые кварталы и промышленные зоны пестрят крышами" loading="lazy">

Сравним четыре модели. Каждую обучим на 10, на 100 и на 1620 размеченных снимках на класс (где столько не наберётся, возьмём все, что есть):

1. **Предобученный ViT-B/16.** Его обучали на 14 миллионах картинок ImageNet-21k, и веса мы берём те, что были *до* обучения на 1000 классов ImageNet. Дообучим его целиком, а снимки в 64 пикселя увеличим для него до 224.
2. **Маленький ViT с нуля.** В нём шесть блоков шириной 192. Патчи по 8 пикселей, поэтому из снимка в 64 пикселя получается 64 патча.
3. **Маленькая CNN с нуля.** Параметров у неё примерно столько же, блоков свёрток четыре. И в неё заложены те самые допущения о картинках (inductive bias), от которых отказался ViT.
4. **Линейный классификатор поверх DINOv2** (linear probe). Малая DINOv2 заморожена и превращает каждый снимок в вектор, а обучается только линейный слой после неё.

Первым трём снимки даём с аугментацией: случайно отражаем и поворачиваем на целое число четвертей оборота. Лес из космоса остаётся лесом, с какой стороны ни посмотри. Для DINOv2 признаки считаются один раз, по снимкам как есть.

```python
def augment(images):
    flip = torch.rand(len(images), device=images.device) < 0.5
    images = torch.where(flip[:, None, None, None], images.flip(-1), images)
    turns = random.randint(0, 3)
    return torch.rot90(images, turns, dims=(-2, -1))


def normalise(images, size, mean, std):
    x = images.float() / 255
    if size != x.shape[-1]:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    mean = torch.tensor(mean, device=x.device).reshape(1, -1, 1, 1)
    std = torch.tensor(std, device=x.device).reshape(1, -1, 1, 1)
    return (x - mean) / std


class SmallCNN(nn.Module):
    def __init__(self, classes, width=64):
        super().__init__()
        layers = []
        channels = 3
        for k in range(4):
            out = width * 2 ** min(k, 2)
            layers += [
                nn.Conv2d(channels, out, 3, padding=1),
                nn.BatchNorm2d(out),
                nn.GELU(),
            ]
            layers += [nn.Conv2d(out, out, 3, padding=1), nn.BatchNorm2d(out), nn.GELU()]
            layers += [nn.MaxPool2d(2)]
            channels = out
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(channels, classes)

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(-2, -1)))


SMALL_VIT = {
    "hidden_size": 192,
    "num_hidden_layers": 6,
    "num_attention_heads": 3,
    "intermediate_size": 768,
    "patch_size": 8,
    "image_size": 64,
}
for name, net in [("small ViT", ViT(SMALL_VIT, 10)), ("small CNN", SmallCNN(10))]:
    print(f"{name}: {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters")
```

<pre class="tfs-printed" markdown="0"><code>small ViT: 2.7M parameters
small CNN: 2.3M parameters</code></pre>

Первые три модели обучает один и тот же цикл. Считает он шаги, а не проходы по данным, поэтому снимок из маленького набора попадётся модели намного больше раз, чем снимок из большого.

```python
def train(model, images, labels, size, mean, std, steps, lr, batch_size=64):
    model = model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, lr, total_steps=steps, pct_start=0.1
    )
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    images, labels = images.to(device), labels.to(device)
    for _ in range(steps):
        pick = torch.randint(0, len(images), (batch_size,), device=device)
        x = normalise(augment(images[pick]), size, mean, std)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            loss = F.cross_entropy(model(x), labels[pick])
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
    return model


@torch.no_grad()
def predict_all(model, images, size, mean, std, batch_size=256):
    model.eval()
    out = []
    for a in range(0, len(images), batch_size):
        x = normalise(images[a : a + batch_size].to(device), size, mean, std)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            out.append(model(x).float().argmax(-1).cpu())
    return torch.cat(out)


def subset(per_class):
    keep = []
    for c in range(10):
        keep += (train_labels == c).nonzero()[:per_class, 0].tolist()
    return train_images[keep], train_labels[keep]
```

DINOv2 возьмём готовую, из библиотеки transformers. Вектор картинки составлен из токена класса и среднего по токенам патчей. А линейный слой после неё обучает AdamW, и на каждом шаге он считает сразу по всем примерам.

```python
from transformers import AutoModel, Dinov2Config, Dinov2Model

if SMOKE:
    dinov2 = Dinov2Model(
        Dinov2Config(
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
            patch_size=14,
            image_size=56,
        )
    )
    dinov2_size = 56
else:
    dinov2 = AutoModel.from_pretrained("facebook/dinov2-small")
    dinov2_size = 224
dinov2 = dinov2.to(device).eval()


@torch.no_grad()
def dinov2_features(images, batch_size=256):
    out = []
    for a in range(0, len(images), batch_size):
        x = normalise(
            images[a : a + batch_size].to(device), dinov2_size, IMAGENET_MEAN, IMAGENET_STD
        )
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            hidden = dinov2(pixel_values=x).last_hidden_state.float()
        out.append(torch.cat([hidden[:, 0], hidden[:, 1:].mean(1)], dim=-1).cpu())
    return torch.cat(out)


train_features = dinov2_features(train_images)
test_features = dinov2_features(test_images)
print("one tile as a DINOv2 vector:", tuple(train_features.shape[1:]))


def linear_probe(features, labels, steps=500):
    mean, std = features.mean(0), features.std(0) + 1e-6
    probe = nn.Linear(features.shape[1], 10)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=1e-3)
    x = (features - mean) / std
    for _ in range(steps):
        loss = F.cross_entropy(probe(x), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return probe((test_features - mean) / std).argmax(-1)
```

<pre class="tfs-printed" markdown="0"><code>one tile as a DINOv2 vector: (768,)</code></pre>

Размеченные снимки у всех моделей одни и те же. В таблице доля верных ответов на 5400 тестовых:

```python
IN21K = "google/vit-base-patch16-224-in21k"
budgets = [3, 10] if SMOKE else [10, 100, 1620]
results = []
predictions = {}
for per_class in budgets:
    images, labels_ = subset(per_class)
    start = time.time()
    chosen = torch.cat([(train_labels == c).nonzero()[:per_class, 0] for c in range(10)])
    guess = linear_probe(train_features[chosen], train_labels[chosen])
    results.append(
        {
            "labels per class": per_class,
            "learner": "DINOv2 + linear probe",
            "accuracy": (guess == test_labels).float().mean().item(),
            "seconds": time.time() - start,
        }
    )
    predictions[("DINOv2 + linear probe", per_class)] = guess

    learners = [
        ("small CNN", lambda: SmallCNN(10), 64, IMAGENET_MEAN, IMAGENET_STD, 3e-3),
        ("small ViT", lambda: ViT(SMALL_VIT, 10), 64, IMAGENET_MEAN, IMAGENET_STD, 1e-3),
        ("ViT-B/16 pretrained", None, 224, [MEAN] * 3, [STD] * 3, 5e-5),
    ]
    for name, make, size, mean, std, lr in learners:
        start = time.time()
        if name == "ViT-B/16 pretrained":
            model = ViT(vit_config, 10)
            if not SMOKE:
                pretrained = rename(load_file(hf_hub_download(IN21K, "model.safetensors")))
                model.load_state_dict(pretrained, strict=False)  # a new head for 10 classes
            steps = 30 if SMOKE else max(300, 3 * len(images) // 32)
            model = train(model, images, labels_, size, mean, std, steps, lr, batch_size=32)
        else:
            steps = 30 if SMOKE else max(1500, 30 * len(images) // 64)
            model = train(make(), images, labels_, size, mean, std, steps, lr)
        guess = predict_all(model, test_images, size, mean, std)
        results.append(
            {
                "labels per class": per_class,
                "learner": name,
                "accuracy": (guess == test_labels).float().mean().item(),
                "seconds": time.time() - start,
            }
        )
        predictions[(name, per_class)] = guess
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
results = pd.DataFrame(results)
order = ["ViT-B/16 pretrained", "small ViT", "small CNN", "DINOv2 + linear probe"]
accuracy = results.pivot(index="learner", columns="labels per class", values="accuracy")
accuracy = accuracy.loc[order]
accuracy.columns = [f"{n:,} labels per class" for n in accuracy.columns]
table(accuracy.reset_index(), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">learner</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">10 labels per class</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">100 labels per class</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">1,620 labels per class</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ViT-B/16 pretrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.916</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.970</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.988</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small ViT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.586</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.815</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.932</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.740</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.920</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.979</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DINOv2 + linear probe</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.845</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.926</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.966</td></tr></tbody></table></div>

У двух моделей, обученных с нуля, вышло то же, что и в 2020 году. Пока меток мало, CNN намного опережает ViT примерно того же размера. Что соседние пиксели связаны, а узоры повторяются, в ней заложено с самого начала, и учить это на тысячах примеров не нужно: на тысяче снимков CNN набрала 0,92, а ViT дошёл до 0,93 только на пятнадцати тысячах.

```python
fig, ax = plt.subplots(figsize=(7.2, 3.8))
for name, color in [
    ("ViT-B/16 pretrained", COLORS["att"]),
    ("DINOv2 + linear probe", COLORS["enc"]),
    ("small CNN", COLORS["data"]),
    ("small ViT", COLORS["dec"]),
]:
    part = results[results.learner == name]
    ax.plot(
        part["labels per class"] * 10,
        part.accuracy,
        marker="o",
        color=color,
        label=name,
        linewidth=2,
    )
ax.set_xscale("log")
ax.set_xlabel("labelled training tiles")
ax.set_ylabel("test accuracy")
ax.set_title("EuroSAT, ten classes: accuracy against the number of labels")
ax.legend(frameon=False, fontsize=9)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/ru/output-13.png" alt="Чем больше размеченных снимков, тем точнее все четыре модели. Слева направо растёт число обучающих снимков, шкала логарифмическая, снизу вверх точность на тестовых. Предобученный ViT-B/16 всё время первый, с 0,92 до 0,99, маленький ViT всё время последний, с 0,59 до 0,93, а маленькая CNN поднимается с 0,74 до 0,98 и под конец обгоняет DINOv2 с линейным слоем" loading="lazy">

Чем больше меток, тем меньше ViT отстаёт, но обойти CNN ему так и не удалось. Ну так авторам ViT для этого понадобились сотни миллионов картинок.

Правда, виновата была не одна архитектура. В том же 2020 году Туврон с коллегами из Facebook AI обучили **DeiT**: с сильной аугментацией и регуляризацией ViT догнал CNN на одном ImageNet, меньше чем за три дня на одной машине. Выходит, огромная коллекция Google понадобилась из-за способа обучения не меньше, чем из-за архитектуры.

По двум предобученным моделям видно, к чему пришла вся отрасль: один раз обучить модель на огромной коллекции, а потом брать её готовой для своих задач. Обе хороши уже при десяти метках на класс.

А если дать все метки, CNN, обученная с нуля, обходит замороженную DINOv2. Признаки DINOv2 под спутниковые снимки никто не подстраивал, и одного линейного слоя тут уже мало. У ViT-B/16 дообучаются все слои, и он остаётся первым.

Но ошибается и он. Посмотрим где:

```python
best = predictions[("ViT-B/16 pretrained", budgets[-1])]
confusion = torch.zeros(10, 10)
for t, p in zip(test_labels.tolist(), best.tolist()):
    confusion[t, p] += 1
confusion = confusion / confusion.sum(1, keepdim=True)
fig, ax = plt.subplots(figsize=(6.2, 5.4))
ax.imshow(confusion, cmap=shades, vmin=0, vmax=1)
ax.set_xticks(range(10), classes, rotation=60, fontsize=8)
ax.set_yticks(range(10), classes, fontsize=8)
ax.set_xlabel("predicted")
ax.set_ylabel("true")
for i in range(10):
    for j in range(10):
        if confusion[i, j] > 0.01:
            ink = "white" if confusion[i, j] > 0.5 else "black"
            ax.text(
                j,
                i,
                f"{confusion[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color=ink,
            )
plt.show()

short = {  # titles that fit under a tile
    "AnnualCrop": "annual crop",
    "HerbaceousVegetation": "herbaceous",
    "PermanentCrop": "permanent crop",
    "SeaLake": "sea or lake",
}
wrong = (best != test_labels).nonzero()[:, 0][:12]
fig, axes = plt.subplots(2, 6, figsize=(12, 4.6))
for ax, i in zip(axes.flat, wrong.tolist()):
    ax.imshow(test_images[i].permute(1, 2, 0))
    truth = short.get(classes[test_labels[i]], classes[test_labels[i]].lower())
    guess = short.get(classes[best[i]], classes[best[i]].lower())
    ax.set_title(f"{truth}\n→ {guess}", fontsize=8)
    ax.axis("off")
for ax in axes.flat[len(wrong) :]:
    ax.axis("off")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/ru/output-14.png" alt="Дообученный ViT-B/16 почти никогда не путает классы. По строкам верный класс, по столбцам ответ модели, на диагонали доли верных ответов от 0,97 до 1,00. Вне диагонали подписаны только два числа: 2 % снимков с многолетними культурами (0,02) модель приняла за травы и 1 % (0,01) за однолетние культуры" loading="lazy">

<img class="tfs-output" src="/assets/posts/arch/11/ru/output-15.png" alt="Двенадцать тестовых снимков, на которых модель ошиблась. Над каждым верный класс, а под ним со стрелкой ответ модели. В шести случаях из двенадцати верным ответом были травы" loading="lazy">

Ошибок мало, и многие связаны с травянистой растительностью (`HerbaceousVegetation`, на картинках «травы»). Модель принимает её за пастбище, за возделанное поле или за лес, а многолетние культуры, наоборот, за травы. С такой высоты что кустарник, что луг, что молодые деревья выглядят одинаково буро-зелёными.

Путает модель и однолетние культуры с многолетними. Да вы и сами попробуйте: в одном пикселе 10 метров, и фруктовый сад от пшеничного поля бывает не отличить.

## 8. Где ViT работает сегодня
{: id="8-where-the-vit-is-today"}

**CLIP и SigLIP** обучают ViT на картинках с подписями: вектор картинки должен оказаться рядом с вектором своей подписи. О них урок 12.

**Модели зрения и языка** берут выходные векторы ViT, по одному на патч, переводят их в пространство эмбеддингов языковой модели и ставят в промпт рядом с токенами текста. Подробности в уроке 13.

И коротко всё о ViT-B/16:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/11/ru/passport-light.png" width="760" alt="Главное о ViT-B/16 в одной таблице. Опубликован в октябре 2020 года, Google Research, команда Brain, веса под лицензией Apache 2.0. Энкодер трансформера для картинок, 86 млн параметров. На входе 224 на 224 пикселя, разрезанные на 196 патчей по 16 на 16, и токен класса. В энкодере 12 блоков шириной 768, по 12 голов, полносвязный слой шириной 3072, нормализация перед каждой частью. Позиции заданы 197 выученными векторами. Обучение на ImageNet-21k, 14 млн картинок, затем на ImageNet-1k. Хорош для классификации фотографий и как основа для других задач. Не годится для обучения с нуля на маленьких наборах данных" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/11/ru/passport-dark.png" width="760" alt="Главное о ViT-B/16 в одной таблице. Опубликован в октябре 2020 года, Google Research, команда Brain, веса под лицензией Apache 2.0. Энкодер трансформера для картинок, 86 млн параметров. На входе 224 на 224 пикселя, разрезанные на 196 патчей по 16 на 16, и токен класса. В энкодере 12 блоков шириной 768, по 12 голов, полносвязный слой шириной 3072, нормализация перед каждой частью. Позиции заданы 197 выученными векторами. Обучение на ImageNet-21k, 14 млн картинок, затем на ImageNet-1k. Хорош для классификации фотографий и как основа для других задач. Не годится для обучения с нуля на маленьких наборах данных" loading="lazy">

## Источники
{: id="references"}

1. {:#ref-1} Dosovitskiy, A., Beyer, L., Kolesnikov, A., et al. (2021). [An image is worth 16x16 words: Transformers for image recognition at scale](https://arxiv.org/abs/2010.11929). *ICLR 2021*.
2. {:#ref-2} Touvron, H., Cord, M., Douze, M., et al. (2021). [Training data-efficient image transformers & distillation through attention](https://arxiv.org/abs/2012.12877). *ICML 2021*.
3. {:#ref-3} Caron, M., Touvron, H., Misra, I., et al. (2021). [Emerging properties in self-supervised vision transformers](https://arxiv.org/abs/2104.14294). *ICCV 2021*.
4. {:#ref-4} Oquab, M., Darcet, T., Moutakanni, T., et al. (2024). [DINOv2: learning robust visual features without supervision](https://arxiv.org/abs/2304.07193). *Transactions on Machine Learning Research*.
5. {:#ref-5} Abnar, S., & Zuidema, W. (2020). [Quantifying attention flow in transformers](https://arxiv.org/abs/2005.00928). *ACL 2020*.
6. {:#ref-6} Naseer, M., Ranasinghe, K., Khan, S., et al. (2021). [Intriguing properties of vision transformers](https://arxiv.org/abs/2105.10497). *NeurIPS 2021*.
7. {:#ref-7} Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). [EuroSAT: a novel dataset and deep learning benchmark for land use and land cover classification](https://arxiv.org/abs/1709.00029). *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*.
8. {:#ref-8} Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). [ImageNet classification with deep convolutional neural networks](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html). *NeurIPS 2012*.
9. {:#ref-9} Фотографии, все в общественном достоянии: Peter Pearsall, U.S. Fish and Wildlife Service, [бурый медведь у водопада Брукс](https://commons.wikimedia.org/wiki/File:A_brown_bear_at_Brooks_Falls_captures_a_salmon_in_its_jaws.jpg); NASA, [взлёт шаттла «Дискавери»](https://commons.wikimedia.org/wiki/File:Space_Shuttle_Discovery_Lifts_Off_(2).jpg); J. D. Griggs, USGS, [фонтан лавы пахоэхоэ](https://commons.wikimedia.org/wiki/File:Pahoeoe_fountain_edit2.jpg); NOAA Olympic Coast National Marine Sanctuary, [косатка в прыжке](https://commons.wikimedia.org/wiki/File:OCNMS_Orca_breaching_(50040737978).jpg); U.S. Fish and Wildlife Service, [рыжий колибри в заказнике Сидскади](https://commons.wikimedia.org/wiki/File:Rufous_hummingbird_at_Seedskadee_National_Wildlife_Refuge_(51349613347).jpg).
{: .tfs-refs}

{% endraw %}
