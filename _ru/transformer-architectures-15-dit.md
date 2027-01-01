---
layout: post
lang: ru
permalink: /ru/blog/2027/transformer-architectures-15-dit/
title: "Диффузионные трансформеры от DiT до Stable Diffusion 3"
date: 2027-01-01 09:15:00
description: "Диффузионная модель начинает со случайного шума и за несколько десятков шагов превращает его в картинку. Пишем такой трансформер с нуля, учим рисовать бабочек и проверяем, не копирует ли он обучающие фотографии"
tags: [transformer-architectures, diffusion-transformer, dit, stable-diffusion-3, flow-matching, mmdit, image-generation, flux]
categories: machine-learning
thumbnail: /assets/posts/arch/15/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/15/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Архитектуры трансформеров от BERT до диффузии</strong> · урок 15 из 15 · <a href="/teaching/transformer-architectures/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-15-dit-and-sd3">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a15_dit.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">код на GitHub</a></p>

Смитсоновский институт сфотографировал своих бабочек и разрешил брать снимки кому угодно. Мы возьмём тысячу. Бабочки сняты сверху, крылья расправлены, фона нет. За полчаса маленький трансформер научится рисовать тысяча первую.

И тут к нему появится неприятный вопрос. Он эту бабочку нарисовал или просто запомнил?

Для сети с 32 миллионами весов тысяча картинок — это очень мало. Она вполне может выучить их наизусть, и рисунки при этом будут прекрасные. Так что потом мы возьмём каждый рисунок и поищем среди обучающих фотографий точно такую же бабочку.

До сих пор трансформеры в этом курсе либо что-нибудь читали, либо писали токен за токеном. Этот не делает ни того ни другого. Ему дают зашумлённую картинку, и он отвечает, какой именно в ней шум.

Вот и вся работа. Начнём с чистого шума, спросим модель пятьдесят раз, каждый раз уберём немного шума, и получится бабочка. Такие модели называются диффузионными.

До 2022 года этим занималась U-Net, свёрточная сеть, которая сначала сжимает картинку, а потом разворачивает обратно. Но Уильям Пиблс и Сайнин Се взяли Vision Transformer из [урока 11](https://modelsofmind.com/blog/2026/transformer-architectures-11-vit/), придумали, как сообщать ему, что рисовать, и обошли на ImageNet все диффузионные модели, какие тогда были<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Peebles, W., &amp; Xie, S. (2022). Scalable diffusion models with Transformers. ICCV 2023. Code: facebookresearch/DiT; weights: facebook/DiT-XL-2-256, CC BY-NC 4.0.">1</a>]</sup>.

Назвали они его DiT, от Diffusion Transformer. Stable Diffusion 3, FLUX и Qwen-Image устроены по его образцу. Да и модели, которые делают видео, тоже.

<aside class="tldr" markdown="1">
<p class="tldr-label">Коротко</p>

Диффузионный трансформер режет сжатую и зашумлённую картинку на патчи, читает их как токены и предсказывает шум. Или скорость, то есть направление от картинки к шуму.

Что рисовать и сколько на картинке шума, ему сообщают через нормализацию слоёв. Этот приём называется adaLN-Zero. В Stable Diffusion 3 у слов и у патчей свои веса, а внимание у них общее.

<div class="stats">
<div class="stat"><span class="stat-value">256</span><span class="stat-label">токенов хватает DiT, чтобы нарисовать картинку 256×256</span></div>
<div class="stat"><span class="stat-value">⅓</span><span class="stat-label">весов DiT с картинкой вообще не работают, они только считают масштабы и сдвиги</span></div>
<div class="stat"><span class="stat-value">1000</span><span class="stat-label">бабочек всего, и такой набор модель может просто выучить наизусть</span></div>
</div>
</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/ru/hero-light.png" width="760" alt="Диффузионный трансформер на одной схеме. Зашумлённый латент 32 на 32 режут на 256 патчей, и они проходят через 28 блоков трансформера. Время и класс поступают в каждый блок сверху, через нормализацию слоёв. На выходе сеть сообщает, какой шум она видит. Небольшую его часть убирают, и латент, который стал чуть чище, снова идёт на вход. Так повторяют пятьдесят раз, а в конце декодер превращает чистый латент в картинку" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/ru/hero-dark.png" width="760" alt="Диффузионный трансформер на одной схеме. Зашумлённый латент 32 на 32 режут на 256 патчей, и они проходят через 28 блоков трансформера. Время и класс поступают в каждый блок сверху, через нормализацию слоёв. На выходе сеть сообщает, какой шум она видит. Небольшую его часть убирают, и латент, который стал чуть чище, снова идёт на вход. Так повторяют пятьдесят раз, а в конце декодер превращает чистый латент в картинку" loading="lazy">

**Что мы сделаем**

1. Сожмём фотографию в 48 раз автоэнкодером Stable Diffusion и посмотрим, что при этом пропало.
2. Превратим облако случайных точек в бабочку на плоскости. Flow matching для этого напишем с нуля.
3. Посчитаем, что нарисовала бы *идеальная* модель, и разочаруемся.
4. Напишем DiT с блоком adaLN-Zero, загрузим в него веса DiT-XL/2 от Meta и попросим нарисовать монарха.
5. Передумаем посреди рисунка и выясним, когда модель решает, что именно она рисует.
6. Обучим свой DiT на тысяче бабочек и будем заказывать бабочек по цвету.
7. Проверим, нет ли среди рисунков копий обучающих фотографий.
8. Напишем двухпоточный блок Stable Diffusion 3. Потом запустим FLUX.2 klein, модель поновее с открытыми весами, которая начинается с таких же блоков, и посмотрим, какие патчи обращают внимание на какое слово.

**Что понадобится**: видеокарта. В Kaggle её включают в меню *Settings → Accelerator → GPU T4 x2*, а в Colab в меню *Runtime → Change runtime type → T4 GPU*. Ноутбук работает около часа и скачивает примерно 20 ГБ, почти всё это FLUX.2 klein для десятого раздела.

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
import copy
import functools
import io
import math
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*local_dir_use_symlinks.*")
SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Тысяча бабочек, сжатых в 48 раз
{: id="1-a-thousand-butterflies-48-times-smaller"}

Фотографии взяты из открытых коллекций Смитсоновского института, они в общественном достоянии (CC0). Кто-то добрый уже убрал фон и оставил по одному снимку на каждое название<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Smithsonian Open Access, butterflies and moths, CC0: ceyda/smithsonianbutterflies and its subset with the background removed.">2</a>]</sup>. Судя по музейным этикеткам, 76 из тысячи — ночные бабочки.

По-английски у ночных и дневных разные названия, *moth* и *butterfly*, а по-русски все они бабочки, так что нам повезло. Каждый снимок вписываем в белый квадрат 256×256 и пропорции не трогаем. Сплющенные бабочки нам ни к чему.

```python
DATA = "huggan/smithsonian_butterflies_subset"
SIZE = 256
file = hf_hub_download(DATA, "data/train-00000-of-00001.parquet", repo_type="dataset")
frame = pd.read_parquet(file)
if SMOKE:
    frame = frame.head(40)


def square(raw):
    photo = Image.open(io.BytesIO(raw)).convert("RGB")
    photo.thumbnail((SIZE, SIZE), Image.LANCZOS)
    page = Image.new("RGB", (SIZE, SIZE), "white")
    page.paste(photo, ((SIZE - photo.width) // 2, (SIZE - photo.height) // 2))
    return np.asarray(page)


images = np.stack([square(row["bytes"]) for row in frame["image"]])
names = frame["name"].fillna("no name").tolist()
print("pictures:", images.shape, " numbers in one picture:", images[0].size)
```

<pre class="tfs-printed" markdown="0"><code>pictures: (1000, 256, 256, 3)  numbers in one picture: 196608</code></pre>

```python
def show(pictures, titles=None, columns=8, width=1.55):
    rows = math.ceil(len(pictures) / columns)
    size = (columns * width, rows * (width + 0.24 * bool(titles)))
    fig, axes = plt.subplots(rows, columns, figsize=size, squeeze=False)
    for k, ax in enumerate(axes.flat):
        ax.axis("off")
        if k < len(pictures):
            ax.imshow(pictures[k])
            if titles:
                ax.set_title(titles[k], fontsize=8)
    plt.tight_layout(pad=0.3)
    plt.show()


some = np.random.default_rng(SEED).permutation(len(images))[:24]
short = [name if len(name) < 20 else name[:17] + "…" for name in names]
show(images[some], [short[i] for i in some])
```

<img class="tfs-output" src="/assets/posts/arch/15/output-01.png" alt="Двадцать четыре бабочки из тысячи. Снимки сверху на белом фоне, крылья расправлены, над каждой стоит её название." loading="lazy">

Одна картинка — это почти двести тысяч чисел, и большинство из них сообщает «белый» или «такой же коричневый, как рядом». Диффузию можно запускать и прямо на пикселях, но обойдётся это очень дорого.

В 2021 году Робин Ромбах с коллегами стали сначала сжимать картинку *автоэнкодером*, а диффузию запускать уже на сжатой<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Rombach, R., Blattmann, A., Lorenz, D., Esser, P., &amp; Ommer, B. (2021). High-resolution image synthesis with latent diffusion models. CVPR 2022. Autoencoder: stabilityai/sd-vae-ft-ema, MIT.">3</a>]</sup>. Автоэнкодер при этом обучают один раз, на самых разных картинках. Так появилась Stable Diffusion.

Энкодер превращает каждый квадрат 8×8 пикселей в 4 числа. Было в нём 192, отсюда и 48 раз. Из картинки получается сетка 32×32 с 4 каналами, её называют *латентом*. Декодер превращает сетку обратно в картинку.

И тот и другой берём готовыми и больше не обучаем. В DiT стоят точно такие же. В коде это VAE, вариационный автоэнкодер. Вместо каждого числа энкодер выдаёт два, среднее и разброс. Нам хватит среднего.

Ещё в коде есть множитель 0,18215. С ним разброс латентов примерно равен 1, как и у шума, который мы будем добавлять.

```python
import diffusers
from diffusers import AutoencoderKL

diffusers.utils.logging.set_verbosity_error()
diffusers.utils.logging.disable_progress_bar()
SCALE = 0.18215
vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema").to(device).eval()


@torch.no_grad()
def encode(pictures):  # (n, 256, 256, 3) bytes -> (n, 4, 32, 32)
    x = torch.tensor(pictures).permute(0, 3, 1, 2).float() / 127.5 - 1
    parts = [vae.encode(part.to(device)).latent_dist.mean.cpu() for part in x.split(16)]
    return torch.cat(parts) * SCALE


@torch.no_grad()
def decode(z):  # and back
    z = z.float().cpu() / SCALE
    x = torch.cat([vae.decode(part.to(device)).sample.cpu() for part in z.split(8)])
    return ((x.clamp(-1, 1) + 1) * 127.5).byte().permute(0, 2, 3, 1).numpy()


latents = encode(images)
print("one picture:", images[0].size, "numbers; one latent:", latents[0].numel())
print("times smaller:", images[0].size / latents[0].numel())
print(f"spread of the latents: {latents.std():.2f}")
```

<pre class="tfs-printed" markdown="0"><code>one picture: 196608 numbers; one latent: 4096
times smaller: 48.0
spread of the latents: 1.05</code></pre>

```python
k = int(some[19])
back = decode(latents[k : k + 1])[0]
fig, axes = plt.subplots(1, 6, figsize=(13, 2.5))
axes[0].imshow(images[k])
axes[0].set_title("the photo", fontsize=10)
ends = [COLORS["enc"], COLORS["card"], COLORS["dec"]]
signed = LinearSegmentedColormap.from_list("signed", ends)
for c in range(4):
    axes[c + 1].imshow(latents[k, c], cmap=signed, vmin=-2.5, vmax=2.5)
    axes[c + 1].set_title(f"channel {c + 1}, 32×32", fontsize=10)
axes[5].imshow(back)
axes[5].set_title("decoded again", fontsize=10)
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()
error = np.abs(images[k].astype(float) - back.astype(float)).mean()
print(f"average error per colour value: {error:.1f} of 255")
```

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-02.png" alt="Фотография, её латент и та же фотография после декодера. Четыре канала 32×32 красным и зелёным, в которых ещё виден контур крыльев, а за ними восстановленная картинка, она выглядит как исходная." loading="lazy">

<pre class="tfs-printed" markdown="0"><code>average error per colour value: 5.1 of 255</code></pre>

Бабочку в четырёх каналах ещё видно, хоть и мутно. На восстановленной картинке часть самых тонких волосков пропала, зато появилось несколько таких, каких на фотографии не было.

Для такой мелкой текстуры чисел в латенте не хватает. Декодер её придумывает, и получается у него хорошо. А трансформер вообще ни одного пикселя не увидит, он будет работать только с сеткой 32×32.

## 2. Как из шума получается картинка
{: id="2-how-noise-becomes-a-picture-in-two-dimensions"}

В латенте 4096 чисел, а представить себе 4096 измерений никто не может. Поэтому сначала проделаем всё на плоскости, там видно, что происходит.

Картинками у нас побудут точки, по два числа в каждой. Настоящими будем считать те, что лежат на кривой. Кривую эту опубликовал в 1989 году Темпл Фэй, математик из Университета Южного Миссисипи<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Fay, T. H. (1989). The butterfly curve. American Mathematical Monthly, 96(5), 442–443.">4</a>]</sup>. Вы её узнаете.

```python
def butterfly(n):
    a = torch.rand(n) * 12 * math.pi
    r = torch.exp(torch.cos(a)) - 2 * torch.cos(4 * a) - torch.sin(a / 12) ** 5
    points = torch.stack([torch.sin(a) * r, torch.cos(a) * r], dim=1)
    return (points - torch.tensor([0.0, 0.6])) / 1.9


torch.manual_seed(SEED)
clean, noise = butterfly(6000), torch.randn(6000, 2)


def scatter(ax, points, title, color="data", size=1.2):
    ax.scatter(points[:, 0], points[:, 1], s=size, color=COLORS[color], linewidths=0)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-2.3, 2.3)
    ax.set_aspect("equal")
    ax.axis("off")


fig, axes = plt.subplots(1, 5, figsize=(13, 2.7))
for ax, t in zip(axes, [0, 0.15, 0.4, 0.7, 1]):
    scatter(ax, (1 - t) * clean + t * noise, f"t = {t}")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-03.png" alt="Те же точки, к которым добавляют всё больше шума. Пять облаков при t = 0; 0,15; 0,4; 0,7 и 1. Бабочка из точек постепенно расплывается в круглое облако." loading="lazy">

Смотрите слева направо. Время $$t$$ идёт от 0 до 1, и бабочка портится. Каждой её точке достаётся в пару случайная, и точка бабочки движется к своей паре по прямой. При $$t = 0$$ она ещё на месте, при $$t = 1$$ уже дошла, и бабочки больше нет:

$$\mathbf{z}_t = (1 - t)\,\mathbf{x} + t\,\boldsymbol{\varepsilon}, \qquad \boldsymbol{\varepsilon} \sim
\mathcal{N}(0, \mathbf{I}).$$

Чистую картинку мы обозначили $$\mathbf{x}$$, чистый шум $$\boldsymbol{\varepsilon}$$, а то, что получается по дороге, $$\mathbf{z}_t$$. Нам бы в обратную сторону, справа налево. Случайных точек можно взять сколько угодно, и каждую хочется превратить в точку бабочки.

Точка идёт по прямой равномерно, так что *скорость* у неё постоянная. Чтобы её найти, вычитаем из конца пути начало:

$$\mathbf{v} = \boldsymbol{\varepsilon} - \mathbf{x}.$$

Возьмём вместо целой картинки одно число. Чистое значение 0,8, шум −1,2, и пройдена четверть пути, $$t = 0{,}25$$. Тогда $$z = 0{,}75 \cdot 0{,}8 + 0{,}25 \cdot (-1{,}2) = 0{,}3$$, а скорость равна $$-1{,}2 - 0{,}8 = -2$$.

Если скорость известна, можно вернуться: $$0{,}3 - 0{,}25 \cdot (-2) = 0{,}8$$. Вот и чистое значение.

При обучении скорость мы знаем, оба конца ведь сами и выбрали. А когда рисуем, у нас есть только точка и время. Поэтому учим сеть $$\mathbf{v}_\theta$$ с весами $$\theta$$ угадывать по ним скорость, и функция потерь тут самая простая:

$$\mathcal{L} = \mathbb{E}_{\mathbf{x},\, \boldsymbol{\varepsilon},\, t}\; \big\lVert
\mathbf{v}_\theta(\mathbf{z}_t, t) - (\boldsymbol{\varepsilon} - \mathbf{x}) \big\rVert^2 .$$

Это и есть *flow matching*<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., &amp; Le, M. (2022). Flow matching for generative modeling. ICLR 2023.">5</a>]</sup>. Когда пути прямые, его ещё называют *rectified flow*, «выпрямленный поток»<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Liu, X., Gong, C., &amp; Liu, Q. (2022). Flow straight and fast: learning to generate and transfer data with rectified flow. ICLR 2023.">6</a>]</sup>. Три группы опубликовали эту идею меньше чем за месяц ([третья](https://arxiv.org/abs/2209.15571) назвала её стохастическими интерполянтами). Видимо, пора было.

```python
class Guess(nn.Module):  # a point and a time in, a velocity out
    def __init__(self, d=256):
        super().__init__()
        self.register_buffer("waves", 0.7 * 2.0 ** torch.arange(5))
        sizes = [33, d, d, d]
        layers = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [nn.Linear(a, b), nn.SiLU()]
        self.layers = nn.Sequential(*layers, nn.Linear(d, 2))

    def forward(self, z, t):
        x = torch.cat([z, t[:, None]], dim=1)  # (n, 3)
        angles = (x[:, :, None] * self.waves).flatten(1)  # finer and finer waves
        return self.layers(torch.cat([x, angles.sin(), angles.cos()], dim=1))


guess = Guess()
steps = 300 if SMOKE else 6000
optimizer = torch.optim.Adam(guess.parameters(), lr=2e-3)
schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
start = time.time()
for step in range(steps):
    x, eps, t = butterfly(1024), torch.randn(1024, 2), torch.rand(1024)
    z = (1 - t[:, None]) * x + t[:, None] * eps
    loss = ((guess(z, t) - (eps - x)) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    schedule.step()
    if step in [0, steps // 10, steps - 1]:
        print(f"step {step:5d}  loss {loss.item():.2f}")
print(f"{time.time() - start:.0f} s on a CPU")
```

<pre class="tfs-printed" markdown="0"><code>step     0  loss 1.46
step   600  loss 1.05
step  5999  loss 0.94
49 s on a CPU</code></pre>

Потеря немного снижается и застревает около 1. В любом другом уроке я бы уже искала ошибку в коде. Здесь так и должно быть.

Почти в любом месте плоскости проходит много точек, и каждая идёт к своей паре. По месту и времени никакая сеть не определит, которая из них перед ней.

Поэтому сеть выдаёт среднюю скорость всех этих точек. А оставшаяся потеря показывает, насколько настоящие скорости расходятся с этой средней.

Ну и хорошо, средняя-то нам и нужна. Липман с коллегами доказали: если каждую точку двигать со средней скоростью того места, где она сейчас находится, облако в любой момент будет такой же формы, как если бы точки шли по прямым к своим парам. Значит, берём случайные точки при $$t = 1$$, спрашиваем у сети скорость, делаем маленький шаг в обратную сторону и спрашиваем снова:

$$\mathbf{z}_{t - \Delta} = \mathbf{z}_t - \Delta \cdot \mathbf{v}_\theta(\mathbf{z}_t, t).$$

```python
@torch.no_grad()
def walk_back(z, steps, velocity):
    path, times = [z], torch.linspace(1, 0, steps + 1)
    for now, after in zip(times[:-1], times[1:]):
        z = z - (now - after) * velocity(z, now.expand(len(z)))
        path.append(z)
    return path


torch.manual_seed(SEED)
static = torch.randn(6000, 2)
path = walk_back(static, 100, guess)
fig, axes = plt.subplots(1, 5, figsize=(13, 2.7))
for ax, k in zip(axes, [0, 50, 75, 90, 100]):
    scatter(ax, path[k], f"t = {1 - k / 100:.2f}", "att")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-04.png" alt="Обратный путь от шума за сто шагов. Пять облаков при t = 1; 0,5; 0,25; 0,1 и 0, от круглого облака до бабочки из точек." loading="lazy">

Был шум, получилась бабочка. Ни одна из этих шести тысяч точек на кривой никогда не лежала. Все они взяты из генератора случайных чисел, а на бабочку их привела сеть.

Сто шагов — это сто запусков сети. Когда сеть большая, за них-то и платят. Сколькими шагами можно обойтись?

```python
fig, axes = plt.subplots(1, 5, figsize=(13, 2.7))
for ax, n in zip(axes, [1, 2, 4, 8, 16]):
    scatter(ax, walk_back(static, n, guess)[-1], f"{n} step" + "s" * (n > 1), "att")
plt.tight_layout()
plt.show()
one = walk_back(static, 1, guess)[-1]
print("where one step lands, on average:", [round(v, 2) for v in one.mean(0).tolist()])
print("the middle of the butterfly:     ", [round(v, 2) for v in clean.mean(0).tolist()])
```

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-05.png" alt="То же самое за 1, 2, 4, 8 и 16 шагов. После одного шага все точки сбились в комок в середине, а чем больше шагов, тем лучше видна бабочка." loading="lazy">

<pre class="tfs-printed" markdown="0"><code>where one step lands, on average: [0.0, -0.03]
the middle of the butterfly:      [-0.01, -0.01]</code></pre>

За один шаг все точки сбились в одну. Сеть тут ни при чём. При $$t = 1$$ перед ней один шум, подсказок никаких, и лучшая догадка о картинке, про которую ничего не известно, — это среднее всех картинок.

Вот точки и оказались в середине бабочки. После двух шагов видны какие-то очертания, после четырёх видны крылья, а после восьми бабочку ни с чем не спутаешь.

Эта точка нам ещё встретится.

При обучении точки идут по прямым. А вот со средней скоростью путь может выйти кривым, и тогда одного шага не хватает:

```python
track = torch.stack(path)[:, :70]  # (101 moments, 70 points, 2)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for k in range(70):
    ends = torch.stack([clean[k], noise[k]])
    axes[0].plot(ends[:, 0], ends[:, 1], color=COLORS["data"], linewidth=0.7)
    axes[1].plot(track[:, k, 0], track[:, k, 1], color=COLORS["att"], linewidth=0.7)
axes[1].scatter(track[-1, :, 0], track[-1, :, 1], s=9, color=COLORS["dec"], zorder=3)
axes[0].set_title("training: 70 walkers, each to a random partner", fontsize=10)
axes[1].set_title("drawing: 70 points that follow the average", fontsize=10)
for ax in axes:
    ax.set_xlim(-2.9, 2.9)
    ax.set_ylim(-2.5, 2.5)
    ax.set_aspect("equal")
    ax.axis("off")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-06.png" alt="При обучении пути прямые, а при рисовании изогнутые. Слева 70 прямых, которые пересекают друг друга, справа 70 кривых, которые расходятся в стороны и заканчиваются на бабочке." loading="lazy">

Слева точки спокойно проходят друг сквозь друга. Справа так нельзя. В одном месте в одно и то же время сеть даёт один ответ, и если бы две точки там встретились, дальше они пошли бы вместе.

Поэтому пути, которые вот-вот встретятся, расходятся в стороны. Сильнее всего они изгибаются под конец, рядом с бабочкой, где уже важно, на какое крыло попадёшь. (Если на правой картинке линии всё-таки пересекаются, значит, точки прошли там в разное время.)

## 3. Что нарисовала бы идеальная модель
{: id="3-what-a-perfect-model-would-draw"}

Если картинок конечное число, сеть вообще не нужна. Лучший возможный ответ для этой функции потерь можно записать формулой. Раз $$\mathbf{z}_t = (1-t)\mathbf{x} + t\boldsymbol{\varepsilon}$$, скорость равна $$(\mathbf{z}_t - \mathbf{x}) / t$$, а средняя скорость вот такая:

$$\mathbf{v}^*(\mathbf{z}, t) = \frac{\mathbf{z} - \hat{\mathbf{x}}(\mathbf{z}, t)}{t}, \qquad
\hat{\mathbf{x}}(\mathbf{z}, t) = \sum_i w_i\, \mathbf{x}_i, \qquad
w = \mathrm{softmax}_i \left( - \frac{\lVert \mathbf{z} - (1-t)\,\mathbf{x}_i \rVert^2}{2 t^2} \right).$$

То есть берём каждую картинку из набора, спрашиваем, насколько вероятно, что наша зашумлённая получилась именно из неё, и усредняем все картинки с этими весами. Ничего не напоминает?

Запрос, набор ключей, softmax по расстояниям, взвешенная сумма значений. Идеальная диффузионная модель — это одна голова внимания по всему обучающему набору.

Дадим ей 150 точек бабочки, и пусть рисует.

```python
def perfect(pictures):
    def velocity(z, t):
        t = t[:, None].clamp(min=1e-3)
        distance = ((z[:, None] - (1 - t[:, None]) * pictures[None]) ** 2).sum(-1)
        weights = (-distance / (2 * t**2)).softmax(dim=-1)  # (drawn points, pictures)
        return (z - weights @ pictures) / t

    return velocity


torch.manual_seed(SEED)
collection = butterfly(150)
drawn_perfect = walk_back(static[:1500], 100, perfect(collection))[-1]
drawn_network = path[-1][:1500]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
scatter(axes[0], collection, "the collection, 150 points", size=9)
scatter(axes[1], drawn_perfect, "1,500 drawings of the perfect model", "dec", size=9)
scatter(axes[2], drawn_network, "1,500 drawings of the network", "att", size=4)
plt.tight_layout()
plt.show()
gap = torch.cdist(drawn_perfect, collection).min(dim=1).values
print(f"from a perfect drawing to the nearest original: {gap.median():.4f} (median)")
```

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-07.png" alt="Идеальная модель только повторяет свой набор. Слева 150 точек, в середине 1500 рисунков идеальной модели, и почти все они попали на те же 150 точек, справа 1500 рисунков сети, которые заполняют бабочку между этими точками." loading="lazy">

<pre class="tfs-printed" markdown="0"><code>from a perfect drawing to the nearest original: 0.0000 (median)</code></pre>

Полторы тысячи рисунков, и почти каждый точно совпал с одной из исходных точек. Приехали. Модель с наименьшей возможной потерей просто копирует то, что ей показали.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

И дело тут не в том, что пример игрушечный. Подставьте в ту же формулу картинки из ImageNet, и она вернёт вам ImageNet. Если диффузионная модель рисует что-то новое, значит, до минимума своей функции потерь она *не дошла*.
</div>

Может, ей не хватило весов или времени. Может, она так устроена, что ошибается в одну сторону чаще, чем в другую. А может, картинок было столько, что запомнить каждую оказалось труднее, чем выучить, как вообще выглядят крылья.

Сянмин Гу с коллегами подробно в этом разобрались<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Gu, X., Du, C., Pang, T., Li, C., Lin, M., &amp; Wang, Y. (2023). On memorization in diffusion models. TMLR 2025.">7</a>]</sup>. Они обучали U-Net на маленьких картинках 32×32, в десять раз дольше, чем принято.

На десяти и двадцати тысячах картинок сеть почти ничего не копировала. А на тысяче копировала больше чем в девяти случаях из десяти.

У нас бабочек как раз тысяча. К этому числу вернёмся в разделе 8.

## 4. DDPM, способ постарше
{: id="4-the-older-road-ddpm"}

DiT появился чуть раньше, чем начали переходить на прямые пути. Его обучали по рецепту DDPM, по-английски *denoising diffusion*, диффузия с удалением шума. В 2020 году с этим рецептом диффузия наконец заработала как следует<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Ho, J., Jain, A., &amp; Abbeel, P. (2020). Denoising diffusion probabilistic models. NeurIPS 2020.">8</a>]</sup>. Чтобы разобраться с весами DiT, о DDPM надо знать две вещи.

Во-первых, путь от картинки к шуму там идёт по дуге, и порезан он на тысячу шагов:

$$\mathbf{z}_t = \sqrt{\bar\alpha_t}\,\mathbf{x} + \sqrt{1 - \bar\alpha_t}\,\boldsymbol{\varepsilon}, \qquad
\bar\alpha_t = \prod_{s \le t} (1 - \beta_s),$$

где $$\beta_s$$ показывает, сколько шума добавляет шаг $$s$$ (от 0,0001 на первом до 0,02 на последнем), а $$\bar\alpha_t$$ показывает, какая доля дисперсии картинки осталась после $$t$$ шагов.

Во-вторых, вместо скорости сеть предсказывает сам шум $$\boldsymbol{\varepsilon}$$. Если шум известен, можно найти картинку, а по ней и скорость. Так что знает сеть то же самое, просто отвечает по-другому.

```python
betas = torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64)
kept = torch.cumprod(1 - betas, dim=0).float()  # the share of the picture's variance left

k = int(some[10])
eps = torch.randn(1, 4, 32, 32, generator=torch.Generator().manual_seed(SEED))
moments = [0.1, 0.3, 0.5, 0.7, 0.9]
straight = [(1 - t) * latents[k : k + 1] + t * eps for t in moments]
arc = []
for t in moments:
    a = kept[int(1000 * t)]
    arc.append(a.sqrt() * latents[k : k + 1] + (1 - a).sqrt() * eps)
pictures = decode(torch.cat(straight + arc))
fig = plt.figure(figsize=(13, 4.3))
for i, picture in enumerate(pictures):
    ax = fig.add_axes([0.36 + 0.128 * (i % 5), 0.5 - 0.5 * (i // 5), 0.123, 0.44])
    ax.imshow(picture)
    ax.axis("off")
    road = "straight" if i < 5 else "DDPM"
    ax.set_title(f"{road}, t = {moments[i % 5]}", fontsize=9)
ax = fig.add_axes([0.04, 0.12, 0.27, 0.78])
t = np.linspace(0, 1, 1000)
ax.plot(t, 1 - t, color=COLORS["data"], label="picture, straight road")
ax.plot(t, t, color=COLORS["att"], label="noise, straight road")
ax.plot(t, kept.sqrt(), "--", color=COLORS["data"], label="picture, DDPM")
ax.plot(t, (1 - kept).sqrt(), "--", color=COLORS["att"], label="noise, DDPM")
ax.set_xlabel("t")
ax.set_title("how much of each is in the mixture", fontsize=10)
ax.set_ylim(0, 1.45)
ax.set_yticks([0, 0.5, 1])
ax.legend(frameon=False, fontsize=8, loc="upper center", ncols=2)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-08.png" alt="Прямой путь и путь DDPM. Слева доли картинки и шума в разные моменты, справа бабочка в шуме в пять моментов на каждом пути." loading="lazy">

Вы, наверное, ждали на картинках справа серой ряби, а там цветные осколки. Это работа декодера. Шум мы добавили к латенту, а декодер сделает картинку из чего угодно.

В DDPM бабочка пропадает намного раньше. На середине прямого пути ещё видно, что это было, а на середине пути DDPM уже нет. И вся вторая половина тысячи шагов уходит на картинки, где почти ничего не разглядеть.

А дуга получается потому, что квадраты двух долей в сумме всегда дают 1, как квадраты координат точки на окружности. Даже если пара точки известна, идти к ней приходится по дуге, а по дуге большими шагами не пройдёшь.

На прямом пути остаются только изгибы из раздела 2, и шагов нужно меньше. На это авторы Stable Diffusion 3 и рассчитывали.

## 5. Как сообщить DiT, сколько на картинке шума
{: id="5-dit-a-vit-that-is-told-how-noisy-the-picture-is"}

Большую часть DiT вы уже знаете. Режем латент 32×32 на патчи 2×2, получаем 256 квадратов по 16 чисел. Каждый превращаем линейным слоем в вектор, прибавляем позиции и пропускаем через энкодер трансформера из урока 11.

В конце линейный слой делает из каждого вектора снова патч 2×2. Токена класса тут нет, сеть отвечает сразу про всю картинку.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/ru/tokens-light.png" width="760" alt="Из латента в токены и обратно. Латент из 4 каналов по 32 на 32 числа режут на патчи 2 на 2. В каждом патче 16 чисел, линейный слой превращает их в вектор, и таких векторов 256. После блоков другой линейный слой делает из каждого вектора снова 16 чисел, и патчи ставят на место" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/ru/tokens-dark.png" width="760" alt="Из латента в токены и обратно. Латент из 4 каналов по 32 на 32 числа режут на патчи 2 на 2. В каждом патче 16 чисел, линейный слой превращает их в вектор, и таких векторов 256. После блоков другой линейный слой делает из каждого вектора снова 16 чисел, и патчи ставят на место" loading="lazy">

Остался вопрос, которого у ViT не было. Как сообщить сети, что сейчас момент 700 из 1000 и что под шумом должна быть бабочка монарх?

Время превращается в вектор через синусы и косинусы, как позиции в самом первом трансформере. У класса свой вектор, как у слова. Ну и куда их теперь девать?

Можно поставить время и класс в последовательность ещё двумя токенами. Можно добавить в каждый блок перекрёстное внимание, как в декодере из [урока 5](https://modelsofmind.com/blog/2026/transformer-architectures-05-t5/).

Пиблс и Се попробовали и то и другое, а потом кое-что постраннее. Оно и победило. Числа на схеме — это FID, он показывает, насколько рисунки далеки от настоящих фотографий. Чем он меньше, тем лучше.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/ru/blocks-light.png" width="760" alt="Четыре способа сообщить блоку время и класс. У каждого подписано расстояние Фреше после 400 000 шагов, и чем оно меньше, тем лучше. Два лишних токена в последовательности дают 35,24, дополнительное перекрёстное внимание 26,14. Если из времени и класса вычислять масштаб и сдвиг нормализации, adaLN, получается 25,21. То же самое с вентилями, которые начинают с нуля, adaLN-Zero, даёт 19,47" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/ru/blocks-dark.png" width="760" alt="Четыре способа сообщить блоку время и класс. У каждого подписано расстояние Фреше после 400 000 шагов, и чем оно меньше, тем лучше. Два лишних токена в последовательности дают 35,24, дополнительное перекрёстное внимание 26,14. Если из времени и класса вычислять масштаб и сдвиг нормализации, adaLN, получается 25,21. То же самое с вентилями, которые начинают с нуля, adaLN-Zero, даёт 19,47" loading="lazy">

Победитель последовательность не трогает, он меняет нормализацию слоя. Обычно она приводит каждый токен к среднему 0 и разбросу 1, потом умножает на выученный масштаб и прибавляет выученный сдвиг. Для любого входа они одни и те же.

В DiT эти числа напрямую не учат. Их вычисляет линейный слой из времени и класса, заново для каждой картинки, каждого момента и каждого блока. Это адаптивная нормализация слоя, adaptive layer norm, или коротко adaLN:

$$\mathbf{h} \leftarrow \mathbf{h} + \boldsymbol{\alpha} \odot \mathrm{Attention}\big((1 + \boldsymbol{\gamma}) \odot
\mathrm{LN}(\mathbf{h}) + \boldsymbol{\beta}\big), \qquad
(\boldsymbol{\beta}, \boldsymbol{\gamma}, \boldsymbol{\alpha}) = \mathbf{W}\,\mathrm{SiLU}(\mathbf{c}).$$

Здесь $$\mathbf{c}$$ — сумма векторов времени и класса. По ней линейный слой $$\mathbf{W}$$ считает сдвиг $$\boldsymbol{\beta}$$, масштаб $$\boldsymbol{\gamma}$$ и *вентиль* $$\boldsymbol{\alpha}$$. Вентиль задаёт, с каким весом прибавить к токену то, что посчитал слой. У MLP свои три вектора, всего на блок выходит шесть, и для всех токенов они одинаковые.

В статьях это называется *модуляцией*. А в коде и выводе этого урока такие слои подписаны `mixing desk`, «микшерный пульт», не удивляйтесь. (Буквы здесь из статьи. С $$\alpha$$ и $$\beta$$ из раздела 4 они никак не связаны.)

*Zero* в названии adaLN-Zero — про самое начало обучения. Матрица $$\mathbf{W}$$ сначала состоит из одних нулей, поэтому все вентили закрыты, и каждый блок возвращает ровно то, что получил.

По ходу обучения вентили открываются там, где от блока есть польза. Может показаться, что с одними нулями сеть вообще ничему не научится. Научится.

Последний слой тоже начинает с нулей, но градиент он получает с первого же шага. Как только его веса станут ненулевыми, градиент дойдёт и до вентилей. В статье adaLN обошёл перекрёстное внимание примерно на единицу FID, а вместе с нулями почти на семь.

```python
def time_features(t, dim=256, less=0):  # `less` is for the check in section 6
    half = dim // 2
    powers = torch.arange(half, device=t.device) / (half - less)
    rates = torch.exp(-math.log(10000) * powers)
    angles = t[:, None].float() * rates
    return torch.cat([angles.cos(), angles.sin()], dim=-1)


def grid_positions(d, side):  # half of the vector for the column, half for the row
    def waves(place, d):
        rates = 1 / 10000 ** (torch.arange(d // 2).double() / (d / 2))
        angles = place.flatten().double()[:, None] * rates
        return torch.cat([angles.sin(), angles.cos()], dim=1)

    line = torch.arange(side)
    rows, columns = torch.meshgrid(line, line, indexing="ij")
    return torch.cat([waves(columns, d // 2), waves(rows, d // 2)], dim=1).float()


def modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x):
        b, n, d = x.shape
        qkv = self.qkv(x).view(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.out(x.transpose(1, 2).reshape(b, n, d))
```

Теперь сам блок. У нормализаций слоя своих весов нет (`elementwise_affine=False`), масштаб и сдвиг приходят снаружи.

```python
class DiTBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(d, heads)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)
        self.to_six = nn.Linear(d, 6 * d)  # the mixing desk

    def forward(self, x, c):
        six = self.to_six(F.silu(c)).chunk(6, dim=-1)
        shift1, scale1, gate1, shift2, scale2, gate2 = six
        x = x + gate1[:, None] * self.attn(modulate(self.norm1(x), shift1, scale1))
        h = self.fc1(modulate(self.norm2(x), shift2, scale2))
        return x + gate2[:, None] * self.fc2(F.gelu(h, approximate="tanh"))


class DiT(nn.Module):
    def __init__(self, d, layers, heads, classes, out=4, side=32, patch=2):
        super().__init__()
        self.patch, self.out = patch, out
        self.patch_embed = nn.Conv2d(4, d, kernel_size=patch, stride=patch)
        positions = grid_positions(d, side // patch)[None]
        self.register_buffer("pos", positions, persistent=False)
        self.time1, self.time2 = nn.Linear(256, d), nn.Linear(d, d)
        self.label = nn.Embedding(classes + 1, d)  # the last one means "no class given"
        self.blocks = nn.ModuleList([DiTBlock(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.to_two = nn.Linear(d, 2 * d)
        self.head = nn.Linear(d, patch * patch * out)

    def condition(self, t, label):
        return self.time2(F.silu(self.time1(time_features(t)))) + self.label(label)

    def unpatchify(self, x):
        b, side, p = len(x), int(x.shape[1] ** 0.5), self.patch
        x = x.view(b, side, side, p, p, self.out).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(b, self.out, side * p, side * p)

    def forward(self, z, t, label):  # t from 0 to 1,000
        x = self.patch_embed(z).flatten(2).transpose(1, 2) + self.pos
        c = self.condition(t, label)
        for block in self.blocks:
            x = block(x, c)
        shift, scale = self.to_two(F.silu(c)).chunk(2, dim=-1)
        return self.unpatchify(self.head(modulate(self.norm(x), shift, scale)))
```

PyTorch заполняет новые слои маленькими случайными числами, так что нули придётся расставить самим, в каждом слое модуляции и в последнем слое. Проверим, что необученный DiT действительно ничего не делает.

```python
def start(model, zero=True):
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    nn.init.xavier_uniform_(model.patch_embed.weight.view(len(model.pos[0, 0]), -1))
    for layer in [model.label, model.time1, model.time2]:
        nn.init.normal_(layer.weight, std=0.02)
    if zero:
        for layer in [*(block.to_six for block in model.blocks), model.to_two, model.head]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
    return model


torch.manual_seed(SEED)
newborn = start(DiT(384, 12, 6, classes=8))
z, t, y = latents[:2], torch.tensor([100.0, 900.0]), torch.tensor([0, 5])
with torch.no_grad():
    x = newborn.patch_embed(z).flatten(2).transpose(1, 2) + newborn.pos
    through = newborn.blocks[0](x, newborn.condition(t, y))
    answer = newborn(z, t, y)
print("tokens:", tuple(x.shape), " answer:", tuple(answer.shape))
print("the first block changes nothing:", torch.equal(through, x))
print("the answer before training:", answer.abs().max().item())
```

<pre class="tfs-printed" markdown="0"><code>tokens: (2, 256, 384)  answer: (2, 4, 32, 32)
the first block changes nothing: True
the answer before training: 0.0</code></pre>

## 6. DiT-XL/2 от Meta рисует монарха
{: id="6-metas-dit-xl2-draws-a-monarch"}

А теперь настоящая модель. Meta опубликовала DiT-XL/2. Буквы XL обозначают размер, двойка — сторону патча. Обучали её семь миллионов шагов на тысяче классов ImageNet.

Лицензия CC BY-NC, то есть играть с моделью можно сколько угодно, а вот бизнес на ней строить нельзя. Шесть из тысячи классов — бабочки, из-за них мы её и взяли.

Загружаем веса в наш класс. Названия слоёв другие, а числа подходят.

Если откроете файл, две вещи покажутся странными. В нём 28 одинаковых копий маленьких слоёв для времени и класса, по одной на блок. Мы берём одну.

И ещё модель Meta выдаёт восемь каналов, хотя мы ждали четыре. В остальных четырёх она предсказывает дисперсию, то есть насколько не уверена в каждом шаге. Нашему способу рисования это не нужно.

```python
REPO = "facebook/DiT-XL-2-256"


def rename(state):
    table = {"attn.out": "attn1.to_out.0", "fc1": "ff.net.0.proj", "fc2": "ff.net.2"}
    table["to_six"] = "norm1.linear"
    first = "transformer_blocks.0.norm1.emb."
    pairs = {"patch_embed": "pos_embed.proj", "to_two": "proj_out_1", "head": "proj_out_2"}
    pairs["time1"] = first + "timestep_embedder.linear_1"
    pairs["time2"] = first + "timestep_embedder.linear_2"
    ours = {"label.weight": state[first + "class_embedder.embedding_table.weight"]}
    for kind in ["weight", "bias"]:
        for name, theirs in pairs.items():
            ours[f"{name}.{kind}"] = state[f"{theirs}.{kind}"]
        for i in range(28):
            old, new = f"transformer_blocks.{i}.", f"blocks.{i}."
            qkv = [state[f"{old}attn1.to_{letter}.{kind}"] for letter in "qkv"]
            ours[f"{new}attn.qkv.{kind}"] = torch.cat(qkv)
            for name, theirs in table.items():
                ours[f"{new}{name}.{kind}"] = state[f"{old}{theirs}.{kind}"]
    return ours
```

```python
if SMOKE:  # a small model with random weights stands in for Meta's
    xl = start(DiT(96, 4, 4, classes=1000, out=8), zero=False)
else:
    with torch.device("meta"):
        xl = DiT(1152, 28, 16, classes=1000, out=8)
    file = hf_hub_download(REPO, "transformer/diffusion_pytorch_model.bin")
    state = torch.load(file, map_location="cpu", weights_only=True)
    print(xl.load_state_dict(rename(state), assign=True))
    del state
    xl.pos = grid_positions(1152, 16)[None]
xl = xl.to(device).eval().requires_grad_(False)
size = sum(p.numel() for p in xl.parameters())
desks = sum(p.numel() for block in xl.blocks for p in block.to_six.parameters())
print(f"{size / 1e6:.0f} million weights, of them {desks / size:.0%} in the mixing desks")
```

<pre class="tfs-printed" markdown="0"><code>&lt;All keys matched successfully&gt;
675 million weights, of them 33% in the mixing desks</code></pre>

Прежде чем верить картинкам, сделаем проверку. В библиотеке `diffusers` есть та же модель. Дадим обеим один и тот же шум, и ответы должны совпасть.

Правда, в одной мелочи они расходятся. В коде Meta показатели степени у синусов делят на 128, а в библиотеке на 127. Для проверки, и только для неё, делаем как в библиотеке.

```python
if not SMOKE:
    from diffusers import DiTTransformer2DModel

    theirs = DiTTransformer2DModel.from_pretrained(
        REPO, subfolder="transformer", use_safetensors=False)
    theirs = theirs.to(device).eval()
    z = torch.randn(2, 4, 32, 32, device=device)
    t, y = torch.tensor([500, 20], device=device), torch.tensor([323, 207], device=device)
    metas = time_features
    with torch.no_grad():
        answer = theirs(z, timestep=t, class_labels=y).sample
        print(f"a typical number in the answer: {answer.abs().mean():.1f}")
        for less, way in [(0, "as Meta counts"), (1, "as the library counts")]:
            time_features = functools.partial(metas, less=less)
            gap = (xl(z, t, y) - answer).abs().max()
            print(f"{way}, the two differ by up to {gap:.0e}")
    time_features = metas
    del theirs
```

<pre class="tfs-printed" markdown="0"><code>a typical number in the answer: 0.5
as Meta counts, the two differ by up to 6e-02
as the library counts, the two differ by up to 2e-06</code></pre>

Модель та же. А мелочь в синусах, оказывается, может сдвинуть ответ на десятую часть его обычной величины. Так что если ваши числа никак не сходятся с библиотечными, начните с самой скучной функции.

И ещё раз про слои модуляции. В них треть всех весов модели. Они считают масштабы, сдвиги и вентили и ни одного патча не видят.

Авторы следующих моделей это заметили. В FLUX.2, которую мы запустим в конце, у блоков одного вида слой модуляции общий, и от этой трети почти ничего не осталось.

Чтобы рисовать, идём по пути DDPM в обратную сторону. На каждом шаге сеть говорит, какой тут шум, мы его вычитаем и получаем догадку о готовой картинке. А потом добавляем тот же шум обратно, но поменьше, сколько положено для следующего момента.

Этот способ рисования называется DDIM<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Источник 9: Song, J., Meng, C., &amp; Ermon, S. (2020). Denoising diffusion implicit models. ICLR 2021.">9</a>]</sup>. Он позволяет пропускать шаги, и тысячу моментов мы проходим за пятьдесят.

Есть ещё один приём. Без него картинки у генераторов много лет выходили такие, что смотреть не хотелось. При обучении класс один раз из десяти прятали, и та же сеть научилась рисовать просто *что-нибудь*.

Спросим её дважды, с классом и без, и возьмём разницу. Она показывает, в какую сторону менять картинку, чтобы та больше походила на монарха. И пойдём в эту сторону дальше, чем предложила сеть:

$$\tilde{\boldsymbol{\varepsilon}} = \boldsymbol{\varepsilon}_\theta(\mathbf{z}, \varnothing) + g \cdot \big(
\boldsymbol{\varepsilon}_\theta(\mathbf{z}, c) - \boldsymbol{\varepsilon}_\theta(\mathbf{z}, \varnothing) \big).$$

Это *classifier-free guidance*, «усиление подсказки»<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Источник 10: Ho, J., &amp; Salimans, T. (2022). Classifier-free diffusion guidance. arXiv.">10</a>]</sup>. При $$g = 1$$ модель рисует как умеет, при $$g > 1$$ черты класса преувеличены, как на карикатуре. Ну и людям так больше нравится.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/ru/guidance-light.png" width="760" alt="Classifier-free guidance в виде стрелок. От зашумлённой картинки одна стрелка показывает ответ сети без класса, другая ответ для монарха. Разницу между ними умножают на g и прибавляют к первой, поэтому при g = 4 итоговая стрелка уходит далеко за стрелку монарха" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/ru/guidance-dark.png" width="760" alt="Classifier-free guidance в виде стрелок. От зашумлённой картинки одна стрелка показывает ответ сети без класса, другая ответ для монарха. Разницу между ними умножают на g и прибавляют к первой, поэтому при g = 4 итоговая стрелка уходит далеко за стрелку монарха" loading="lazy">

```python
NOTHING = 1000  # the class "no class given"
kept = kept.to(device)


@torch.no_grad()
def draw_xl(noise, label, guidance=4.0, steps=50, swap=None, watch=False):
    z, seen = noise.to(device), []
    label = torch.as_tensor(label, device=device).expand(len(z))
    times = torch.linspace(999, 0, steps).long().tolist() + [None]
    for i, (now, after) in enumerate(zip(times[:-1], times[1:])):
        if swap and i == swap[0]:  # change of plan: from this step on, another class
            label = torch.full_like(label, swap[1])
        both = torch.cat([label, torch.full_like(label, NOTHING)])
        t = torch.full((len(both),), now, device=device)
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            eps = xl(torch.cat([z, z]), t, both)[:, :4].float()
        given, free = eps.chunk(2)
        eps = free + guidance * (given - free)
        picture = (z - (1 - kept[now]).sqrt() * eps) / kept[now].sqrt()
        seen.append(torch.stack([z[0], picture[0]]).cpu())
        level = kept[after] if after is not None else torch.tensor(1.0)
        z = level.sqrt() * picture + (1 - level).sqrt() * eps
    return (z, seen) if watch else z
```

```python
kinds = {321: "admiral", 322: "ringlet", 323: "monarch"}
kinds |= {324: "cabbage butterfly", 325: "sulphur butterfly", 326: "lycaenid"}
torch.manual_seed(3)
static = torch.randn(6, 4, 32, 32)
steps = 4 if SMOKE else 50
strengths = [4.0] if SMOKE else [1.0, 1.5, 4.0, 8.0]
drawn = [decode(draw_xl(static, list(kinds), g, steps)) for g in strengths]
titles = [f"{kind}, g = {g}" for g in strengths for kind in kinds.values()]
show(np.concatenate(drawn), titles, columns=6, width=2.0)
```

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-09.png" alt="Шесть бабочек из ImageNet при четырёх значениях усиления. При 1 они немного небрежные, при 4 чёткие и крупные, при 8 цвета слишком яркие." loading="lazy">

В каждом столбце шум один и тот же, поэтому видно, как усиление меняет картинку. При 1 бабочки правдоподобные, но чуть небрежные.

При 4 хоть в определитель вставляй, и фон размылся, чтобы не мешать. При 8 цвета уже вырви глаз.

А в таблице из статьи лучший результат у скромных 1,5. Там FID 2,27 против 9,62 без усиления.

FID, расстояние Фреше, сравнивает десятки тысяч рисунков с огромным набором фотографий. Он растёт и от плохих картинок, и от однообразных. С усилением картинки лучше, но однообразнее, так что добавлять его стоит чуть-чуть.

Но отобранные для показа картинки 256×256 авторы нарисовали с усилением 4. Десятки тысяч рисунков никто разглядывать не будет. Вы смотрите на один и хотите, чтобы хорош был именно он.

Посмотрим, как получается один рисунок. В верхнем ряду то, что сеть получает на вход, в нижнем готовая картинка, какой её представляет сеть. Здесь десять моментов из пятидесяти.

```python
final, seen = draw_xl(static[2:3], 323, steps=steps, watch=True)
picks = np.linspace(0, steps - 1, min(10, steps)).round().astype(int)
given = decode(torch.stack([seen[i][0] for i in picks]))
believed = decode(torch.stack([seen[i][1] for i in picks]))
titles = [f"step {i + 1}" for i in picks] + [""] * len(picks)
show(np.concatenate([given, believed]), titles, columns=len(picks), width=1.3)
```

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-10.png" alt="Один монарх в десять моментов из пятидесяти. Вверху то, что сеть получает, от шума до картинки. Внизу готовая картинка, какой её представляет сеть, от бурого пятна на зелёном до монарха." loading="lazy">

Первая картинка в нижнем ряду — просто каша. Чтобы получить догадку, мы делим на долю картинки в смеси, а доля эта в первый момент почти нулевая.

Дальше видно бурое пятно посреди зелёного, что-то вроде среднего всех монархов на всех лугах. Потом проступает крыло, за ним прожилки и пятнышки по краю, а усики и последние оттенки уже в самом конце.

Сеть рисует от крупного к мелкому, хотя никто её об этом не просил. Мелкие детали пропадают в шуме первыми, а крупные формы последними. На обратном пути крупные, значит, видно раньше.

Значит, на каком-то шаге модель решает, что именно рисует, и этот шаг можно найти. Начнём рисовать монарха, а через несколько шагов попросим вместо него капустницу.

```python
moments = [0, 1, 2, 3] if SMOKE else [0, 6, 9, 12, 15, 20, 25, 30, 40, 50]
swapped = [draw_xl(static[2:3], 323, steps=steps, swap=(m, 324)) for m in moments]
titles = [f"monarch for {m} steps" for m in moments]
show(decode(torch.cat(swapped)), titles, columns=5, width=2.0)
```

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-11.png" alt="Монарх, которого после 0–50 шагов попросили заменить на капустницу. Если попросить рано, получается белая бабочка. Чуть позже белая бабочка сидит на оранжевом цветке, ещё позже большое крыло монарха закрашено бледно-зелёным, а под конец остаётся монарх." loading="lazy">

Это моя любимая картинка в уроке. Передумаете после шести шагов, и получится капустница, как ни в чём не бывало. После сорока уже поздно. Это монарх, монархом он и останется.

А между ними, с девятого шага по пятнадцатый, посреди картинки уже есть что-то оранжевое, а заказали-то белую бабочку. Вот незадача. И сеть выкручивается.

Из оранжевого получается цветок, и капустница садится на него. Чуть позже большое крыло уже никуда не денешь, и сеть его закрашивает. А если передумать после тридцати шагов, из-под новой краски проступает старая.

То есть что рисовать, модель решает рано, а остальное время занимается деталями. Этим пользуются программы, которые начинают рисовать с вашей фотографии. Они добавляют к ней шум, а потом шаг за шагом его убирают. Ползунок «strength», «сила», как раз и задаёт, сколько шума добавить.

Если немного, изменятся разве что прожилки. А если много, вместо монарха вам могут вернуть цветок.

Теперь посмотрим, что делают слои модуляции.

```python
moments = torch.arange(0, 1000, 25, device=device)
with torch.no_grad():
    asked = F.silu(xl.condition(moments, torch.full_like(moments, 323)))
    silent = F.silu(xl.condition(moments, torch.full_like(moments, NOTHING)))
    desk = torch.stack([block.to_six(asked) for block in xl.blocks])  # (28, 40, 6 d)
    plain = torch.stack([block.to_six(silent) for block in xl.blocks])
parts = desk.unflatten(-1, (6, -1))
changes = (desk - plain).unflatten(-1, (6, -1))
charts = {
    "gate after attention": parts[:, :, 2].abs().mean(-1),
    "gate after the MLP": parts[:, :, 5].abs().mean(-1),
    "what the class changes in the scales": changes[:, :, [1, 4]].abs().mean((-1, -2)),
}
warm = LinearSegmentedColormap.from_list("warm", [COLORS["card"], COLORS["att"]])
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (title, values) in zip(axes, charts.items()):
    extent = [0, 1000, 0.5, len(values) + 0.5]
    image = ax.imshow(
        values.float().cpu(), aspect="auto", origin="lower", cmap=warm, extent=extent
    )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("t, from a clean picture to pure noise")
    ax.grid(False)
    plt.colorbar(image, ax=ax)
axes[0].set_ylabel("block")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-12.png" alt="Что делают слои модуляции в каждом блоке и в каждый момент. Тепловые карты, где строки — 28 блоков, а столбцы — время. Сильнее всего вентили открыты в блоках с 24 по 27, а класс важнее всего в блоках с 6 по 17." loading="lazy">

В строках здесь блоки, в столбцах моменты. Рисование идёт справа налево.

Сильнее всего вентили открыты в последних блоках, кроме самого последнего, и чем чище картинка, тем сильнее. Думаю, там и рисуются прожилки, но это только моя догадка.

Класс сильнее всего влияет на блоки с шестого по семнадцатый, причём в любой момент одинаково. На сороковом шаге указание «капустница» такое же сильное, как и на первом. Просто к этому времени в картинке уже слишком много монарха.

## 7. Свой DiT на тысяче бабочек
{: id="7-your-own-dit-on-a-thousand-butterflies"}

DiT-XL видел больше миллиона фотографий, и обучали его на целом кластере TPU. А у нас тысяча фотографий и одна чужая видеокарта 2018 года. Поэтому берём самый маленький DiT из статьи, S/2, с 12 блоками и векторами по 384 числа, и прямой путь вместо пути DDPM.

Нужны классы, иначе и попросить будет не о чем. Названия не подойдут, они почти все разные. А вот по цвету бабочек разложить можно.

Считаем средний цвет крыльев и раскладываем тысячу бабочек методом *k-means* на восемь групп. Цвета сравниваем в пространстве CIELAB, там равные расстояния и на глаз кажутся примерно равными.

```python
from skimage.color import lab2rgb, rgb2lab
from sklearn.cluster import KMeans

COLOURS = 4 if SMOKE else 8
colours = rgb2lab(images / 255.0)
wings = images.min(axis=-1) < 235  # everything that isn't the white page
average = np.stack([c[w].mean(axis=0) for c, w in zip(colours, wings)])
heaps = KMeans(COLOURS, n_init=10, random_state=SEED).fit(average)
label = torch.tensor(heaps.labels_).long()
paint = lab2rgb(heaps.cluster_centers_[None])[0]

fig, axes = plt.subplots(COLOURS, 13, figsize=(13, COLOURS * 1.0))
for c in range(COLOURS):
    members = np.flatnonzero(heaps.labels_ == c)
    axes[c, 0].imshow(paint[c][None, None])
    axes[c, 0].set_title(f"{c}: {len(members)} pictures", fontsize=8)
    for ax, i in zip(axes[c, 1:], members):
        ax.imshow(images[i])
    for ax in axes[c]:
        ax.axis("off")
plt.tight_layout(pad=0.2)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-13.png" alt="Бабочки, разложенные по цвету на восемь групп. В каждом ряду показан средний цвет группы, число картинок в ней и двенадцать бабочек. На одной фотографии в последнем ряду видна линейка." loading="lazy">

Синей группы нет. Синих бабочек тут мало, а самая яркая из них попала к серовато-коричневым, потому что у неё чёрная кайма, и в среднем синего почти не осталось.

Ну и ладно. Нам нужны классы, которые модель сможет отличить друг от друга, и эти годятся.

Десятую часть бабочек откладываем и модели никогда не показываем, они пригодятся для проверки. Остальные идут в обучение дважды, как есть и зеркально.

Шаг обучения тот же, что и на плоскости в разделе 2. Если не считать мелочей, отличий три. Во-первых, один раз из десяти вместо класса подставляем «ничего», чтобы потом работало усиление.

Во-вторых, моменты выбираем неравномерно, по рецепту Stable Diffusion 3. Берём случайное число из нормального распределения и пропускаем через сигмоиду, так что чаще выпадает середина. По краям учиться почти нечему, картинка там либо почти готова, либо её ещё совсем нет.

И в-третьих, рядом с моделью держим её копию, веса которой усредняются по ходу обучения. В статьях это EMA, экспоненциальное скользящее среднее, у нас в коде `shadow`. Её веса меньше меняются от шага к шагу, так что рисовать будем ею. Время модель получает по шкале от 0 до 1000, как у Meta, отсюда и `1000 * t`.

```python
order = np.random.default_rng(SEED).permutation(len(images))
held, shown = order[: len(order) // 10], order[len(order) // 10 :]
mirrored = encode(images[:, :, ::-1].copy())
train_z = torch.cat([latents[shown], mirrored[shown]]).to(device)
train_y = torch.cat([label[shown], label[shown]]).to(device)
seen = shown[: len(held)]  # as many of the others, to compare
print("to learn from:", len(shown), "and their reflections; set aside:", len(held))


def flow_loss(model, z, y, t, eps):
    road = t[:, None, None, None]
    guess = model((1 - road) * z + road * eps, 1000 * t, y)
    return ((guess - (eps - z)) ** 2).mean(dim=(1, 2, 3))


@torch.no_grad()
def exam(model, rows):  # the same noise and the same moments every time
    z, y, scores = latents[rows].to(device), label[rows].to(device), []
    rng = torch.Generator(device).manual_seed(0)
    eps = torch.randn(z.shape, generator=rng, device=device)
    for t in [0.1, 0.3, 0.5, 0.7, 0.9]:
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            t = torch.full((len(z),), t, device=device)
            scores.append(flow_loss(model, z, y, t, eps).mean().item())
    return np.mean(scores)
```

<pre class="tfs-printed" markdown="0"><code>to learn from: 900 and their reflections; set aside: 100</code></pre>

```python
def step_rate(step, peak=3e-4, warmup=200):
    return peak * min(1, step / warmup)


def train(model, steps, album=None, marks=(), look=None, quiet=False, batch=64):
    all_z, all_y = album or (train_z, train_y)
    shadow = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    diary, losses, begun = [], [], time.time()
    for step in range(1, steps + 1):
        pick = torch.randint(len(all_z), (batch,), device=device)
        z, y = all_z[pick], all_y[pick].clone()
        y[torch.rand(batch, device=device) < 0.1] = COLOURS  # one in ten has no class
        t = torch.randn(batch, device=device).sigmoid()
        optimizer.param_groups[0]["lr"] = step_rate(step)
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            loss = flow_loss(model, z, y, t, torch.randn_like(z)).mean()
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        keep = min(0.9995, (1 + step) / (10 + step))  # a short memory at first
        with torch.no_grad():
            for slow, fast in zip(shadow.parameters(), model.parameters()):
                slow.lerp_(fast, 1 - keep)
        losses.append(loss.item())
        if step in marks:
            scores = [exam(shadow, seen), exam(shadow, held)]
            diary.append([step, np.mean(losses[-250:]), *scores])
            if look:
                look(shadow, step)
            minutes = (time.time() - begun) / 60
            if not quiet:
                print(f"step {step:6,}  loss {diary[-1][1]:.3f}  {minutes:4.1f} min")
    return shadow, pd.DataFrame(diary, columns=["step", "loss", "shown", "set aside"])
```

А обратный путь от шума к бабочке — это `walk_back` из раздела 2, к которому добавили усиление.

```python
@torch.no_grad()
def draw(model, noise, y, steps=50, guidance=2.0):
    z, times = noise.to(device), torch.linspace(1, 0, steps + 1).tolist()
    y = torch.as_tensor(y, device=device).expand(len(z))
    for now, after in zip(times[:-1], times[1:]):
        t = torch.full((len(z),), 1000 * now, device=device)
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            free = model(z, t, torch.full_like(y, COLOURS))
            v = free + guidance * (model(z, t, y) - free)
        z = z - (now - after) * v.float()
    return z
```

Сначала проверим авторов статьи. Нули в adaLN-Zero правда нужны или это просто красивая история? Берём две новые модели, одинаковые во всём, кроме того, чем заполнены в начале слои модуляции и последний слой, и даём каждой по пятьсот шагов.

```python
shape = (96, 2, 4) if SMOKE else (384, 12, 6)
trial = 20 if SMOKE else 500
every = range(trial // 10, trial + 1, trial // 10)
fig, ax = plt.subplots(figsize=(7, 3.4))
starts = [(True, "att", "gates start at zero"), (False, "data", "random start")]
for zero, color, name in starts:
    torch.manual_seed(SEED)
    model = start(DiT(*shape, classes=COLOURS), zero).to(device)
    _, diary = train(model, trial, marks=every, quiet=True)
    ax.plot(diary["step"], diary["set aside"], "o-", color=COLORS[color], label=name)
    final = diary["set aside"].iloc[-1]
    print(f"{name:20s} loss on the butterflies set aside: {final:.3f}")
ax.set_xlabel("step")
ax.set_ylabel("loss, butterflies set aside")
ax.legend(frameon=False)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>gates start at zero  loss on the butterflies set aside: 0.514
random start         loss on the butterflies set aside: 0.551</code></pre>

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-14.png" alt="Нули и случайные числа в начале обучения. Две кривые потерь за 500 шагов. С нулями обучение начинается медленнее, примерно к шагу 200 догоняет и дальше держится чуть ниже." loading="lazy">

Большая часть сети поначалу закрыта, вот нули и отстают. К шагу 200 разрыва уже нет, а дальше они впереди.

Запуск всего один на каждый вариант, так что за такую маленькую разницу я бы не поручилась. Но авторы видели похожее в гораздо большем масштабе, и там нули улучшили FID почти на шесть единиц.

Теперь обучаем долго, примерно полчаса. По дороге несколько раз останавливаемся, и усреднённая копия рисует восемь бабочек, по одной на каждый цвет, всегда из одного и того же шума.

```python
rng = torch.Generator("cpu").manual_seed(1)
same_noise = torch.randn(8, 4, 32, 32, generator=rng)
same_colours = torch.arange(8) % COLOURS
diary_pictures = {}


def look(shadow, step):
    diary_pictures[step] = decode(draw(shadow, same_noise, same_colours, steps=25))


torch.manual_seed(SEED)
mine = start(DiT(*shape, classes=COLOURS)).to(device)
size = sum(p.numel() for p in mine.parameters())
print(f"{size / 1e6:.1f} million weights")
total = 40 if SMOKE else 5000
marks = [10, 40] if SMOKE else [250, 500, 1000, 2000, 3000, 4000, 5000]
mine, diary = train(mine, total, marks=marks, look=look)
```

<pre class="tfs-printed" markdown="0"><code>32.5 million weights
step    250  loss 1.139   1.4 min
step    500  loss 0.550   2.9 min
step  1,000  loss 0.478   5.7 min
step  2,000  loss 0.434  11.3 min
step  3,000  loss 0.409  16.8 min
step  4,000  loss 0.391  22.4 min
step  5,000  loss 0.373  28.0 min</code></pre>

```python
pages = list(diary_pictures)
titles = [f"step {s:,}" if k == 0 else "" for s in pages for k in range(8)]
show(np.concatenate(list(diary_pictures.values())), titles, columns=8, width=1.55)
```

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-15.png" alt="Восемь бабочек в семь моментов обучения. После 250 шагов это мозаика, а после 5000 бабочки с прожилками и усиками. Над второй, бледной, висит полоска с делениями, похожая на линейку." loading="lazy">

После 250 шагов бабочки такие, будто их кошка принесла. Сеть уже знает, что бабочка симметричная, а остальное мозаика. Даже патчи видно.

После тысячи очертания готовы. Потом прорисовываются края крыльев, прожилки, усики. Шум в столбце не меняется, так что можно проследить за одной и той же бабочкой.

Второй бабочке не повезло. Над головой у неё висит бледная полоска с делениями, и сеть тут не виновата. На некоторых музейных снимках лежит линейка или этикетка (поищите линейку в последнем ряду на картинке с восемью группами). Откуда сети знать, что к бабочке они не относятся?

```python
fig, ax = plt.subplots(figsize=(7.5, 3.6))
for column, color in [("shown", "att"), ("set aside", "dec")]:
    ax.plot(diary["step"], diary[column], "o-", color=COLORS[color], label=column)
ax.set_xlabel("step")
ax.set_ylabel("loss, same noise, same moments")
ax.legend(frameon=False)
plt.show()
print(diary.round(3).to_string(index=False))
```

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-16.png" alt="Потеря на показанных и на отложенных бабочках. Сначала обе кривые снижаются вместе. Потом кривая показанных бабочек идёт вниз и дальше, а вторая выравнивается." loading="lazy">

<pre class="tfs-printed" markdown="0"><code> step  loss  shown  set aside
  250 1.139  0.634      0.609
  500 0.550  0.532      0.514
 1000 0.478  0.488      0.474
 2000 0.434  0.452      0.446
 3000 0.409  0.432      0.435
 4000 0.391  0.415      0.430
 5000 0.373  0.399      0.430</code></pre>

Примерно три тысячи шагов обе кривые идут вниз вместе. Всё, что сеть узнаёт об одной бабочке, годится и для остальных. Потом кривые расходятся.

На бабочках, которых сеть видела, потеря снижается и дальше, а на остальных почти остановилась. С этого места сеть учит уже *конкретных* бабочек, а чем это кончается, мы видели в разделе 3.

Но на отложенных потеря пока не растёт, так что пять тысяч шагов — это ещё нормально. Намного дальше я бы не пошла. (Отложенные бабочки случайно оказались чуть легче, поэтому смотрите на наклон кривых. Какая из них ниже, неважно.)

По самим рисункам вы этого не заметите. Они становятся только красивее.

```python
rng = torch.Generator("cpu").manual_seed(7)
fresh = torch.randn(8, 4, 32, 32, generator=rng)
rows, titles = [], []
for g in [2.0] if SMOKE else [1.0, 2.0, 4.0]:
    rows.append(decode(draw(mine, fresh, torch.arange(8) % COLOURS, guidance=g)))
    titles += [f"colour {c % COLOURS}, g = {g:.0f}" for c in range(8)]
show(np.concatenate(rows), titles, columns=8, width=1.55)
```

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-17.png" alt="Восемь цветов при трёх значениях усиления. В каждом столбце один и тот же шум. Чем больше усиление, тем ярче цвета." loading="lazy">

Цвет получается тот, который попросили, хотя без усиления ($$g = 1$$) только примерно. Да и бабочки порой разваливаются на куски, посмотрите на последнюю в ряду.

При 2 они уже целые. При 4 с цветом явный перебор. Я бы остановилась на 2.

```python
counts = [1, 2] if SMOKE else [1, 2, 4, 8, 16, 50]
strip = [decode(draw(mine, fresh[:6], torch.arange(6) % COLOURS, steps=n)) for n in counts]
titles = [f"{n} step" + "s" * (n > 1) if k == 0 else "" for n in counts for k in range(6)]
show(np.concatenate(strip), titles, columns=12, width=1.1)
```

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-18.png" alt="Шесть бабочек, нарисованных за 1–50 шагов. После одного шага они размытые, после 16 почти не отличаются от тех, что получились за 50." loading="lazy">

Один шаг, и вот она, та самая точка. Только теперь с крыльями. Фотографы Смитсоновского института клали каждую бабочку в середину кадра головой вверх, поэтому среднее всех бабочек одного цвета — это бабочка не в фокусе. (Цвета у неё ярче, чем должны быть, это всё усиление.)

При восьми шагах надо присмотреться, чтобы понять, чего не хватает, а после шестнадцати я разницу почти не вижу.

## 8. Ищем копии
{: id="8-open-the-drawer"}

Так нарисовала модель своих бабочек или запомнила? Нарисуем двести и для каждой найдём самую похожую картинку из тех, на которых сеть обучали.

Сравниваем латенты, зеркальные картинки тоже считаем. И сразу ищем вторую по близости, потому что само по себе «близко» ничего не значит. Две простые белые бабочки всегда близки друг к другу.

Гу с коллегами считают рисунок копией, если ближайший оригинал хотя бы втрое ближе второго. Так будем считать и мы.

```python
many = 16 if SMOKE else 200
rng = torch.Generator("cpu").manual_seed(11)
wishes = torch.randn(many, 4, 32, 32, generator=rng)
asked = torch.arange(many) % COLOURS
made = torch.cat([draw(mine, a, b) for a, b in zip(wishes.split(50), asked.split(50))])


def originals(z, book, rows):  # the two nearest; a mirror image is the same butterfly
    gaps = torch.cdist(z.flatten(1).float(), book.flatten(1).float())
    gaps = torch.stack(gaps.chunk(2, dim=1)).min(dim=0).values  # (drawings, butterflies)
    near = gaps.topk(2, largest=False)
    return near.values.cpu(), rows[near.indices[:, 0].cpu().numpy()]


gaps, source = originals(made, train_z, shown)
ratio = gaps[:, 0] / gaps[:, 1]
copies = (ratio < 1 / 3).float().mean()
print(f"copies by the one-third rule: {copies:.0%} of {many} drawings")
real_gaps, _ = originals(latents[held].to(device), train_z, shown)
real_ratio = real_gaps[:, 0] / real_gaps[:, 1]
copies = (real_ratio < 1 / 3).float().mean()
print(f"the same for real butterflies it never saw: {copies:.0%}")
print(f"nearest original, median distance: drawings {gaps[:, 0].median():.1f}", end=", ")
print(f"real butterflies {real_gaps[:, 0].median():.1f}")
```

<pre class="tfs-printed" markdown="0"><code>copies by the one-third rule: 0% of 200 drawings
the same for real butterflies it never saw: 0%
nearest original, median distance: drawings 36.6, real butterflies 37.2</code></pre>

```python
closest = ratio.argsort()
picks = closest[torch.linspace(0, many - 1, 8).long()]
top, bottom = decode(made[picks.to(device)]), images[source[picks.numpy()]]
titles = [f"drawn, ratio {ratio[i]:.2f}" for i in picks] + ["nearest original"] * 8
show(np.concatenate([top, bottom]), titles, columns=8, width=1.6)
```

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-19.png" alt="Восемь рисунков и ближайший оригинал к каждому. В большинстве пар совпадают тип крыла и цвета, но бабочки всё-таки разные." loading="lazy">

Ни одной копии. До ближайшего оригинала от рисунка так же далеко, как от настоящей бабочки, которой сеть не видела. И второй по близости оригинал почти не дальше первого. (Отношение этих двух расстояний написано над каждой картинкой, оно близко к 1.)

У первой пары отношение самое маленькое из всех двухсот, так что если где-то и есть копия, то здесь. Посмотрите на неё и на остальные. Обычно похож тип крыла, часто и палитра, а бабочка другая.

А как же сеть Гу, которая копировала в девяти случаях из десяти? Она прошла свою тысячу картинок сорок тысяч раз.

Наша видела каждую из своих девятисот примерно 350 раз, в половине случаев зеркально. Мы просто остановились намного раньше.

Только вот проверка, которая всегда отвечает «копий нет», мало чего стоит. Вдруг она копий не замечает? Поэтому давайте специально испортим одну модель, в коде она называется `cheat`. Та же сеть, тот же рецепт, но учится она всего на шестнадцати бабочках.

```python
few = shown[:16]
book = torch.cat([latents[few], mirrored[few]]).to(device)
tags = torch.cat([label[few], label[few]]).to(device)
whose, growing = tags[torch.arange(len(wishes[:48])) % len(few)], {}


def catch(shadow, step):
    global source
    forged = draw(shadow, wishes[:48], whose, steps=25)
    gaps, source = originals(forged, book, few)
    copies = (gaps[:, 0] / gaps[:, 1] < 1 / 3).float().mean()
    print(f"step {step:5,}: copies {copies:4.0%} of {len(forged)} drawings")
    growing[step] = decode(forged[:8])


torch.manual_seed(SEED)
cheat = start(DiT(*shape, classes=COLOURS)).to(device)
marks = [10, 20] if SMOKE else [300, 600, 900, 1200, 1500]
_ = train(cheat, marks[-1], album=(book, tags), marks=marks, look=catch, quiet=True)
```

<pre class="tfs-printed" markdown="0"><code>step   300: copies   0% of 48 drawings
step   600: copies   6% of 48 drawings
step   900: copies  60% of 48 drawings
step 1,200: copies  81% of 48 drawings
step 1,500: copies 100% of 48 drawings</code></pre>

```python
stops = [marks[0], marks[1], marks[-1]]
rows = [growing[m] for m in stops] + [images[source[:8]]]
heads = [f"after {m} steps" for m in stops] + ["the original"]
titles = [head if k == 0 else "" for head in heads for k in range(8)]
show(np.concatenate(rows), titles, columns=8, width=1.55)
```

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-20.png" alt="Та же сеть, которую обучали только на шестнадцати бабочках. Три ряда рисунков после 300, 600 и 1500 шагов, а под ними ближайшие оригиналы. Последние рисунки выглядят так же, как оригиналы, вплоть до обрывка этикетки." loading="lazy">

После 300 шагов она ещё рисует новых бабочек, довольно грубых. После 1500 повторяет шестнадцать оригиналов, со всеми пятнышками и рваными краями, вплоть до обрывка этикетки над последней. А ведь мы уменьшили только набор. Зато каждую бабочку сеть увидела около шести тысяч раз.

Кстати, правило это довольно снисходительное. На шаге 600 оно находит всего несколько копий, а я на глаз вижу гораздо больше.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Осторожно</p>

Рисунки испорченной модели *лучше*, чем у честной. Они резче, и прожилки тоньше. Если судить по самым красивым картинкам, вы выберете именно её.
</div>

С большими моделями такое тоже бывает. В 2023 году Николас Карлини с коллегами взяли 350 000 картинок, которые чаще всего повторялись в обучающих данных Stable Diffusion, нарисовали по их подписям 175 миллионов изображений и нашли среди них 109 копий<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Источник 11: Carlini, N., Hayes, J., Nasr, M., et al. (2023). Extracting training data from diffusion models. USENIX Security 2023.">11</a>]</sup>. Это очень мало. Но каждая из них была чьей-то картинкой.

Так что если вы обучаете модель на своих картинках, смотрите, сколько их, как часто модель их видит, сколько среди них одинаковых и насколько велика сама модель. От этого и зависит, рисует она или копирует.

Сначала выбросьте дубликаты. Потом отложите десятую часть и следите, где разойдутся кривые. А прежде чем показывать кому-нибудь результаты, поищите среди них копии.

Правда, большинство с нуля ничего не обучает. Берут открытую модель и дообучают на двадцати своих картинках, с LoRA или без. Ну и хорошо, двадцать картинок можно проверить за минуту.

## 9. В Stable Diffusion 3 у слов свои веса
{: id="9-stable-diffusion-3-gives-the-words-their-own-weights"}

Наша модель знает восемь цветов и ни одного слова. Класс — это просто номер, передать его в нормализацию слоя легко. А теперь попробуйте передать туда «синюю бабочку на красном цветке рядом со стеклянным чайником».

Если сжать всё предложение в один вектор, рано или поздно вы получите синий чайник. В векторе записано, что было что-то синее и что-то красное, но что именно было синим, там легко перепутать.

Авторы Stable Diffusion 3 используют предложение дважды<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Источник 12: Esser, P., Kulal, S., Blattmann, A., et al. (2024). Scaling rectified flow Transformers for high-resolution image synthesis. ICML 2024.">12</a>]</sup>. Короткая выжимка из него идёт в нормализацию слоёв вместе со временем, как класс в DiT. А всё предложение целиком, токен за токеном, идёт во внимание.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/ru/text-light.png" width="760" alt="Что читает Stable Diffusion 3. Промпт читают два текстовых энкодера CLIP и T5. Итоговые векторы двух CLIP, 768 и 1280 чисел, ставят друг за другом в один вектор из 2048 чисел, и он вместе со временем идёт в модуляцию. Векторы их 77 токенов, дополненные нулями до 4096 чисел, и 77 векторов T5 по 4096 чисел составляют последовательность из 154 токенов, которая идёт во внимание" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/ru/text-dark.png" width="760" alt="Что читает Stable Diffusion 3. Промпт читают два текстовых энкодера CLIP и T5. Итоговые векторы двух CLIP, 768 и 1280 чисел, ставят друг за другом в один вектор из 2048 чисел, и он вместе со временем идёт в модуляцию. Векторы их 77 токенов, дополненные нулями до 4096 чисел, и 77 векторов T5 по 4096 чисел составляют последовательность из 154 токенов, которая идёт во внимание" loading="lazy">

Промпт читают три энкодера, два CLIP и T5. Самый большой из них, T5, можно вообще не загружать. При обучении каждый энкодер отключали почти в половине случаев, так что модель справляется.

Люди сочли картинки с T5 и без него одинаково красивыми, а вот надписи без него вышли заметно хуже. T5 знает, как слова пишутся.

Теперь в одном трансформере два вида токенов, слова и патчи, и общего у них немного. Поэтому у каждого вида свои веса, то есть свои нормализации, проекции, MLP и слой модуляции.

Слова и патчи встречаются только во внимании. Две последовательности там ставят одну за другой, так что любой патч может посмотреть на любое слово, и наоборот.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/ru/mmdit-light.png" width="760" alt="Блок Stable Diffusion 3. У текста и у картинки свои нормализации, проекции, MLP и модуляция. Только во внимании две последовательности соединяют, и каждый патч может посмотреть на каждое слово, а каждое слово на каждый патч. Потом их снова разделяют" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/ru/mmdit-dark.png" width="760" alt="Блок Stable Diffusion 3. У текста и у картинки свои нормализации, проекции, MLP и модуляция. Только во внимании две последовательности соединяют, и каждый патч может посмотреть на каждое слово, а каждое слово на каждый патч. Потом их снова разделяют" loading="lazy">

Авторы назвали это MM-DiT, от слова multimodal. Ещё такие блоки называют двухпоточными, потому что слова и патчи идут через них раздельно. В коде это наш блок DiT, взятый дважды, только внимание у двух половин общее. А запросы и ключи мы нормализуем, как в [уроке 6](https://modelsofmind.com/blog/2026/transformer-architectures-06-modern/).

Когда авторы перешли к большим картинкам и половинной точности, скалярные произведения росли, пока обучение не разваливалось. С этой нормализацией они так не растут.

```python
class Stream(nn.Module):  # everything that belongs to one kind of token
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.norm_q = nn.RMSNorm(d // heads, eps=1e-6)
        self.norm_k = nn.RMSNorm(d // heads, eps=1e-6)
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.to_six = nn.Linear(d, 6 * d)

    def before(self, x, six):
        b, n, d = x.shape
        qkv = self.qkv(modulate(self.norm1(x), six[0], six[1]))
        q, k, v = qkv.view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        return self.norm_q(q), self.norm_k(k), v

    def after(self, x, six, mixed):
        x = x + six[2][:, None] * self.out(mixed.transpose(1, 2).flatten(2))
        h = self.fc1(modulate(self.norm2(x), six[3], six[4]))
        return x + six[5][:, None] * self.fc2(F.gelu(h, approximate="tanh"))


class MMDiTBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.patches, self.words = Stream(d, heads), Stream(d, heads)

    def forward(self, patches, words, c):
        six = [s.to_six(F.silu(c)).chunk(6, dim=-1) for s in (self.patches, self.words)]
        left = self.patches.before(patches, six[0])
        right = self.words.before(words, six[1])
        q, k, v = [torch.cat(pair, dim=2) for pair in zip(left, right)]  # the meeting
        mixed = F.scaled_dot_product_attention(q, k, v)
        n = patches.shape[1]
        patches = self.patches.after(patches, six[0], mixed[:, :, :n])
        return patches, self.words.after(words, six[1], mixed[:, :, n:])
```

Чтобы скачать веса Stable Diffusion 3, надо заполнить анкету, поэтому проверим блок по-другому. Берём блок из библиотеки `diffusers` со случайными весами, копируем веса в свой и даём обоим один и тот же вход.

```python
from diffusers.models.attention import JointTransformerBlock

theirs = JointTransformerBlock(128, 4, 32, qk_norm="rms_norm").eval()
block = MMDiTBlock(128, 4).eval()
source, ours = theirs.state_dict(), {}
spelling = {
    "patches": ["norm1.linear", "attn.to_{}", "attn.to_out.0", "attn.norm_{}", "ff"],
    "words": ["norm1_context.linear", "attn.add_{}_proj", "attn.to_add_out"]
    + ["attn.norm_added_{}", "ff_context"],
}
for stream, (six, letter, out, norm, mlp) in spelling.items():
    for kind in ["weight", "bias"]:
        ours[f"{stream}.to_six.{kind}"] = source[f"{six}.{kind}"]
        qkv = [source[f"{letter.format(x)}.{kind}"] for x in "qkv"]
        ours[f"{stream}.qkv.{kind}"] = torch.cat(qkv)
        ours[f"{stream}.out.{kind}"] = source[f"{out}.{kind}"]
        ours[f"{stream}.fc1.{kind}"] = source[f"{mlp}.net.0.proj.{kind}"]
        ours[f"{stream}.fc2.{kind}"] = source[f"{mlp}.net.2.{kind}"]
    for x in "qk":
        ours[f"{stream}.norm_{x}.weight"] = source[f"{norm.format(x)}.weight"]
print(block.load_state_dict(ours))

torch.manual_seed(SEED)
patches, words, c = torch.randn(2, 64, 128), torch.randn(2, 20, 128), torch.randn(2, 128)
with torch.no_grad():
    a, b = block(patches, words, c)
    their_words, their_patches = theirs(patches, words, c)
print(f"patches differ by {(a - their_patches).abs().max():.0e}")
print(f"words differ by   {(b - their_words).abs().max():.0e}")
```

<pre class="tfs-printed" markdown="0"><code>&lt;All keys matched successfully&gt;
patches differ by 0e+00
words differ by   0e+00</code></pre>

Размеры моделей в статье подчиняются одному правилу. В модели глубины $$N$$ ровно $$N$$ блоков, $$N$$ голов и векторы длины $$64N$$. Посчитаем, сколько весов у модели, которую выложили в июне 2024 года, и у самой большой из статьи. Скачивать для этого ничего не нужно:

```python
for depth, name in [(24, "Stable Diffusion 3 Medium"), (38, "the largest in the paper")]:
    with torch.device("meta"):
        block = MMDiTBlock(64 * depth, depth)
    weights = depth * sum(p.numel() for p in block.parameters())
    print(f"{name}: width {64 * depth:,}, blocks weigh {weights / 1e9:.1f} billion")
```

<pre class="tfs-printed" markdown="0"><code>Stable Diffusion 3 Medium: width 1,536, blocks weigh 2.0 billion
the largest in the paper: width 2,432, blocks weigh 8.1 billion</code></pre>

Два и восемь миллиардов, как и обещали.

Ещё в статье очень много сравнений. Авторы обучили модели с 61 способом добавлять шум и выбирать моменты. Старый способ обошли только прямые пути, у которых моменты выбирают неравномерно, а первое место занял вариант, где их чаще берут из середины.

Для больших картинок моменты сдвигают ближе к шуму, для 1024×1024 по формуле $$t' = 3t / (1 + 2t)$$. У большой картинки соседние пиксели почти одинаковы, и чтобы её скрыть, шума нужно больше.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/ru/times-light.png" width="760" alt="На каких моментах учится модель. При равномерном выборе все моменты встречаются одинаково часто. Stable Diffusion 3 берёт число из нормального распределения и пропускает через сигмоиду, поэтому чаще всего выпадает середина пути. Со сдвигом 3, который используют для 1024 пикселей, кривая смещается к шуму" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/ru/times-dark.png" width="760" alt="На каких моментах учится модель. При равномерном выборе все моменты встречаются одинаково часто. Stable Diffusion 3 берёт число из нормального распределения и пропускает через сигмоиду, поэтому чаще всего выпадает середина пути. Со сдвигом 3, который используют для 1024 пикселей, кривая смещается к шуму" loading="lazy">

## 10. На какие слова смотрят патчи в FLUX.2 klein
{: id="10-flux2-klein-and-who-listens-to-which-word"}

Часть авторов Stable Diffusion 3 ушла из Stability AI, основала Black Forest Labs и продолжила ту же идею. Их самая маленькая модель для картинок, FLUX.2 klein 4B, вышла в январе 2026 года под Apache 2.0. Никаких анкет, и на нашу T4 она помещается.

Начинается она с пяти блоков MM-DiT с раздельными весами. Дальше слова и патчи складывают в одну последовательность, и она проходит ещё двадцать блоков, уже однопоточных, где веса общие. Видимо, к этому времени раздельные больше не нужны.

Слова читает Qwen3, языковая модель того же типа, что мы собирали в [уроке 6](https://modelsofmind.com/blog/2026/transformer-architectures-06-modern/). Весит она столько же, сколько сам рисующий трансформер, и вместе они в память не помещаются. Поэтому сначала запускаем Qwen3, сохраняем ответ, выгружаем её и только потом загружаем трансформер.

Промпт оформляем как сообщение в чате (на таких Qwen3 и обучали) и дополняем до 64 токенов. На каждый из них трансформер получает 7680 чисел, это выходы трёх слоёв Qwen3, поставленные друг за другом.

```python
del xl
torch.cuda.empty_cache()
KLEIN = "black-forest-labs/FLUX.2-klein-4B"
PROMPTS = {
    "teapot": "a blue butterfly on a red flower next to a glass teapot, morning light",
    "swapped": "a red butterfly on a blue flower next to a glass teapot, morning light",
    "paper": "a butterfly made of folded newspaper on a grey background, studio photo",
    "drawer": "a museum drawer of pinned butterflies, the label says LESSON 15",
    "count": "three yellow butterflies and one black butterfly on a white wall",
}
if not SMOKE:
    from diffusers import Flux2KleinPipeline

    half = torch.bfloat16
    reader = Flux2KleinPipeline.from_pretrained(
        KLEIN, transformer=None, vae=None, torch_dtype=half
    ).to(device)
    understood, tokens = {}, {}
    for name, prompt in PROMPTS.items():
        with torch.no_grad():
            understood[name] = reader.encode_prompt(prompt, max_sequence_length=64)[0]
        chat = reader.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = reader.tokenizer(chat, padding="max_length", max_length=64)["input_ids"]
        tokens[name] = [reader.tokenizer.decode([i]) for i in ids]
    print("what the painter gets:", tuple(understood["teapot"].shape))
    del reader
    torch.cuda.empty_cache()
    painter = Flux2KleinPipeline.from_pretrained(
        KLEIN, text_encoder=None, tokenizer=None, torch_dtype=half
    ).to(device)
    painter.set_progress_bar_config(disable=True)
    sizes = {name: p.numel() for name, p in painter.transformer.named_parameters()}
    desks = sum(n for name, n in sizes.items() if "modulation" in name)
    print(f"{sum(sizes.values()) / 1e9:.1f} billion weights", end=", ")
    print(f"{desks / sum(sizes.values()):.0%} in the mixing desks")
```

<pre class="tfs-printed" markdown="0"><code>what the painter gets: (1, 64, 7680)
3.9 billion weights, 4% in the mixing desks</code></pre>

```python
def paint(name, steps=4, seed=0):
    rng = torch.Generator("cpu").manual_seed(seed)
    embedded = understood[name].to(device)
    settings = {"height": 512, "width": 512, "guidance_scale": 1.0}
    settings["num_inference_steps"] = steps
    return painter(prompt_embeds=embedded, generator=rng, **settings).images[0]


if not SMOKE:
    begun = time.time()
    drawn = {name: paint(name) for name in PROMPTS if name != "count"}
    print(f"{(time.time() - begun) / len(drawn):.0f} s per picture")
    show(list(drawn.values()), list(drawn), columns=4, width=3.3)
```

<pre class="tfs-printed" markdown="0"><code>15 s per picture</code></pre>

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-21.png" alt="Четыре картинки FLUX.2 klein. Синяя бабочка на красном цветке рядом со стеклянным чайником, та же сцена, где цвета поменяли местами, бабочка, сложенная из газеты, и музейный ящик с бабочками, у которого на этикетке написано Lesson 15, а сквозь неё торчит ручка." loading="lazy">

Бабочка синяя, цветок красный. Меняем два слова местами, и цвета тоже меняются, а сад, свет и чайник остаются на месте, потому что шум тот же.

Попросите, и klein сложит бабочку из газеты. Писать она тоже умеет, на этикетке так и стоит «Lesson 15». А что прямо сквозь неё прикручена ручка ящика, сделаем вид, что не заметили.

Этой модели хватает четырёх шагов, её так обучали. Усиление ей тоже не нужно, библиотека для таких моделей его просто не считает, поэтому на шаг приходится один запуск сети. Вот что получается, если шагов меньше или больше:

```python
if not SMOKE:
    counts = [1, 2, 3, 4, 8]
    strip = [paint("teapot", steps=n) for n in counts]
    show(strip, [f"{n} step" + "s" * (n > 1) for n in counts], columns=5, width=2.6)
```

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-22.png" alt="Картинка с чайником за разное число шагов. После одного шага она размытая, после четырёх готова." loading="lazy">

После одного шага картинка размыта по той же причине, по которой в разделе 2 получилась точка. Только эта модель уже знает, что вот тут что-то красное, а там что-то стеклянное.

Теперь узнаем, на какие слова смотрят патчи. Подменяем функцию внимания в PyTorch своей. Она делает то же самое, только ещё записывает, кто на кого смотрел. Картинка 512×512 здесь — это сетка 32×32 патча, и для каждого из 1024 патчей мы получаем его внимание к каждому токену промпта.

```python
real_attention, notes = F.scaled_dot_product_attention, []


def noting(query, key, value, **rest):
    if query.shape[2] > 1024 and query.shape[1] == 24:  # words and patches together
        scores = query.float() @ key.float().transpose(-1, -2)
        weights = (scores / query.shape[-1] ** 0.5).softmax(-1).mean(1)[0]
        words = len(weights) - 1024  # the words come first
        notes.append(weights[words:, :words].cpu())
    return real_attention(query, key, value, **rest)


def word_maps(name):
    notes.clear()
    F.scaled_dot_product_attention = noting
    picture = paint(name)
    F.scaled_dot_product_attention = real_attention
    return picture, torch.stack(notes).mean(0)  # over blocks and steps
```

```python
if not SMOKE:
    heard = [" blue", " butterfly", " red", " flower", " glass", " light"]
    sky = LinearSegmentedColormap.from_list("sky", [COLORS["card"], COLORS["att"]])
    fig, axes = plt.subplots(2, 7, figsize=(13, 4.4))
    for row, name in zip(axes, ["teapot", "swapped"]):
        picture, maps = word_maps(name)
        row[0].imshow(picture)
        for ax, word in zip(row[1:], heard):
            ax.imshow(maps[:, tokens[name].index(word)].reshape(32, 32), cmap=sky)
            ax.set_title(word.strip(), fontsize=10)
    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout(pad=0.4)
    plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/15/ru/output-23.png" alt="Какие патчи смотрят на какое слово. Два ряда, по одному на промпт: сама картинка и карты для нескольких слов. В первом ряду слово blue относится к бабочке, во втором к цветку." loading="lazy">

Найдите слово `blue`, «синий». В верхнем ряду на него смотрят патчи бабочки, а в нижнем патчи цветка.

Слово одно и то же, а к чему оно относится, видно только из предложения. Один вектор на весь промпт такого не передаст, поэтому слова и приходят во внимание отдельными токенами.

Или вот `light`, «свет». Пальцем показать не на что, а патчи на него всё равно смотрят, в саду на заднем плане и в солнечном углу внизу.

Карта внимания — это только подсказка. Чтобы узнать, зависит ли картинка от слова, надо поменять слово. Поэтому рядов два.

А теперь попросим трёх жёлтых бабочек и одну чёрную и посчитаем:

```python
if not SMOKE:
    strip = [paint("count", seed=s) for s in range(4)]
    show(strip, columns=4, width=3.3)
```

<img class="tfs-output" src="/assets/posts/arch/15/output-24.png" alt="Три жёлтые бабочки и одна чёрная, заказанные четыре раза. Три жёлтые есть только на первой картинке, на остальных их две." loading="lazy">

Первая картинка правильная. На остальных жёлтых только две и одна чёрная, зато освещены они прекрасно. Все слова модель учла, а считать не умеет. С кем не бывает.

## 11. Диффузионные трансформеры в 2026 году
{: id="11-where-diffusion-transformers-are-in-2026"}

**Они почти победили.** Большинство ведущих открытых моделей для картинок — это трансформеры, обученные методом flow matching. В Qwen-Image 60 двухпоточных блоков и около 20 миллиардов весов<sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Источник 13: Wu, C., Li, J., Zhou, J., et al. (2025). Qwen-Image technical report. arXiv.">13</a>]</sup>, в FLUX.2 dev 32 миллиарда<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Источник 14: Black Forest Labs (2025–2026). FLUX.2, FLUX.2 klein and FLUX 3 Image Klein. Weights: FLUX.2-klein-4B, Apache 2.0.">14</a>]</sup>.

Потом модели стали уменьшаться. FLUX 3 Image Klein вышла в октябре 2026 года, у неё всего 5,6 миллиарда весов, и по тестам самих авторов она обходит старшую версию нашей klein, на 9 миллиардов<sup class="cite">[<a href="#ref-14" id="cite-15" data-ref="14" aria-label="Источник 14: Black Forest Labs (2025–2026). FLUX.2, FLUX.2 klein and FLUX 3 Image Klein. Weights: FLUX.2-klein-4B, Apache 2.0.">14</a>]</sup>.

Модели для видео тоже стали трансформерами, например Wan — это DiT с flow matching<sup class="cite">[<a href="#ref-15" id="cite-16" data-ref="15" aria-label="Источник 15: Wan team (2025). Wan: open and advanced large-scale video generative models. arXiv.">15</a>]</sup>. Есть и другие подходы. Emu3.5 рисует так, как языковая модель пишет, токен за токеном<sup class="cite">[<a href="#ref-16" id="cite-17" data-ref="16" aria-label="Источник 16: Cui, Y., Chen, H., Deng, H., et al. (2025). Emu3.5: native multimodal models are world learners. arXiv.">16</a>]</sup>.

**Один поток или два.** Отдельные веса для слов стоят дорого, и непонятно, нужны ли они во всех блоках. FLUX отказывается от них через несколько блоков.

В Z-Image, модели Alibaba на 6 миллиардов весов, у слов и у картинки только по два своих маленьких блока, а дальше всё идёт через тридцать общих, как в языковой модели<sup class="cite">[<a href="#ref-17" id="cite-18" data-ref="17" aria-label="Источник 17: Z-Image team (2025). Z-Image: an efficient image generation foundation model with single-stream diffusion Transformer. arXiv.">17</a>]</sup>. Её версия Turbo рисует за 8 запусков сети.

**Меньше шагов.** Пятьдесят шагов хороши, когда никто никуда не спешит. А если спешат, большая модель учит свою копию проходить тот же путь за несколько шагов. Это называется дистилляцией, и FLUX.2 klein обходится четырьмя.

А что бывает за один шаг, если модель этому не учили, вы уже видели.

**Начинать не с нуля.** Немалую часть обучения сеть выясняет, что такое бабочка, а DINOv2 из урока 11 давно это знает. Метод REPA приближает внутренние векторы DiT к векторам такой модели, и тогда 400 тысяч шагов дают столько же, сколько семь миллионов<sup class="cite">[<a href="#ref-18" id="cite-19" data-ref="18" aria-label="Источник 18: Yu, S., Kwak, S., Jang, H., et al. (2024). Representation alignment for generation: training diffusion Transformers is easier than you think. ICLR 2025.">18</a>]</sup>.

В representation autoencoders, «автоэнкодерах на представлениях», автоэнкодер из раздела 1 вообще выбросили, и диффузия работает прямо на векторах DINOv2. Без всякого усиления это даёт FID 1,51 на ImageNet<sup class="cite">[<a href="#ref-19" id="cite-20" data-ref="19" aria-label="Источник 19: Zheng, B., Ma, N., Tong, S., &amp; Xie, S. (2025). Diffusion Transformers with representation autoencoders. ICLR 2026.">19</a>]</sup>. У DiT было 9,62.

**Лицензии.** Веса DiT и FLUX.2 dev нельзя использовать в коммерческих целях. Stable Diffusion 3.5 бесплатна, пока ваша выручка меньше миллиона долларов в год, а у FLUX 3 Image Klein порог пять миллионов.

FLUX.2 klein 4B, Qwen-Image и Z-Image выпущены под Apache 2.0. Если вы что-то на этом строите, начните с них.

И главное о DiT-XL/2 в одной таблице:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/ru/passport-light.png" width="760" alt="Главное о DiT-XL/2 в одной таблице. Модель опубликовали в декабре 2022 года Уильям Пиблс из Калифорнийского университета в Беркли и Сайнин Се из Нью-Йоркского университета, веса под лицензией CC BY-NC 4.0. Энкодер трансформера, 28 блоков шириной 1152, 675 миллионов параметров. На входе зашумлённый латент 4 на 32 на 32, время и один из 1000 классов ImageNet. На выходе шум и дисперсия шага. Хороша для картинок известного класса, не годится для промптов словами" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/ru/passport-dark.png" width="760" alt="Главное о DiT-XL/2 в одной таблице. Модель опубликовали в декабре 2022 года Уильям Пиблс из Калифорнийского университета в Беркли и Сайнин Се из Нью-Йоркского университета, веса под лицензией CC BY-NC 4.0. Энкодер трансформера, 28 блоков шириной 1152, 675 миллионов параметров. На входе зашумлённый латент 4 на 32 на 32, время и один из 1000 классов ImageNet. На выходе шум и дисперсия шага. Хороша для картинок известного класса, не годится для промптов словами" loading="lazy">

Вот курс и закончился.

В уроке 1 трансформер угадывал слово под маской. Четырнадцать уроков спустя ему дают целую картинку в шуме, и он угадывает, что там было. Задача, если подумать, та же самая, только раньше прятали слово, а теперь всю картинку, хоть и не до конца.

## Источники
{: id="references"}

1. {:#ref-1} Peebles, W., & Xie, S. (2022). [Scalable diffusion models with Transformers](https://arxiv.org/abs/2212.09748). *ICCV 2023*. Код: [facebookresearch/DiT](https://github.com/facebookresearch/DiT); веса: [facebook/DiT-XL-2-256](https://huggingface.co/facebook/DiT-XL-2-256), CC BY-NC 4.0. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Смитсоновский институт, открытые коллекции, дневные и ночные бабочки, CC0: [ceyda/smithsonian_butterflies](https://huggingface.co/datasets/ceyda/smithsonian_butterflies) и его [часть с удалённым фоном](https://huggingface.co/datasets/huggan/smithsonian_butterflies_subset). <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2021). [High-resolution image synthesis with latent diffusion models](https://arxiv.org/abs/2112.10752). *CVPR 2022*. Автоэнкодер: [stabilityai/sd-vae-ft-ema](https://huggingface.co/stabilityai/sd-vae-ft-ema), MIT. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Fay, T. H. (1989). [The butterfly curve](https://doi.org/10.2307/2325155). *American Mathematical Monthly*, 96(5), 442–443. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2022). [Flow matching for generative modeling](https://arxiv.org/abs/2210.02747). *ICLR 2023*. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Liu, X., Gong, C., & Liu, Q. (2022). [Flow straight and fast: learning to generate and transfer data with rectified flow](https://arxiv.org/abs/2209.03003). *ICLR 2023*. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Gu, X., Du, C., Pang, T., Li, C., Lin, M., & Wang, Y. (2023). [On memorization in diffusion models](https://arxiv.org/abs/2310.02664). *TMLR 2025*. <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Ho, J., Jain, A., & Abbeel, P. (2020). [Denoising diffusion probabilistic models](https://arxiv.org/abs/2006.11239). *NeurIPS 2020*. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Song, J., Meng, C., & Ermon, S. (2020). [Denoising diffusion implicit models](https://arxiv.org/abs/2010.02502). *ICLR 2021*. <a class="ref-back" href="#cite-9" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} Ho, J., & Salimans, T. (2022). [Classifier-free diffusion guidance](https://arxiv.org/abs/2207.12598). *arXiv*. <a class="ref-back" href="#cite-10" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} Carlini, N., Hayes, J., Nasr, M., et al. (2023). [Extracting training data from diffusion models](https://arxiv.org/abs/2301.13188). *USENIX Security 2023*. <a class="ref-back" href="#cite-11" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Esser, P., Kulal, S., Blattmann, A., et al. (2024). [Scaling rectified flow Transformers for high-resolution image synthesis](https://arxiv.org/abs/2403.03206). *ICML 2024*. <a class="ref-back" href="#cite-12" aria-label="Вернуться к тексту">&#8617;</a>
13. {:#ref-13} Wu, C., Li, J., Zhou, J., et al. (2025). [Qwen-Image technical report](https://arxiv.org/abs/2508.02324). *arXiv*. <a class="ref-back" href="#cite-13" aria-label="Вернуться к тексту">&#8617;</a>
14. {:#ref-14} Black Forest Labs (2025–2026). [FLUX.2](https://bfl.ai/blog/flux-2), [FLUX.2 klein](https://bfl.ai/blog/flux2-klein-towards-interactive-visual-intelligence) и [FLUX 3 Image Klein](https://bfl.ai/blog/flux-3-image-klein). Веса: [FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), Apache 2.0. <a class="ref-back" href="#cite-14" aria-label="Вернуться к тексту">&#8617;</a>
15. {:#ref-15} Wan team (2025). [Wan: open and advanced large-scale video generative models](https://arxiv.org/abs/2503.20314). *arXiv*. <a class="ref-back" href="#cite-16" aria-label="Вернуться к тексту">&#8617;</a>
16. {:#ref-16} Cui, Y., Chen, H., Deng, H., et al. (2025). [Emu3.5: native multimodal models are world learners](https://arxiv.org/abs/2510.26583). *arXiv*. <a class="ref-back" href="#cite-17" aria-label="Вернуться к тексту">&#8617;</a>
17. {:#ref-17} Z-Image team (2025). [Z-Image: an efficient image generation foundation model with single-stream diffusion Transformer](https://arxiv.org/abs/2511.22699). *arXiv*. <a class="ref-back" href="#cite-18" aria-label="Вернуться к тексту">&#8617;</a>
18. {:#ref-18} Yu, S., Kwak, S., Jang, H., et al. (2024). [Representation alignment for generation: training diffusion Transformers is easier than you think](https://arxiv.org/abs/2410.06940). *ICLR 2025*. <a class="ref-back" href="#cite-19" aria-label="Вернуться к тексту">&#8617;</a>
19. {:#ref-19} Zheng, B., Ma, N., Tong, S., & Xie, S. (2025). [Diffusion Transformers with representation autoencoders](https://arxiv.org/abs/2510.11690). *ICLR 2026*. <a class="ref-back" href="#cite-20" aria-label="Вернуться к тексту">&#8617;</a>
20. {:#ref-20} Albergo, M. S., & Vanden-Eijnden, E. (2022). [Building normalizing flows with stochastic interpolants](https://arxiv.org/abs/2209.15571). *ICLR 2023*.
{: .tfs-refs}

{% endraw %}
