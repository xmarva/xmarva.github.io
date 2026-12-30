---
layout: post
lang: ru
permalink: /ru/blog/2026/math-for-ml-01-dot-products/
title: "Скалярное произведение и косинусное сходство в 4096 измерениях"
date: 2026-12-30 09:01:00
description: "Почему 0,30 в одной модели стоит почти столько же, сколько 0,78 в другой, какое косинусное сходство хорошее и при чём тут понедельник и чувство вины"
tags: [math-for-ml, linear-algebra, cosine-similarity, embeddings, attention, johnson-lindenstrauss, qwen3, kimi-k2]
categories: machine-learning
thumbnail: /assets/posts/math/01/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/math/01/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Математика современного машинного обучения</strong> · урок 1 из 21 · <a href="/teaching/math-for-machine-learning/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/math-for-ml-01-dot-products-and-cosines">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/math-for-machine-learning/blob/main/notebooks/colab/m01_dot_products.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/math-for-machine-learning">код на GitHub</a></p>

Где-то в вашем коде или в коде коллеги, которого вы уважаете, есть строчка вроде `if similarity > 0.7`. Спросите, откуда взялись эти 0,7, и вам скажут, что подобрали на глаз.

Вот вам маленькая проверка. Одна модель оценивает сходство двух слов в 0,78.

Другая модель ставит двум словам 0,30. Больше 1 не может получить никто. Какие два слова ближе?

Это одни и те же слова, Monday и Tuesday, понедельник и вторник. Оценку 0,78 им поставила Qwen3-0.6B, языковая модель, которой хватает обычного ноутбука, а 0,30 дала Qwen3-8B, модель из того же семейства, но намного крупнее.

Дни недели крупная модель знает прекрасно. Но при пороге 0,7 ей пришлось бы утверждать, что понедельник не имеет ко вторнику никакого отношения.

Это число называется *косинусным сходством*. На нём стоит семантический поиск, на нём стоят рекомендации и те чат-боты, которые заглядывают в ваши документы, прежде чем ответить.

Ведёт оно себя как школьная отметка. Есть учителя, у которых выше четвёрки не получишь, и есть такие, которые ставят пятёрку уже за то, что ты пришёл.

Чтобы понять, чего стоит отметка, надо знать, что этот учитель ставит всем остальным. С косинусом так же: его приходится сравнивать с косинусами случайных пар в той же модели.

Дальше хуже. Есть модели, в которых косинусы можно менять как угодно, и ни один ответ модели от этого не изменится. Чтобы это увидеть, хватит салфетки и ручки, двух фильмов и одного зрителя.

Опишем фильм двумя числами: сколько в нём комедии и сколько космоса. Фильм A получит $$(1, 1)$$. Фильм B получит $$(1, -1)$$: он такой же смешной, а минус говорит, что Землю в нём никто не покидает.

Если нарисовать фильмы стрелками, между ними окажется прямой угол. Косинус прямого угла равен 0, так что по этой мерке у них нет ничего общего.

Зритель — это тоже два числа: насколько он любит комедии и насколько космос. Возьмём, скажем, $$(3, 1)$$. Чтобы предсказать, как ему понравится фильм, модель перемножает числа попарно и складывает результаты: $$3 \cdot 1 + 1 \cdot 1 = 4$$ для фильма A и $$3 \cdot 1 - 1 \cdot 1 = 2$$ для фильма B.

А теперь умножим первое число каждого фильма на 3, второе разделим на 3, а со зрителем поступим наоборот.

Фильмы превратятся в $$(3, \frac13)$$ и $$(3, -\frac13)$$, зритель в $$(1, 3)$$, а предсказания, $$1 \cdot 3 + 3 \cdot \frac13 = 4$$ и $$1 \cdot 3 - 3 \cdot \frac13 = 2$$, останутся прежними. Зато косинус между фильмами теперь равен 0,98. Поменяйте умножение и деление местами, и он станет равен −0,98.

<figure class="tfs-play tfs-stretch" markdown="0">
<p class="tfs-play-title">Растяните пространство и следите за числами под ним</p>
<div class="tfs-stretch-planes">
<svg viewBox="-112 -112 224 224" role="img" aria-label="Два фильма в виде стрелок. Они поворачиваются вслед за ползунком"><path class="axis" d="M-108 0H108M0 -108V108"/><text x="106" y="-6" text-anchor="end">комедия</text><text x="-6" y="-101" text-anchor="end">космос</text><path class="arc"/><path class="a"/><path class="b"/><text class="a-name">A</text><text class="b-name">B</text></svg>
<svg viewBox="-12 -112 324 224" role="img" aria-label="Зритель в виде стрелки, которая растягивается в обратную сторону"><path class="axis" d="M-8 0H306M0 -108V108"/><text x="304" y="-6" text-anchor="end">любит комедии</text><text x="6" y="-101">любит космос</text><path class="u"/><text class="u-name">зритель</text></svg>
</div>
<dl><div><dt>предсказание, фильм A</dt><dd class="pa">4,00</dd></div><div><dt>предсказание, фильм B</dt><dd class="pb">2,00</dd></div><div class="hot"><dt>косинус A и B</dt><dd class="cos">0,00</dd></div></dl>
<label><span>комедия <b class="by">× 1,0</b></span><input type="range" min="-100" max="100" step="1" value="0" aria-label="Растяжение столбца «комедия»"></label>
<figcaption>Первое число каждого фильма умножается на растяжение, второе на него делится, а у зрителя всё наоборот. Предсказания пересчитываются при каждом движении ползунка.</figcaption>
<script>
(function () {
  var root = document.currentScript.parentNode;
  var pick = function (name) { return root.querySelector(name); };
  var slider = pick("input"), unit = 32;
  function arrow(x, y) {
    var tx = x * unit, ty = -y * unit, size = Math.sqrt(tx * tx + ty * ty), ux = tx / size, uy = ty / size;
    var bx = tx - ux * 9, by = ty - uy * 9;
    return "M0 0L" + bx + " " + by + "M" + tx + " " + ty + "L" + (bx - uy * 4.5) + " " + (by + ux * 4.5) + "L" + (bx + uy * 4.5) + " " + (by - ux * 4.5) + "Z";
  }
  function name(node, x, y, dx, dy) { node.setAttribute("x", x * unit + dx); node.setAttribute("y", -y * unit + dy); }
  function number(value) { return value.toFixed(2).replace(".", ",").replace("-0,00", "0,00").replace("-", "−"); }
  function draw() {
    var s = Math.pow(3, slider.value / 100);
    var a = [s, 1 / s], b = [s, -1 / s], u = [3 / s, s];
    pick(".a").setAttribute("d", arrow(a[0], a[1]));
    pick(".b").setAttribute("d", arrow(b[0], b[1]));
    pick(".u").setAttribute("d", arrow(u[0], u[1]));
    name(pick(".a-name"), a[0], a[1], 5, -5); name(pick(".b-name"), b[0], b[1], 5, 13); name(pick(".u-name"), u[0], u[1], u[0] > 7 ? -44 : 8, u[1] > 2.2 ? 12 : -8);
    var half = Math.atan2(a[1], a[0]), r = 20;
    pick(".arc").setAttribute("d", "M" + r * Math.cos(half) + " " + -r * Math.sin(half) + "A" + r + " " + r + " 0 0 1 " + r * Math.cos(half) + " " + r * Math.sin(half));
    var lengths = Math.sqrt((a[0] * a[0] + a[1] * a[1]) * (b[0] * b[0] + b[1] * b[1]));
    pick(".pa").textContent = number(u[0] * a[0] + u[1] * a[1]);
    pick(".pb").textContent = number(u[0] * b[0] + u[1] * b[1]);
    pick(".cos").textContent = number((a[0] * b[0] + a[1] * b[1]) / lengths);
    pick(".by").textContent = s >= 1 ? "× " + s.toFixed(1).replace(".", ",") : "÷ " + (1 / s).toFixed(1).replace(".", ",");
  }
  slider.addEventListener("input", draw);
  draw();
})();
</script>
</figure>

<noscript><img class="tfs-figure tfs-light" src="/assets/posts/math/01/ru/stretch-light.png" width="760" alt="Те же два фильма и тот же зритель в трёх версиях одной модели. В середине стрелки фильмов стоят под прямым углом, косинус 0. Слева пространство сжато по горизонтали, и фильмы смотрят почти в противоположные стороны, косинус −0,98. Справа оно растянуто по горизонтали, и стрелки почти совпали, косинус 0,98. Предсказания под всеми тремя версиями одинаковы, 4 для фильма A и 2 для фильма B" loading="lazy"><img class="tfs-figure tfs-dark" src="/assets/posts/math/01/ru/stretch-dark.png" width="760" alt="Те же два фильма и тот же зритель в трёх версиях одной модели. В середине стрелки фильмов стоят под прямым углом, косинус 0. Слева пространство сжато по горизонтали, и фильмы смотрят почти в противоположные стороны, косинус −0,98. Справа оно растянуто по горизонтали, и стрелки почти совпали, косинус 0,98. Предсказания под всеми тремя версиями одинаковы, 4 для фильма A и 2 для фильма B" loading="lazy"></noscript>

Для зрителя всё осталось как было, а два фильма, у которых не было ничего общего, стали близнецами. Или противоположностями, как вам больше нравится. Харальд Штек, Чайтанья Эканадхам и Натан Каллус из Netflix задали вопрос прямо в заголовке своей статьи: [Is cosine-similarity of embeddings really about similarity?](https://arxiv.org/abs/2403.05440) («Точно ли косинусное сходство эмбеддингов говорит о сходстве?»; эмбеддинги — это наборы чисел вроде тех, что мы дали фильмам).

В разделе 5 мы проделаем то же самое с настоящей языковой моделью. В таблице, по которой она выбирает следующее слово, ближайшим соседом слова <code markdown="0">&nbsp;Monday</code> станет <code markdown="0">&nbsp;guilt</code>, чувство вины, о чём многие из нас давно догадывались. А все ответы модели останутся прежними до последнего бита.

До этого мы разберём само число на части и выясним, какие косинусы пять разных моделей дают случайным парам. После этого выбросим пятнадцать столбцов таблицы из каждых шестнадцати и посмотрим, какие углы уцелеют. А в двух последних разделах вернётся длина векторов, которую косинус отбрасывает, и испортит обучение большой модели.

**Что понадобится**: немного Python и школьная алгебра. Ноутбук выполняется на обычном процессоре за несколько минут. Он скачает с Hugging Face Hub около 2,6 ГБ открытых моделей, из них 164 МБ займёт кусочек Qwen3-8B.

## Подготовка
{: id="setup"}

Маленький вспомогательный пакет `tfs` рисует графики курса и плашки с токенами, а ещё знает, где запущен ноутбук: в Kaggle, в Colab или у вас на компьютере. Всё, чему учит урок, написано в самом ноутбуке.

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
import json
import math
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from huggingface_hub import HfFileSystem, hf_hub_download
from scipy.stats import spearmanr
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

SMOKE = env.smoke()  # a quick check runs the lesson on less data; you run it in full
```

## 1. Что измеряет скалярное произведение
{: id="1-what-a-dot-product-measures"}

*Вектор* — это список чисел, стоящих в определённом порядке. У языковой модели есть по вектору на каждый [токен](https://modelsofmind.com/glossary/token/), то есть на слово или кусочек слова.

В Qwen3-8B токену <code markdown="0">&nbsp;Monday</code> отвечает список из 4096 чисел, одна строка большой таблицы. Заполнилась она при обучении, и что означает какой столбец, никто никогда не записывал.

Список из двух чисел можно нарисовать на бумаге стрелкой. Список из 4096 не нарисуешь, но арифметика у него та же, и скоро мы увидим, что геометрия тоже.

*Скалярное произведение* (dot product) берёт два вектора, в которых поровну чисел, и возвращает одно число. Перемножьте то, что стоит на одинаковых местах, и всё сложите, как мы сделали со зрителем и фильмами:

$$\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{d} a_i\, b_i$$

Здесь $$d$$ — число измерений, а $$a_i$$ — число, которое стоит на месте $$i$$ в векторе $$\mathbf{a}$$. Там, где знаки у двух векторов одинаковые, сумма растёт. Где знаки разные, она убывает, а ноль с любой стороны ничего к ней не добавляет.

То же число можно увидеть. Возьмём $$\mathbf{a} = (3, 4)$$ и $$\mathbf{b} = (5, 0)$$ и посветим на $$\mathbf{b}$$ прямо сверху. Стрелка $$\mathbf{a}$$ отбросит на неё тень длиной 3, эта тень называется *проекцией* $$\mathbf{a}$$ на $$\mathbf{b}$$. Умножим тень на длину $$\mathbf{b}$$, получится $$3 \cdot 5 = 15$$, и арифметика даёт столько же: $$3 \cdot 5 + 4 \cdot 0 = 15$$.

<img class="tfs-figure tfs-light" src="/assets/posts/math/01/ru/projection-light.png" width="760" alt="Скалярное произведение в виде тени. На всех трёх рисунках стрелка b равна (5, 0), а длина стрелки a равна 5. Когда a = (3, 4), её тень на b имеет длину 3, и скалярное произведение равно 15. Когда a = (0, 5), она стоит под прямым углом к b и тени не отбрасывает, скалярное произведение равно 0. Когда a = (−3, 4), тень ложится по другую сторону от начала координат, и скалярное произведение равно −15" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/01/ru/projection-dark.png" width="760" alt="Скалярное произведение в виде тени. На всех трёх рисунках стрелка b равна (5, 0), а длина стрелки a равна 5. Когда a = (3, 4), её тень на b имеет длину 3, и скалярное произведение равно 15. Когда a = (0, 5), она стоит под прямым углом к b и тени не отбрасывает, скалярное произведение равно 0. Когда a = (−3, 4), тень ложится по другую сторону от начала координат, и скалярное произведение равно −15" loading="lazy">

Длину вектора даёт теорема Пифагора: возвести числа в квадрат, сложить, извлечь корень. Для $$(3, 4)$$ это $$\sqrt{9 + 16} = 5$$. Сумма квадратов — это скалярное произведение вектора на самого себя, поэтому $$\lVert \mathbf{a} \rVert = \sqrt{\mathbf{a} \cdot \mathbf{a}}$$, где двойные чёрточки обозначают длину.

Теперь запишем тень в буквах, угол между векторами обозначим $$\theta$$:

$$\mathbf{a} \cdot \mathbf{b} = \lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert \cos\theta$$

Множитель $$\lVert \mathbf{a} \rVert \cos\theta$$ и есть тень: в прямоугольном треугольнике катет, прилежащий к углу, равен гипотенузе, умноженной на косинус. Если угол больше 90°, множитель отрицательный, а тень падает по другую сторону от начала координат.

Какое дело сумме произведений до теней? Чтобы это выяснить, измерим расстояние между остриями двух стрелок двумя способами. Теорема Пифагора, применённая к координатам, даёт

$$\begin{aligned} \lVert \mathbf{a} - \mathbf{b} \rVert^2 &= \sum_i (a_i - b_i)^2 \\ &= \lVert \mathbf{a} \rVert^2 + \lVert \mathbf{b} \rVert^2 - 2 \sum_i a_i\, b_i. \end{aligned}$$

А вот что говорит школьная теорема косинусов о треугольнике, две стороны которого — наши стрелки:

$$\lVert \mathbf{a} - \mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 + \lVert \mathbf{b} \rVert^2 - 2\, \lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert \cos\theta.$$

Расстояние одно и то же, значит, равны и последние слагаемые, а это и есть наша формула.

Сколько у нас измерений, в этом рассуждении никто не спрашивал. Любые две стрелки лежат в одной плоскости, даже если вокруг пространство из 4096 измерений, и образуют в ней самый обычный треугольник. Угол между <code markdown="0">&nbsp;Monday</code> и <code markdown="0">&nbsp;Tuesday</code> такой же настоящий, как угол на салфетке.

```python
def dot(a, b):
    return (a * b).sum()


def length(a):
    return dot(a, a) ** 0.5


def cosine(a, b):
    return dot(a, b) / (length(a) * length(b))


b = torch.tensor([5.0, 0.0])
for a in [torch.tensor([3.0, 4.0]), torch.tensor([0.0, 5.0]), torch.tensor([-3.0, 4.0])]:
    print(f"a = {a.tolist()}  a·b = {dot(a, b):5.1f}  length {length(a):.0f}  "
          f"cosine {cosine(a, b):5.2f}")
```

<pre class="tfs-printed" markdown="0"><code>a = [3.0, 4.0]  a·b =  15.0  length 5  cosine  0.60
a = [0.0, 5.0]  a·b =   0.0  length 5  cosine  0.00
a = [-3.0, 4.0]  a·b = -15.0  length 5  cosine -0.60</code></pre>

## 2. Косинусное сходство отбрасывает длины
{: id="2-cosine-similarity-drops-the-lengths"}

Итак, в скалярном произведении упакованы сразу две вещи: длины векторов и угол между ними. Разделим его на обе длины, и останется только угол:

$$\cos\theta = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert}$$

Это и есть косинусное сходство. Оно равно 1, когда стрелки смотрят в одну сторону, 0, когда угол между ними прямой, и −1, когда они смотрят в противоположные стороны.

Длину вектора называют ещё его *нормой*. Разделить вектор на его норму, чтобы длина стала равна 1, значит *нормализовать* его. У нормализованных векторов косинус и скалярное произведение совпадают.

Перейдём к настоящей модели. Веса Qwen3-8B занимают около 16 ГБ, а нам нужно только начало одной таблицы. В первых байтах файла записано, где какая таблица лежит, поэтому можно попросить у сервера один нужный кусок, а остальное оставить на месте.

```python
QWEN_8B = "Qwen/Qwen3-8B"
index = json.load(open(hf_hub_download(QWEN_8B, "model.safetensors.index.json")))
shard = f"{QWEN_8B}/{index['weight_map']['model.embed_tokens.weight']}"

hub = HfFileSystem()
header_size = int.from_bytes(hub.cat_file(shard, start=0, end=8), "little")
header = json.loads(hub.cat_file(shard, start=8, end=8 + header_size))
table_info = header["model.embed_tokens.weight"]
print(table_info["dtype"], table_info["shape"])

ROWS, DIM = 20_000, table_info["shape"][1]
start = 8 + header_size + table_info["data_offsets"][0]
raw = hub.cat_file(shard, start=start, end=start + ROWS * DIM * 2)  # 2 bytes a number
big = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).view(ROWS, DIM).float()
print(f"{len(raw) / 1e6:.0f} MB, {tuple(big.shape)}")
```

<pre class="tfs-printed" markdown="0"><code>BF16 [151936, 4096]
164 MB, (20000, 4096)</code></pre>

Каждая строка таблицы называется [эмбеддингом](https://modelsofmind.com/glossary/embedding/), это вектор, который модель читает вместо самого токена. Мы взяли первые 20 000 строк, в них токены, которые встречаются чаще других. Вот ближайшие по косинусу соседи трёх из них: Monday (понедельник), brain (мозг) и dream (сон или мечта).

```python
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")  # all Qwen3 models share it


def token_id(word):
    ids = tok.encode(word)
    assert len(ids) == 1, f"{word!r} is {len(ids)} tokens"
    return ids[0]


def visible(token):
    return token.replace(" ", "␣").replace("\n", "⏎")


def normalize(M):
    return M / M.norm(dim=1, keepdim=True)


def neighbours(M, word, k=5):
    unit = normalize(M)
    cosines = unit @ unit[token_id(word)]  # one dot product per row
    values, ids = cosines.topk(k + 1)
    names = [visible(tok.decode([i])) for i in ids[1:].tolist()]
    return [f"{name} {value:.2f}" for name, value in zip(names, values[1:])]


words = [" Monday", " brain", " dream"]
table(pd.DataFrame({visible(w): neighbours(big, w) for w in words}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">␣Monday</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">␣brain</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">␣dream</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Tuesday 0.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣heart 0.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Dream 0.28</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Wednesday 0.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣mind 0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣dreams 0.24</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Thursday 0.26</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣breast 0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">REAM 0.14</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Sunday 0.26</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣bird 0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣fantasy 0.13</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Friday 0.26</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣jaw 0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ream 0.13</td></tr></tbody></table></div>

Значком ␣ отмечен пробел перед словом: он тоже входит в токен.

Слова в списках разумные, а числа рядом с ними жалкие. День, который ближе всех к <code markdown="0">&nbsp;Monday</code>, получает 0,30 на шкале, доходящей до 1. Много это или мало, покажет следующий раздел.

Но прежде взглянем на то, что выбросило деление. Длина у строк этой таблицы разная, и у самых коротких есть кое-что общее.

```python
lengths = big.norm(dim=1)
place = lengths.argsort().argsort() + 1  # 1 is the shortest row
pairs = [(" lawy", " lawyer"), (" guarante", " guarantee"), (" weap", " weapon"),
         (" oppon", " opponent"), (" strugg", " struggle")]
rows = []
for piece, word in pairs:
    i, j = token_id(piece), token_id(word)
    rows.append([visible(piece), lengths[i].item(), place[i].item(),
                 visible(word), lengths[j].item()])
shortest = [tok.decode([i]) for i in lengths.argsort()[:100].tolist()]
broken = [t for t in shortest if "\ufffd" in t]  # the sign for bytes that make no character
print(f"median length {lengths.median():.2f}")
print(f"of the 100 shortest rows {len(broken)} are pieces of characters, "
      "lower-case ones among the rest:")
leftovers = ", ".join(t for t in shortest if t.isalpha() and t.islower())
print(textwrap.fill(leftovers, 76, initial_indent="  ", subsequent_indent="  "))
table(pd.DataFrame(rows, columns=["piece", "length", "place from the shortest",
                                  "whole word", "its length"]))
```

<pre class="tfs-printed" markdown="0"><code>median length 1.66
of the 100 shortest rows 38 are pieces of characters, lower-case ones among the rest:
  itempty, utowired, umbn, ecycle, unately, edback, redients, antity,
  ereotype, rray, contri, lluminate, theless, stroy, lyphicon, ntax,
  perature, izontal</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">piece</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">length</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">place from the shortest</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">whole word</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">its length</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣lawy</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣lawyer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.54</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣guarante</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.77</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣guarantee</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.70</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣weap</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.92</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣weapon</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.55</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣oppon</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.94</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣opponent</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.63</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣strugg</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.99</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">78</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣struggle</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.65</td></tr></tbody></table></div>

Сотня самых коротких строк — это обрезки, вроде стружки на полу мастерской. Попадаются задние половины слов, например `unately` от *unfortunately* и `redients` от *ingredients*, попадаются и передние, как <code markdown="0">&nbsp;lawy</code>. Ещё 38 токенов содержат лишь часть байтов какого-нибудь символа, скажем китайского иероглифа.

Остались они от работы *токенизатора*, программы, которая режет текст на токены. Сами токены он собирает, склеивая частых соседей: сначала буквы, потом кусочки, потом целые слова. У токенизатора Qwen по дороге к слову <code markdown="0">&nbsp;lawyer</code> («юрист») получился обрезок <code markdown="0">&nbsp;lawy</code>, а когда у слова появился собственный токен, обрезок почти перестал встречаться в текстах.

Короткие строки обычно объясняют так. Если модель строку почти не читает, её почти и не поправляют. А тем временем при обучении, как правило, все числа на каждом шаге чуть-чуть подтягивают к нулю, это называется *затуханием весов* (weight decay).

Там, где затухание распространяется и на таблицу, заброшенная строка съёживается. Там, где не распространяется, она остаётся при своих маленьких начальных числах.

Сандер Ланд и Макс Бартоло из Cohere по коротким строкам выслеживали *глитч-токены* (glitch tokens), от которых модель начинает вести себя странно, потому что при обучении почти их не встречала<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Land, S., &amp; Bartolo, M. (2024). Fishing for Magikarp: automatically detecting under-trained tokens in large language models. arXiv:2405.05417.">1</a>]</sup>.

Выходит, длина кое-что помнит о жизни токена, а косинус это выбросил. Если вы хотите знать, что токен означает, цена справедливая.

Если же вы хотите знать, часто ли модель его видела, смотрите на длину. Она ещё понадобится нам в разделе 7.

## 3. Когда измерений много, случайные векторы почти перпендикулярны
{: id="3-random-vectors-in-high-dimensions-are-almost-perpendicular"}

Чтобы понять, много ли 0,30, надо знать, что даёт случай. Возьмём две стрелки, которые смотрят куда попало. На плоском рисунке любой угол между ними одинаково вероятен.

В трёх измерениях углы около 90° встречаются чаще. Пусть первая стрелка показывает на северный полюс глобуса. Тогда прямому углу отвечает экватор, а вдоль экватора места больше, чем вокруг полюсов. С каждым новым измерением экватору достаётся всё большая часть пространства.

Насколько большая, подскажет симметрия. Если повернуть всё пространство целиком, угол между двумя стрелками не изменится. Повернём его так, чтобы первая стрелка легла вдоль первой оси. Тогда косинус — это просто $$u_1$$, первая координата второй стрелки $$\mathbf{u}$$, длину которой мы примем за 1:

$$u_1^2 + u_2^2 + \dots + u_d^2 = 1.$$

У случайного направления любимой оси нет, поэтому у всех $$d$$ квадратов среднее одно и то же, а раз в сумме они дают 1, это среднее равно $$1/d$$. Сам косинус в среднем равен нулю: направление и противоположное ему одинаково вероятны. Его типичная величина (в таблице ниже она называется typical size), или *стандартное отклонение*, равна корню из среднего квадрата:

$$\text{типичная величина } \cos\theta = \frac{1}{\sqrt{d}}$$

Для трёх измерений это 0,58. Для 4096, а это 64 в квадрате, выходит $$1/64 \approx 0{,}016$$, то есть отклонение примерно на один градус от прямого угла. На рисунке ниже каждый луч — случайный вектор, проведённый под своим настоящим углом к горизонтальной стрелке.

<img class="tfs-figure tfs-light" src="/assets/posts/math/01/ru/fans-light.png" width="760" alt="Чем больше измерений, тем теснее случайные векторы жмутся к прямому углу. На четырёх полукругах, для 3, 30, 300 и 4096 измерений, проведено по 300 случайных векторов под их настоящим углом к горизонтальной стрелке. В 3 измерениях лучи заполняют весь полукруг. В 30 они раскрываются широким веером вокруг вертикали, в 300 узким, а в 4096 собираются в тонкую вертикальную кисть и отклоняются от вертикали обычно на один градус. На последнем рисунке один малиновый луч, Tuesday относительно Monday в Qwen3-8B, стоит под углом 73 градуса, далеко в стороне от кисти" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/01/ru/fans-dark.png" width="760" alt="Чем больше измерений, тем теснее случайные векторы жмутся к прямому углу. На четырёх полукругах, для 3, 30, 300 и 4096 измерений, проведено по 300 случайных векторов под их настоящим углом к горизонтальной стрелке. В 3 измерениях лучи заполняют весь полукруг. В 30 они раскрываются широким веером вокруг вертикали, в 300 узким, а в 4096 собираются в тонкую вертикальную кисть и отклоняются от вертикали обычно на один градус. На последнем рисунке один малиновый луч, Tuesday относительно Monday в Qwen3-8B, стоит под углом 73 градуса, далеко в стороне от кисти" loading="lazy">

Малиновый луч на последнем рисунке — это <code markdown="0">&nbsp;Tuesday</code> относительно <code markdown="0">&nbsp;Monday</code> в Qwen3-8B. Косинусу 0,30 отвечает угол 73°, и на плоском рисунке вы бы назвали его почти прямым. А в 4096 измерениях от того, что даёт случай, его отделяют примерно девятнадцать типичных величин.

```python
rows = []
for d in [2, 3, 30, 300, 4096]:
    a, b = torch.randn(20_000, d), torch.randn(20_000, d)
    c = (normalize(a) * normalize(b)).sum(1)
    near = (c.abs() < math.cos(math.radians(80))).float().mean()
    rows.append([d, c.std().item(), 1 / math.sqrt(d), f"{100 * near:.0f}%"])
monday_tuesday = cosine(big[token_id(" Monday")], big[token_id(" Tuesday")]).item()
print(f"Monday–Tuesday: cosine {monday_tuesday:.3f}, "
      f"angle {math.degrees(math.acos(monday_tuesday)):.0f}°, "
      f"{monday_tuesday * math.sqrt(DIM):.0f} times the typical size")
table(pd.DataFrame(rows, columns=["dimensions", "typical size, measured", "1/√d",
                                  "pairs within 10° of a right angle"]), digits=4)
```

<pre class="tfs-printed" markdown="0"><code>Monday–Tuesday: cosine 0.297, angle 73°, 19 times the typical size</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">dimensions</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">typical size, measured</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">1/√d</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">pairs within 10° of a right angle</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.7080</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.7071</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">11%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.5790</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.5774</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">18%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.1818</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.1826</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">65%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">300</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0576</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0577</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0156</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0156</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100%</td></tr></tbody></table></div>

С тремя измерениями разобрались ещё в третьем веке до нашей эры. В сочинении «О шаре и цилиндре» Архимед показал, что если нарезать шар на ломти одинаковой толщины, то каждому достанется [одинаковая площадь](https://en.wikipedia.org/wiki/On_the_Sphere_and_Cylinder) поверхности шара, как бы по-разному ломти ни выглядели.

Высота точки на сфере равна косинусу угла между ней и вертикальной стрелкой. Значит, в трёх измерениях все косинусы от −1 до 1 одинаково вероятны.

(Равным шагам косинуса отвечают неравные шаги угла: от 0 до 0,1 это около 6°, от 0,9 до 1 около 26°. Потому углы всё-таки теснятся возле 90°.)

Когда измерений больше, тем же самым ломтям достаётся уже не поровну.

<img class="tfs-figure tfs-light" src="/assets/posts/math/01/ru/slices-light.png" width="760" alt="Шар разрезан на десять ломтей одинаковой толщины, и рядом с каждым написано, какая доля случайных направлений в него попала. В 3 измерениях каждому ломтю достаётся по 10 процентов, как и нашёл Архимед. В 30 измерениях два ломтя у экватора получают по 36 процентов, а крайние почти ничего. В 4096 измерениях два средних ломтя забирают всё, по 50 процентов каждый" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/01/ru/slices-dark.png" width="760" alt="Шар разрезан на десять ломтей одинаковой толщины, и рядом с каждым написано, какая доля случайных направлений в него попала. В 3 измерениях каждому ломтю достаётся по 10 процентов, как и нашёл Архимед. В 30 измерениях два ломтя у экватора получают по 36 процентов, а крайние почти ничего. В 4096 измерениях два средних ломтя забирают всё, по 50 процентов каждый" loading="lazy">

Из этого можно извлечь пользу. *Строго* перпендикулярных друг другу направлений в пространстве из $$d$$ измерений помещается только $$d$$. Но если согласиться на косинусы в пределах ±0,2, то есть на углы от 78° до 102°, их поместится гораздо больше.

Выберем одно направление. Доля остальных, у которых косинус с ним больше $$\varepsilon$$, не превышает $$e^{-d\varepsilon^2/2}$$ <sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Ball, K. (1997). An elementary introduction to modern convex geometry. In S. Levy (Ed.), Flavors of Geometry, MSRI Publications 31, 1–58. Cambridge University Press.">2</a>]</sup>. Среди $$N$$ случайных векторов около $$N^2/2$$ пар, и каждая может выйти за границу с двух сторон, так что в среднем неудачных пар будет меньше одной, пока

$$N^2 \, e^{-d\varepsilon^2/2} < 1, \qquad \text{то есть} \qquad N < e^{d\varepsilon^2/4}.$$

Для косинусов в пределах ±0,2 и $$d = 1024$$ это даёт около 28 000 векторов, в 27 раз больше, чем измерений. Для $$d = 4096$$ выходит около $$6 \cdot 10^{17}$$. Первое число достаточно скромное, чтобы его проверить: возьмём 20 000 случайных векторов и переберём все 200 миллионов пар.

```python
def largest_cosine(M, block=4_000):
    unit, largest = normalize(M), 0.0
    for i in range(0, len(unit), block):
        cosines = unit[i : i + block] @ unit[i:].T
        cosines.fill_diagonal_(0)  # a vector against itself
        largest = max(largest, cosines.abs().max().item())
    return largest


N = 2_000 if SMOKE else 20_000
worst = largest_cosine(torch.randn(N, 1024))
print(f"{N:,} random vectors in 1,024 dimensions, {N * (N - 1) // 2:,} pairs")
print(f"largest cosine {worst:.3f}, an angle of {math.degrees(math.acos(worst)):.1f}°")
for d in [1024, 4096]:
    room = math.exp(d * 0.2**2 / 4)
    print(f"d = {d}: room for {room:.1e} vectors with cosines within ±0.2")
```

<pre class="tfs-printed" markdown="0"><code>20,000 random vectors in 1,024 dimensions, 199,990,000 pairs
largest cosine 0.180, an angle of 79.6°
d = 1024: room for 2.8e+04 vectors with cosines within ±0.2
d = 4096: room for 6.1e+17 vectors with cosines within ±0.2</code></pre>

Даже самая тесная из 200 миллионов пар разошлась на 80°. Нейронные сети, похоже, этим простором пользуются.

Модель может хранить куда больше понятий, чем у неё измерений: каждое понятие получает собственное направление, а платить приходится небольшими помехами между ними. Это называется *суперпозицией*<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Elhage, N., Hume, T., Olsson, C., et al. (2022). Toy models of superposition. Transformer Circuits Thread.">3</a>]</sup>, и разбирать её мы будем в уроке 20.

## 4. Какое косинусное сходство считать хорошим
{: id="4-what-is-a-good-cosine-similarity"}

Об этом спрашивают у поисковиков, а честный ответ начинается со встречного вопроса: в какой модели? Вот одни и те же пары слов в двух моделях из начала урока. Qwen3-0.6B так мала, что её можно загрузить целиком, и в таблице у неё 1024 столбца.

```python
QWEN_SMALL = "Qwen/Qwen3-0.6B"
small_lm = AutoModelForCausalLM.from_pretrained(QWEN_SMALL, dtype=torch.float32).eval()
small = small_lm.model.embed_tokens.weight.detach()[:ROWS].clone()

pairs = [(" Monday", " Tuesday"), (" three", " four"), (" mother", " father"),
         (" brain", " mind"), (" Paris", " Berlin"), (" Monday", " brain")]
models = {"Qwen3-0.6B": small, "Qwen3-8B": big}
some = torch.randperm(ROWS)[:5_000]
upper = torch.triu_indices(len(some), len(some), offset=1)
chance, columns = {}, {"pair": [f"{a} –{b}" for a, b in pairs]}
for name, M in models.items():
    unit = normalize(M)
    chance[name] = (unit[some] @ unit[some].T)[upper[0], upper[1]]
    values = [(unit[token_id(a)] @ unit[token_id(b)]).item() for a, b in pairs]
    higher = [(chance[name] > v).float().mean().item() for v in values]
    columns[name] = values
    columns[f"{name}, random pairs above"] = [f"{100 * h:.3f}%" for h in higher]
table(pd.DataFrame(columns))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">pair</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Qwen3-0.6B</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Qwen3-0.6B, random pairs above</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Qwen3-8B</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Qwen3-8B, random pairs above</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> Monday – Tuesday</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.78</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.002%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.004%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> three – four</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.007%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.33</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.003%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> mother – father</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.63</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.011%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.006%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> brain – mind</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.036%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.090%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> Paris – Berlin</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.045%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.055%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> Monday – brain</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.04</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">49.984%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.04</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">16.937%</td></tr></tbody></table></div>

Вот они, 0,78 и 0,30 для одних и тех же двух дней.

Чего стоит каждое из этих чисел, видно по колонкам с процентами. В каждой модели мы взяли 12 миллионов пар случайных токенов и посчитали, у какой их доли косинус выше.

В обеих моделях косинус больше, чем у <code markdown="0">&nbsp;Monday</code> и <code markdown="0">&nbsp;Tuesday</code>, лишь у нескольких пар из ста тысяч. Среди случайных пар своей модели 0,30 встречается так же редко, как 0,78 среди своих.

А как эти два числа устроены внутри? Приведём оба вектора к длине 1, и их косинус станет суммой по столбцам.

Столбец прибавляет к сумме, если знаки у двух слов в нём одинаковые, и отнимает от неё, если разные. Вот и посчитаем знаки.

```python
rows = []
for name, M in models.items():
    unit = normalize(M)
    steps = unit * unit[token_id(" Monday")]  # what every column adds, for every token
    tuesday = steps[token_id(" Tuesday")]
    angle = math.degrees(math.acos(tuesday.sum()))
    crowd = steps.sum(1)
    crowd = crowd[crowd < 0.999]  # everybody except Monday itself
    rows.append([name, f"{angle:.0f}°", f"{angle / 180:.0%}",
                 f"{(tuesday < 0).float().mean():.0%}", f"{(steps < 0).float().mean():.0%}",
                 tuesday.abs().max().item(),
                 f"{((tuesday.sum() - crowd.mean()) / crowd.std()).item():.1f}"])
table(pd.DataFrame(rows, columns=["model", "angle", "angle ÷ 180°", "signs differ, Tuesday",
                                  "signs differ, any token", "largest step",
                                  "height over the crowd, in its spreads"]), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">angle</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">angle ÷ 180°</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">signs differ, Tuesday</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">signs differ, any token</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">largest step</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">height over the crowd, in its spreads</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3-0.6B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">39°</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">22%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">21%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">48%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.010</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">15.5</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3-8B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">73°</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">40%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">41%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">49%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.003</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">13.7</td></tr></tbody></table></div>

В большой модели у <code markdown="0">&nbsp;Monday</code> и <code markdown="0">&nbsp;Tuesday</code> знаки расходятся в 41 % столбцов и совпадают в 59 %.

У <code markdown="0">&nbsp;Monday</code> с любым другим токеном выходит примерно пополам. Перевес у двух дней скромный, зато держится он на протяжении 4096 столбцов, и ни один столбец в одиночку не прибавляет больше 0,003.

В маленькой модели знаки расходятся только в 21 % столбцов, и сумма поднимается до 0,78.

Найдите в таблице колонку signs differ, Tuesday (доля разных знаков) и сравните её с колонкой слева. Доля столбцов, в которых знаки расходятся, почти в точности равна углу, делённому на 180°.

Чтобы понять почему, посмотрим на плоскость, где лежат обе стрелки. Каждый столбец проводит в ней прямую через начало координат: с одной стороны от прямой плюс, с другой минус.

Стрелки получают разные знаки, когда прямая проходит между ними. Если направление прямой случайно, вероятность этого равна углу, делённому на 180°. Столбцы обученной модели не случайны, но к этому числу они подходят вплотную.

В последней колонке таблицы <code markdown="0">&nbsp;Tuesday</code> сравнивается с толпой, то есть со всеми остальными токенами, для которых тоже посчитан косинус с <code markdown="0">&nbsp;Monday</code>. Берём расстояние от середины толпы и делим на типичный разброс внутри неё.

Получается около 14 в большой модели и 15,5 в маленькой. Этого сравнения нам и не хватало в самом начале. Вот оно же, столбец за столбцом:

<figure class="tfs-play tfs-film" markdown="0">
<video class="tfs-light" src="/assets/posts/math/01/walks-film-ru-light.mp4" poster="/assets/posts/math/01/walks-film-ru-light.webp" width="760" height="560" controls muted loop playsinline preload="none" aria-label="Косинус слов Monday и Tuesday растёт столбец за столбцом. В таблице Qwen3-8B после первых 20 столбцов сумма ещё около нуля, все 4096 доводят её до 0,30, а суммы случайных слов остаются около нуля. В модели поменьше, Qwen3-0.6B, те же слова добираются до 0,78, но и случайные слова разбросаны шире. Когда левый рисунок растянут так, что оба пучка становятся одной высоты, 0,30 стоит почти так же высоко, как 0,78"></video>
<video class="tfs-dark" src="/assets/posts/math/01/walks-film-ru-dark.mp4" poster="/assets/posts/math/01/walks-film-ru-dark.webp" width="760" height="560" controls muted loop playsinline preload="none" aria-label="Тот же ролик в цветах тёмной темы"></video>
<div class="tfs-modes" hidden><button type="button" data-film="toggle" data-pause="Пауза">Играть</button><button type="button" data-film="restart">Сначала</button></div>
<script>
(function () {
  var root = document.currentScript.parentNode, films = root.querySelectorAll("video");
  var toggle = root.querySelector("[data-film='toggle']"), words = { play: toggle.textContent, pause: toggle.dataset.pause };
  var waits = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  function shown() { return getComputedStyle(films[0]).display === "none" ? films[1] : films[0]; }
  function play(film) { film.muted = true; film.play()["catch"](function () {}); }
  function name() { toggle.textContent = shown().paused ? words.play : words.pause; }
  var screen = new IntersectionObserver(function (entries) {
    entries.forEach(function (entry) {
      if (!entry.isIntersecting) entry.target.pause();
      else if (!waits) play(entry.target);
      name();
    });
  }, { threshold: 0.4 });
  films.forEach(function (film) {
    film.controls = false;
    film.addEventListener("play", name);
    film.addEventListener("pause", name);
    screen.observe(film);
  });
  toggle.addEventListener("click", function () {
    waits = !shown().paused;
    if (waits) shown().pause(); else play(shown());
  });
  root.querySelector("[data-film='restart']").addEventListener("click", function () {
    waits = false; shown().currentTime = 0; play(shown());
  });
  root.querySelector(".tfs-modes").hidden = false;
})();
</script>
</figure>

<noscript><img class="tfs-figure tfs-light" src="/assets/posts/math/01/ru/walks-light.png" width="760" alt="Косинус слов Monday и Tuesday, сложенный столбец за столбцом. Слева, в Qwen3-8B, сумма поднимается почти по прямой и за 4096 столбцов доходит до 0,30. Справа, в Qwen3-0.6B, она за 1024 столбца поднимается до 0,78. Под ней узким пучком около нуля держатся суммы Monday с сотней случайных слов. Левый рисунок растянут так, чтобы оба пучка были одной высоты, и тогда 0,30 стоит почти так же высоко, как 0,78" loading="lazy"><img class="tfs-figure tfs-dark" src="/assets/posts/math/01/ru/walks-dark.png" width="760" alt="Косинус слов Monday и Tuesday, сложенный столбец за столбцом. Слева, в Qwen3-8B, сумма поднимается почти по прямой и за 4096 столбцов доходит до 0,30. Справа, в Qwen3-0.6B, она за 1024 столбца поднимается до 0,78. Под ней узким пучком около нуля держатся суммы Monday с сотней случайных слов. Левый рисунок растянут так, чтобы оба пучка были одной высоты, и тогда 0,30 стоит почти так же высоко, как 0,78" loading="lazy"></noscript>

Почему обучение оставило большой модели косинусы поменьше, эти числа не объясняют. Зато они объясняют, как такие косинусы читать.

Сотня случайных слов — толпа небольшая. Вот все 12 миллионов случайных пар.

```python
fig, axes = plt.subplots(2, 1, figsize=(8.5, 4.6), sharex=True)
for ax, (name, M) in zip(axes, models.items()):
    d = M.shape[1]
    grid = np.linspace(-0.2, 0.9, 1200)
    bell = np.exp(-(grid**2) * d / 2) * math.sqrt(d / (2 * math.pi))
    ax.hist(chance[name].numpy(), bins=300, range=(-0.2, 0.9), density=True,
            color=COLORS["data"], alpha=0.55, label="random tokens")
    ax.plot(grid, bell, color=COLORS["muted"], lw=1.4, label="random directions")
    top = ax.get_ylim()[1]
    for (a, b), height in zip([pairs[0], pairs[3]], [0.32, 0.55]):
        value = cosine(M[token_id(a)], M[token_id(b)]).item()
        ax.plot([value, value], [0, top * height], color=COLORS["dec"], lw=1.6)
        ax.text(value + 0.008, top * height * 0.86, f"{a} –{b}", color=COLORS["dec_ink"])
    ax.set_title(f"{name}, {d:,} dimensions")
    ax.set_yticks([])
axes[0].legend(loc="upper right")
axes[1].set_xlabel("cosine")
fig.suptitle("Cosines of random pairs of tokens in two Qwen models", x=0.02, ha="left")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/math/01/ru/output-01.png" alt="Косинусы случайных пар токенов в двух моделях Qwen. Сверху Qwen3-0.6B, снизу Qwen3-8B. Янтарный холм случайных токенов в обеих моделях шире тонкой кривой, которая обещана случайным направлениям, и сдвинут вправо от нуля. Далеко справа от холма стоят малиновые черты двух пар: brain – mind на 0,43 вверху и 0,13 внизу, Monday – Tuesday на 0,78 вверху и 0,30 внизу" loading="lazy">

Тонкая линия показывает то, что раздел 3 обещал случайным направлениям, а цветной холм сложен из настоящих токенов. Следуют они этому обещанию не слишком строго: косинусы разбросаны шире, и весь холм сидит чуть правее нуля. Так что $$1/\sqrt{d}$$ — хорошая линейка для случайных направлений, ею и отмерены девятнадцать типичных величин в разделе 3. А для настоящих слов толпу приходится измерять, как мы и сделали в таблице.

Сдвиг вправо можно объяснить точно. Возьмём $$N$$ нормализованных векторов и усредним косинусы всех пар, считая и пару каждого вектора с самим собой. Двойная сумма распадётся на произведение двух одинаковых сумм:

$$\begin{aligned} &\frac{1}{N^2} \sum_{i} \sum_{j} \mathbf{u}_i \cdot \mathbf{u}_j \\ &= \Bigl(\frac{1}{N}\sum_i \mathbf{u}_i\Bigr) \cdot \Bigl(\frac{1}{N}\sum_j \mathbf{u}_j\Bigr) \\ &= \boldsymbol{\mu} \cdot \boldsymbol{\mu} = \lVert \boldsymbol{\mu} \rVert^2 \end{aligned}$$

Здесь $$\boldsymbol{\mu}$$ — средний вектор, и средний косинус равен квадрату его длины. Если векторы смотрят кто куда, они гасят друг друга, $$\boldsymbol{\mu}$$ близок к нулю, а с ним и средний косинус. Если же у них есть общее направление, каждая пара получает надбавку ни за что.

В *энкодерах предложений*, на которых держится почти весь семантический поиск, надбавка бывает огромной. Такая модель читает предложение, даёт каждому токену вектор, зависящий от соседей, а потом сводит все эти векторы к одному на целое предложение: MiniLM и E5 берут среднее, BGE оставляет первый.

Возьмём эти три модели и [набор STS](https://arxiv.org/abs/1708.00055), в тестовой части которого 1379 пар предложений. Сходство в каждой паре люди оценили числом от 0 до 5.

```python
sts = load_dataset("sentence-transformers/stsb", split="test")
if SMOKE:
    sts = sts.select(range(100))
human = 5 * np.array(sts["score"])
print(sts["sentence1"][0], "|", sts["sentence2"][0], "| people say", human[0])

encoders = {  # name: (repository, how a sentence becomes one vector, required prefix)
    "MiniLM": ("sentence-transformers/all-MiniLM-L6-v2", "mean", ""),
    "BGE": ("BAAI/bge-small-en-v1.5", "first", ""),
    "E5": ("intfloat/e5-small-v2", "mean", "query: "),
}


@torch.no_grad()
def encode(sentences, repo, pooling, prefix):
    tokenizer = AutoTokenizer.from_pretrained(repo)
    encoder = AutoModel.from_pretrained(repo).eval()
    vectors = []
    for i in range(0, len(sentences), 64):
        texts = [prefix + s for s in sentences[i : i + 64]]
        batch = tokenizer(texts, padding=True, return_tensors="pt")
        states = encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        if pooling == "mean":
            vectors.append((states * mask).sum(1) / mask.sum(1))
        else:
            vectors.append(states[:, 0])
    return normalize(torch.cat(vectors))


left, right = {}, {}
for name, how in encoders.items():
    left[name] = encode(list(sts["sentence1"]), *how)
    right[name] = encode(list(sts["sentence2"]), *how)
```

<pre class="tfs-printed" markdown="0"><code>A girl is styling her hair. | A girl is brushing her hair. | people say 2.5</code></pre>

Для каждой модели посмотрим на две группы пар: предложения, сходство которых люди оценили в 4 и выше, то есть почти одинаковые по смыслу, и предложения, соединённые наугад.

```python
shuffled = torch.randperm(len(sts))


def strangers(A, B):
    return (A * B[shuffled]).sum(1).numpy()  # almost every sentence meets a stranger


fig, axes = plt.subplots(3, 1, figsize=(8.5, 5.2), sharex=True)
rows = []
for ax, name in zip(axes, encoders):
    same = (left[name] * right[name]).sum(1).numpy()
    unrelated = strangers(left[name], right[name])
    mu = torch.cat([left[name], right[name]]).mean(0)
    rows.append([name, unrelated.mean(), dot(mu, mu).item(),
                 f"{100 * (unrelated > 0.7).mean():.0f}%",
                 np.quantile(unrelated, 0.99), same[human >= 4].mean(),
                 spearmanr(same, human).statistic])
    bins = np.linspace(-0.25, 1, 80)
    ax.hist(unrelated, bins, density=True, color=COLORS["data"], alpha=0.6,
            label="random pairs of sentences")
    ax.hist(same[human >= 4], bins, density=True, color=COLORS["enc"], alpha=0.6,
            label="pairs people rated 4 or higher")
    ax.axvline(0.7, color=COLORS["dec"], lw=1.4)
    ax.set_title(name)
    ax.set_yticks([])
axes[2].legend(loc="upper left")
axes[2].set_xlabel("cosine (the rose line is a threshold of 0.7)")
fig.suptitle("Cosines of unrelated and similar sentences", x=0.02, ha="left")
plt.tight_layout()
plt.show()
table(pd.DataFrame(rows, columns=["model", "random pairs, average", "squared length of μ",
                                  "random pairs above 0.7",
                                  "99% of random pairs are below",
                                  "similar pairs, average",
                                  "rank correlation with people"]))
```

<img class="tfs-output" src="/assets/posts/math/01/ru/output-02.png" alt="Косинусы непохожих и похожих предложений в трёх моделях. Янтарным показаны случайные пары предложений, бирюзовым пары, которым люди поставили 4 и выше, малиновая черта отмечает порог 0,7. В MiniLM случайные пары собрались около нуля, в BGE около 0,4, в E5 около 0,7, прямо на пороге. Похожие пары во всех трёх моделях лежат правее, ближе к 1" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">random pairs, average</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">squared length of μ</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">random pairs above 0.7</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">99% of random pairs are below</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">similar pairs, average</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">rank correlation with people</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MiniLM</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.02</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.02</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.37</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.84</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.82</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BGE</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.37</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.37</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.62</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.91</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.86</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">E5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">54%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.84</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.86</td></tr></tbody></table></div>

E5 — тот самый учитель, который ставит пятёрку за то, что ты пришёл. Два предложения, никак между собой не связанные, получают у неё в среднем 0,71, и больше половины случайных пар проходят порог 0,7. В MiniLM его не проходит почти ни одна случайная пара, правда, теряется и примерно каждая восьмая похожая.

С людьми все три модели согласны примерно одинаково. В последней колонке стоит *ранговая корреляция*, она сравнивает только порядок пар: 1 означает, что модель расставила их точно так же, как люди. Значит, судит E5 не хуже остальных, просто отсчёт начинает с другого места.

Теперь можно ответить на вопрос, вынесенный в заголовок раздела. Хорошее косинусное сходство — то, которое ваша модель даёт парам, похожим на ваш взгляд, а найти его помогут два числа, которые придётся измерить.

Первое — косинус, ниже которого лежат 99 % случайных пар. До этой отметки сходство может оказаться случайным. В поиске по миллиону документов 1 % означает десять тысяч, так что там берите процентиль повыше.

Второе — средний косинус тех пар, которые вы сами признали похожими.

У MiniLM эти два числа равны 0,37 и 0,84, у E5 они равны 0,84 и 0,96. Одно и то же 0,8 в первой модели говорит о близком сходстве, а во второй может выйти случайно. Если вам нужен один-единственный порог, ищите его между двумя своими числами, на парах, которые разметили сами.

Колонка squared length of μ, квадрат длины $$\boldsymbol{\mu}$$, и есть надбавка из формулы выше. В E5 все предложения клонятся в одну сторону, квадрат длины среднего вектора равен 0,71, и с этой отметки начинают любые два предложения, даже никак не связанные.

Авторы E5 [сами пишут об этом в карточке модели](https://huggingface.co/intfloat/e5-small-v2#faq): её обучали с очень низкой температурой, и *«важен относительный порядок оценок»*. Температура решает, насколько малая разница между двумя косинусами ещё что-то значит при обучении (урок 7). Если хватает одной сотой, модели незачем разводить косинусы подальше друг от друга.

<img class="tfs-figure tfs-light" src="/assets/posts/math/01/ru/cone-light.png" width="760" alt="Почему у не связанных между собой предложений косинус бывает 0,7. Слева эмбеддинги предложений нарисованы стрелками внутри узкого конуса вокруг среднего вектора μ, поэтому угол между любыми двумя мал. Справа средний вектор вычли: стрелки выходят из середины пучка и смотрят во все стороны, и между несвязанными предложениями снова почти прямой угол" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/01/ru/cone-dark.png" width="760" alt="Почему у не связанных между собой предложений косинус бывает 0,7. Слева эмбеддинги предложений нарисованы стрелками внутри узкого конуса вокруг среднего вектора μ, поэтому угол между любыми двумя мал. Справа средний вектор вычли: стрелки выходят из середины пучка и смотрят во все стороны, и между несвязанными предложениями снова почти прямой угол" loading="lazy">

Если хочется, чтобы ноль опять означал «ничего общего», вычтите средний вектор и нормализуйте ещё раз. Цзяци Му и Прамод Вишванат предложили делать так с векторами слов, а заодно убирать ещё несколько направлений, общих для всех слов<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Mu, J., &amp; Viswanath, P. (2018). All-but-the-top: simple and effective postprocessing for word representations. ICLR 2018.">4</a>]</sup>.

```python
rows = []
for name in encoders:
    mu = torch.cat([left[name], right[name]]).mean(0)
    A, B = normalize(left[name] - mu), normalize(right[name] - mu)
    same, unrelated = (A * B).sum(1).numpy(), strangers(A, B)
    average = round(unrelated.mean(), 2) + 0.0  # + 0.0 turns −0.00 into 0.00
    rows.append([name, average, np.quantile(unrelated, 0.99),
                 same[human >= 4].mean(), spearmanr(same, human).statistic])
table(pd.DataFrame(rows, columns=["model, average subtracted", "random pairs, average",
                                  "99% of random pairs are below", "similar pairs, average",
                                  "rank correlation with people"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model, average subtracted</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">random pairs, average</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">99% of random pairs are below</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">similar pairs, average</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">rank correlation with people</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MiniLM</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.34</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.83</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.82</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BGE</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.01</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.87</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">E5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.87</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.86</td></tr></tbody></table></div>

Теперь у случайных пар среднее во всех трёх моделях равно нулю, а у похожих лежит между 0,83 и 0,87. Согласие с людьми почти не изменилось: модели знают столько же, сколько и раньше, переехал только ноль.

Разброс случайных пар у каждой модели по-прежнему свой, так что первое из двух чисел всё равно придётся измерить.

## 5. У одной модели может быть много наборов косинусов
{: id="5-one-model-can-have-many-sets-of-cosines"}

До сих пор у каждой модели были свои косинусы, и нам оставалось научиться их читать. Статья из Netflix идёт дальше.

Есть модели, в которых обучение закрепляет только предсказания, а косинусы зависят от масштаба столбцов. Поменять этот масштаб может кто угодно, и ни одно предсказание не сдвинется. Так мы и обошлись с фильмами.

Возьмём одного зрителя $$\mathbf{v}$$ и один фильм $$\mathbf{f}$$. Каждое число фильма умножим на число $$D_i$$, выбранное по нашему вкусу, лишь бы не ноль, а такое же по счёту число зрителя на него разделим:

$$\sum_{i=1}^{d} \frac{v_i}{D_i} \cdot f_i D_i = \sum_{i=1}^{d} v_i f_i$$

Все $$D_i$$ сокращаются, и предсказание остаётся прежним, причём сразу для всех зрителей и всех фильмов.

А косинус между двумя фильмами меняется: умножены оба, и сокращаться нечему. После растяжения скалярное произведение фильмов $$\mathbf{b}$$ и $$\mathbf{c}$$ равно

$$\sum_{i=1}^{d} D_i^2\, b_i\, c_i.$$

Каждый столбец получает вес, который мы вольны выбрать сами. Если большие веса достанутся столбцам, где фильмы сходятся, выйдут близнецы, а если тем, где расходятся, то противоположности. На салфетке столбцов было два, по одному каждого вида.

У языковой модели такая же свобода есть на последнем шаге. Qwen3 превращает прочитанный текст в вектор $$\hat{\mathbf{x}}$$, умножает его числа на выученный список *множителей* (gains) $$\mathbf{g}$$ и для каждого токена $$t$$ берёт скалярное произведение с его строкой $$\mathbf{w}_t$$ в выходной таблице:

$$\text{оценка}_t = \sum_{i=1}^{d} \hat{x}_i \; g_i \, w_{ti}$$

Чем больше оценка, тем вероятнее, что этот токен окажется следующим. Множитель и таблица встречаются только в произведении $$g_i w_{ti}$$. Умножьте столбец таблицы на 4, разделите его множитель на 4, и каждая оценка останется на месте.

У Qwen3-0.6B одна таблица на две работы: по ней модель читает токены, по ней же их и оценивает. Чтение мы трогать не будем и растянем отдельную копию, которая занята только оценками. (У Qwen3-8B таблиц с самого начала две.)

Цель у нас такая: <code markdown="0">&nbsp;Monday</code> должен оказаться ближе к <code markdown="0">&nbsp;guilt</code>, чем к <code markdown="0">&nbsp;Tuesday</code>. В каждом столбце сравним два произведения: числа <code markdown="0">&nbsp;Monday</code> на число <code markdown="0">&nbsp;guilt</code> и числа <code markdown="0">&nbsp;Monday</code> на число <code markdown="0">&nbsp;Tuesday</code>.

Где первое произведение больше, столбец голосует за <code markdown="0">&nbsp;guilt</code>, и мы умножаем его на 4. Остальные столбцы делим на 4. Степень двойки выбрана потому, что на неё компьютер умножает без округления.

```python
W = small_lm.lm_head.weight.detach().clone()  # the output table, one row per token
gain = small_lm.model.norm.weight.detach().clone()
monday, tuesday, guilt = [W[token_id(w)] for w in [" Monday", " Tuesday", " guilt"]]
for_guilt = monday * guilt > monday * tuesday
stretch = torch.where(for_guilt, 4.0, 0.25)
print(f"{for_guilt.sum()} columns multiplied by 4, {(~for_guilt).sum()} divided by 4")


@torch.no_grad()
def answer(text):
    inputs = tok(text, return_tensors="pt")
    scores = small_lm(**inputs).logits[0]
    written = small_lm.generate(**inputs, max_new_tokens=12, do_sample=False,
                                pad_token_id=0)
    return scores, tok.decode(written[0])


texts = ["The meeting was moved from Monday to", "What I feel on Monday morning is"]
original = [answer(text) for text in texts]
small_lm.lm_head.weight = torch.nn.Parameter(W * stretch)
small_lm.model.norm.weight.data = gain / stretch
for text, (scores, written) in zip(texts, original):
    new_scores, new_written = answer(text)
    assert torch.equal(new_scores, scores) and new_written == written
    print(f"{scores.numel():,} scores, all equal to the last bit")
    print(textwrap.fill(written, 76, initial_indent="  ", subsequent_indent="  "))

table(pd.DataFrame({"neighbours of Monday": neighbours(W, " Monday", 6),
                    "after the stretch": neighbours(W * stretch, " Monday", 6)}))
```

<pre class="tfs-printed" markdown="0"><code>347 columns multiplied by 4, 677 divided by 4
1,063,552 scores, all equal to the last bit
  The meeting was moved from Monday to Wednesday, and the meeting was held
  in the afternoon. The
1,063,552 scores, all equal to the last bit
  What I feel on Monday morning is that I am going to be a good person. I
  feel</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">neighbours of Monday</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">after the stretch</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Monday 0.79</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣guilt 0.75</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Tuesday 0.78</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Monday 0.74</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Wednesday 0.75</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣monday 0.67</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Thursday 0.75</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Mondays 0.58</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Friday 0.72</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Thursday 0.58</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣monday 0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Sunday 0.56</td></tr></tbody></table></div>

Модель пишет те же слова с теми же оценками, вплоть до последнего бита. (Стать утром в понедельник хорошим человеком, *I am going to be a good person*, она решила сама.) А в выходной таблице ближайшим соседом <code markdown="0">&nbsp;Monday</code> стал <code markdown="0">&nbsp;guilt</code>. Он обогнал даже `Monday` без пробела, а <code markdown="0">&nbsp;Tuesday</code> вообще выпал из списка.

Другое растяжение настраивает два дня друг против друга.

```python
apart = torch.where(monday * tuesday > 0, 0.25, 4.0)
rows = []
for name, D in [("as trained", 1.0), ("towards guilt", stretch), ("days apart", apart)]:
    rows.append([name, cosine(monday * D, tuesday * D).item(),
                 cosine(monday * D, guilt * D).item()])
table(pd.DataFrame(rows, columns=["output table", "Monday – Tuesday", "Monday – guilt"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">output table</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Monday – Tuesday</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Monday – guilt</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">as trained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.78</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.16</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">towards guilt</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.75</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">days apart</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.04</td></tr></tbody></table></div>

Справедливости ради, растяжения мы подбирали, заранее зная, чего хотим, и моделей так никто не обучает. Но опыт показывает, что по ответам модели нельзя узнать, какая из трёх таблиц правильная.

Обычно что-нибудь в обучении выбирает одну из них. Если затухание весов применять к двум таблицам по отдельности, оно предпочтёт определённый баланс между ними, и для простой модели с нашей салфетки Штек с соавторами доказывают, что косинусы тогда определены однозначно. Хорошо ли эти однозначные косинусы измеряют сходство по смыслу, они оставляют открытым вопросом<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Steck, H., Ekanadham, C., &amp; Kallus, N. (2024). Is cosine-similarity of embeddings really about similarity? Companion Proceedings of the ACM Web Conference 2024. doi:10.1145/3589335.3651526.">5</a>]</sup>.

Когда же косинусу можно верить? Посмотрите, на чём модель обучали. Энкодеры предложений из раздела 4 обучали на самом косинусе.

Растяжение изменило бы те самые числа, которые поправляло обучение, поэтому косинусы у этих моделей закреплены.

Рекомендательную систему или языковую модель обучают на скалярных произведениях, и косинусы у неё выходят побочным продуктом. Прежде чем на них положиться, проверьте их на парах, которые оценили сами.

Это касается и таблицы из разделов 2 и 4, той, по которой Qwen читает. Растягивать её так же свободно, как выходную, нельзя: её строки проходят через все слои, а каждый слой первым делом делит вектор на его общий размер, который от растяжения изменился бы. Но и её косинусы никто не обучал.

## 6. Случайная проекция и лемма Джонсона–Линденштрауса
{: id="6-random-projection-and-the-johnsonlindenstrauss-lemma"}

Растяжение меняло косинусы и щадило ответы. Есть операция с противоположными повадками: она выбрасывает большую часть таблицы, а углы почти сохраняет.

Выручает она, когда векторов много. Поисковый индекс хранит по вектору на каждый документ, и сто миллионов векторов по 4096 чисел, по два байта на число, занимают 819 ГБ памяти. Если чисел в каждом будет 256, хватит 51 ГБ.

Рецепт с виду такой, будто должен всё испортить. Чтобы от 4096 чисел перейти к $$k$$, заполним случайными числами матрицу $$\mathbf{P}$$, в которой 4096 строк и $$k$$ столбцов, и заменим каждый вектор $$\mathbf{x}$$ его скалярными произведениями с этими $$k$$ столбцами:

$$\mathbf{x}' = \mathbf{x}\mathbf{P}, \qquad P_{ij} \sim \mathcal{N}(0, 1/k)$$

Запись справа говорит, что каждое число матрицы взято из нормального распределения, той самой кривой в форме колокола, со средним 0 и *дисперсией* $$1/k$$ (здесь это средний квадрат такого числа). О ваших данных матрица ничего не знает, и обучать в ней нечего.

Работает это потому, что каждый столбец $$\mathbf{P}$$ даёт шумный замер каждого скалярного произведения, а много шумных замеров складываются в один хороший.

Пусть $$\mathbf{p}$$ — один такой столбец. Он превращает $$\mathbf{x}$$ и $$\mathbf{y}$$ в два числа, $$\mathbf{x} \cdot \mathbf{p}$$ и $$\mathbf{y} \cdot \mathbf{p}$$. Раскройте скобки в $$(\mathbf{x} \cdot \mathbf{p})(\mathbf{y} \cdot \mathbf{p})$$, и получатся слагаемые вида $$x_i y_j\, p_i p_j$$.

Когда $$i$$ и $$j$$ разные, случайные числа $$p_i$$ и $$p_j$$ независимы, и слагаемое в среднем равно нулю. Когда они совпадают, среднее $$p_i^2$$ равно $$1/k$$. Поэтому один столбец в среднем даёт $$\mathbf{x} \cdot \mathbf{y} / k$$, а $$k$$ столбцов вместе дают $$\mathbf{x} \cdot \mathbf{y}$$.

Сложить $$k$$ независимых замеров — всё равно что взять среднее, а ошибка среднего убывает как $$1/\sqrt{k}$$ (почему, объяснит урок 6). Длины тоже скалярные произведения, так что и они уцелеют, а вместе с ними косинусы.

```python
sample = big[torch.randperm(ROWS)[:1_500]]
unit = normalize(sample)
upper = torch.triu_indices(len(sample), len(sample), offset=1)  # every pair once
before = (unit @ unit.T)[upper[0], upper[1]]
chosen, closest = torch.randperm(len(before))[:4_000], before.topk(300).indices


def nearest(M, k):  # for each token of the sample, its k nearest among all rows
    cosines = normalize(M)[asked] @ normalize(M).T
    cosines[torch.arange(len(asked)), asked] = -1  # a vector against itself
    return cosines.topk(k).indices


asked = torch.randperm(ROWS)[:1_000]
true_neighbour = nearest(big, 1)
fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.5), sharex=True, sharey=True)
rows = []
for ax, k in zip(axes, [64, 256, 1024]):
    P = torch.randn(DIM, k) / math.sqrt(k)
    squeezed = normalize(sample @ P)
    after = (squeezed @ squeezed.T)[upper[0], upper[1]]
    kept = (nearest(big @ P, 5) == true_neighbour).any(dim=1).float().mean().item()
    rows.append([k, (after - before).std().item(), 1 / math.sqrt(k), f"{100 * kept:.0f}%"])
    ax.plot([-0.4, 0.8], [-0.4, 0.8], color=COLORS["line"], lw=1)
    ax.scatter(before[chosen], after[chosen], s=4, alpha=0.35, color=COLORS["data"], lw=0)
    ax.scatter(before[closest], after[closest], s=5, alpha=0.6, color=COLORS["dec"], lw=0)
    ax.set_title(f"{k} columns kept")
    ax.set_xlabel("cosine in 4,096 dimensions")
    ax.set_xticks([-0.4, 0, 0.4, 0.8])
axes[0].set_ylabel("cosine after the projection")
fig.suptitle("Cosines before and after a random projection", x=0.02, ha="left")
plt.tight_layout()
plt.show()
table(pd.DataFrame(rows, columns=["columns kept", "typical error of a cosine", "1/√k",
                                  "nearest neighbour still in the top 5"]), digits=3)
```

<img class="tfs-output" src="/assets/posts/math/01/ru/output-03.png" alt="Косинусы до и после случайной проекции. На трёх рисунках оставлено 64, 256 и 1024 столбца, слева направо отложен косинус в 4096 измерениях, снизу вверх косинус после проекции. Янтарными точками показаны случайные пары токенов, малиновыми самые близкие. Чем больше столбцов оставлено, тем теснее оба облака прижимаются к диагонали" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">columns kept</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">typical error of a cosine</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">1/√k</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">nearest neighbour still in the top 5</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.124</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.125</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">12%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.062</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.062</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">47%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.031</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.031</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">83%</td></tr></tbody></table></div>

Янтарные точки — это 4000 случайных пар токенов, а малиновыми отмечены 300 самых близких. На диагонали лежат пары, которых проекция не изменила. Большинство пар почти перпендикулярны, и типичная ошибка у них $$1/\sqrt{k}$$, как и обещано.

Хорошо это или плохо, зависит от того, какой косинус вам важен. При 256 столбцах ошибка равна 0,06. Косинус 0,30 на её фоне прекрасно виден, а два соседа с 0,13 и 0,12 легко поменяются местами.

Это видно и по последней колонке таблицы: при 1024 столбцах ближайший сосед токена остаётся в первой пятёрке примерно в пяти случаях из шести, при 256 примерно в половине.

В 1984 году Уильям Джонсон и Йорам Линденштраус доказали, что подходящее *отображение*, то есть правило, которое переносит точки из одного пространства в другое, найдётся всегда<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Johnson, W. B., &amp; Lindenstrauss, J. (1984). Extensions of Lipschitz mappings into a Hilbert space. Contemporary Mathematics, 26, 189–206.">6</a>]</sup>. Возьмём $$N$$ точек и выберем ошибку $$\varepsilon$$ между 0 и 1, с которой готовы мириться.

Точки можно перенести в $$k$$ измерений так, что квадрат расстояния между любыми двумя изменится не больше чем в $$1 \pm \varepsilon$$ раз, и вот сколько измерений для этого достаточно<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Dasgupta, S., &amp; Gupta, A. (2003). An elementary proof of a theorem of Johnson and Lindenstrauss. Random Structures &amp; Algorithms, 22(1), 60–65.">7</a>]</sup>:

$$k \ge \frac{4 \ln N}{\varepsilon^2/2 - \varepsilon^3/3}$$

Посмотрите, что входит в эту формулу. Число точек стоит под логарифмом, поэтому для 20 миллионов точек столбцов нужно всего в 1,7 раза больше, чем для 20 тысяч. Это посчитано в следующих строчках кода.

А числа столбцов, с которого мы начинали, в формуле нет. Таблице с миллионом столбцов понадобилось бы не больше, чем нашей.

```python
eps = 0.2
for N in [20_000, 20_000_000]:
    k = 4 * math.log(N) / (eps**2 / 2 - eps**3 / 3)
    print(f"{N:>10,} points, squared distances within {eps:.0%}: k = {k:,.0f}")
```

<pre class="tfs-printed" markdown="0"><code>    20,000 points, squared distances within 20%: k = 2,285
20,000,000 points, squared distances within 20%: k = 3,880</code></pre>

Выходит гораздо больше, чем 256 столбцов с нашего рисунка, потому что и обещает теорема больше. Она говорит о квадратах расстояний, и все 200 миллионов пар до единой должны одновременно уложиться в 20 %. Наша типичная ошибка косинуса оставляет место для невезучих пар.

## 7. Самая большая оценка внимания в GPT-2
{: id="7-the-largest-attention-score-in-gpt-2"}

Пора вернуть длину, которую мы выбросили в разделе 2. Самую тяжёлую работу скалярное произведение делает внутри [внимания](https://modelsofmind.com/glossary/self-attention/), и в GPT-2 длины из него никто не убирал.

Во внимании каждый токен создаёт два вектора: *запрос* $$\mathbf{q}$$ говорит, что этот токен ищет, а *ключ* $$\mathbf{k}$$ говорит, что он предлагает. Насколько пристально один токен посмотрит на другой, решает оценка:

$$s = \frac{\mathbf{q} \cdot \mathbf{k}}{\sqrt{d}} = \frac{\lVert \mathbf{q} \rVert \, \lVert \mathbf{k} \rVert \cos\theta}{\sqrt{d}}$$

Затем оценки одного запроса проходят через [softmax](https://modelsofmind.com/glossary/softmax/), который превращает их в доли, в сумме дающие 1. Если одна оценка больше другой на 1, её доля больше в $$e \approx 2{,}7$$ раза, а если на 10, то в 22 000 раз.

Корень $$\sqrt{d}$$ пришёл из раздела 3. Пусть все $$d$$ чисел в запросе и в ключе случайны и каждое величиной около 1. Тогда длина обоих векторов около $$\sqrt{d}$$, их типичный косинус $$1/\sqrt{d}$$, а типичное скалярное произведение $$\sqrt{d} \cdot \sqrt{d} \cdot 1/\sqrt{d} = \sqrt{d}$$.

Разделим на $$\sqrt{d}$$, и оно снова станет около 1, сколько бы ни было измерений. Ту же причину называют в сноске и авторы трансформера<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention is all you need. Advances in Neural Information Processing Systems, 30.">8</a>]</sup>.

После обучения запросы и ключи уже не случайны, так что оценки всё-таки растут. Докуда они могут дорасти, видно по второй записи формулы. Косинус не бывает больше 1, а длины бывают какими угодно.

Найдём самую большую оценку, которую GPT-2 даёт на коротком тексте. Возьмём начало «Флатландии» (1884). Рассказывает её квадрат, который недавно узнал, что есть на свете третье измерение, и которому нелегко пришлось бы с остальными 4093.

```python
FLATLAND = (
    "I call our world Flatland, not because we call it so, but to make its nature "
    "clearer to you, my happy readers, who are privileged to live in Space.\n\n"
    "Imagine a vast sheet of paper on which straight Lines, Triangles, Squares, "
    "Pentagons, Hexagons, and other figures, instead of remaining fixed in their "
    "places, move freely about, on or in the surface, but without the power of "
    "rising above or sinking below it, very much like shadows - only hard and "
    "with luminous edges - and you will then have a pretty correct notion of my "
    "country and countrymen."
)
gpt_tok = AutoTokenizer.from_pretrained("gpt2")
gpt = AutoModelForCausalLM.from_pretrained("gpt2").eval()
LAYERS, HEADS, WIDTH = gpt.config.n_layer, gpt.config.n_head, gpt.config.n_embd
d = WIDTH // HEADS  # numbers in one query or key

caught = {}
for number, block in enumerate(gpt.transformer.h):
    def keep(module, inputs, output, number=number):
        caught[number] = output[0].detach()  # queries, keys and values side by side
    block.attn.c_attn.register_forward_hook(keep)
inputs = gpt_tok(FLATLAND, return_tensors="pt")
with torch.no_grad():
    gpt(**inputs)
tokens = [gpt_tok.decode([i]) for i in inputs["input_ids"][0]]
T = len(tokens)
print(f"{T} tokens, {LAYERS} layers of {HEADS} heads, d = {d}")
```

<pre class="tfs-printed" markdown="0"><code>123 tokens, 12 layers of 12 heads, d = 64</code></pre>

В каждом слое 12 *голов*, маленьких механизмов внимания, работающих бок о бок. Для каждой головы посчитаем все оценки и оставим самую большую. Токен может смотреть только на себя и на токены перед собой, поэтому оценки, которые заглядывают вперёд, мы убираем.

```python
Q, K, S = {}, {}, {}
for layer in range(LAYERS):
    q, k, _ = caught[layer].split(WIDTH, dim=1)
    Q[layer] = q.view(T, HEADS, d).transpose(0, 1)  # heads, tokens, d
    K[layer] = k.view(T, HEADS, d).transpose(0, 1)
    scores = Q[layer] @ K[layer].transpose(1, 2) / math.sqrt(d)
    ahead = torch.ones(T, T, dtype=torch.bool).triu(1)
    S[layer] = scores.masked_fill(ahead, -math.inf)

S_max = torch.stack([S[layer].amax(dim=(1, 2)) for layer in range(LAYERS)])  # layers, heads
rows = []
for flat in S_max.flatten().topk(4).indices.tolist():
    layer, head = divmod(flat, HEADS)
    i, j = divmod(S[layer][head].argmax().item(), T)
    q, k = Q[layer][head, i], K[layer][head, j]
    rows.append([f"{layer + 1}, {head + 1}", visible(tokens[i]), visible(tokens[j]),
                 S_max[layer, head].item(), cosine(q, k).item(),
                 length(q).item(), length(k).item()])
table(pd.DataFrame(rows, columns=["layer, head", "query from", "key from", "score",
                                  "cosine", "length of q", "length of k"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">layer, head</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">query from</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">key from</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">score</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">cosine</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">length of q</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">length of k</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5, 12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">men</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣country</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41.92</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">71.98</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1, 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">angles</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">angles</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.83</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13.48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13.93</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1, 4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣pretty</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣pretty</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.01</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.33</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25.75</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">12, 12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣instead</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">⏎</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10.63</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.92</td></tr></tbody></table></div>

```python
top_layer, top_head = divmod(S_max.argmax().item(), HEADS)
weights = S[top_layer][top_head].softmax(dim=1)
i, j = divmod(S[top_layer][top_head].argmax().item(), T)
previous = (weights[1:].argmax(dim=1) == torch.arange(T - 1)).float().mean()
print(f"{tokens[i]!r} gives {weights[i, j]:.5f} of its attention to {tokens[j]!r}")
print(f"this head looks mostly at the previous token in {previous:.0%} of the cases")

fig, ax = plt.subplots(figsize=(8.5, 3.6))
for layer in range(LAYERS):
    ax.scatter([layer + 1] * HEADS, S_max[layer], s=26, color=COLORS["att"],
               alpha=0.55, lw=0)
ax.annotate("“men” looks at “ country”", (top_layer + 1, S_max.max()),
            xytext=(12, -4), textcoords="offset points", color=COLORS["dec_ink"])
ax.scatter([top_layer + 1], [S_max.max()], s=46, color=COLORS["dec"])
ax.set_xticks(range(1, LAYERS + 1))
ax.set_xlabel("layer")
ax.set_title("The largest attention score of every head on this text")
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>&#x27;men&#x27; gives 0.99998 of its attention to &#x27; country&#x27;
this head looks mostly at the previous token in 98% of the cases</code></pre>

<img class="tfs-output" src="/assets/posts/math/01/ru/output-04.png" alt="Самая большая оценка внимания у каждой головы на этом тексте. Слева направо 12 слоёв, в каждом по 12 точек, по одной на голову. Почти все оценки меньше 10, в первом слое одна доходит до 19. Малиновая точка в слое 5 поднялась до 42: здесь токен men смотрит на токен country" loading="lazy">

Рекорд принадлежит голове 12 из слоя 5. В ней конец слова *countrymen* («соотечественники») оглядывается на своё начало. Косинус при этом всего 0,17, немногим больше случайного, который в 64 измерениях равен $$1/\sqrt{64} = 0{,}125$$.

По углу эта пара не попала бы ни в один список близких соседей. Но у ключа длина 72, он намного длиннее остальных в таблице, и это поднимает оценку над всеми прочими.

Сравните с лучшей оценкой среди других голов. В слое 1 токен смотрит на самого себя с косинусом 0,83, это угол всего в 34°, а оценка вдвое с лишним ниже рекордной, потому что оба вектора короткие.

В GPT-2 ничего не сломано. У этой головы одна обязанность: смотреть на предыдущий токен. ([Ван и др., 2022](https://arxiv.org/abs/2211.00593) нашли её среди деталей схемы, которая разбирается с именами; у них она значится как 4.11, потому что счёт они ведут с нуля.)

Чтобы голова отдала всё внимание одному токену, его оценка должна намного превзойти остальные. В отдельном прогоне, на отрывках по 1024 токена (длиннее GPT-2 не прочтёт), она переваливала за 100.

Беда начинается, когда оценки продолжают расти по ходу обучения. Обучение слегка подталкивает веса и смотрит, как отзовётся *потеря* (loss), число, которое говорит, насколько модель ошибается. Когда одна оценка ушла далеко вперёд, softmax отдаёт этому токену всё, лёгкий толчок ничего не меняет, и учиться голове не на чем.

Толчок посильнее опасен. Когда запрос немного меняется, его оценка меняется на скалярное произведение этой поправки и ключа, поэтому чем длиннее ключ, тем больше скачок. При длинных ключах и запросах один шаг обучения может перебросить внимание головы с одного токена на другой, а вместе с ним подскочит и потеря.

## 8. Как QK-Clip в Kimi K2 укорачивает запросы и ключи
{: id="8-how-qk-clip-in-kimi-k2-shortens-queries-and-keys"}

В июле 2025 года компания Moonshot AI опубликовала [технический отчёт о Kimi K2](https://arxiv.org/abs/2507.20534), модели с триллионом параметров, которую обучили на 15,5 триллиона токенов без единого скачка потери.

Стоит за этим *оптимизатор*, то есть правило, которое превращает ошибки модели в поправки к её весам. Описание его умещается на страницах 3 и 4: полстраницы формул и около десяти обозначений, с которыми вы, по мнению авторов, уже встречались.

Если не встречались, вы пришли по адресу: ради этих двух страниц и задуман наш курс. Вот их сердцевина, а у каждой строки стоит номер урока, который её объясняет.

В уроке 21 мы прочтём её сверху донизу. Янтарные строки вы можете прочесть уже сегодня.

<img class="tfs-figure tfs-light" src="/assets/posts/math/01/ru/k2-page-light.png" width="760" alt="Сердцевина алгоритма обучения из отчёта о Kimi K2. Это шесть формул, и у каждой отмечен урок курса, который её объясняет. Импульс, урок 11. Шаг Ньютона–Шульца в оптимизаторе Muon, урок 12. Обновление весов с затуханием, урок 11. Янтарным выделен урок 1: самая большая оценка внимания у головы, множитель γ, который опускает её до потолка, и умножение весов запросов и ключей на квадратный корень из γ" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/01/ru/k2-page-dark.png" width="760" alt="Сердцевина алгоритма обучения из отчёта о Kimi K2. Это шесть формул, и у каждой отмечен урок курса, который её объясняет. Импульс, урок 11. Шаг Ньютона–Шульца в оптимизаторе Muon, урок 12. Обновление весов с затуханием, урок 11. Янтарным выделен урок 1: самая большая оценка внимания у головы, множитель γ, который опускает её до потолка, и умножение весов запросов и ключей на квадратный корень из γ" loading="lazy">

Янтарные строки занимаются оценками, которые всё растут и растут. Когда на пробу обучали модель поменьше, на 53 миллиарда параметров, с оптимизатором Muon, самая большая оценка внимания быстро перевалила за 1000.

На такой высоте, пишет команда, потеря обычно подскакивает, а иногда обучение и вовсе разваливается. Поэтому они записали величину, за которой надо следить у каждой головы $$h$$:

$$S^{h}_{\max} = \frac{1}{\sqrt{d}} \, \max_{\mathbf{X} \in B} \, \max_{i,j} \, \bigl[\mathbf{Q}^{h} \mathbf{K}^{h\top}\bigr]_{ij}$$

<img class="tfs-figure tfs-light" src="/assets/posts/math/01/ru/attention-line-light.png" width="760" alt="Формула самой большой оценки внимания, разобранная на части. В таблице стоят оценки одной головы: строки отведены запросам токенов i, столбцы ключам токенов j, а каждая клетка равна скалярному произведению одного запроса и одного ключа. Клетки справа от диагонали пусты, потому что вперёд токен смотреть не может. Самая большая клетка выделена. Подписи объясняют каждую часть формулы: разделить на корень из d, перебрать все тексты X батча B, перебрать все пары токенов, оставить самую большую" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/01/ru/attention-line-dark.png" width="760" alt="Формула самой большой оценки внимания, разобранная на части. В таблице стоят оценки одной головы: строки отведены запросам токенов i, столбцы ключам токенов j, а каждая клетка равна скалярному произведению одного запроса и одного ключа. Клетки справа от диагонали пусты, потому что вперёд токен смотреть не может. Самая большая клетка выделена. Подписи объясняют каждую часть формулы: разделить на корень из d, перебрать все тексты X батча B, перебрать все пары токенов, оставить самую большую" loading="lazy">

Вы её только что посчитали. $$\mathbf{Q}^h \mathbf{K}^{h\top}$$ — это таблица скалярных произведений всех запросов со всеми ключами в голове $$h$$, а $$[\;]_{ij}$$ выбирает из неё клетку для токенов $$i$$ и $$j$$.

Внутренний максимум перебирает пары токенов в одном тексте $$\mathbf{X}$$, а внешний перебирает тексты батча $$B$$, то есть пачки, которую модель обрабатывает за один шаг. Наш `S_max` делал то же самое для батча из одного текста.

Что с этой величиной делать, говорят две следующие строки страницы. Если самая большая оценка выше потолка $$\tau$$, а команда поставила его на 100, вычисляем множитель $$\gamma$$, который опустит её до потолка, и укорачиваем запросы и ключи:

$$\begin{aligned} \gamma &= \frac{\tau}{S^{h}_{\max}} \\ \mathbf{W}_q &\leftarrow \sqrt{\gamma}\, \mathbf{W}_q, \quad \mathbf{W}_k \leftarrow \sqrt{\gamma}\, \mathbf{W}_k \end{aligned}$$

$$\mathbf{W}_q$$ и $$\mathbf{W}_k$$ — таблицы весов, из которых получаются запросы и ключи, а стрелка означает «заменить на». Пусть самая большая оценка равна 400. Тогда $$\gamma = 1/4$$, а $$\sqrt{\gamma} = 1/2$$. Каждый запрос и каждый ключ этой головы станет вдвое короче, каждая оценка вчетверо меньше, и самая большая опустится до 100.

Авторы назвали это QK-Clip. Все углы остаются прежними, меняются только длины.

```python
tau = 20.0  # this text never gets to 100, so we set the cap lower
q, k = Q[top_layer][top_head], K[top_layer][top_head]
gamma = tau / S_max[top_layer, top_head]
clipped = (gamma.sqrt() * q) @ (gamma.sqrt() * k).T / math.sqrt(d)
print(f"largest score {S_max[top_layer, top_head]:.1f}, gamma {gamma:.3f}, "
      f"after the clip {clipped[i, j]:.1f}")
print(f"cosine before {cosine(q[i], k[j]):.4f}, "
      f"after {cosine(gamma.sqrt() * q[i], gamma.sqrt() * k[j]):.4f}")
```

<pre class="tfs-printed" markdown="0"><code>largest score 41.9, gamma 0.477, after the clip 20.0
cosine before 0.1710, after 0.1710</code></pre>

Так правило выглядит для обычного внимания. В Kimi K2 одна часть каждого ключа общая для всех голов, и укоротить её ради одной головы нельзя.

Поэтому та часть запроса, которая с ней встречается, берёт на себя весь множитель $$\gamma$$, и углы там всё же немного сдвигаются. К этому мы вернёмся в уроке 21.

Удержать длины можно и по-другому. Qwen3, от которой нам достались понедельник и вторник, делит каждый запрос и каждый ключ на его общий размер ещё до того, как их перемножить, а потом применяет множители, выученные при обучении.

Остальные строки страницы работают с целыми таблицами чисел: весами $$\mathbf{W}$$, накопленной суммой $$\mathbf{M}$$ и шагом $$\mathbf{O}$$. Урок 2 посвящён тому, как такие таблицы перемножать, а это тысячи сегодняшних скалярных произведений разом.

А что же 0,7 в вашем коде? Наведайтесь к ним на этой неделе. Возьмите тысячу случайных пар из собственных данных и посмотрите, какие косинусы им даёт ваша модель.

Потом возьмите пятьдесят пар, которые похожими считаете вы сами. Если 0,7 лежит между двумя группами, оставьте этот порог в покое: теперь вы знаете, что он там делает.

## Источники
{: id="references"}

1. {:#ref-1} Land, S., & Bartolo, M. (2024). [Fishing for Magikarp: automatically detecting under-trained tokens in large language models](https://arxiv.org/abs/2405.05417). arXiv:2405.05417. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Ball, K. (1997). [An elementary introduction to modern convex geometry](https://library.slmath.org/books/Book31/files/ball.pdf). In S. Levy (Ed.), *Flavors of Geometry*, MSRI Publications 31, 1–58. Cambridge University Press. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Elhage, N., Hume, T., Olsson, C., et al. (2022). [Toy models of superposition](https://arxiv.org/abs/2209.10652). *Transformer Circuits Thread*. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Mu, J., & Viswanath, P. (2018). [All-but-the-top: simple and effective postprocessing for word representations](https://arxiv.org/abs/1702.01417). *ICLR 2018*. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Steck, H., Ekanadham, C., & Kallus, N. (2024). [Is cosine-similarity of embeddings really about similarity?](https://arxiv.org/abs/2403.05440) *Companion Proceedings of the ACM Web Conference 2024*. [doi:10.1145/3589335.3651526](https://doi.org/10.1145/3589335.3651526). <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Johnson, W. B., & Lindenstrauss, J. (1984). [Extensions of Lipschitz mappings into a Hilbert space](https://doi.org/10.1090/conm/026/737400). *Contemporary Mathematics*, 26, 189–206. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Dasgupta, S., & Gupta, A. (2003). [An elementary proof of a theorem of Johnson and Lindenstrauss](https://doi.org/10.1002/rsa.10073). *Random Structures & Algorithms*, 22(1), 60–65. <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). *Advances in Neural Information Processing Systems*, 30. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Kimi Team (2025). [Kimi K2: open agentic intelligence](https://arxiv.org/abs/2507.20534). arXiv:2507.20534.
10. {:#ref-10} Yang, A., Li, A., Yang, B., et al. (2025). [Qwen3 technical report](https://arxiv.org/abs/2505.09388). arXiv:2505.09388. Веса: [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), Apache 2.0.
11. {:#ref-11} Архимед (III век до н. э.). [*О шаре и цилиндре*](https://en.wikipedia.org/wiki/On_the_Sphere_and_Cylinder).
12. {:#ref-12} Cer, D., Diab, M., Agirre, E., Lopez-Gazpio, I., & Specia, L. (2017). [SemEval-2017 task 1: semantic textual similarity, multilingual and cross-lingual focused evaluation](https://arxiv.org/abs/1708.00055). *SemEval 2017*. Данные: [sentence-transformers/stsb](https://huggingface.co/datasets/sentence-transformers/stsb).
13. {:#ref-13} Wang, L., Yang, N., Huang, X., et al. (2022). [Text embeddings by weakly-supervised contrastive pre-training](https://arxiv.org/abs/2212.03533). arXiv:2212.03533. Веса: [e5-small-v2](https://huggingface.co/intfloat/e5-small-v2), MIT.
14. {:#ref-14} Xiao, S., Liu, Z., Zhang, P., et al. (2023). [C-Pack: packed resources for general Chinese embeddings](https://arxiv.org/abs/2309.07597). arXiv:2309.07597. Веса: [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), MIT.
15. {:#ref-15} Wang, W., Wei, F., Dong, L., et al. (2020). [MiniLM: deep self-attention distillation for task-agnostic compression of pre-trained Transformers](https://arxiv.org/abs/2002.10957). arXiv:2002.10957. Веса: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Apache 2.0.
16. {:#ref-16} Wang, K., Variengien, A., Conmy, A., Shlegeris, B., & Steinhardt, J. (2022). [Interpretability in the wild: a circuit for indirect object identification in GPT-2 small](https://arxiv.org/abs/2211.00593). arXiv:2211.00593.
17. {:#ref-17} Abbott, E. A. (1884). [*Flatland: A Romance of Many Dimensions*](https://www.gutenberg.org/ebooks/201). Seeley & Co.
{: .tfs-refs}

{% endraw %}
