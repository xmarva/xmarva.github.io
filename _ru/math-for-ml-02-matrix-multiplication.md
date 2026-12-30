---
layout: post
lang: ru
permalink: /ru/blog/2026/math-for-ml-02-matrix-multiplication/
title: "Умножение матриц и einsum в трансформере"
date: 2026-12-30 09:02:00
description: "Почему компьютеру нет дела до рекорда AlphaEvolve, как читать произведение матриц, записать внимание через einsum и ускорить счёт в сто раз парой скобок."
tags: [math-for-ml, linear-algebra, matrix-multiplication, einsum, attention, strassen, alphaevolve, qwen3, gpt-2]
categories: machine-learning
thumbnail: /assets/posts/math/02/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/math/02/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Математика современного машинного обучения</strong> · урок 2 из 21 · <a href="/teaching/math-for-machine-learning/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/math-for-ml-02-matrix-multiplication-and-einsum">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/math-for-machine-learning/blob/main/notebooks/colab/m02_matrix_multiplication.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/math-for-machine-learning">код на GitHub</a></p>

Посчитайте в уме 37 × 25 × 4.

Если вы пошли слева направо, то сейчас держите в голове число 925 и немного себя жалеете. А кто-то глянул сперва на правый конец, увидел, что 25 × 4 — это сто, сказал «3700» и ушёл заваривать чай.

Числа те же, стоят на тех же местах, и ответ одинаковый. Переехала только пара скобок: было (37 × 25) × 4, стало 37 × (25 × 4).

Языковая модель занята такими вычислениями целыми днями, только вместо чисел она перемножает большие таблицы. Qwen3-0.6B, модель, которой хватает домашнего компьютера, тратит около 600 миллионов умножений на каждый токен короткого текста. Хорошо бы узнать, в кого из этих двоих она пошла.

В мае 2025 года Google DeepMind [объявила](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/), что её агент AlphaEvolve умеет перемножать две таблицы чисел 4 × 4 за 48 умножений. Способу из учебника их нужно 64.

В 1969 году Фолькер Штрассен опубликовал схему, которой хватает 49, причём она работает и тогда, когда вместо чисел в таблицах стоят другие таблицы. Чтобы сберечь ещё одно умножение и не потерять это свойство, понадобилось 56 лет, если не считать экзотической арифметики, в которой 1 + 1 = 0.

Казалось бы, уже к выходным на новую схему должны были перейти все компьютеры. Мой не перешёл, и ваш, я уверена, тоже. Они по-прежнему умножают так, как написано в учебнике.

Этот урок о том, почему они правы и где спрятана настоящая экономия. В разделе 7 мы переставим одну пару скобок в произведении трёх таблиц, и для длинного текста тот же самый ответ придёт больше чем в сто раз быстрее. А потом выясним, кто мешает обычному трансформеру сделать то же.

Но сначала вы научитесь читать произведение матриц четырьмя способами, записывать его через `einsum`, как принято в современном коде, и узнавать, во что оно обойдётся, ещё до запуска. А в конце мы своими руками, одной строкой, проверим 48 умножений DeepMind.

**Что понадобится**: немного Python и скалярное произведение из [урока 1](https://modelsofmind.com/blog/2026/math-for-ml-01-dot-products/). Ноутбук Jupyter с кодом урока выполняется на обычном процессоре за несколько минут и скачивает две открытые модели, Qwen3-0.6B и GPT-2, вместе около 2 ГБ.

## Подготовка
{: id="setup"}

Маленький вспомогательный пакет `tfs` рисует графики курса и плашки с токенами и сам выясняет, где запущен ноутбук: в Kaggle, в Colab или у вас на компьютере. Всё, чему учит урок, написано прямо в ноутбуке.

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
import ast
import itertools
import json
import math
import time
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)  # we only read models, nothing is trained
SMOKE = env.smoke()  # a quick check runs the lesson on less data; you run it in full
```

## 1. Четыре способа прочесть произведение матриц
{: id="1-four-ways-to-read-a-matrix-product"}

*Матрица* — это таблица чисел. Вернёмся к фильмам из урока 1 и посадим перед ними трёх зрителей.

Каждому зрителю отведена строка таблицы $$\mathbf{V}$$: первое число говорит, насколько он любит комедию, второе — насколько он любит космос. Точно так же, по строкам, в таблицу $$\mathbf{F}$$ записаны четыре фильма:

$$\mathbf{V} = \begin{pmatrix} 3 & 1 \\ 1 & 2 \\ 0 & 1 \end{pmatrix}, \qquad \mathbf{F} = \begin{pmatrix} 1 & 1 \\ 1 & -1 \\ 2 & 0 \\ 0 & 3 \end{pmatrix}$$

Размер таблицы записывают как «строки × столбцы», поэтому у $$\mathbf{V}$$ он 3 × 2, а у $$\mathbf{F}$$ 4 × 2. Третий зритель к шуткам совершенно равнодушен, а в четвёртом фильме их и нет. Запомните этого зрителя, он понадобится нам в разделе 2.

Мы хотим знать, что каждый зритель подумает о каждом фильме. В произведении матриц строки первой таблицы встречаются со *столбцами* второй, а наши фильмы лежат в строках.

Поставим их стоймя, и каждая строка превратится в столбец. Такую операцию называют *транспонированием* и обозначают маленькой буквой T:

$$\mathbf{F}^\top = \begin{pmatrix} 1 & 1 & 2 & 0 \\ 1 & -1 & 0 & 3 \end{pmatrix}$$

Теперь произведение $$\mathbf{P} = \mathbf{V}\mathbf{F}^\top$$ — это таблица всех предсказаний. В клетке для зрителя $$v$$ и фильма $$f$$ стоит их скалярное произведение, сумма по двум вкусам $$t$$, к комедии и к космосу:

$$P_{vf} = \sum_{t} V_{vt}\, F_{ft}$$

Для первого зрителя и первого фильма выходит $$3 \cdot 1 + 1 \cdot 1 = 4$$, как и в уроке 1.

По размерам сразу видно, можно ли перемножить две таблицы. Запишите их рядом: (3 × 2)(2 × 4).

Два внутренних числа обязаны совпадать, потому что по ним идёт сумма, у нас — по двум вкусам. В ответе они исчезают, и остаются внешние: 3 зрителя × 4 фильма.

Размеры сообщают и цену. Каждый зритель встречается с каждым фильмом, и за каждый вкус мы платим одним умножением, всего $$3 \cdot 4 \cdot 2 = 24$$. Для двух таблиц 4 × 4 выходит $$4 \cdot 4 \cdot 4 = 64$$, те самые 64, которые сбивали Штрассен и AlphaEvolve.

В каком порядке делать умножения, решаете вы, и в каждом порядке видно то, что прячут остальные. Попробуйте все четыре:

<figure class="tfs-play tfs-readings" markdown="0">
<p class="tfs-play-title">Соберите произведение шаг за шагом</p>
<div class="tfs-modes" role="group" aria-label="Способы прочесть произведение"><button type="button" aria-pressed="true">по клеткам</button><button type="button" aria-pressed="false">по строкам</button><button type="button" aria-pressed="false">по столбцам</button><button type="button" aria-pressed="false">по листам</button></div>
<div class="tfs-readings-board">
<svg viewBox="0 0 320 206" role="img" aria-label="Слева таблица зрителей, сверху таблица фильмов, а в углу между ними шаг за шагом заполняется ответ"></svg>
<dl><div><dt>этот шаг</dt><dd class="sum" aria-live="polite"></dd></div><div class="hot"><dt>умножений сделано</dt><dd><span class="count">2</span> из 24</dd></div></dl>
</div>
<label><span>шаг <b class="step">1 из 12</b></span><input type="range" min="1" max="12" step="1" value="1" aria-label="Шаг умножения"></label>
<figcaption>Янтарным цветом нарисованы зрители, малиновым ответ, а бирюзовым фильмы, поставленные стоймя. Как ни читай, в конце выходит одна и та же таблица и одни и те же 24 умножения.</figcaption>
<script>
(function () {
  var root = document.currentScript.parentNode;
  var pick = function (name) { return root.querySelector(name); };
  var svg = pick("svg"), slider = pick("input"), buttons = root.querySelectorAll("button");
  var V = [[3, 1], [1, 2], [0, 1]], F = [[1, 1, 2, 0], [1, -1, 0, 3]], size = 38, gap = 4;
  var steps = [12, 3, 4, 3], cost = [2, 8, 6, 12], mode = 0;
  function sign(value) { return String(value).replace("-", "−"); }
  function list(values) { return "(" + values.map(sign).join(", ") + ")"; }
  function board(x, y, rows, columns, kind) {
    var cells = [];
    for (var i = 0; i < rows; i++) for (var j = 0; j < columns; j++) {
      var g = document.createElementNS(svg.namespaceURI, "g"), box = document.createElementNS(svg.namespaceURI, "rect"), text = document.createElementNS(svg.namespaceURI, "text");
      box.setAttribute("x", x + j * size); box.setAttribute("y", y + i * size); box.setAttribute("width", size - gap); box.setAttribute("height", size - gap); box.setAttribute("rx", 5);
      text.setAttribute("x", x + j * size + (size - gap) / 2); text.setAttribute("y", y + i * size + (size - gap) / 2 + 5); text.setAttribute("text-anchor", "middle");
      g.appendChild(box); g.appendChild(text); svg.appendChild(g);
      cells.push({ node: g, text: text, i: i, j: j, kind: kind });
    }
    return cells;
  }
  var films = board(88, 2, 2, 4, "films"), viewers = board(2, 90, 3, 2, "viewers"), answer = board(88, 90, 3, 4, "answer");
  ["комедия", "космос"].forEach(function (taste, t) {
    var text = document.createElementNS(svg.namespaceURI, "text");
    text.setAttribute("x", 246); text.setAttribute("y", 24 + t * size); text.setAttribute("class", "taste"); text.textContent = taste; svg.appendChild(text);
  });
  function paint(cells, value, hot) {
    cells.forEach(function (c) {
      var shown = value(c.i, c.j);
      c.text.textContent = shown === null ? "" : sign(shown);
      c.node.setAttribute("class", c.kind + (hot(c.i, c.j) ? " on" : "") + (shown === null ? " empty" : ""));
    });
  }
  function draw() {
    var s = slider.value - 1, row = mode === 0 ? Math.floor(s / 4) : s, column = mode === 0 ? s % 4 : s;
    var product = function (i, j) { return V[i][0] * F[0][j] + V[i][1] * F[1][j]; };
    var done = [function (i, j) { return i * 4 + j <= s; }, function (i) { return i <= s; }, function (i, j) { return j <= s; }, function () { return true; }][mode];
    var hot = [function (i, j) { return i === row && j === column; }, function (i) { return i === row; }, function (i, j) { return j === column; }, function () { return true; }][mode];
    paint(viewers, function (i, j) { return V[i][j]; }, function (i, j) { return mode === 2 || (mode === 3 ? s === 2 || j === s : i === row); });
    paint(films, function (i, j) { return F[i][j]; }, function (i, j) { return mode === 1 || (mode === 3 ? s === 2 || i === s : j === column); });
    paint(answer, function (i, j) { return !done(i, j) ? null : mode === 3 && s < 2 ? V[i][s] * F[s][j] : product(i, j); }, hot);
    var v = V.map(function (r) { return r[mode === 3 ? s % 2 : 0]; }), all = [0, 1, 2, 3], sum;
    if (mode === 0) sum = V[row][0] + " · " + sign(F[0][column]) + " + " + V[row][1] + " · " + (F[1][column] < 0 ? "(" + sign(F[1][column]) + ")" : F[1][column]) + " = " + sign(product(row, column));
    if (mode === 1) sum = V[row][0] + " · " + list(F[0]) + " + " + V[row][1] + " · " + list(F[1]) + " = " + list(all.map(function (j) { return product(row, j); }));
    if (mode === 2) sum = F[0][column] + " · " + list(v) + " + " + (F[1][column] < 0 ? "(" + sign(F[1][column]) + ")" : F[1][column]) + " · " + list(V.map(function (r) { return r[1]; })) + " = " + list([0, 1, 2].map(function (i) { return product(i, column); }));
    if (mode === 3) sum = s === 2 ? "сложили два листа, клетку с клеткой" : "столбец " + list(v) + " на строку " + list(F[s]);
    pick(".sum").textContent = sum;
    pick(".count").textContent = Math.min(24, (s + 1) * cost[mode]);
    pick(".step").textContent = (s + 1) + " из " + steps[mode];
  }
  buttons.forEach(function (button, k) {
    button.addEventListener("click", function () {
      mode = k; slider.max = steps[k]; slider.value = 1;
      buttons.forEach(function (other, n) { other.setAttribute("aria-pressed", String(n === k)); });
      draw();
    });
  });
  slider.addEventListener("input", draw);
  draw();
})();
</script>
</figure>

<noscript><img class="tfs-figure tfs-light" src="/assets/posts/math/02/ru/readings-light.png" width="760" alt="Одно и то же произведение, прочитанное четырьмя способами. По клеткам: строка первого зрителя (3, 1) встречается со столбцом первого фильма (1, 1) и даёт клетку 4. По строкам: 3 части строки комедии и 1 часть строки космоса дают первую строку ответа, (4, 2, 6, 3). По столбцам: 1 часть первого столбца зрителей и 1 часть второго дают первый столбец ответа, (4, 3, 1). По листам: столбец комедии, умноженный на строку комедии, даёт целую таблицу, столбец космоса на строку космоса даёт ещё одну, а в сумме получается ответ" loading="lazy"><img class="tfs-figure tfs-dark" src="/assets/posts/math/02/ru/readings-dark.png" width="760" alt="Одно и то же произведение, прочитанное четырьмя способами. По клеткам: строка первого зрителя (3, 1) встречается со столбцом первого фильма (1, 1) и даёт клетку 4. По строкам: 3 части строки комедии и 1 часть строки космоса дают первую строку ответа, (4, 2, 6, 3). По столбцам: 1 часть первого столбца зрителей и 1 часть второго дают первый столбец ответа, (4, 3, 1). По листам: столбец комедии, умноженный на строку комедии, даёт целую таблицу, столбец космоса на строку космоса даёт ещё одну, а в сумме получается ответ" loading="lazy"></noscript>

Если читать по клеткам, каждое число ответа — это скалярное произведение: один зритель, один фильм, один приговор. Так читают оценки внимания $$\mathbf{Q}\mathbf{K}^\top$$ из урока 1, где каждый запрос встречается с каждым ключом.

Если читать по строкам, каждая строка ответа оказывается коктейлем. В бутылках налиты строки второй таблицы, а рецепт записан в первой: первому зрителю три части комедии и одна часть космоса. Так читают то, что выдаёт внимание.

Новый вектор токена смешан из векторов тех токенов, на которые он смотрит, включая его самого, а веса внимания говорят, сколько какого налить.

Если читать по столбцам, каждый столбец ответа смешан из столбцов первой таблицы. Так работает слой, который умножает таблицу весов $$\mathbf{W}$$ на вектор $$\mathbf{x}$$: числа в $$\mathbf{x}$$ говорят, сколько взять от каждого столбца $$\mathbf{W}$$.

Если читать по листам, один столбец, умноженный на одну строку, даёт сразу целую таблицу, лист, а ответ складывается из таких листов. Здесь их два, один про комедию, другой про космос.

Сам по себе лист скучен: все его строки кратны одной и той же строке. О такой таблице говорят, что у неё *ранг 1*.

Сложите 8 или 16 скучных листов, и получится адаптер [LoRA](https://modelsofmind.com/glossary/lora/), который кладут поверх большой таблицы весов, чтобы научить модель чему-нибудь новому.

В коде на каждый способ уходит одна строка. Если я вас не дурачила, все четыре дадут одну и ту же таблицу.

```python
V = np.array([[3, 1], [1, 2], [0, 1]])
F = np.array([[1, 1], [1, -1], [2, 0], [0, 3]])
comedy, space = F.T

cells = np.array([[viewer @ film for film in F] for viewer in V])
rows = np.array([viewer[0] * comedy + viewer[1] * space for viewer in V])
columns = np.array([film[0] * V[:, 0] + film[1] * V[:, 1] for film in F]).T
sheets = [np.outer(V[:, t], F[:, t]) for t in range(2)]

print(V @ F.T)
for name, answer in [("cells", cells), ("rows", rows), ("columns", columns),
                     ("sheets", sum(sheets))]:
    print(f"by {name}:", "the same" if np.array_equal(answer, V @ F.T) else "different")
```

<pre class="tfs-printed" markdown="0"><code>[[ 4  2  6  3]
 [ 3 -1  2  6]
 [ 1 -1  0  3]]
by cells: the same
by rows: the same
by columns: the same
by sheets: the same</code></pre>

## 2. Во сколько умножений обходится один токен
{: id="2-how-many-multiplications-one-token-costs"}

Вернёмся к зрителю, который равнодушен к шуткам. Числа у него $$(0, 1)$$, и в ответе ему досталась строка космоса, переписанная без изменений.

Строка, где стоит одна 1 среди нулей, выбирает из таблицы единственную строку, а остальных не замечает. Её называют *one-hot*.

С выбора строк начинает любая языковая модель. [Токен](https://modelsofmind.com/glossary/token/) для неё — просто число, и из своей таблицы [эмбеддингов](https://modelsofmind.com/glossary/embedding/) она берёт строку с этим номером.

В формулах этот шаг записывают как умножение строк one-hot на таблицу. Сделаем честно всё, что велит формула, и посмотрим на счёт. Модель у нас Qwen3-0.6B, в её таблице 151 936 строк по 1024 числа.

```python
QWEN = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(QWEN)
qwen = AutoModelForCausalLM.from_pretrained(
    QWEN, dtype=torch.float32, attn_implementation="eager").eval()
E = qwen.model.embed_tokens.weight

text = ("On Tuesday the committee agreed to postpone the meeting, "
        "because on Monday nobody had read the report.")
ids = tok(text, return_tensors="pt")["input_ids"]
length = ids.shape[1]
one_hot = torch.zeros(length, len(E))
one_hot[torch.arange(length), ids[0]] = 1

print(f"one-hot rows {tuple(one_hot.shape)} times the table {tuple(E.shape)}")
print("the product equals the picked rows:", torch.equal(one_hot @ E, E[ids[0]]))
print(f"multiplications spent on it: {length * E.numel():,}")
```

<pre class="tfs-printed" markdown="0"><code>one-hot rows (19, 151936) times the table (151936, 1024)
the product equals the picked rows: True
multiplications spent on it: 2,956,066,816</code></pre>

Ответ верный, только на то, чтобы переписать 19 строк, ушло три миллиарда умножений. Почти все они были умножениями на ноль.

Так, разумеется, никто не работает. Программы просто копируют строки, а произведение остаётся в формулах, где оно ничего не стоит.

Запомните этот пример. Формула говорит, каким будет ответ, а дорогу к нему оставляет на ваше усмотрение.

Во всей остальной модели такого удобного обхода нет. Когда вектор из 1024 чисел проходит через таблицу из 2048 × 1024 весов, каждый вес участвует ровно в одном умножении. Поэтому, чтобы узнать цену токена, достаточно пересчитать веса.

В таблице ниже это сделано для одного слоя. Первые четыре строки относятся к вниманию: эти веса готовят запросы и ключи из урока 1 и значения, о которых речь пойдёт в разделе 4, а потом возвращают результат к прежним 1024 числам.

Следующие три относятся к [полносвязной](https://modelsofmind.com/glossary/feed-forward/) части слоя, которая обрабатывает каждый токен сам по себе. После последнего слоя модели таблица эмбеддингов нужна ещё раз. Модель скалярно умножает вектор на каждую из 151 936 строк этой таблицы, и так каждый токен словаря получает оценку.

```python
layer = qwen.model.layers[0]
rows = []
for name, weights in layer.named_parameters():
    if weights.dim() == 2:
        size = "{:,} × {:,}".format(*weights.shape)
        rows.append([name.split(".")[1], size, f"{weights.numel():,}"])
one_layer = sum(w.numel() for w in layer.parameters() if w.dim() == 2)
all_layers = len(qwen.model.layers) * one_layer
rows.append(["one layer", "", f"{one_layer:,}"])
rows.append([f"{len(qwen.model.layers)} layers", "", f"{all_layers:,}"])
rows.append(["scores of all tokens", "{:,} × {:,}".format(*E.shape), f"{E.numel():,}"])
rows.append(["one token", "", f"{all_layers + E.numel():,}"])
table(pd.DataFrame(rows, columns=["table", "size", "multiplications"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">table</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">size</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">multiplications</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">q_proj</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2,048 × 1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2,097,152</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">k_proj</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1,024 × 1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1,048,576</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">v_proj</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1,024 × 1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1,048,576</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">o_proj</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1,024 × 2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2,097,152</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gate_proj</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3,072 × 1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3,145,728</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">up_proj</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3,072 × 1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3,145,728</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">down_proj</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1,024 × 3,072</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3,145,728</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one layer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">15,728,640</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">28 layers</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">440,401,920</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scores of all tokens</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">151,936 × 1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">155,582,464</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one token</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">595,984,384</td></tr></tbody></table></div>

Выходит, 0.6B в названии модели — это ещё и ценник: 0,6 миллиарда весов и 0,6 миллиарда умножений на каждый токен. (За то, чтобы оглядываться на уже прочитанный текст, плата отдельная, и чем длиннее текст, тем она больше. Этот счёт придёт в разделе 7.)

А теперь представьте такой ценник на Kimi K2 из урока 1, в которой триллион параметров. Её авторы тоже его представили и устроили модель так, что каждый токен проходит лишь через [32 миллиарда](https://arxiv.org/abs/2507.20534) параметров.

## 3. Почему матрицы умножают строкой на столбец
{: id="3-a-matrix-product-is-one-map-after-another"}

Правило и правда странное. Скорее всего, вам велели его просто запомнить. Причина у него, однако, есть, и она умещается на одном рисунке.

Посмотрите на таблицу как на *отображение*, то есть правило, которое переносит каждую точку плоскости на новое место. Вот два отображения:

$$\mathbf{R} = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}, \qquad \mathbf{S} = \begin{pmatrix} 2 & 0 \\ 0 & 1 \end{pmatrix}$$

$$\mathbf{R}$$ поворачивает плоскость на 90° влево, а $$\mathbf{S}$$ растягивает всё в ширину вдвое. Это видно по столбцам. Стрелка первой оси записывается как $$(1, 0)$$. Умножьте на неё таблицу, и вы возьмёте одну часть первого столбца и ничего от второго. Значит, первая стрелка превращается в первый столбец таблицы, а вторая, $$(0, 1)$$, во второй.

Допустим, сначала мы растягиваем, а потом поворачиваем. Точка $$\mathbf{x}$$ переходит в $$\mathbf{S}\mathbf{x}$$, а оттуда в $$\mathbf{R}(\mathbf{S}\mathbf{x})$$. Хочется иметь одну таблицу, которая делает оба шага сразу. Это и есть произведение $$\mathbf{R}\mathbf{S}$$. Если читать его по столбцам, в нём записано, что $$\mathbf{R}$$ делает со столбцами $$\mathbf{S}$$:

$$\mathbf{R}\mathbf{S} = \begin{pmatrix} 0 & -1 \\ 2 & 0 \end{pmatrix}, \qquad \mathbf{S}\mathbf{R} = \begin{pmatrix} 0 & -2 \\ 1 & 0 \end{pmatrix}$$

Рецепт со строками и столбцами придумали именно для этого. Когда Артур Кэли в 1858 году закладывал алгебру матриц, произведение означало у него две подстановки, выполненные одна за другой<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Cayley, A. (1858). A memoir on the theory of matrices. Philosophical Transactions of the Royal Society of London, 148, 17–37.">1</a>]</sup>.

Два произведения получились разными, и маленький домик показывает почему. Растяните его и потом поверните, и выйдет широкий приземистый дом, лежащий на боку. Если же сначала повернуть, растяжение потянет дом вдоль его собственной высоты, и на боку окажется лежать башня.

<img class="tfs-figure tfs-light" src="/assets/posts/math/02/ru/maps-light.png" width="760" alt="Домик проходит через одни и те же два отображения в разном порядке. В верхнем ряду его сначала растягивают вдвое в ширину, потом поворачивают на 90 градусов влево, и получается широкий приземистый дом, лежащий на боку, 1,5 в ширину и 2 в высоту. В нижнем ряду его сначала поворачивают, потом растягивают, и получается башня, лежащая на боку, 3 в ширину и 1 в высоту. Вместе с домиком путешествуют две стрелки осей, янтарная и бирюзовая, и по тому, где оказались их концы, читаются столбцы произведения" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/02/ru/maps-dark.png" width="760" alt="Домик проходит через одни и те же два отображения в разном порядке. В верхнем ряду его сначала растягивают вдвое в ширину, потом поворачивают на 90 градусов влево, и получается широкий приземистый дом, лежащий на боку, 1,5 в ширину и 2 в высоту. В нижнем ряду его сначала поворачивают, потом растягивают, и получается башня, лежащая на боку, 3 в ширину и 1 в высоту. Вместе с домиком путешествуют две стрелки осей, янтарная и бирюзовая, и по тому, где оказались их концы, читаются столбцы произведения" loading="lazy">

Так что поменять таблицы местами нельзя, как нельзя сначала отправить письмо, а потом его написать.

Другое дело скобки. В $$\mathbf{A}\mathbf{B}\mathbf{C}$$ можно начать с первых двух таблиц или с последних двух, ведь три отображения всё равно выполняются в одном и том же порядке.

Математики называют это *ассоциативностью*, школьный учебник — сочетательным законом. Им-то и воспользовался наш любитель чая, когда считал 37 × 25 × 4.

Одно предостережение тем, кто переходит от статей к коду: там всё часто стоит наоборот. В формуле вроде $$\mathbf{W}\mathbf{x}$$ вектор токена — столбец, и отображение стоит слева от него. В $$\mathbf{Q}\mathbf{K}^\top$$ и в коде токен — строка, а отображения стоят справа, в том порядке, в каком они выполняются. Одну запись переводит в другую равенство $$(\mathbf{W}\mathbf{x})^\top = \mathbf{x}^\top \mathbf{W}^\top$$: транспонирование превращает столбцы в строки, поэтому множители меняются местами.

Библиотеки тоже не договорились, в каком виде хранить таблицы. PyTorch хранит их как в статьях, выход × вход, поэтому `q_proj` в прошлом разделе была размером 2048 × 1024.

GPT-2 хранит их транспонированными, вход × выход, и потому её таблицы можно читать слева направо. Этим мы сейчас и займёмся.

## 4. Голова GPT-2, которая превращает понедельник во вторник
{: id="4-a-head-of-gpt-2-that-turns-monday-into-tuesday"}

Раз несколько отображений подряд складываются в одно, то и кусок языковой модели можно собрать в одну таблицу и читать её как расписание поездов. Возьмём для этого одну голову [внимания](https://modelsofmind.com/glossary/self-attention/).

У головы две обязанности. С помощью запросов и ключей из урока 1 она решает, на какой токен смотреть.

Что оттуда принести, решают ещё две таблицы: $$\mathbf{W}_V$$ сжимает 768 чисел токена до 64, их называют *значениями*, а $$\mathbf{W}_O$$ разворачивает их обратно в 768. Допустим, голова смотрит на <code markdown="0">&nbsp;Monday</code>, понедельник. С чем она вернётся?

Чтобы получить ответ словами, впустим в цепочку с одного конца семь дней недели, а на другом конце соберём голоса за каждый из семи дней:

$$\underset{7 \times 7}{\mathbf{N}} = \underset{7 \times 768}{\mathbf{X}} \;\; \underset{768 \times 64}{\mathbf{W}_V} \;\; \underset{64 \times 768}{\mathbf{W}_O} \;\; \underset{768 \times 7}{\mathbf{D}^\top}$$

Здесь $$\mathbf{X}$$ — то, что делает из дней недели полносвязная часть первого слоя GPT-2. $$\mathbf{D}$$ — семь строк той таблицы, по которой каждый токен получает оценку. По ним и видно, за какой день голосует голова.

Число в строке <code markdown="0">&nbsp;Monday</code> и столбце <code markdown="0">&nbsp;Tuesday</code> показывает, как сильно голова подталкивает модель к ответу <code markdown="0">&nbsp;Tuesday</code>, вторник, когда смотрит на <code markdown="0">&nbsp;Monday</code>.

<img class="tfs-figure tfs-light" src="/assets/posts/math/02/ru/chain-light.png" width="760" alt="Четыре таблицы, которые ведут от дня недели к дню недели. Масштаб не соблюдён. В X семь дней недели по 768 чисел. Таблица значений сжимает 768 чисел до 64, выходная таблица разворачивает 64 обратно в 768, а последняя сравнивает результат с семью днями недели. Стороны, которые встречаются, одинаковой длины: 768, 64 и 768. Остаётся таблица 7 на 7, от дня, на который смотрит голова, к дню, за который она голосует" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/02/ru/chain-dark.png" width="760" alt="Четыре таблицы, которые ведут от дня недели к дню недели. Масштаб не соблюдён. В X семь дней недели по 768 чисел. Таблица значений сжимает 768 чисел до 64, выходная таблица разворачивает 64 обратно в 768, а последняя сравнивает результат с семью днями недели. Стороны, которые встречаются, одинаковой длины: 768, 64 и 768. Остаётся таблица 7 на 7, от дня, на который смотрит голова, к дню, за который она голосует" loading="lazy">

И здесь важно, с какого конца начать. Начните с $$\mathbf{W}_V\mathbf{W}_O$$, и придётся заплатить почти 38 миллионов умножений за таблицу 768 × 768, причём за каждую голову.

Начните с семи дней, и вся цепочка обойдётся примерно в 0,7 миллиона. Код ниже начинает с дней.

Три вещи мы опускаем: внимание первого слоя, собственный вектор слова, который модель прибавляет к результату, и все изменения масштаба после первого слоя. Поэтому числа в таблице измеряются сотнями, и сравнивать их можно только друг с другом.

Всего у GPT-2 насчитывается 144 головы, и ни одна не носит бейджа с именем. Поэтому допросим все до единой о днях недели, месяцах и числах и посчитаем, как часто самое большое число в строке стоит под следующим по порядку словом.

```python
gpt_tok = AutoTokenizer.from_pretrained("gpt2")
gpt = AutoModelForCausalLM.from_pretrained("gpt2").eval()
blocks, vocabulary = gpt.transformer.h, gpt.transformer.wte.weight

DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
MONTHS = ("January February March April May June July August September "
          "October November December").split()
WORDS = "one two three four five six seven eight nine ten".split()
DIGITS = [str(n) for n in range(1, 11)]


def token_ids(words):
    return torch.tensor([gpt_tok.encode(" " + word)[0] for word in words])


def head_table(layer, head, words):
    D = vocabulary[token_ids(words)]
    X = blocks[0].mlp(blocks[0].ln_2(D))  # what the first block makes of each word
    part = slice(64 * head, 64 * (head + 1))
    W_V = blocks[layer].attn.c_attn.weight[:, 2 * 768:][:, part]  # stored as Q, K, V
    W_O = blocks[layer].attn.c_proj.weight[part]
    return X @ W_V @ W_O @ D.T


def next_ones(scores, circle):  # how many rows have their largest number at the next item
    best = scores.argmax(dim=1).tolist()
    steps = len(scores) if circle else len(scores) - 1  # after ten the list ends
    return sum(best[i] == (i + 1) % len(scores) for i in range(steps))


rows = []
for layer in range(12):
    for head in range(12):
        days = next_ones(head_table(layer, head, DAYS), circle=True)
        months = next_ones(head_table(layer, head, MONTHS), circle=True)
        words = next_ones(head_table(layer, head, WORDS), circle=False)
        digits = next_ones(head_table(layer, head, DIGITS), circle=False)
        rows.append([layer + 1, head + 1, days, months, words, digits,
                     days + months + words + digits])
heads = pd.DataFrame(rows, columns=["layer", "head", "days, of 7", "months, of 12",
                                    "words, of 9", "digits, of 9", "all, of 37"])
table(heads.sort_values("all, of 37", ascending=False).head(4))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">layer</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">head</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">days, of 7</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">months, of 12</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">words, of 9</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">digits, of 9</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">all, of 37</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td></tr></tbody></table></div>

```python
best = heads["all, of 37"].idxmax()
week = head_table(best // 12, best % 12, DAYS) / 100
fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4.2), width_ratios=[1, 1.15])
fig.suptitle("Which heads of GPT-2 know what comes next", x=0.02, ha="left")
left.scatter(heads["layer"], heads["all, of 37"], s=26, color=COLORS["att"], alpha=0.5,
             lw=0)
left.scatter([best // 12 + 1], [heads["all, of 37"].max()], s=46, color=COLORS["dec"])
left.set_xticks(range(1, 13))
left.set_xlabel("layer")
left.set_title("correct answers of each head, of 37")
right.imshow(week, cmap="YlOrBr", vmin=0)
for i in range(7):
    for j in range(7):
        label = f"{week[i, j]:.0f}".replace("-0", "0").replace("-", "−")
        right.text(j, i, label, ha="center", va="center",
                   color="white" if week[i, j] > 9 else "#33353B")
right.set_xticks(range(7), [day[:3] for day in DAYS])
right.set_yticks(range(7), [day[:3] for day in DAYS])
right.grid(False)
right.set_xlabel("the day it pushes")
right.set_ylabel("the day the head looks at")
right.set_title(f"layer {best // 12 + 1}, head {best % 12 + 1}, in hundreds")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/math/02/ru/output-01.png" alt="Какие головы GPT-2 знают, что идёт следом. Слева точки показывают, сколько верных ответов из 37 дала каждая голова, по слоям, и одна голова слоя 10 стоит намного выше всех. Справа таблица этой головы для семи дней недели, и самые тёмные клетки в ней сдвинуты на шаг вправо от диагонали" loading="lazy">

Одна голова оставила всех далеко позади. Справа её таблица, и самые тёмные клетки в ней сдвинуты на шаг вправо от диагонали: понедельник голосует за вторник, вторник — за среду.

В строке воскресенья самая тёмная клетка стоит под понедельником, так что голове известно и то, что неделя начинается заново. (Число 12 в первой строке означает 1200: так сильно <code markdown="0">&nbsp;Monday</code> подталкивает модель к <code markdown="0">&nbsp;Tuesday</code> в нашем упрощённом подсчёте.)

Голова 2 слоя 10 даёт 34 верных ответа из 37. Календарю GPT-2 никто нарочно не учил. Она училась угадывать следующее слово и где-то по дороге отрастила деталь, которая отсчитывает один шаг вперёд.

Нашли мы эту деталь, не показав модели ни одного предложения. Исследователи, которые описали такие головы, назвали их *successor heads* (successor значит «следующий по порядку») и обнаружили их в GPT-2, Pythia и Llama 2<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Gould, R., Ong, E., Ogden, G., &amp; Conmy, A. (2023). Successor heads: recurring, interpretable attention heads in the wild. arXiv:2312.09230.">2</a>]</sup>.

Тут очень хочется объявить, что мы нашли место, где GPT-2 хранит календарь. Я лучше сперва проверю. Таблица показывает, что говорит голова, а прислушивается ли к ней остальная модель — вопрос отдельный.

Поэтому дадим GPT-2 начало «Monday, Tuesday, Wednesday,» и ещё шесть таких же, начатых с других дней недели, отключим голову и сравним оценку правильного дня со средней оценкой шести остальных.

```python
starts = [f"{DAYS[i]}, {DAYS[(i + 1) % 7]}, {DAYS[(i + 2) % 7]}," for i in range(7)]
prompts = gpt_tok(starts, return_tensors="pt")
right_day = torch.tensor([(i + 3) % 7 for i in range(7)])


def without_head(module, inputs):
    kept = inputs[0].clone()
    kept[..., 64 * (best % 12) : 64 * (best % 12 + 1)] = 0
    return (kept,)


def lead():
    scores = gpt(**prompts).logits[:, -1][:, token_ids(DAYS)]
    right = scores[torch.arange(7), right_day]
    others = (scores.sum(dim=1) - right) / 6
    return (right - others).mean().item(), (scores.argmax(dim=1) == right_day).sum().item()


print("all heads:        lead {:.2f}, correct days {} of 7".format(*lead()))
hook = blocks[best // 12].attn.c_proj.register_forward_pre_hook(without_head)
print("without this one: lead {:.2f}, correct days {} of 7".format(*lead()))
hook.remove()
```

<pre class="tfs-printed" markdown="0"><code>all heads:        lead 4.28, correct days 7 of 7
without this one: lead 3.39, correct days 7 of 7</code></pre>

Без этой головы отрыв правильного дня сокращается на одну пятую, но GPT-2 все семь раз по-прежнему ставит его выше шести остальных. Значит, голова помогает, а модель проживёт неделю и без неё. Хорошо, что мы ничего не объявили.

## 5. Как устроен einsum
{: id="5-how-einsum-works"}

До сих пор у наших таблиц было две стороны, строки и столбцы. У запросов одного слоя их четыре: одна для текстов, другая для голов, третья для токенов и четвёртая для чисел внутри головы.

Таблицу с любым числом сторон называют *тензором*, и правило «строка на столбец» перед ней пасует: никто не скажет, какая из четырёх сторон тут строка. Сторонам нужны имена.

Как их называть, придумали в физике. В 1916 году Эйнштейн излагал общую теорию относительности, и его формулы заросли знаками суммы.

Он заметил, что индекс под таким знаком всегда встречается в выражении дважды, как $$t$$ в нашей сумме $$\sum_t V_{vt} F_{ft}$$, а значит, знак можно выбросить и ничего не потерять<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Einstein, A. (1916). Die Grundlage der allgemeinen Relativitätstheorie. Annalen der Physik, 354(7), 769–822.">3</a>]</sup>. Позже он [в шутку похвастался другу](https://mathworld.wolfram.com/EinsteinSummation.html), что это его великое открытие в математике.

В 2011 году открытие добралось до [NumPy](https://numpy.org/doc/stable/release/1.6.0-notes.html) под именем `einsum`, сокращённо от Einstein summation, «суммирование по Эйнштейну». Каждой стороне каждой таблицы вы даёте букву:

<img class="tfs-figure tfs-light" src="/assets/posts/math/02/ru/einsum-light.png" width="760" alt="Как читать запись vt,ft-&gt;vf. До запятой стоят стороны первой таблицы: v идёт вниз по трём зрителям, t идёт поперёк по двум вкусам. После запятой стоят стороны второй таблицы: f по четырём фильмам и t по двум вкусам. После стрелки стоят стороны ответа, v и f. Буквы t там нет, поэтому по ней идёт суммирование. Ниже та же запись в виде трёх циклов на Python" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/02/ru/einsum-dark.png" width="760" alt="Как читать запись vt,ft-&gt;vf. До запятой стоят стороны первой таблицы: v идёт вниз по трём зрителям, t идёт поперёк по двум вкусам. После запятой стоят стороны второй таблицы: f по четырём фильмам и t по двум вкусам. После стрелки стоят стороны ответа, v и f. Буквы t там нет, поэтому по ней идёт суммирование. Ниже та же запись в виде трёх циклов на Python" loading="lazy">

Каждая буква означает цикл. Буквы после стрелки дают стороны ответа.

Если буквы после стрелки нет, по ней суммируют. Этими тремя фразами описан весь язык, и работающий `einsum` укладывается в двадцать строк.

```python
def my_einsum(formula, *tables):
    inputs, output = formula.split("->")
    inputs = inputs.split(",")
    size = {}
    for letters, one in zip(inputs, tables):
        for letter, n in zip(letters, one.shape):
            size[letter] = n

    answer = np.zeros([size[letter] for letter in output])
    for step in itertools.product(*[range(n) for n in size.values()]):
        at = dict(zip(size, step))  # the current value of every letter
        product = 1
        for letters, one in zip(inputs, tables):
            product *= one[tuple(at[letter] for letter in letters)]
        answer[tuple(at[letter] for letter in output)] += product
    return answer


rows = []
for formula, tables, meaning in [
    ("vt,ft->vf", [V, F], "all predictions"),
    ("vt,ft->vft", [V, F], "the sheets of section 1, before they are added"),
    ("vt->tv", [V], "the table transposed"),
    ("vt,vt->v", [V, V], "squared length of every viewer"),
    ("vt,ft->", [V, F], "the sum of all predictions"),
]:
    mine = my_einsum(formula, *tables)
    assert np.array_equal(mine, np.einsum(formula, *tables))
    rows.append([formula, meaning, " × ".join(map(str, mine.shape)) or "one number"])
table(pd.DataFrame(rows, columns=["formula", "what it computes", "size of the answer"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">formula</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">what it computes</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">size of the answer</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vt,ft-&gt;vf</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all predictions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3 × 4</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vt,ft-&gt;vft</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the sheets of section 1, before they are added</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3 × 4 × 2</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vt-&gt;tv</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the table transposed</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2 × 3</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vt,vt-&gt;v</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">squared length of every viewer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vt,ft-&gt;</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the sum of all predictions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one number</td></tr></tbody></table></div>

В первой формуле фильмы как лежали строками, так и лежат, и ставить их стоймя никому не нужно. Einsum узнаёт стороны, которые встречаются, по буквам, и ему всё равно, на каком месте они стоят.

Вторая формула показывает, что делает стрелка. Оставьте после неё букву `t`, и вы получите два листа из раздела 1, положенные рядом. Уберите букву, и листы сложатся в одну таблицу.

Без einsum код внимания пестрит вызовами вроде `transpose(1, 2)`. Какие стороны шли под номерами 1 и 2, помнит автор, а через месяц не помнит никто. В einsum буквы стоят прямо в записи, и помнить ничего не надо.

## 6. Внимание Qwen3, записанное через einsum
{: id="6-attention-in-qwen3-written-with-einsum"}

Теперь настоящая модель. Возьмём первый слой Qwen3-0.6B и перепишем его внимание так, чтобы каждое произведение стало одной записью einsum.

В слое 16 голов, и живут они парами. Запросы у каждой головы свои, а ключи и значения на двоих общие, как кухня в коммуналке. Это [внимание с группами запросов](https://modelsofmind.com/glossary/grouped-query-attention/), и оно бережёт память, когда модель пишет длинные тексты<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Ainslie, J., Lee-Thorp, J., de Jong, M., et al. (2023). GQA: training generalized multi-query transformer models from multi-head checkpoints. arXiv:2305.13245.">4</a>]</sup>.

Нам нужны шесть букв: `g` для 8 пар, `h` для 2 голов в паре, `q` для токена, который смотрит, `k` для токена, на который он смотрит, `c` для 128 чисел внутри головы и `d` для 1024 чисел токена.

<img class="tfs-figure tfs-light" src="/assets/posts/math/02/ru/attention-light.png" width="760" alt="Внимание одной пары голов в Qwen3-0.6B. Слева направо: две таблицы запросов, по одной на голову, встречаются с одной общей таблицей ключей. У каждой головы выходит свой треугольник весов внимания для токенов On Tuesday the committee agreed to: первая голова распределяет внимание по всем, вторая смотрит почти только на сам токен. Оба треугольника смешивают строки одной общей таблицы значений. Под каждым шагом стоит его запись einsum" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/02/ru/attention-dark.png" width="760" alt="Внимание одной пары голов в Qwen3-0.6B. Слева направо: две таблицы запросов, по одной на голову, встречаются с одной общей таблицей ключей. У каждой головы выходит свой треугольник весов внимания для токенов On Tuesday the committee agreed to: первая голова распределяет внимание по всем, вторая смотрит почти только на сам токен. Оба треугольника смешивают строки одной общей таблицы значений. Под каждым шагом стоит его запись einsum" loading="lazy">

Прочтём первую запись вслух, `ghcd,qd->ghqc`. Для каждой пары `g`, головы `h` и токена `q` она умножает 1024 числа токена на веса и суммирует по `d`. Остаются 128 чисел `c`, это и есть запрос.

Задержимся на записи для оценок, `ghqc,gkc->ghqk`. У запросов есть буква `h`, а у ключей её нет. В этой пропавшей букве и состоит внимание с группами запросов: обе головы пары встречаются с одним и тем же ключом, а в следующей записи и с одним и тем же значением.

Код библиотеки перед умножением делает копию ключей для второй головы. В einsum вы просто не пишете букву.

Остальные шаги остались обычным кодом, потому что никакие две таблицы в них не встречаются. Запросы и ключи проходят нормализацию, её мы одалживаем у библиотеки, а [RoPE](https://modelsofmind.com/glossary/rope/) поворачивает их на угол, который зависит от места токена в тексте.

Оценки делят на $$\sqrt{c}$$. Оценки более поздних токенов прячут, чтобы ни один токен не подсматривал слова, которые ещё не написаны. Потом [softmax](https://modelsofmind.com/glossary/softmax/) превращает каждую строку оценок в доли.

```python
G, H, C = 8, 2, 128  # pairs of heads, heads in a pair, numbers in a head


def turn(x, cos, sin):  # RoPE
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-right, left], dim=-1) * sin


def attention(x, layer, rope, steps=None):
    W_Q = layer.q_proj.weight.view(G, H, C, -1)
    W_K = layer.k_proj.weight.view(G, C, -1)
    W_V = layer.v_proj.weight.view(G, C, -1)
    W_O = layer.o_proj.weight.view(-1, G, H, C)

    queries = layer.q_norm(torch.einsum("ghcd,qd->ghqc", W_Q, x))
    keys = layer.k_norm(torch.einsum("gcd,kd->gkc", W_K, x))
    values = torch.einsum("gcd,kd->gkc", W_V, x)
    cos, sin = rope[0][0], rope[1][0]
    queries, keys = turn(queries, cos, sin), turn(keys, cos, sin)

    scores = torch.einsum("ghqc,gkc->ghqk", queries, keys) / math.sqrt(C)
    ahead = torch.ones(len(x), len(x), dtype=torch.bool).triu(1)
    weights = scores.masked_fill(ahead, -math.inf).softmax(dim=-1)

    mixed = torch.einsum("ghqk,gkc->ghqc", weights, values)
    answer = torch.einsum("ghqc,dghc->qd", mixed, W_O)
    if steps is not None:
        steps += [("queries", queries), ("keys", keys), ("values", values),
                  ("weights", weights), ("mixed values", mixed), ("answer", answer)]
    return answer


caught = {}


def keep(module, args, kwargs, output):
    caught["x"], caught["answer"] = kwargs["hidden_states"][0], output[0][0]


hook = qwen.model.layers[0].self_attn.register_forward_hook(keep, with_kwargs=True)
library = qwen(ids).logits[0]
hook.remove()

rope = qwen.model.rotary_emb(caught["x"], torch.arange(length)[None])
steps = []
mine = attention(caught["x"], qwen.model.layers[0].self_attn, rope, steps)
error = (mine - caught["answer"]).abs().max() / caught["answer"].abs().max()
print(f"largest difference from the library: {error:.0e} of the largest number")

letters = ["ghqc", "gkc", "gkc", "ghqk", "ghqc", "qd"]
table(pd.DataFrame([[name, " ".join(sides), " × ".join(f"{n:,}" for n in value.shape)]
                    for (name, value), sides in zip(steps, letters)],
                   columns=["table", "letters", "size"]))
```

<pre class="tfs-printed" markdown="0"><code>largest difference from the library: 1e-06 of the largest number</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">table</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">letters</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">size</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">queries</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">g h q c</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 × 2 × 19 × 128</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">keys</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">g k c</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 × 19 × 128</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">values</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">g k c</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 × 19 × 128</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">weights</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">g h q k</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 × 2 × 19 × 19</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">mixed values</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">g h q c</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 × 2 × 19 × 128</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">answer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">q d</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">19 × 1,024</td></tr></tbody></table></div>

Два ответа совпадают до шестого знака, остальное — округление. Но это был один слой и одно предложение. Теперь вынем внимание из всех 28 слоёв, поставим на его место наше, и пусть модель пишет.

```python
prompt = tok("The day before yesterday was Monday, so tomorrow is", return_tensors="pt")


def write(tokens=12):
    out = qwen.generate(**prompt, max_new_tokens=tokens, do_sample=False, use_cache=False,
                        pad_token_id=0)
    return tok.decode(out[0])


def our_forward(hidden_states, position_embeddings, layer, **unused):
    return attention(hidden_states[0], layer, position_embeddings)[None], None


before = write()
for block in qwen.model.layers:
    layer = block.self_attn
    layer.forward = lambda layer=layer, **inputs: our_forward(layer=layer, **inputs)
ours = qwen(ids).logits[0]
print("the same most likely token at every place:",
      torch.equal(ours.argmax(dim=1), library.argmax(dim=1)))
print("the same text:", write() == before)
print(before)
```

<pre class="tfs-printed" markdown="0"><code>the same most likely token at every place: True
the same text: True
The day before yesterday was Monday, so tomorrow is...? Let&#x27;s see, if the day before yesterday was</code></pre>

Текст совпал до последнего знака. Модели досталась загадка: «Позавчера был понедельник, значит, завтра…». Правильный ответ, кстати, четверг. Она ещё только собиралась с мыслями, когда двенадцать отпущенных ей токенов кончились.

## 7. Порядок скобок и цена внимания
{: id="7-the-order-of-brackets-and-the-price-of-attention"}

Вернёмся к тому, кто ушёл заваривать чай.

Einsum показывает цену произведения ещё до запуска. Каждая буква означает цикл, поэтому перемножьте размеры всех букв в записи. Для `vt,ft->vf` выходит $$3 \cdot 2 \cdot 4 = 24$$, то же число, что в разделе 1.

Когда таблиц три, появляется выбор. Возьмём столбец $$\mathbf{u}$$ из 1000 чисел, строку $$\mathbf{v}$$ из 1000 и ещё один столбец $$\mathbf{w}$$ из 1000. Если идти слева направо, $$(\mathbf{u}\mathbf{v})\mathbf{w}$$ строит таблицу из миллиона чисел, а потом умножает её на $$\mathbf{w}$$, всего два миллиона умножений.

Если начать с другого конца, $$\mathbf{v}\mathbf{w}$$ — это скалярное произведение, одно-единственное число, и всё $$\mathbf{u}(\mathbf{v}\mathbf{w})$$ готово через две тысячи умножений. Ответ тот же. Кто идёт слева направо, строит таблицу из миллиона чисел только для того, чтобы её выбросить.

Значит, искать надо порядок, при котором большая таблица вообще не появится. Обычный `@` в Python искать за вас не станет, он идёт слева направо. А `torch.einsum` с тремя таблицами поищет, если установлен пакет `opt_einsum`, и NumPy тоже, если добавить `optimize=True`.

На этом выборе держится LoRA. Большую таблицу весов она оставляет как есть и обучает к ней маленькую поправку $$\mathbf{B}\mathbf{A}$$. Возьмём модель, у которой в токене 4096 чисел, и поправку из 16 скучных листов, знакомых нам по разделу 1. Ранг такой поправки равен 16. Из столбцов этих листов составлена $$\mathbf{B}$$, 4096 × 16, а из строк — $$\mathbf{A}$$, 16 × 4096.

Если считать поправку как $$\mathbf{B}(\mathbf{A}\mathbf{x})$$, она стоит $$2 \cdot 16 \cdot 4096 = 131\,072$$ умножения на токен. Если же сначала построить таблицу $$\mathbf{B}\mathbf{A}$$, каждый токен встретится со всеми её $$4096^2$$ числами, а их почти 17 миллионов, в 128 раз больше.

Теперь внимание. Для текста из $$n$$ токенов и головы, в которой $$c$$ чисел, возьмём запросы $$\mathbf{Q}$$, ключи $$\mathbf{K}$$ и значения $$\mathbf{V}$$, три таблицы размером $$n \times c$$. Их произведение $$\mathbf{Q}\mathbf{K}^\top\mathbf{V}$$ можно вычислить двумя способами, и в каждом таблицы перемножаются дважды:

$$\begin{aligned} (\mathbf{Q}\mathbf{K}^\top)\,\mathbf{V} &: \quad 2\,n^2 c \text{ умножений} \\ \mathbf{Q}\,(\mathbf{K}^\top\mathbf{V}) &: \quad 2\,n\,c^2 \text{ умножений} \end{aligned}$$

Первый способ по дороге строит таблицу $$n \times n$$, второй — таблицу $$c \times c$$. Текст может быть каким угодно длинным, а $$c$$ в нашей модели равно 128 и останется 128. Для текста длиннее $$c$$ токенов второй способ дешевле, в $$n/c$$ раз.

<figure class="tfs-play tfs-film" markdown="0">
<video class="tfs-light" src="/assets/posts/math/02/brackets-film-ru-light.mp4" poster="/assets/posts/math/02/brackets-film-ru-light.webp" width="760" height="560" controls muted loop playsinline preload="none" aria-label="Два способа перемножить одни и те же три таблицы, оба работают с одной скоростью. Верхний начинает с запросов и ключей, и ему сначала приходится заполнить большую квадратную таблицу. Нижний начинает с ключей и значений, заполняет маленькую и заканчивает в 4 раза раньше. Когда текст становится вдвое длиннее, большая таблица вырастает в 4 раза, маленькая остаётся прежней, а разница доходит до 8 раз. Для softmax нужна большая таблица, и обычному трансформеру остаётся длинный путь"></video>
<video class="tfs-dark" src="/assets/posts/math/02/brackets-film-ru-dark.mp4" poster="/assets/posts/math/02/brackets-film-ru-dark.webp" width="760" height="560" controls muted loop playsinline preload="none" aria-label="Тот же ролик в цветах тёмной темы"></video>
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

<noscript><img class="tfs-figure tfs-light" src="/assets/posts/math/02/ru/brackets-light.png" width="760" alt="Одно произведение запросов, ключей и значений, вычисленное в двух порядках. Всё нарисовано в одном масштабе. В первом порядке высокая таблица запросов умножается на широкую таблицу ключей, получается большой квадрат n на n, и он встречается со значениями. Во втором порядке ключи умножаются на значения, получается маленький квадрат c на c, и с ним встречаются запросы. Ответы одинаковы, первый путь стоит 2 n² c умножений, второй 2 n c²" loading="lazy"><img class="tfs-figure tfs-dark" src="/assets/posts/math/02/ru/brackets-dark.png" width="760" alt="Одно произведение запросов, ключей и значений, вычисленное в двух порядках. Всё нарисовано в одном масштабе. В первом порядке высокая таблица запросов умножается на широкую таблицу ключей, получается большой квадрат n на n, и он встречается со значениями. Во втором порядке ключи умножаются на значения, получается маленький квадрат c на c, и с ним встречаются запросы. Ответы одинаковы, первый путь стоит 2 n² c умножений, второй 2 n c²" loading="lazy"></noscript>

```python
def fastest(function, *tables, seconds=1):  # the best of all runs that fit into a second
    results = []
    while len(results) < 3 or sum(results) < seconds:
        start = time.perf_counter()
        answer = function(*tables)
        results.append(time.perf_counter() - start)
    return min(results), answer


rows = []
for n in [512, 1024] if SMOKE else [1024, 4096, 16384]:
    Q, K, values = torch.randn(3, n, C)
    slow, first = fastest(lambda Q, K, V: (Q @ K.T) @ V, Q, K, values)
    fast, second = fastest(lambda Q, K, V: Q @ (K.T @ V), Q, K, values)
    difference = ((first - second).abs().max() / first.abs().max()).item()
    rows.append([n, f"{1000 * slow:,.1f} ms", f"{1000 * fast:,.2f} ms", f"{n / C:.0f}",
                 f"{slow / fast:.0f}", f"{difference:.0e}"])
table(pd.DataFrame(rows, columns=[
    "tokens", "(QKᵀ)V", "Q(KᵀV)", "times cheaper, by count", "times faster, by the clock",
    "difference of the answers"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">(QKᵀ)V</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Q(KᵀV)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">times cheaper, by count</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">times faster, by the clock</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">difference of the answers</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.5 ms</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.06 ms</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2e-06</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">13.3 ms</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.22 ms</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3e-06</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,384</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">216.9 ms</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1.28 ms</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">169</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8e-06</td></tr></tbody></table></div>

При 16 384 токенах одна пара скобок ускоряет произведение больше чем в сто раз, а ответы расходятся только из-за округления. Штрассену и AlphaEvolve такие числа и не снились.

Часы на моём компьютере показывают даже больше, чем обещал подсчёт. Таблица 16 384 × 16 384 занимает гигабайт, и на то, чтобы возить её в память и обратно, тоже уходит время.

А обычный трансформер воспользоваться этим не может. Внимание — это $$\operatorname{softmax}(\mathbf{Q}\mathbf{K}^\top)\,\mathbf{V}$$, а softmax превращает строку оценок в доли, поэтому ему нужна вся строка целиком, и только потом можно смешивать значения. В порядке $$\mathbf{Q}(\mathbf{K}^\top\mathbf{V})$$ оценки вообще не появляются, и применить softmax не к чему.

Так что модель пошла в того, кто держит в голове 925. Выбора у неё нет, и виноват в этом softmax.

Вот и счёт, обещанный в разделе 2. За каждый токен, на который она оглядывается, голова Qwen3-0.6B платит 128 умножений, чтобы получить оценку, и ещё 128, чтобы подмешать значение. Голов 16, слоёв 28, итого $$2 \cdot 128 \cdot 16 \cdot 28 = 114\,688$$.

Примерно к 5200-му токену текста оглядываться становится так же дорого, как пройти через все веса модели, а счёт всё растёт. Сделайте весь текст вдвое длиннее, и эта часть подорожает вчетверо.

Кое-кто указал softmax на дверь. [Линейное внимание](https://modelsofmind.com/glossary/linear-attention/) применяет к запросам и ключам по отдельности какую-нибудь простую функцию, и дешёвый порядок снова возможен<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Katharopoulos, A., Vyas, A., Pappas, N., &amp; Fleuret, F. (2020). Transformers are RNNs: fast autoregressive transformers with linear attention. ICML 2020.">5</a>]</sup>. В модели, которая пишет слева направо, $$\mathbf{K}^\top\mathbf{V}$$ копится по ходу дела: каждый новый токен прибавляет к сумме свою часть.

Но и от softmax была польза. Без него голове труднее выбрать один токен из многих, поэтому во многих недавних моделях, например в [Kimi Linear](https://arxiv.org/abs/2510.26692), слои двух видов перемешаны. Я писала о них в статье о [гибридном внимании](https://modelsofmind.com/blog/2026/hybrid-attention/).

На той странице отчёта о Kimi K2, которую мы весь курс учимся читать, стоит такой же выбор. Оптимизатор этой модели, разновидность Muon, берёт таблицу $$\mathbf{X}$$ намеченных изменений весов и несколько раз подряд вычисляет $$\mathbf{X}\mathbf{X}^\top\mathbf{X}$$. Зачем, объяснит урок 12, а цену мы можем посчитать уже сегодня.

Самые большие таблицы в слое Qwen3-0.6B имеют размер 3072 × 1024. Для такой таблицы $$\mathbf{X}(\mathbf{X}^\top\mathbf{X})$$ втрое дешевле, чем $$(\mathbf{X}\mathbf{X}^\top)\mathbf{X}$$, и [опубликованный код Muon](https://kellerjordan.github.io/posts/muon/) следит за тем, чтобы посередине строилась меньшая из двух таблиц.

## 8. Алгоритм Штрассена на настоящем процессоре
{: id="8-strassens-algorithm-on-a-real-processor"}

Скобки меняют порядок произведений, а сами произведения не трогают. Штрассен забрался внутрь произведения. Для двух таблиц 2 × 2 способу из учебника нужно 8 умножений, а Штрассен придумал, как обойтись 7, если сначала кое-какие числа сложить, а кое-какие вычесть:

<img class="tfs-figure tfs-light" src="/assets/posts/math/02/ru/strassen-light.png" width="760" alt="Семь произведений Штрассена на примере (1, 2; 3, 4) и (5, 6; 7, 8), по одному в столбце. В каждом столбце янтарный квадратик показывает, какие клетки первой таблицы складываются или вычитаются, бирюзовый показывает то же для второй таблицы, дальше стоят две суммы и их произведение, а малиновый квадратик показывает, к каким клеткам ответа произведение прибавляется или из каких вычитается. Произведения равны 65, 35, −2, 8, 24, 22 и −30, а ответ (19, 22; 43, 50)" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/02/ru/strassen-dark.png" width="760" alt="Семь произведений Штрассена на примере (1, 2; 3, 4) и (5, 6; 7, 8), по одному в столбце. В каждом столбце янтарный квадратик показывает, какие клетки первой таблицы складываются или вычитаются, бирюзовый показывает то же для второй таблицы, дальше стоят две суммы и их произведение, а малиновый квадратик показывает, к каким клеткам ответа произведение прибавляется или из каких вычитается. Произведения равны 65, 35, −2, 8, 24, 22 и −30, а ответ (19, 22; 43, 50)" loading="lazy">

Возьмём произведение 1. В первой таблице сложим клетки с числами 1 и 4, во второй — с числами 5 и 8 и перемножим суммы: $$5 \cdot 13 = 65$$. Малиновый квадратик говорит, куда идёт результат: в левую верхнюю и в правую нижнюю клетки ответа. В левой верхней клетке так собираются четыре произведения, $$65 + 8 - 24 - 30 = 19$$. Способ из учебника даёт то же, $$1 \cdot 5 + 2 \cdot 7 = 19$$.

Одно умножение сэкономлено, и заплачено за него 18 сложениями против 4 в способе из учебника. Для двух таблиц 2 × 2 это смешная сделка.

Выгодной она становится, когда четыре «числа» каждой таблицы сами оказываются таблицами. Разрежьте таблицу 4 × 4 на четыре блока 2 × 2. Схема Штрассена делает 7 произведений блоков, а каждое из них по той же схеме обходится в 7 умножений, всего 49.

Так можно делать потому, что схема никогда не меняет местами два множителя. С блоками такая перестановка изменила бы ответ, это мы видели на домике в разделе 3.

Схема с 48 умножениями известна с 1968 года, но она множители переставляет, и повторить её на блоках нельзя<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Winograd, S. (1968). A new algorithm for inner product. IEEE Transactions on Computers, C-17(7), 693–694.">6</a>]</sup>. Схему AlphaEvolve можно, потому её 48 и считаются рекордом.

Чем больше таблицы, тем больше раз их можно разрезать, и на бумаге каждый разрез прибавляет экономии. Разрежем один раз и посмотрим на часы.

```python
def strassen(A, B):
    n = len(A) // 2
    a, b, c, d = A[:n, :n], A[:n, n:], A[n:, :n], A[n:, n:]
    e, f, g, h = B[:n, :n], B[:n, n:], B[n:, :n], B[n:, n:]
    p1 = (a + d) @ (e + h)
    p2 = (c + d) @ e
    p3 = a @ (f - h)
    p4 = d @ (g - e)
    p5 = (a + b) @ h
    p6 = (c - a) @ (e + f)
    p7 = (b - d) @ (g + h)
    top = torch.cat([p1 + p4 - p5 + p7, p3 + p5], dim=1)
    bottom = torch.cat([p2 + p4, p1 - p2 + p3 + p6], dim=1)
    return torch.cat([top, bottom])


print(strassen(torch.tensor([[1, 2], [3, 4]]), torch.tensor([[5, 6], [7, 8]])).tolist())
rows = []
for n in [256, 512] if SMOKE else [1024, 2048, 4096]:
    A, B = torch.randn(2, n, n)
    usual, _ = fastest(torch.matmul, A, B)
    clever, _ = fastest(strassen, A, B)
    rows.append([n, f"{usual:.3f} s", f"{clever:.3f} s", clever / usual])
table(pd.DataFrame(rows, columns=["rows", "usual", "Strassen", "ratio"]))
```

<pre class="tfs-printed" markdown="0"><code>[[19, 22], [43, 50]]</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">rows</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">usual</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Strassen</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ratio</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.002 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.003 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.46</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.017 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.020 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.17</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.151 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.151 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td></tr></tbody></table></div>

На моём компьютере метод Штрассена проигрывает на маленьких таблицах, а при 4096 строках идёт примерно вровень с обычным. У самой большой таблицы в слое Qwen3-0.6B строк 3072, так что компьютер ничего не теряет, умножая по учебнику.

Один разрез экономит восьмую часть умножений, а лишние сложения целых блоков съедают этот выигрыш. Чтобы перемножить два блока из $$n$$ строк, нужно $$n^3$$ умножений, а чтобы сложить их, $$n^2$$ сложений, поэтому на очень больших блоках сложения перестают быть заметны.

При тысяче-двух строк их ещё видно, потому что для каждого сложения надо доставить из памяти два блока, а процессор дольше ждёт память, чем считает.

Специалистам удаётся кое-что из этого выжать. Цзяньюй Хуан, Чэньхань Юй и Роберт ван де Гейн переписали самую сердцевину кода, который умножает матрицы на видеокарте, так, чтобы сложения Штрассена делались попутно. Один разрез дал ускорение до 11 %, начиная примерно с 1500 строк, а два разреза — до 19 %, начиная с 7680<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Huang, J., Yu, C. D., &amp; van de Geijn, R. A. (2018). Implementing Strassen&#x27;s algorithm with CUTLASS on NVIDIA Volta GPUs. arXiv:1808.07984.">7</a>]</sup>.

Значит, экономия всё-таки есть, десятая или пятая часть. Достаётся она тем, кто готов переписывать самый нижний уровень кода. Скобки из раздела 7 обошлись нам в два символа.

## 9. Проверяем AlphaEvolve одной строкой einsum
{: id="9-checking-alphaevolve-with-one-line-of-einsum"}

Красоты у числа 48 от всего этого не убавилось. Когда машина говорит, что сберегла умножение, которое люди искали с 1969 года, мне хочется проверить это своими руками.

Взгляните ещё раз на рисунок со схемой Штрассена. По нему видно, какие числа первой таблицы входят в каждое из семи произведений, какие числа второй и куда попадают сами произведения. Значит, весь алгоритм — это три таблицы из единиц, минус единиц и нулей, где 4 строки отвечают четырём клеткам, а 7 столбцов — семи произведениям. В статьях их называют $$\mathbf{U}$$, $$\mathbf{V}$$ и $$\mathbf{W}$$, и к зрителям, значениям и весам эти буквы здесь никакого отношения не имеют.

AlphaEvolve искал три такие таблицы с 16 строками, по одной на каждую из 16 клеток таблицы 4 × 4, и с как можно меньшим числом столбцов. Начал он с простой программы, которая их ищет.

Программу раз за разом переписывала языковая модель Gemini. Варианты, которые находили таблицы с меньшим числом столбцов, оставляли и отдавали ей переписывать дальше. DeepMind [опубликовала результат](https://github.com/google-deepmind/alphaevolve_results), так что мы можем его загрузить.

```python
SOURCE = ("https://raw.githubusercontent.com/google-deepmind/alphaevolve_results/"
          "4226acbf237ff9ad10ba7673a2af127a2d8a5971/mathematical_results.ipynb")
notebook = json.load(urllib.request.urlopen(SOURCE))
cells = ["".join(cell["source"]) for cell in notebook["cells"]]
numbers = next(cell for cell in cells if "decomposition_444 = " in cell).split(" = ", 1)[1]
numbers = numbers.replace("np.array(", "(").replace("dtype=np.complex64", "")
found = ast.literal_eval(numbers)  # it reads numbers and runs no code
alpha = [np.array(one[0]) for one in found]

strassen_tables = [
    np.array([[1, 0, 1, 0, 1, -1, 0], [0, 0, 0, 0, 1, 0, 1],
              [0, 1, 0, 0, 0, 1, 0], [1, 1, 0, 1, 0, 0, -1]]),
    np.array([[1, 1, 0, -1, 0, 1, 0], [0, 0, 1, 0, 0, 1, 0],
              [0, 0, 0, 1, 0, 0, 1], [1, 0, -1, 0, 1, 0, 1]]),
    np.array([[1, 0, 0, 1, -1, 0, 1], [0, 0, 1, 0, 1, 0, 0],
              [0, 1, 0, 1, 0, 0, 0], [1, -1, 1, 0, 0, 1, 0]]),
]
print("Strassen:   ", [one.shape for one in strassen_tables])
print("AlphaEvolve:", [one.shape for one in alpha])
```

<pre class="tfs-printed" markdown="0"><code>Strassen:    [(4, 7), (4, 7), (4, 7)]
AlphaEvolve: [(16, 48), (16, 48), (16, 48)]</code></pre>

Можно было бы перемножить этим алгоритмом несколько случайных таблиц и убедиться, что ответы верны. Это доказало бы, что он верен для нескольких случайных таблиц. А нам нужны все сразу.

Любой способ умножать таблицы можно описать, если сказать, какие клетки перемножаются и какая клетка ответа получает результат. В способе из учебника клетка $$(i, j)$$ первой таблицы встречается с клеткой $$(j, k)$$ второй, а произведение идёт в клетку $$(i, k)$$ ответа.

Запишем это тензором с тремя сторонами: клетки первой таблицы, клетки второй и клетки ответа. Там, где способ из учебника делает умножение, поставим 1, а во всех остальных местах 0. Для таблиц 2 × 2 в тензоре $$4 \cdot 4 \cdot 4 = 64$$ клетки, и в восьми из них стоит 1, по одной на каждое умножение.

Теперь возьмём алгоритм, записанный тремя таблицами. Его произведение номер $$r$$ берёт клетку $$a$$ первой таблицы с весом $$U_{ar}$$, клетку $$b$$ второй с весом $$V_{br}$$ и отправляет результат в клетку $$c$$ ответа с весом $$W_{cr}$$. В сумме клетки $$a$$ и $$b$$ доходят до клетки $$c$$ с таким весом:

$$\sum_{r} U_{ar}\, V_{br}\, W_{cr}$$

Если это число равно 1 для тех восьми троек клеток, которые есть в способе из учебника, и 0 для всех остальных, алгоритм даст тот же ответ, что и учебник, для любых двух таблиц. В einsum вся проверка умещается в одну запись, `ar,br,cr->abc`.

```python
def usual_method(n):
    tensor = np.zeros((n * n, n * n, n * n))
    for i, j, k in itertools.product(range(n), repeat=3):
        tensor[i * n + j, j * n + k, i * n + k] = 1
    return tensor


# DeepMind lists the cells of the answer column by column, we go row by row
alpha[2] = alpha[2].reshape(4, 4, -1).transpose(1, 0, 2).reshape(16, -1)
for name, n, (U, V, W) in [("Strassen", 2, strassen_tables), ("AlphaEvolve", 4, alpha)]:
    built = np.einsum("ar,br,cr->abc", U, V, W)
    wrong = (built != usual_method(n)).sum()
    print(f"{name}: {U.shape[1]} multiplications replace {int(usual_method(n).sum())}, "
          f"{wrong} wrong cells out of {built.size:,}")
```

<pre class="tfs-printed" markdown="0"><code>Strassen: 7 multiplications replace 8, 0 wrong cells out of 64
AlphaEvolve: 48 multiplications replace 64, 0 wrong cells out of 4,096</code></pre>

Среди 4096 клеток нет ни одной неверной. Все веса составлены из половинок, а половинки компьютер складывает без округления. Поэтому проверка точная, и 48 умножений верны для любых двух таблиц.

Все веса — это $$\frac12$$, $$\frac12 i$$ и их суммы, с плюсом или с минусом, где $$i$$ обозначает квадратный корень из −1. За умножения они не считаются, ведь разделить большой блок пополам не дороже, чем сложить два блока.

Есть, однако, подвох. Раз внутри сидит $$i$$, во всех 48 произведениях перемножаются комплексные числа, и каждое такое умножение стоит по меньшей мере трёх обычных. Через месяц после объявления Жан-Гийом Дюма, Клеман Перне и Александр Седоглавич опубликовали вариант [без $$i$$](https://arxiv.org/abs/2506.13242), в котором умножений тоже 48.

Семь произведений Штрассена можно выучить наизусть за вечер. Вот 48 произведений AlphaEvolve, нарисованные так же, только без весов. Каждая тройка квадратов рядом — это одно умножение: какие клетки оно берёт из первой таблицы, какие из второй и куда идёт произведение.

В первой тройке два первых столбца первой таблицы встречаются с первым столбцом второй, а произведение идёт в столбцы 1, 2 и 4 ответа. Остальное я бы заучивать не стала.

```python
fig, ax = plt.subplots(figsize=(9.5, 5))
colors = [COLORS["data"], COLORS["enc"], COLORS["dec"]]
for board, (one, color) in enumerate(zip(alpha, colors)):
    cell, product = np.nonzero(np.ones_like(one))
    x = 18 * (product % 6) + 5 * board + cell % 4
    y = 6.5 * (product // 6) + cell // 4
    used = one[cell, product] != 0
    ax.scatter(x[~used], y[~used], s=18, marker="s", color=COLORS["line"], lw=0)
    ax.scatter(x[used], y[used], s=18, marker="s", color=color, lw=0)
ax.set_aspect("equal")
ax.invert_yaxis()
ax.axis("off")
ax.set_title("The 48 multiplications found by AlphaEvolve")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/math/02/ru/output-02.png" alt="48 умножений, которые нашёл AlphaEvolve. Каждое нарисовано тройкой квадратов 4 на 4: янтарный показывает клетки первой таблицы, бирюзовый клетки второй, малиновый клетки ответа, куда идёт произведение" loading="lazy">

В том же объявлении был и второй результат. Агента попросили ускорить умножение матриц, с помощью которого Google обучает Gemini. На этот раз он оставил формулу в покое, со всеми её $$n^3$$ умножениями, и нашёл лучший способ резать большие таблицы на куски, которые помещаются в чип.

Операция стала быстрее на 23 %, а обучение Gemini — короче на 1 %<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Novikov, A., Vũ, N., Eisenberger, M., et al. (2025). AlphaEvolve: a coding agent for scientific and algorithmic discovery. arXiv:2506.13131. Data: alphaevolveresults, CC BY 4.0.">8</a>]</sup>. Так что, когда AlphaEvolve понадобилось зарабатывать себе на хлеб, он тоже пошёл менять порядок работы.

Вы можете сделать то же самое на этой неделе. Найдите в своём коде три таблицы, перемноженные подряд, взгляните на самую большую из тех, что строятся по дороге, и спросите, нужна ли она кому-нибудь.

В уроке 3 мы вернёмся к таблице дней недели. Она сдвигает каждый день на шаг вперёд, и через семь шагов понедельник снова понедельник. В геометрии такое движение называют поворотом, и мы поищем внутри языковой модели окружность, по которой этот поворот идёт.

## Источники
{: id="references"}

1. {:#ref-1} Cayley, A. (1858). [A memoir on the theory of matrices](https://doi.org/10.1098/rstl.1858.0002). *Philosophical Transactions of the Royal Society of London*, 148, 17–37. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Gould, R., Ong, E., Ogden, G., & Conmy, A. (2023). [Successor heads: recurring, interpretable attention heads in the wild](https://arxiv.org/abs/2312.09230). arXiv:2312.09230. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Einstein, A. (1916). [Die Grundlage der allgemeinen Relativitätstheorie](https://doi.org/10.1002/andp.19163540702). *Annalen der Physik*, 354(7), 769–822. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Ainslie, J., Lee-Thorp, J., de Jong, M., et al. (2023). [GQA: training generalized multi-query transformer models from multi-head checkpoints](https://arxiv.org/abs/2305.13245). arXiv:2305.13245. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Katharopoulos, A., Vyas, A., Pappas, N., & Fleuret, F. (2020). [Transformers are RNNs: fast autoregressive transformers with linear attention](https://arxiv.org/abs/2006.16236). *ICML 2020*. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Winograd, S. (1968). [A new algorithm for inner product](https://doi.org/10.1109/TC.1968.227420). *IEEE Transactions on Computers*, C-17(7), 693–694. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Huang, J., Yu, C. D., & van de Geijn, R. A. (2018). [Implementing Strassen's algorithm with CUTLASS on NVIDIA Volta GPUs](https://arxiv.org/abs/1808.07984). arXiv:1808.07984. <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Novikov, A., Vũ, N., Eisenberger, M., et al. (2025). [AlphaEvolve: a coding agent for scientific and algorithmic discovery](https://arxiv.org/abs/2506.13131). arXiv:2506.13131. Данные: [alphaevolve_results](https://github.com/google-deepmind/alphaevolve_results), CC BY 4.0. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Strassen, V. (1969). [Gaussian elimination is not optimal](https://doi.org/10.1007/BF02165411). *Numerische Mathematik*, 13(4), 354–356.
10. {:#ref-10} Dumas, J.-G., Pernet, C., & Sedoglavic, A. (2025). [A non-commutative algorithm for multiplying 4 × 4 matrices using 48 non-complex multiplications](https://arxiv.org/abs/2506.13242). arXiv:2506.13242.
11. {:#ref-11} Yang, A., Li, A., Yang, B., et al. (2025). [Qwen3 technical report](https://arxiv.org/abs/2505.09388). arXiv:2505.09388. Веса: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), Apache 2.0.
12. {:#ref-12} Hu, E. J., Shen, Y., Wallis, P., et al. (2021). [LoRA: low-rank adaptation of large language models](https://arxiv.org/abs/2106.09685). arXiv:2106.09685.
13. {:#ref-13} Kimi Team (2025). [Kimi Linear: an expressive, efficient attention architecture](https://arxiv.org/abs/2510.26692). arXiv:2510.26692.
14. {:#ref-14} Kimi Team (2025). [Kimi K2: open agentic intelligence](https://arxiv.org/abs/2507.20534). arXiv:2507.20534.
15. {:#ref-15} Jordan, K., Jin, Y., Boza, V., et al. (2024). [Muon: an optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/).
16. {:#ref-16} Radford, A., Wu, J., Child, R., et al. (2019). [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). Веса: [gpt2](https://huggingface.co/openai-community/gpt2), MIT.
{: .tfs-refs}

{% endraw %}
