---
layout: post
lang: ru
permalink: /ru/blog/2026/math-for-ml-03-eigenvectors-pca/
title: "Собственные векторы, PCA и кольцо дней недели внутри языковой модели"
date: 2026-12-30 09:03:00
description: "Как PCA находит самый широкий вид на 768 чисел, почему красивые кривые выходят и из случайных данных и что ответит GPT-2, если повернуть её кольцо дней."
tags: [math-for-ml, linear-algebra, eigenvectors, pca, covariance, power-method, gpt-2, interpretability]
categories: machine-learning
thumbnail: /assets/posts/math/03/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/math/03/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Математика современного машинного обучения</strong> · урок 3 из 21 · <a href="/teaching/math-for-machine-learning/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/math-for-ml-03-eigenvectors-and-pca">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/math-for-machine-learning/blob/main/notebooks/colab/m03_eigenvectors_pca.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/math-for-machine-learning">код на GitHub</a></p>

Нарисуйте велосипед. Сойдёт и оборотная сторона чека, в музей это всё равно никто не повесит.

Сбоку нарисовали, правда? Хотя никто вас об этом не просил. Спереди велосипед похож на узкую полоску с рулём, сверху на полоску подлиннее, а сбоку видны два колеса, рама и седло, и любому ясно, что это такое.

Вы повернули велосипед так, чтобы на рисунок попало как можно больше, и сами этого не заметили.

Теперь найдите на своём рисунке цепь. В 2006 году психолог Ребекка Лоусон из Ливерпульского университета спросила людей, как устроен велосипед.

Больше трети тех, кто на велосипеде не ездит, решили, что цепь охватывает оба колеса<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Lawson, R. (2006). The science of cycology: failures to understand how everyday objects work. Memory &amp; Cognition, 34(8), 1667–1675.">1</a>]</sup>. На бумаге такой велосипед выглядит прекрасно. Только повернуть на нём нельзя, потому что цепь не даст переднему колесу отклониться в сторону.

Выходит, рисунку можно задать два вопроса: с какой стороны он сделан и поедет ли то, что на нём нарисовано. В этом уроке мы спросим о том же про вещь, которой никто никогда не видел.

GPT-2, небольшая языковая модель 2019 года, хранит слово <code markdown="0">&nbsp;Monday</code>, понедельник, в виде списка из 768 чисел. У вещи, в которой 768 измерений, очень много сторон, и почти с любой из них семь дней недели сбиваются в кучу.

Но есть сторона, с которой они стоят кольцом, в порядке календаря, и после воскресенья снова идёт понедельник.

Эту сторону находит *метод главных компонент*, по-английски principal component analysis, или PCA, а сам он держится на *собственных векторах*. Действует он так же, как вы со своим чеком: ищет сторону, с которой вещь шире всего.

И слабость у него та же. Удачный вид показывает, как вещь выглядит, и ничего не говорит о том, поедет ли она.

Сначала мы найдём кольцо. Потом начнём подозревать неладное, потому что PCA рисует красивые кривые и из случайных чисел. Вы увидите одну такую: она каждый раз, без единого промаха, расставляет дни недели в верном порядке, хотя понятия не имеет, что дни недели существуют.

А под конец мы сядем на велосипед и покрутим педали. Повернём кольцо внутри работающей модели и посмотрим, повернётся ли вместе с ним её ответ на «Today is Monday. Tomorrow is» («Сегодня понедельник. Завтра»).

По дороге нам встретятся четыре недели кофе, метод, которым Google расставил по местам свои первые веб-страницы, и кипа старых газет. В ней всё это время лежало то же самое кольцо, и никакой нейросети рядом не было.

**Что понадобится**: немного Python, скалярное произведение из [урока 1](https://modelsofmind.com/blog/2026/math-for-ml-01-dot-products/) и матрица как отображение из [урока 2](https://modelsofmind.com/blog/2026/math-for-ml-02-matrix-multiplication/). Ноутбук Jupyter с кодом урока выполняется на обычном процессоре за минуту-другую и скачивает GPT-2 и собрание новостей, вместе около 0,6 ГБ.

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
import math
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)  # we only read the model, nothing is trained
SMOKE = env.smoke()  # a quick check runs the lesson on less data; you run it in full
```

## 1. О чём рассказывает ковариационная матрица
{: id="1-what-a-covariance-matrix-tells-you"}

Начнём с чего-нибудь поменьше языковой модели, с четырёх недель рабочей жизни. Про каждую запишем два числа: сколько чашек кофе в день и сколько дедлайнов. Получилось (5, 4), (4, 5), (2, 1) и (1, 2).

В средней неделе 3 чашки и 3 дедлайна. Вычтем её из каждой: фотограф ведь тоже первым делом наводит камеру на середину группы. Теперь о каждой неделе сказано, насколько она отличается от средней:

$$\mathbf{X} = \begin{pmatrix} 2 & 1 \\ 1 & 2 \\ -1 & -2 \\ -2 & -1 \end{pmatrix}$$

В первую неделю чашек было на 2 больше обычного, а дедлайнов на 1. Последние две недели выдались спокойными и по кофе, и по дедлайнам.

Нам хотелось бы описывать неделю одним числом вместо двух и терять при этом как можно меньше.

На языке урока 1 это значит выбрать направление, то есть стрелку $$\mathbf{u}$$ длиной 1, и посмотреть, какую тень каждая точка отбросит на прямую, проведённую вдоль этой стрелки. Тень точки $$\mathbf{x}$$ равна скалярному произведению $$\mathbf{x} \cdot \mathbf{u}$$.

Чем дальше друг от друга упали тени, тем легче отличить одну неделю от другой. Чтобы измерить, насколько далеко, возведём тени в квадрат и возьмём среднее. Это число называется *дисперсией*, а я буду говорить проще: разброс.

<img class="tfs-figure tfs-light" src="/assets/posts/math/03/ru/shadows-light.png" width="760" alt="Одни и те же четыре недели, если смотреть вдоль трёх направлений. Каждая неделя нарисована точкой на плоскости, где вправо растёт кофе, а вверх дедлайны. Вдоль одного только кофе тени точек равны 2, 1, −1 и −2, а среднее их квадратов равно 2,5. Вдоль того и другого вместе, по направлению (1, 1), тени равны 2,12; 2,12; −2,12 и −2,12, и разброс 4,5. Вдоль одного против другого, по направлению (1, −1), тени равны 0,71 и −0,71, и разброс 0,5" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/03/ru/shadows-dark.png" width="760" alt="Одни и те же четыре недели, если смотреть вдоль трёх направлений. Каждая неделя нарисована точкой на плоскости, где вправо растёт кофе, а вверх дедлайны. Вдоль одного только кофе тени точек равны 2, 1, −1 и −2, а среднее их квадратов равно 2,5. Вдоль того и другого вместе, по направлению (1, 1), тени равны 2,12; 2,12; −2,12 и −2,12, и разброс 4,5. Вдоль одного против другого, по направлению (1, −1), тени равны 0,71 и −0,71, и разброс 0,5" loading="lazy">

Посмотрим вдоль одного только кофе, $$\mathbf{u} = (1, 0)$$. Тени равны 2, 1, −1 и −2, а разброс $$(4 + 1 + 1 + 4)/4 = 2{,}5$$. Вдоль одних дедлайнов тоже выходит 2,5.

Теперь посмотрим вдоль того и другого вместе, $$\mathbf{u} = (1, 1)/\sqrt2$$. (Корень нужен лишь затем, чтобы длина стрелки равнялась 1.) Разброс 4,5. А теперь вдоль одного против другого, $$(1, -1)/\sqrt2$$, то есть в ту сторону, где кофе больше, а дедлайнов меньше. Четыре недели почти сливаются, и разброс всего 0,5.

Почему квадраты? Потому что с ними работает теорема Пифагора. Возьмите любые две перпендикулярные прямые, проведённые через середину: квадрат расстояния от точки до середины равен сумме квадратов двух её теней на них.

Поэтому разбросы вдоль двух перпендикулярных направлений всегда дают в сумме одно и то же, $$2{,}5 + 2{,}5 = 4{,}5 + 0{,}5 = 5$$, и можно говорить о долях.

На направление $$(1, 1)$$ приходится 4,5 из 5, то есть 90 % всего, чем эти недели отличаются друг от друга. И назвать его легко: насколько тяжёлой выдалась неделя.

Перебирать направления по одному скоро надоест, так что посчитаем сразу для всех. Тени всех точек собраны в произведении $$\mathbf{X}\mathbf{u}$$, это столбец чисел. Чтобы получить среднее их квадратов, умножим столбец скалярно на него самого и разделим на число точек $$n$$:

$$\text{разброс}(\mathbf{u}) = \frac{1}{n}\,(\mathbf{X}\mathbf{u})^\top(\mathbf{X}\mathbf{u}) = \mathbf{u}^\top \Big(\frac{1}{n}\,\mathbf{X}^\top\mathbf{X}\Big)\, \mathbf{u} = \mathbf{u}^\top \mathbf{C}\, \mathbf{u}$$

Мы всего лишь передвинули скобки, как в уроке 2. Точки собрались в середине, в таблице $$\mathbf{C}$$, и никакого $$\mathbf{u}$$ в ней нет. Эта таблица называется *ковариационной матрицей*. Для наших недель она такая:

$$\mathbf{C} = \frac{1}{4}\,\mathbf{X}^\top\mathbf{X} = \begin{pmatrix} 2{,}5 & 2 \\ 2 & 2{,}5 \end{pmatrix}$$

На диагонали стоят разбросы кофе и дедлайнов. Число 2 рядом с ними получится, если в каждой неделе перемножить кофе и дедлайны и взять среднее. Оно говорит, что растут и убывают они вместе.

Двойка стоит сразу в двух углах, потому что кофе, умноженный на дедлайны, равен дедлайнам, умноженным на кофе. Таблица, которая не меняется, когда её строки становятся столбцами, называется *симметричной*. Запомните это слово, на нём держится весь следующий раздел.

Теперь одна таблица отвечает за все направления сразу. Для $$(1, 1)/\sqrt2$$ она даёт $$\frac12 (2{,}5 + 2 + 2 + 2{,}5) = 4{,}5$$, столько же, сколько дали тени.

```python
X = torch.tensor([[2.0, 1], [1, 2], [-1, -2], [-2, -1]])  # weeks minus the average
C = X.T @ X / len(X)
print(C)

rows = []
for name, direction in [("coffee alone", [1.0, 0]), ("deadlines alone", [0, 1.0]),
                        ("both together", [1.0, 1]), ("one against the other", [1.0, -1])]:
    u = torch.tensor(direction)
    u = u / u.norm()
    shadows = X @ u
    rows.append([name, ", ".join(f"{s:.2f}" for s in shadows.tolist()),
                 (shadows**2).mean().item(), (u @ C @ u).item()])
table(pd.DataFrame(rows, columns=["direction", "four shadows", "average of their squares",
                                  "uᵀCu"]), digits=2)
```

<pre class="tfs-printed" markdown="0"><code>tensor([[2.5000, 2.0000],
        [2.0000, 2.5000]])</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">direction</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">four shadows</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">average of their squares</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">uᵀCu</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">coffee alone</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2.00, 1.00, -1.00, -2.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">deadlines alone</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1.00, 2.00, -2.00, -1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">both together</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2.12, 2.12, -2.12, -2.12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one against the other</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.71, -0.71, 0.71, -0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td></tr></tbody></table></div>

## 2. Собственные векторы матрица не поворачивает
{: id="2-eigenvectors-are-the-directions-a-matrix-doesnt-turn"}

В уроке 2 таблица была отображением, то есть правилом, которое переносит каждую точку плоскости на новое место. Посмотрим, куда отображение $$\mathbf{C}$$ отправляет стрелки.

Стрелка чистого кофе, $$(1, 0)$$, попадает в $$(2{,}5;\, 2)$$. Её повернуло на 39° в сторону дедлайнов.

Стрелку чистых дедлайнов поворачивает в сторону кофе. Возьмите почти любую стрелку, и $$\mathbf{C}$$ её повернёт.

А вот $$(1, 1)$$ попадает в $$(4{,}5;\, 4{,}5)$$. Стрелка стала в 4,5 раза длиннее, но смотрит туда же, куда и смотрела. И $$(1, -1)$$ попадает в $$(0{,}5;\, -0{,}5)$$: стрелка укоротилась вдвое, а направление осталось прежним.

Направление, которое матрица не поворачивает, называется её *собственным вектором*, а число, на которое при этом умножается длина, *собственным значением*. Его обозначают буквой $$\lambda$$:

$$\mathbf{C}\mathbf{u} = \lambda \mathbf{u}$$

Слово «собственный» переведено с немецкого *eigen*, а в английском *eigenvector* первая половина так и осталась немецкой. Пошло это название от статьи Давида Гильберта 1904 года<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Miller, J. Earliest known uses of some of the words of mathematics. MacTutor, University of St Andrews.">2</a>]</sup>. Так что собственные векторы — это направления, которые принадлежат самой матрице.

(При отрицательном $$\lambda$$ стрелка развернулась бы задом наперёд, но со своей прямой не сошла бы. У ковариационной матрицы отрицательных собственных значений не бывает, и скоро вы увидите почему.)

<figure class="tfs-play tfs-widest" markdown="0">
<p class="tfs-play-title">Посмотрите на четыре недели с любой стороны</p>
<div class="tfs-widest-planes">
<svg viewBox="-128 -122 256 244" role="img" aria-label="Четыре недели в виде точек, их тени на прямой, направление этой прямой и место, куда его отправляет матрица"><path class="axis" d="M-124 0H124M0 -118V118"/><text x="124" y="-6" text-anchor="end">кофе</text><text x="-6" y="-108" text-anchor="end">дедлайны</text><path class="line"/><path class="drops"/><g class="weeks"></g><g class="feet"></g><path class="cu"/><path class="u"/></svg>
<svg viewBox="-34 -8 250 208" role="img" aria-label="Разброс теней для каждого направления: волна, у которой вершина на 45 градусах, а низ на 135"><path class="axis" d="M0 0V160H208"/><text x="-6" y="24" text-anchor="end">4,5</text><text x="-6" y="150" text-anchor="end">0,5</text><text x="0" y="178" text-anchor="middle">0°</text><text x="52" y="178" text-anchor="middle">45°</text><text x="156" y="178" text-anchor="middle">135°</text><text x="104" y="196" text-anchor="middle">направление</text><text x="8" y="6">разброс</text><path class="curve"/><circle class="now" r="5.5"/></svg>
</div>
<dl><div class="hot"><dt>разброс теней</dt><dd class="spread">2,50</dd></div><div><dt>длина малиновой стрелки</dt><dd class="long">3,20</dd></div><div><dt>угол между стрелками</dt><dd class="angle">39°</dd></div></dl>
<label><span>направление <b class="by">0°</b></span><input type="range" min="0" max="180" step="1" value="0" aria-label="Направление, вдоль которого мы смотрим"></label>
<figcaption>Янтарные точки означают недели, бирюзовые их тени. Бирюзовая стрелка длиной 1 показывает направление, а малиновая место, куда эту стрелку отправляет матрица. При 45° и при 135° обе стрелки ложатся на одну прямую, а длина умножается ровно на разброс.</figcaption>
<script>
(function () {
  var root = document.currentScript.parentNode;
  var pick = function (name) { return root.querySelector(name); };
  var slider = pick("input"), unit = 34, weeks = [[2, 1], [1, 2], [-1, -2], [-2, -1]];
  function dots(place, name) {
    return weeks.map(function () {
      var dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      dot.setAttribute("class", name); dot.setAttribute("r", name === "week" ? 5.5 : 4);
      place.appendChild(dot);
      return dot;
    });
  }
  var points = dots(pick(".weeks"), "week"), feet = dots(pick(".feet"), "foot");
  weeks.forEach(function (week, i) { points[i].setAttribute("cx", week[0] * unit); points[i].setAttribute("cy", -week[1] * unit); });
  function arrow(x, y) {
    var tx = x * unit, ty = -y * unit, size = Math.sqrt(tx * tx + ty * ty), ux = tx / size, uy = ty / size, head = Math.min(9, size * 0.6);
    var bx = tx - ux * head, by = ty - uy * head;
    return "M0 0L" + bx + " " + by + "M" + tx + " " + ty + "L" + (bx - uy * head / 2) + " " + (by + ux * head / 2) + "L" + (bx + uy * head / 2) + " " + (by - ux * head / 2) + "Z";
  }
  function spread(t) { return 2.5 + 2 * Math.sin(2 * t); }
  function spot(t) { return [t / Math.PI * 208, 160 - spread(t) * 31]; }
  var wave = [];
  for (var k = 0; k <= 90; k++) wave.push(spot(k * Math.PI / 90).join(" "));
  pick(".curve").setAttribute("d", "M" + wave.join("L"));
  function draw() {
    var t = slider.value * Math.PI / 180, x = Math.cos(t), y = Math.sin(t), cx = 2.5 * x + 2 * y, cy = 2 * x + 2.5 * y;
    var size = Math.sqrt(cx * cx + cy * cy), gap = Math.acos(Math.min(1, (x * cx + y * cy) / size)) * 180 / Math.PI, drops = "";
    pick(".line").setAttribute("d", "M" + -116 * x + " " + 116 * y + "L" + 116 * x + " " + -116 * y);
    weeks.forEach(function (week, i) {
      var shadow = (week[0] * x + week[1] * y) * unit;
      feet[i].setAttribute("cx", shadow * x); feet[i].setAttribute("cy", -shadow * y);
      drops += "M" + week[0] * unit + " " + -week[1] * unit + "L" + shadow * x + " " + -shadow * y;
    });
    pick(".drops").setAttribute("d", drops);
    pick(".u").setAttribute("d", arrow(x, y));
    pick(".cu").setAttribute("d", arrow(cx, cy));
    var top = pick(size < 1 ? ".cu" : ".u");
    if (top.nextSibling) top.parentNode.appendChild(top);
    pick(".now").setAttribute("cx", spot(t)[0]); pick(".now").setAttribute("cy", spot(t)[1]);
    pick(".spread").textContent = spread(t).toFixed(2).replace(".", ",");
    pick(".long").textContent = size.toFixed(2).replace(".", ",");
    pick(".angle").textContent = Math.round(gap) + "°";
    pick(".by").textContent = slider.value + "°";
  }
  slider.addEventListener("input", draw);
  draw();
})();
</script>
</figure>

<noscript><img class="tfs-figure tfs-light" src="/assets/posts/math/03/ru/arrows-light.png" width="760" alt="Стрелки длиной 1 и места, куда их отправляет матрица. Строки матрицы (2,5; 2) и (2; 2,5). Слева стрелка (1, 0) попадает в (2,5; 2), стрелка (0, 1) попадает в (2; 2,5), и обе повернулись. Справа стрелка вдоль (1, 1) становится в 4,5 раза длиннее, стрелка вдоль (1, −1) вдвое короче, и ни одна не повернулась. Концы всех стрелок длиной 1 образуют окружность, и матрица превращает её в длинный узкий эллипс" loading="lazy"><img class="tfs-figure tfs-dark" src="/assets/posts/math/03/ru/arrows-dark.png" width="760" alt="Стрелки длиной 1 и места, куда их отправляет матрица. Строки матрицы (2,5; 2) и (2; 2,5). Слева стрелка (1, 0) попадает в (2,5; 2), стрелка (0, 1) попадает в (2; 2,5), и обе повернулись. Справа стрелка вдоль (1, 1) становится в 4,5 раза длиннее, стрелка вдоль (1, −1) вдвое короче, и ни одна не повернулась. Концы всех стрелок длиной 1 образуют окружность, и матрица превращает её в длинный узкий эллипс" loading="lazy"></noscript>

Бирюзовые стрелки показывают направления, вдоль которых вы смотрите, а малиновые — куда их отправляет $$\mathbf{C}$$. На одну прямую те и другие ложатся при $$(1, 1)$$ и при $$(1, -1)$$.

Это самый широкий вид и самый узкий. Длина умножается на 4,5 и на 0,5, и ровно такими же были разбросы. Так выходит всегда, и доказать это можно в три коротких шага.

Шаг первый, длина. Если $$\mathbf{u}$$ — собственный вектор длиной 1, то разброс вдоль него равен $$\mathbf{u}^\top \mathbf{C}\mathbf{u} = \lambda\, \mathbf{u}^\top \mathbf{u} = \lambda$$. Собственное значение и есть разброс, а среднее квадратов не бывает меньше нуля.

Шаг второй: самое широкое направление обязано быть собственным вектором. Допустим, вы нашли самое широкое направление $$\mathbf{u}$$, а $$\mathbf{C}$$ его всё-таки поворачивает. Тогда какая-то часть $$\mathbf{C}\mathbf{u}$$ направлена вбок. Направление этой боковой части назовём $$\mathbf{w}$$, это стрелка длиной 1, перпендикулярная $$\mathbf{u}$$. Отклоним свой взгляд от $$\mathbf{u}$$ в сторону $$\mathbf{w}$$ на небольшой угол $$t$$. Отклонённая стрелка равна $$\cos t\,\mathbf{u} + \sin t\,\mathbf{w}$$. Подставим её в $$\mathbf{u}^\top\mathbf{C}\mathbf{u}$$ вместо $$\mathbf{u}$$, раскроем скобки, и разброс окажется таким:

$$\cos^2 t \;\, \mathbf{u}^\top\mathbf{C}\mathbf{u} \;+\; 2 \sin t \cos t \;\, \mathbf{w}^\top\mathbf{C}\mathbf{u} \;+\; \sin^2 t \;\, \mathbf{w}^\top\mathbf{C}\mathbf{w}$$

Возьмём $$t = 0{,}01$$. Первый множитель уменьшился с 1 до 0,9999, последний вырос с 0 до 0,0001, а средний уже равен 0,02. Стоит он при $$\mathbf{w}^\top\mathbf{C}\mathbf{u}$$, а это длина боковой части, и она больше нуля. Значит, если отклониться совсем чуть-чуть, вид станет шире. Но мы начали с того, что шире $$\mathbf{u}$$ ничего нет. Поэтому никакой боковой части быть не может, и $$\mathbf{C}\mathbf{u}$$ направлен вдоль $$\mathbf{u}$$.

Двойка в середине появилась благодаря симметрии. Слагаемых там было два, $$\mathbf{u}^\top\mathbf{C}\mathbf{w}$$ и $$\mathbf{w}^\top\mathbf{C}\mathbf{u}$$, и у симметричной таблицы они равны.

Шаг третий, следующий по ширине вид. Искать его будем среди направлений, перпендикулярных первому. Если $$\mathbf{w}$$ перпендикулярен $$\mathbf{u}$$, то и $$\mathbf{C}\mathbf{w}$$ ему перпендикулярен, потому что $$\mathbf{u}^\top\mathbf{C}\mathbf{w} = (\mathbf{C}\mathbf{u})^\top\mathbf{w} = \lambda\, \mathbf{u}^\top\mathbf{w} = 0$$. Отображение никогда не выводит за пределы этих направлений, так что всё рассуждение можно повторить среди них, потом ещё раз и так далее, пока направления не кончатся.

Если в данных $$d$$ столбцов, вы получите $$d$$ направлений. Все они перпендикулярны друг другу, все — собственные векторы, и выстроены они от самого широкого вида к самому узкому. Это верно для любой симметричной матрицы и называется *спектральной теоремой*. Доказал её Огюстен Луи Коши в 1820-х годах<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: O&#x27;Connor, J. J., &amp; Robertson, E. F. Matrices and determinants. MacTutor, University of St Andrews.">3</a>]</sup>.

Несимметричная матрица ничего подобного не обещает. Матрица $$\mathbf{R}$$ из урока 2 поворачивает на 90° каждую стрелку плоскости, и собственного направления у неё там нет ни одного.

PCA — это всё то же самое, только применённое к данным. Вычитаем среднее, находим собственные векторы ковариационной матрицы, оставляем два или три с самыми большими собственными значениями и смотрим, какие тени отбрасывают на них точки.

Такие направления называют *главными компонентами*. Я буду говорить просто «вид», потому что для нас каждая из них и есть вид на данные с какой-то стороны.

Из двух видов складывается фотография. Тень на первом говорит, насколько правее поставить точку, тень на втором — насколько выше.

Так нарисован и ваш велосипед. Самое широкое направление идёт у него вдоль дороги, второе по ширине вверх, а третье, поперёк, вдоль руля, на рисунок не попало.

Эту идею описал в 1901 году Карл Пирсон, когда искал прямую и плоскость, которые проходят ближе всего к облаку точек<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Pearson, K. (1901). On lines and planes of closest fit to systems of points in space. Philosophical Magazine, 2(11), 559–572.">4</a>]</sup>. Гарольд Хотеллинг в 1933 году пришёл к ней заново и дал ей имя, которым мы пользуемся<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Hotelling, H. (1933). Analysis of a complex of statistical variables into principal components. Journal of Educational Psychology, 24(6), 417–441, and 24(7), 498–520.">5</a>]</sup>.

## 3. Как степенной метод находит собственный вектор
{: id="3-how-the-power-method-finds-an-eigenvector"}

На плоскости самое широкое направление можно найти на глаз. В 768 измерениях неясно даже, с чего начать.

К счастью, начинать можно с чего угодно. Возьмите любую стрелку и умножайте её на матрицу снова и снова.

Начнём с чистого кофе, $$(1, 0)$$. Это половина $$(1, 1)$$ плюс половина $$(1, -1)$$. Матрица умножает первую половину на 4,5, а вторую на 0,5, поэтому после одного шага мы окажемся в точке $$\frac12 \cdot 4{,}5 \cdot (1, 1) + \frac12 \cdot 0{,}5 \cdot (1, -1) = (2{,}5;\, 2)$$. После двух шагов мы будем в $$(10{,}25;\, 10)$$, после трёх в $$(45{,}625;\, 45{,}5)$$.

<img class="tfs-figure tfs-light" src="/assets/posts/math/03/ru/power-light.png" width="760" alt="Стрелка (1, 0), которую трижды умножили на матрицу и каждый раз укорачивали до прежней длины. В начале она составлена из двух равных частей, одной вдоль (1, 1) и другой вдоль (1, −1), и до ответа ей 45 градусов. После одного шага вторая часть в 9 раз меньше первой, и до ответа остаётся 6,3 градуса, после двух шагов 0,7 градуса, после трёх 0,08 градуса" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/03/ru/power-dark.png" width="760" alt="Стрелка (1, 0), которую трижды умножили на матрицу и каждый раз укорачивали до прежней длины. В начале она составлена из двух равных частей, одной вдоль (1, 1) и другой вдоль (1, −1), и до ответа ей 45 градусов. После одного шага вторая часть в 9 раз меньше первой, и до ответа остаётся 6,3 градуса, после двух шагов 0,7 градуса, после трёх 0,08 градуса" loading="lazy">

С каждым шагом ненужная половина становится в 9 раз меньше по сравнению с нужной, потому что $$4{,}5 / 0{,}5 = 9$$. После трёх шагов стрелке до ответа остаётся меньше десятой доли градуса.

С чего бы вы ни начали, побеждает направление с самым большим собственным значением. (На месте осталась бы только стрелка, которая смотрит точно вдоль $$(1, -1)$$, но случайная стрелка точно туда никогда не попадает.)

Это *степенной метод*. Без присмотра стрелка скоро стала бы длиннее Вселенной, поэтому после каждого шага мы укорачиваем её до длины 1.

В 1998 году двое аспирантов Стэнфорда выясняли с его помощью, какие веб-страницы важнее других. Они записали, какая страница на какую ссылается, в одну огромную таблицу и умножали на неё, пока числа не перестали меняться.

Для 26 миллионов страниц на это ушло несколько часов на одной рабочей станции, а ранги страниц и были главным собственным вектором этой таблицы<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Brin, S., &amp; Page, L. (1998). The anatomy of a large-scale hypertextual Web search engine. Computer Networks and ISDN Systems, 30(1–7), 107–117.">6</a>]</sup>. Свою поисковую систему аспиранты назвали Google.

Нам даже не придётся строить $$\mathbf{C}$$, в которой для GPT-2 было бы $$768 \times 768$$ клеток. Как и в уроке 2, посмотрите на скобки: чтобы вычислить $$(\mathbf{X}^\top\mathbf{X})\mathbf{u}$$, нужна большая таблица, а чтобы вычислить $$\mathbf{X}^\top(\mathbf{X}\mathbf{u})$$, не нужна. Деление на $$n$$ тоже можно выбросить, оно меняет только длину.

А второй вид? Отнимем у каждой точки её тень на первом и начнём сначала. В том, что осталось, самым широким направлением будет второй собственный вектор.

```python
def widest(X, steps=200):
    u = torch.randn(X.shape[1])
    for _ in range(steps):
        u = X.T @ (X @ u)
        u = u / u.norm()
    return u


def pca(X, k=2):
    X = X - X.mean(0)
    total = (X**2).sum()
    directions, shares = [], []
    for _ in range(k):
        u = widest(X)
        shadows = X @ u
        directions.append(u)
        shares.append(((shadows**2).sum() / total).item())
        X = X - torch.outer(shadows, u)  # what is left after this view
    return torch.stack(directions), shares


directions, shares = pca(X)
print("our directions:\n", directions)
print("their shares of the spread:", [round(s, 3) for s in shares])
found = torch.linalg.eigh(C).eigenvalues
print("eigenvalues from the library:", [round(v, 3) for v in found.tolist()])
```

<pre class="tfs-printed" markdown="0"><code>our directions:
 tensor([[ 0.7071,  0.7071],
        [ 0.7071, -0.7071]])
their shares of the spread: [0.9, 0.1]
eigenvalues from the library: [0.5, 4.5]</code></pre>

Наши направления — это $$(1, 1)$$ и $$(1, -1)$$, укороченные до длины 1. На них приходится 0,9 и 0,1 разброса, и библиотека со своими 4,5 и 0,5 с этим согласна.

Тот же приём работает в Muon. Этим оптимизатором обучали Kimi K2, ту самую модель, отчёт о которой мы в этом курсе учимся читать.

Muon тоже несколько раз подряд умножает на одну и ту же таблицу. Но на каждом шаге он смешивает результат с тем, что было до умножения, и доли подобраны так, чтобы все направления вышли примерно одинаково сильными. Зачем это нужно, объяснит урок 12.

## 4. PCA для 5000 токенов GPT-2
{: id="4-pca-of-5000-tokens-in-gpt-2"}

Перейдём к модели. [Токен](https://modelsofmind.com/glossary/token/), то есть слово или кусок слова, проходит через 12 слоёв GPT-2, и каждый слой выдаёт для него новый список из 768 чисел. Мы заглянем в середину, после слоя 6.

Сначала сфотографируем толпу. Возьмём первые 5000 токенов словаря, который начинается с отдельных символов и продолжается самыми частыми кусками слов, и покажем их модели по одному.

Перед каждым поставим знак, который отделяет один текст от другого. У GPT-2 есть странность: у самого первого токена в тексте числа выходят примерно в 36 раз больше, чем у остальных. Попади в толпу один такой великан, и PCA не показал бы вам ничего, кроме великана.

```python
tok = AutoTokenizer.from_pretrained("gpt2")
gpt = AutoModelForCausalLM.from_pretrained("gpt2").eval()
LAYER = 6

N = 1_000 if SMOKE else 5_000
START = tok.eos_token_id  # the mark that separates texts
pairs = torch.stack([torch.full((N,), START), torch.arange(N)], dim=1)
crowd = torch.cat([gpt(part, output_hidden_states=True).hidden_states[LAYER][:, 1]
                   for part in pairs.split(500)])
print("tokens and numbers in each:", tuple(crowd.shape))
first = gpt(pairs[:1], output_hidden_states=True).hidden_states[LAYER][0, 0]
print(f"length of an average list: {crowd.norm(dim=1).mean():.0f}, "
      f"of the first one in a text: {first.norm():.0f}")

views, shares = pca(crowd)
places = (crowd - crowd.mean(0)) @ views.T
rows = []
for k in range(2):
    order = places[:, k].argsort().tolist()
    for end, ids in [("one end", order[:9]), ("other end", order[::-1][:9])]:
        names = "  ".join(tok.decode([i]).replace(" ", "␣") for i in ids)
        rows.append([k + 1, f"{shares[k]:.1%}", end, names])
table(pd.DataFrame(rows, columns=["view", "share of the spread", "where", "tokens"]))
```

<pre class="tfs-printed" markdown="0"><code>tokens and numbers in each: (5000, 768)
length of an average list: 83, of the first one in a text: 3029</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">view</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">share of the spread</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">where</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">tokens</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5.7%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one end</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣public  ␣custom  ␣limited  ␣private  ␣slow  ␣fast  ␣transport  ␣search  ␣starting</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5.7%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">other end</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ue  ech  ild  ict  omen  uth  ead  og  uf</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3.8%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one end</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0  +  ␣|  |  ]  #  ␣*  ␣]  ␣+</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3.8%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">other end</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣scient  ␣charact  ␣histor  ␣indust  ␣conserv  ␣manufact  ␣sens  ␣differe  ␣wom</td></tr></tbody></table></div>

Знак ␣ обозначает пробел перед словом, этот пробел входит в токен.

Самый широкий вид на пять тысяч токенов раскладывает их по тому, как они пишутся. На одном конце стоят целые слова с пробелом впереди, на другом `ech` и `ild`, обрывки из середины слов.

Во втором виде на одном конце собрались цифры и знаки. На другом стоят наши знакомые из урока 1, передние половины слов: <code markdown="0">&nbsp;scient</code> от *scientist* («учёный»), <code markdown="0">&nbsp;histor</code> от *history* («история») и им подобные.

Дни недели тоже в этой толпе, и на фотографии все семь стоят на одном и том же месте. В следующем разделе мы это измерим. Два вида, выбранные для толпы, сохраняют меньше тысячной доли того, чем дни отличаются друг от друга.

PCA подбирает виды под то, что ему дали, а дали мы ему пять тысяч токенов. С верхнего ряда стадиона видно, как заполнены трибуны, а семеро друзей в 12-м ряду сливаются в одно пятнышко. Дайте PCA только семь дней, и он станет искать сторону, с которой сильнее всего различаются дни.

## 5. Кольцо дней недели в GPT-2
{: id="5-the-ring-of-weekdays-in-gpt-2"}

Остальные 4993 токена идут домой, а семь дней остаются перед камерой.

Поставим каждый день в одни и те же двенадцать предложений: «We met on Monday» («Мы встретились в понедельник»), «The shop is closed every Monday» («Магазин закрыт каждый понедельник») и так далее. Возьмём список чисел, который есть у модели для этого дня после слоя 6, и усредним его по предложениям.

Предложения у всех дней одинаковые, поэтому, когда мы вычтем средний день, большая часть того, что они добавили, исчезнет. С месяцами поступим так же.

<figure class="tfs-play tfs-film" markdown="0">
<video class="tfs-light" src="/assets/posts/math/03/sides-film-ru-light.mp4" poster="/assets/posts/math/03/sides-film-ru-light.webp" width="760" height="560" controls muted loop playsinline preload="none" aria-label="Велосипед спереди похож на узкую полоску, и видно только 32 процента разброса его точек. Он поворачивается, картинка становится шире, и сбоку видно уже 99 процентов, а велосипед легко узнать. Потом появляются семь дней недели в GPT-2, каждый записан списком из 768 чисел. Со случайной стороны они сбились в кучу, видно 0,3 процента разброса, и под лупой дни стоят без всякого порядка. Они поворачиваются самой широкой стороной, с которой видно 68 процентов, и раскрываются в кольцо в порядке календаря, где рядом с воскресеньем стоит понедельник"></video>
<video class="tfs-dark" src="/assets/posts/math/03/sides-film-ru-dark.mp4" poster="/assets/posts/math/03/sides-film-ru-dark.webp" width="760" height="560" controls muted loop playsinline preload="none" aria-label="Тот же ролик в цветах тёмной темы"></video>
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

<noscript><img class="tfs-figure tfs-light" src="/assets/posts/math/03/ru/sides-light.png" width="760" alt="Велосипед и дни недели с узкой стороны и с самой широкой. В верхнем ряду велосипед: спереди это узкая полоска с рулём, после небольшого поворота он шире, а сбоку видны колёса и рама. В нижнем ряду семь дней недели в GPT-2: с двух случайных сторон они сбились в кучу без всякого порядка, а с самой широкой стоят кольцом в порядке календаря" loading="lazy"><img class="tfs-figure tfs-dark" src="/assets/posts/math/03/ru/sides-dark.png" width="760" alt="Велосипед и дни недели с узкой стороны и с самой широкой. В верхнем ряду велосипед: спереди это узкая полоска с рулём, после небольшого поворота он шире, а сбоку видны колёса и рама. В нижнем ряду семь дней недели в GPT-2: с двух случайных сторон они сбились в кучу без всякого порядка, а с самой широкой стоят кольцом в порядке календаря" loading="lazy"></noscript>

```python
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
MONTHS = ("January February March April May June July August September "
          "October November December").split()
ON = ["We met on", "The shop is closed every", "It rained all day on",
      "The letter arrived on", "She was born on a", "I will call you on",
      "The train leaves on", "They got married last", "The report is due next",
      "He never works on", "The concert was moved to", "Nobody came on"]
IN = ["We met in", "The shop is closed every", "It rained all through",
      "The letter arrived in", "She was born in", "I will call you in",
      "The museum opens in", "They got married last", "The report is due next",
      "He never works in", "The concert was moved to", "Nobody came in"]


def average_vectors(words, beginnings):  # words × 13 depths × 768
    result = []
    for word in words:
        seen = []
        for beginning in beginnings:
            ids = tok(f"{beginning} {word}", return_tensors="pt").input_ids
            states = gpt(ids, output_hidden_states=True).hidden_states
            seen.append(torch.stack([state[0, -1] for state in states]))
        result.append(torch.stack(seen).mean(0))
    return torch.stack(result)


def in_order(places):  # do the points go round the middle in the order of the list?
    angles = torch.atan2(places[:, 1], places[:, 0])
    round_trip = angles.argsort().tolist()
    start = round_trip.index(0)
    round_trip = round_trip[start:] + round_trip[:start]
    n = len(places)
    return round_trip in (list(range(n)), [0] + list(range(n - 1, 0, -1)))


def draw_ring(ax, places, words, color, closed=True):
    line = torch.cat([places, places[:1]]) if closed else places
    ax.plot(line[:, 0], line[:, 1], color=COLORS["line"], lw=1.6, zorder=1)
    ax.scatter(places[:, 0], places[:, 1], s=46, color=COLORS[color], zorder=2)
    for word, (x, y) in zip(words, places.tolist()):
        size = math.hypot(x, y)
        ax.annotate(word[:3], (x, y), (16 * x / size, 16 * y / size), ha="center",
                    va="center", textcoords="offset points")
    ax.set_aspect("equal")
    ax.margins(0.16)
    ax.axis("off")


last_step = gpt.transformer.ln_f  # rescales the list after layer 12, let it wait
gpt.transformer.ln_f = torch.nn.Identity()
day_states, month_states = average_vectors(DAYS, ON), average_vectors(MONTHS, IN)
gpt.transformer.ln_f = last_step

fig, axes = plt.subplots(1, 2, figsize=(9.5, 5.2))
fig.suptitle("Days and months in GPT-2 from their widest side", x=0.02, ha="left")
for ax, words, states in [(axes[0], DAYS, day_states), (axes[1], MONTHS, month_states)]:
    points = states[:, LAYER]
    print(words[0], "…", words[-1], tuple(points.shape))
    views, shares = pca(points)
    places = (points - points.mean(0)) @ views.T
    draw_ring(ax, places, words, "dec")
    ax.set_title(f"{sum(shares):.0%} of the spread, calendar order: "
                 f"{'yes' if in_order(places) else 'no'}")
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>Monday … Sunday (7, 768)
January … December (12, 768)</code></pre>

<img class="tfs-output" src="/assets/posts/math/03/ru/output-01.png" alt="Дни недели и месяцы в GPT-2 с самой широкой стороны. Слева кольцо из семи дней от понедельника до воскресенья, на два вида приходится 68 % разброса. Справа кольцо из двенадцати месяцев от января до декабря, на два вида приходится 41 % разброса. В обоих кольцах порядок календаря соблюдён" loading="lazy">

Обойдите левый рисунок по кругу и прочтите названия. Понедельник, вторник, среда и так до воскресенья, а рядом с воскресеньем снова понедельник.

О календаре PCA ничего не знал. Ему дали семь списков чисел, а дни рядом с точками мы подписали уже потом.

На эти два вида приходится 68 % всего, чем дни различаются. Кольцо немного кривое, суббота и воскресенье стоят дальше от середины, чем рабочие дни. Двенадцать месяцев тоже встали кольцом, и никто не влез без очереди, хотя на два вида приходится только 41 % их разброса.

Теперь посмотрим на остальные слои, а заодно измерим, как я и обещала, что осталось от дней на фотографии толпы.

```python
found = []
for depth in range(13):
    points = day_states[:, depth]
    views, _ = pca(points)
    found.append(in_order((points - points.mean(0)) @ views.T))
print("calendar order after 0, 1, … 12 layers:", *["yes" if ok else "no" for ok in found])
crowd_views, _ = pca(crowd)
days = day_states[:, LAYER] - day_states[:, LAYER].mean(0)
kept = ((days @ crowd_views.T) ** 2).sum() / (days**2).sum()
print(f"spread of the days in the two views of the crowd: {kept:.2%}")

tries = 50 if SMOKE else 1_000
lucky = sum(in_order(days @ torch.linalg.qr(torch.randn(768, 2)).Q) for _ in range(tries))
print(f"calendar order from a random side: {lucky} of {tries:,}")
```

<pre class="tfs-printed" markdown="0"><code>calendar order after 0, 1, … 12 layers: yes yes yes yes yes yes yes yes yes yes yes yes yes
spread of the days in the two views of the crowd: 0.06%
calendar order from a random side: 65 of 1,000</code></pre>

Кольцо есть ещё до того, как первый слой успел что-нибудь сделать, в самой таблице, из которой модель берёт свои токены. И оно доживает до конца, через все двенадцать слоёв.

А на фотографии толпы осталось 0,06 % того, чем дни отличаются друг от друга. Со случайных сторон тоже видно немного.

Из тысячи таких сторон верный порядок дней показали 65. Запомните это число, в следующем разделе мы посчитаем, сколько их набралось бы при чистом везении.

Джошуа Энгельс с коллегами нашли это кольцо в GPT-2 и Mistral 7B другим путём, с помощью инструмента, до которого мы доберёмся в уроке 20<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Engels, J., Michaud, E. J., Liao, I., Gurnee, W., &amp; Tegmark, M. (2025). Not all language model features are one-dimensionally linear. ICLR 2025.">7</a>]</sup>.

## 6. Что PCA рисует из случайных чисел
{: id="6-what-pca-draws-from-random-numbers"}

Картинка красивая, а значит, самое время начать к ней придираться.

Может быть, нам просто повезло. Семь точек всегда как-нибудь да стоят, и обойти их по кругу можно всегда. Сколько для этого есть способов?

Начнём с понедельника. Остальные шесть дней могут идти за ним в $$6! = 720$$ порядках. Но обход по часовой стрелке и обход против неё дают одно и то же кольцо, так что всего колец 360.

Календарь среди них один. Значит, при чистом везении верный порядок показали бы примерно 3 случайные стороны из тысячи.

Мы насчитали 65, то есть кольцо немного видно даже со случайной стороны, а PCA нашёл ту, с которой оно шире всего. Из месяцев можно составить $$11!/2$$ колец, почти 20 миллионов. GPT-2 не ошиблась ни в днях, ни в месяцах, так что везение отпадает.

Есть и второе объяснение, куда более хитрое. Возьмём *случайное блуждание*. Первая точка случайна, а каждая следующая получается из предыдущей, если прибавить к ней случайный шаг, и всё это в 768 измерениях.

В таком блуждании каждая точка стоит недалеко от предыдущей, а больше в нём ничего и нет. Подпишем семь его точек названиями дней, в том порядке, в каком оно шло, и сфотографируем.

```python
def look(points):
    views, shares = pca(points)
    places = (points - points.mean(0)) @ views.T
    steps = (points - points.roll(-1, 0)).norm(dim=1)  # the last leads back to the first
    return sum(shares), in_order(places), (steps[-1] / steps[:-1].mean()).item(), places


rows, pictures = [], []
for name, make in [("random points", lambda: torch.randn(7, 768)),
                   ("a random walk", lambda: torch.randn(7, 768).cumsum(0))]:
    looks = [look(make()) for _ in range(tries)]
    share, order, back, _ = zip(*looks)
    rows.append([name, f"{np.mean(share):.0%}", f"{sum(order)} of {tries:,}",
                 np.mean(back)])
    pictures.append((name, looks[0][3]))
share, order, back, places = look(day_states[:, LAYER])
rows.append(["weekdays in GPT-2", f"{share:.0%}", "yes" if order else "no", back])
pictures.append(("weekdays in GPT-2", places))
table(pd.DataFrame(rows, columns=["seven points", "share of the two views",
                                  "calendar order", "from last to first, in steps"]),
      digits=2)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">seven points</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">share of the two views</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">calendar order</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">from last to first, in steps</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random points</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">37%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">7 of 1,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">a random walk</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">80%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1000 of 1,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.45</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">weekdays in GPT-2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">68%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.27</td></tr></tbody></table></div>

Случайное блуждание расставило «дни» в порядке календаря 1000 раз из 1000. На два его вида приходится 80 % разброса, больше, чем у GPT-2.

```python
fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.9))
fig.suptitle("Seven points through PCA, two sets of them random", x=0.02, ha="left")
for ax, (name, places) in zip(axes, pictures):
    draw_ring(ax, places, DAYS, "dec" if "GPT-2" in name else "att", closed=False)
    ax.set_title(name)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/math/03/ru/output-02.png" alt="Три семёрки точек после PCA, две из них случайные. Слева случайные точки, порядка в них нет. В середине случайное блуждание, оно изогнулось плавной дугой, и дни на ней стоят по порядку от понедельника до воскресенья. Справа дни недели в GPT-2, они стоят кольцом, и воскресенье оказалось недалеко от понедельника" loading="lazy">

Если бы я показала вам один только средний рисунок, уже с подписями, вы вполне могли бы поверить, что случайные числа знают дни недели. (Кольцо GPT-2 на этот раз идёт в другую сторону. У собственного вектора нет переда и зада, поэтому фотография может выйти зеркальной.)

PCA рисует плавную кривую из всего, что меняется понемногу. Джозеф Антоньини и Яша Золь-Дикштейн вычислили, что после PCA все длинные случайные блуждания во многих измерениях выглядят одинаково.

Они превращаются в фигуры Лиссажу, которые вы, возможно, помните по экрану осциллографа. И каким бы длинным ни было блуждание, на первые два вида приходится от трёх четвертей до 80 % разброса<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Antognini, J. M., &amp; Sohl-Dickstein, J. (2018). PCA of high dimensional random walks with comparison to neural network training. NeurIPS 2018.">8</a>]</sup>.

На эту удочку люди уже попадались. Луиджи Лука Кавалли-Сфорца с коллегами рисовали карты главных компонент человеческих генов, видели на них волны, которые бегут через целые континенты, и читали эти волны как следы древних переселений.

В 2008 году Джон Новембре и Мэтью Стивенс показали, что PCA рисует такие волны всякий раз, когда у людей, живущих по соседству, похожие гены, даже если никакого великого переселения не было<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Источник 9: Novembre, J., &amp; Stephens, M. (2008). Interpreting principal component analyses of spatial population genetic variation. Nature Genetics, 40(5), 646–649.">9</a>]</sup>.

Выходит, верный порядок на фотографии доказывает только, что соседи похожи, а они похожи и в случайном блуждании. Чем же тогда неделя отличается от блуждания?

Посмотрите на последний столбец таблицы, где измерен путь от последней точки обратно к первой. Блуждание уходит и не возвращается. Шесть его шагов почти перпендикулярны друг другу, как все случайные стрелки, когда измерений много (урок 1). Поэтому, по теореме Пифагора, его конец отстоит от начала примерно на $$\sqrt6 \approx 2{,}45$$ шага. В GPT-2 путь от воскресенья обратно к понедельнику равен 1,27 среднего шага, а в идеальном кольце был бы равен 1.

У случайных точек тоже выходит 1, но в нашей таблице они встали в верном порядке 7 раз из тысячи. Случайные точки возвращаются, но порядка в них нет. У блуждания порядок есть, но оно не возвращается. У недели есть и то и другое.

С рисунком мы разобрались. Поедет ли велосипед, мы по-прежнему не знаем, и сядем на него в разделе 9. А сначала посмотрим, откуда берётся кольцо.

## 7. Почему из похожих соседей выходит кольцо
{: id="7-why-similar-neighbours-make-a-ring"}

Почему из всех фигур именно кольцо? Чтобы это увидеть, хватит четырёх времён года, и посчитать всё можно в уме.

Запишем, насколько времена года похожи друг на друга, в виде скалярных произведений. Пусть у каждого будет 4 с самим собой, 2 с соседями и 1 с противоположным. В порядке «зима, весна, лето, осень» получится такая таблица:

$$\mathbf{G} = \begin{pmatrix} 4 & 2 & 1 & 2 \\ 2 & 4 & 2 & 1 \\ 1 & 2 & 4 & 2 \\ 2 & 1 & 2 & 4 \end{pmatrix}$$

Каждая строка повторяет предыдущую со сдвигом на одно место. Эта таблица знает только одно: как далеко друг от друга стоят два времени года.

Найдём её собственные векторы. Здесь собственный вектор — это узор, по одному числу на каждое время года. Возьмём $$(1, 0, -1, 0)$$, зиму с плюсом и лето с минусом. Первая строка даёт $$4 - 1 = 3$$, вторая $$2 - 2 = 0$$, третья $$1 - 4 = -3$$, четвёртая $$2 - 2 = 0$$. Вышел тот же узор, только втрое больше.

Сдвиньте узор на одно время года, получится $$(0, 1, 0, -1)$$, и он снова даст 3, потому что в этой таблице все времена года равноправны. Узор $$(1, -1, 1, -1)$$ даёт 1. А $$(1, 1, 1, 1)$$ даёт 9, но в этом узоре записано то, что у всех времён года общее, и PCA вычитает его ещё до начала работы.

<img class="tfs-figure tfs-light" src="/assets/posts/math/03/ru/seasons-light.png" width="760" alt="Четыре времени года и три узора из плюсов и минусов. Узор, где у зимы плюс, а у лета минус, после умножения на таблицу сходства становится втрое больше. Тот же узор, сдвинутый на одно время года, с плюсом у весны и минусом у осени, тоже становится втрое больше. Узор, в котором плюсы и минусы чередуются, остаётся прежним. Если первый узор считать расстоянием вправо, а второй расстоянием вверх, зима, весна, лето и осень встают кольцом" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/03/ru/seasons-dark.png" width="760" alt="Четыре времени года и три узора из плюсов и минусов. Узор, где у зимы плюс, а у лета минус, после умножения на таблицу сходства становится втрое больше. Тот же узор, сдвинутый на одно время года, с плюсом у весны и минусом у осени, тоже становится втрое больше. Узор, в котором плюсы и минусы чередуются, остаётся прежним. Если первый узор считать расстоянием вправо, а второй расстоянием вверх, зима, весна, лето и осень встают кольцом" loading="lazy">

Итак, два самых широких вида одинаково широки, 3 и 3. Первый узор говорит, насколько правее поставить каждое время года, второй — насколько выше.

Зиме достаётся $$(1, 0)$$, весне $$(0, 1)$$, лету $$(-1, 0)$$, осени $$(0, -1)$$. Соедините их, и вот вам кольцо, хотя об окружностях никто не сказал ни слова. Мы сказали только, что с расстоянием сходство убывает и что год замыкается.

Для семи дней или двенадцати месяцев узоры превращаются в волны, косинус и синус, которые обходят календарь ровно один раз. Такие волны ходят парами одинаковой ширины, и о них будет урок 5. Если число точек чётное, один узор остаётся без пары, как наш плюс, минус, плюс, минус.

Одно пока не сходится. PCA искал собственные векторы $$\mathbf{C}$$, таблицы 768 × 768, а у нас здесь $$\mathbf{G}$$, где на каждое время года приходится по строке. Сделаны они из одних и тех же точек: большая — это $$\mathbf{X}^\top\mathbf{X}$$ (делённое на $$n$$), маленькая — $$\mathbf{X}\mathbf{X}^\top$$. Пусть узор $$\mathbf{p}$$ — собственный вектор маленькой таблицы. Передвинем скобки ещё раз:

$$\mathbf{X}^\top\mathbf{X}\,(\mathbf{X}^\top\mathbf{p}) = \mathbf{X}^\top(\mathbf{X}\mathbf{X}^\top\mathbf{p}) = \lambda\,(\mathbf{X}^\top\mathbf{p})$$

Значит, $$\mathbf{X}^\top\mathbf{p}$$ — собственный вектор большой таблицы с тем же $$\lambda$$. А тени точек на нём равны $$\mathbf{X}(\mathbf{X}^\top\mathbf{p}) = \lambda\,\mathbf{p}$$, это сам узор, только растянутый. Чтобы получить всю фотографию семи дней GPT-2, хватит таблицы 7 × 7.

```python
G = days @ days.T
G = G / G.diag().mean()
by_distance = [torch.stack([G[i, (i + k) % 7] for i in range(7)]).mean().item()
               for k in range(4)]
print("likeness of days that are 0, 1, 2 and 3 apart:", [round(s, 2) for s in by_distance])

small = torch.linalg.eigvalsh(days @ days.T).flip(0)
print("eigenvalues of the 7 × 7 table:", [round(v) for v in small.tolist()])
views, _ = pca(days)
large = ((days @ views.T) ** 2).sum(0)
print("from the 768 numbers:          ", [round(v) for v in large.tolist()])

even = torch.tensor([[by_distance[min((i - j) % 7, (j - i) % 7)] for j in range(7)]
                     for i in range(7)])
print("eigenvalues of the evened-out week:",
      [round(v, 2) for v in torch.linalg.eigvalsh(even).flip(0).tolist()])
```

<pre class="tfs-printed" markdown="0"><code>likeness of days that are 0, 1, 2 and 3 apart: [1.0, 0.26, -0.27, -0.49]
eigenvalues of the 7 × 7 table: [953, 671, 294, 227, 201, 43, 0]
from the 768 numbers:           [953, 671]
eigenvalues of the evened-out week: [2.33, 2.33, 0.76, 0.76, 0.41, 0.41, 0.0]</code></pre>

В GPT-2 сходство убывает с расстоянием точно так же. У дня 1 с самим собой, 0,26 с соседями, −0,27 с днями, до которых два шага, и −0,49 с днями, до которых три. (Минусы появились потому, что мы вычли средний день.)

Маленькая таблица и 768 чисел дают одни и те же собственные значения, 953 и 671. Между собой эти два числа не равны, потому что настоящая неделя немного неровная.

Выровняйте её так, чтобы все пары на одном и том же расстоянии были одинаково похожи, и собственные значения встанут парами: 2,33 и 2,33; 0,76 и 0,76; 0,41 и 0,41. Каждая пара — это волна.

## 8. То же кольцо в кипе старых газет
{: id="8-the-same-ring-in-a-pile-of-newspapers"}

Откуда же у GPT-2 это сходство? Календаря на стене она никогда не видела. Всё, что ей досталось, — это тексты.

Раз так, кольцо должно лежать в самих текстах, и мы, по идее, сможем поднять его оттуда без всякой нейросети.

Возьмём 120 000 старых новостных заметок<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Источник 10: Zhang, X., Zhao, J., &amp; LeCun, Y. (2015). Character-level convolutional networks for text classification. NeurIPS 2015. Data: AG News.">10</a>]</sup> и для каждых двух дней посчитаем те, где названы оба. Потом разделим на число, которого следовало бы ожидать, если бы дни попадали в заметки независимо друг от друга, и примем среднюю пару за 1.

Что поставить на диагональ? Спрашивать, как часто понедельник встречается с понедельником, глупо, поэтому во всех семи клетках поставим 0. Любое положительное число дало бы ту же фотографию. Если прибавить $$t$$ ко всей диагонали, к собственному значению каждого узора, на который мы смотрим, прибавится $$t$$, а сами узоры не изменятся, ведь $$\mathbf{G}\mathbf{p} + t\,\mathbf{p} = (\lambda + t)\,\mathbf{p}$$.

```python
items = load_dataset("fancyzhx/ag_news", split="train[:20000]" if SMOKE else "train")
news, topics = items["text"], items["label"]
named = torch.tensor([[bool(re.search(rf"\b{day}\b", item)) for day in DAYS]
                      for item in news], dtype=torch.float64)
several = named[named.sum(1) > 1]
print(f"{len(news):,} items, {len(several):,} of them name two days or more")


def ring_of(several):
    together = several.T @ several  # items that name both days
    alone = named.sum(0)
    ratio = together / torch.outer(alone, alone)
    ratio.fill_diagonal_(0)
    ratio = ratio / (ratio.sum() / 42)  # 1 is the average pair
    centred = ratio - ratio.mean(0) - ratio.mean(1, keepdim=True) + ratio.mean()
    patterns = torch.linalg.eigh(centred).eigenvectors
    return ratio, patterns[:, -2:].flip(1)  # the two with the largest eigenvalues


ratio, places = ring_of(several)
fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4.8), width_ratios=[1.05, 1])
fig.suptitle("The days of the week in 120,000 news items", x=0.02, ha="left")
left.imshow(ratio, cmap="YlOrBr", vmin=0, vmax=2.4)
for i in range(7):
    for j in range(7):
        if i != j:
            left.text(j, i, f"{ratio[i, j]:.1f}", ha="center", va="center",
                      color="white" if ratio[i, j] > 1.5 else "#33353B")
left.set_xticks(range(7), [day[:3] for day in DAYS])
left.set_yticks(range(7), [day[:3] for day in DAYS])
left.grid(False)
left.set_title("two days in one news item, 1 is the average pair")
draw_ring(right, places, DAYS, "data")
right.set_title("the ring this table gives")
plt.tight_layout()
plt.show()

again = sum(in_order(ring_of(several[torch.randint(len(several), (len(several),))])[1])
            for _ in range(tries))
shuffled = sum(in_order(ring_of(several)[1][torch.randperm(7)]) for _ in range(tries))
print(f"calendar order with items drawn anew: {again} of {tries:,}")
print(f"calendar order with the names of the days shuffled: {shuffled} of {tries:,}")
```

<pre class="tfs-printed" markdown="0"><code>120,000 items, 1,055 of them name two days or more</code></pre>

<img class="tfs-output" src="/assets/posts/math/03/ru/output-03.png" alt="Дни недели в 120 000 новостных заметок. Слева таблица 7 на 7: в каждой клетке написано, во сколько раз чаще средней пары два дня встречаются в одной заметке. Самые тёмные клетки у субботы с воскресеньем, 3,4, соседние дни темнее далёких. Справа кольцо, которое получается из этой таблицы: дни стоят в порядке календаря, а суббота и воскресенье почти слились" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>calendar order with items drawn anew: 967 of 1,000
calendar order with the names of the days shuffled: 3 of 1,000</code></pre>

Во вторник журналист пишет о том, что случилось в понедельник, поэтому понедельник и вторник встречаются в одной заметке в 1,3 раза чаще, чем средняя пара. А понедельнику с четвергом говорить почти не о чем, у них 0,3.

Теперь примем эту таблицу за таблицу сходства из прошлого раздела. Уберём то, что у всех дней общее, найдём два самых широких узора, и каждый день получит от них своё место на рисунке справа. Кольцо то же самое, а хватило для него 1055 заметок и таблицы 7 × 7.

Везение отпадает и здесь. Если набрать заметки заново, с повторениями, порядок календаря сохраняется в 967 случаях из 1000. Если перемешать названия дней, он выпадает 3 раза из 1000, а это и есть то самое «1 из 360», которое мы посчитали раньше.

Кольцо помятое, и вмятины на нём можно объяснить.

```python
TOPICS = ["world", "sport", "business", "science and technology"]
topics = torch.tensor(topics)
rows = []
for a, b in [("Monday", "Tuesday"), ("Saturday", "Sunday"), ("Friday", "Monday")]:
    both = (named[:, DAYS.index(a)] * named[:, DAYS.index(b)]) > 0
    counts = topics[both].bincount(minlength=4).tolist()
    rows.append([f"{a} and {b}", sum(counts)] + counts)
table(pd.DataFrame(rows, columns=["items that name", "all"] + TOPICS))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">items that name</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">all</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">world</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">sport</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">business</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">science and technology</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Monday and Tuesday</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">102</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">21</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">37</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Saturday and Sunday</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Friday and Monday</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td></tr></tbody></table></div>

Суббота и воскресенье почти слились из-за спорта: ему посвящены 58 из 89 заметок, в которых названы оба дня.

От пятницы до понедельника три дня, от понедельника до четверга тоже три, но у первой пары 1,2, а у второй было 0,3. Из 85 заметок с пятницей и понедельником деловых 56, и я подозреваю биржу, которая закрывается в пятницу и открывается в понедельник.

С месяцами такое проделали с куда большим размахом. Дхрува Каркада с коллегами взяли Википедию и обнаружили, что частота, с которой два месяца встречаются в одном тексте, зависит только от времени между ними. Из этого они вывели, на бумаге, то самое кольцо, которое видно в векторах слов и в языковых моделях<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Источник 11: Karkada, D., Korchinski, D. J., Nava, A., Wyart, M., &amp; Bahri, Y. (2026). Symmetry in language statistics shapes the geometry of model representations. ICML 2026.">11</a>]</sup>.

## 9. Пользуется ли GPT-2 кольцом дней недели
{: id="9-does-gpt-2-use-the-ring-of-weekdays"}

Пора садиться на велосипед.

Кольцо в модели есть, и в кипе газет лежит точно такое же. Но до сих пор мы видели только рисунок. Кольцо могло просто остаться от текстов, а на вопросы о днях модель, может быть, отвечает с помощью чего-то совсем другого.

Так что крутим педали. GPT-2 читает «Today is Monday. Tomorrow is», и из семи дней самую высокую оценку получает Tuesday, вторник. Мы останавливаем модель после слоя 6, на слове Monday, и подменяем два числа, его тени на двух видах кольца.

Поставим на их место тени четверга. В остальных 766 направлениях это по-прежнему понедельник. Если модель берёт день из кольца, теперь она должна ответить Friday, пятница.

<img class="tfs-figure tfs-light" src="/assets/posts/math/03/ru/turning-light.png" width="760" alt="Что мы подменяем внутри GPT-2. Модель читает «Today is Monday. Tomorrow is». После слоя 6 список из 768 чисел слова Monday разделён на место в кольце, это два числа, и тени на остальные 766 направлений. Место в кольце переставлено с понедельника на четверг, остальное не тронуто, и дальше работают слои 7–12. Без подмены модель отвечает Tuesday, вторник, а если она берёт день из кольца, теперь она должна ответить Friday, пятница" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/03/ru/turning-dark.png" width="760" alt="Что мы подменяем внутри GPT-2. Модель читает «Today is Monday. Tomorrow is». После слоя 6 список из 768 чисел слова Monday разделён на место в кольце, это два числа, и тени на остальные 766 направлений. Место в кольце переставлено с понедельника на четверг, остальное не тронуто, и дальше работают слои 7–12. Без подмены модель отвечает Tuesday, вторник, а если она берёт день из кольца, теперь она должна ответить Friday, пятница" loading="lazy">

Проделаем это с шестью предложениями, семью днями и шестью поворотами, от одного дня до шести, всего 252 вопроса.

С чем это сравнить? Семь точек различаются самое большее в шести направлениях, поэтому видов у дней всего шесть. Точно так же подменим виды 3 и 4, потом 5 и 6, потом все шесть, а напоследок все 768 чисел.

```python
PROMPTS = ["If today is {}, then tomorrow is", "Today is {} and tomorrow is",
           "Today is {}. Tomorrow is", "Yesterday was {}, so today is",
           "Yesterday was {}. Today is", "If yesterday was {}, today is"]
day_ids = torch.tensor([tok.encode(" " + day)[0] for day in DAYS])


def answers(ids):  # the number of the day with the highest score
    return gpt(ids).logits[:, -1][:, day_ids].argmax(dim=1)


def exchange(prompt, directions):  # moved[k, m]: a turn by k moved the answer by m
    ids = tok([prompt.format(day) for day in DAYS], return_tensors="pt").input_ids
    place = (ids[0] == day_ids[0]).nonzero().item()
    states = gpt(ids, output_hidden_states=True).hidden_states[LAYER][:, place]
    moved = np.zeros((7, 7), dtype=int)
    for k in range(7):
        other = states.roll(-k, 0)  # the vector of the day k days later
        new = states + (other - states) @ directions.T @ directions

        def put_in(module, inputs, new=new):
            hidden = inputs[0].clone()
            hidden[:, place] = new
            return (hidden,) + inputs[1:]

        hook = gpt.transformer.h[LAYER].register_forward_pre_hook(put_in)
        said = answers(ids)
        hook.remove()
        for i in range(7):
            moved[k, (said[i] - i - 1) % 7] += 1
    return moved


views, _ = pca(day_states[:, LAYER], k=6)
rows, moves = [], {}
for name, directions in [("the ring, views 1 and 2", views[:2]),
                         ("views 3 and 4", views[2:4]), ("views 5 and 6", views[4:]),
                         ("all six views", views), ("all 768 numbers", torch.eye(768))]:
    moved = sum(exchange(prompt, directions) for prompt in PROMPTS)
    moves[name] = moved
    followed, middle = np.trace(moved[1:, 1:]), np.trace(moved[2:6, 2:6])
    held = ((days @ directions.T) ** 2).sum() / (days**2).sum()
    rows.append([name, f"{held:.0%}", f"{followed} of {moved[1:].sum()}",
                 f"{middle} of {moved[2:6].sum()}"])
print("right answers with nothing exchanged:", moved[0, 0], "of", moved[0].sum())
table(pd.DataFrame(rows, columns=["what was exchanged", "its share of the spread",
                                  "answers that followed", "in turns by 2 to 5 days"]))
```

<pre class="tfs-printed" markdown="0"><code>right answers with nothing exchanged: 39 of 42</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">what was exchanged</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">its share of the spread</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">answers that followed</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">in turns by 2 to 5 days</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the ring, views 1 and 2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">68%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">129 of 252</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">104 of 168</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">views 3 and 4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">22%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">39 of 252</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">6 of 168</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">views 5 and 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">10%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5 of 252</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2 of 168</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all six views</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">232 of 252</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">155 of 168</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all 768 numbers</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">239 of 252</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">161 of 168</td></tr></tbody></table></div>

За кольцом последовала половина ответов, 129 из 252. Когда подменяли все шесть видов, последовали 232, почти столько же, сколько при подмене всех 768 чисел.

Последний столбец нужен, чтобы мы себя не обманывали. Модель, которую наша операция сбила с толку, иногда повторяет день, который ей дали. Monday вместо Tuesday выглядит точь-в-точь как поворот на шесть дней, хотя ничего не повернулось.

Поэтому в том столбце я оставила только повороты на два, три, четыре и пять дней, где такие промахи не засчитываются. Кольцо сдвинуло 104 ответа из 168, а виды 3 и 4 сдвинули 6.

```python
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6))
fig.suptitle("Where the answers of GPT-2 went after a turn", x=0.02, y=1.03, ha="left")
for ax, name in zip(axes, ["the ring, views 1 and 2", "views 3 and 4"]):
    ax.imshow(moves[name], cmap="YlOrBr", vmin=0, vmax=42)
    for k in range(7):
        for m in range(7):
            if moves[name][k, m]:
                ax.text(m, k, moves[name][k, m], ha="center", va="center",
                        color="white" if moves[name][k, m] > 22 else "#33353B")
    ax.set_title(name)
    ax.set_xlabel("days the answer moved")
    ax.grid(False)
axes[0].set_ylabel("days we turned by")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/math/03/ru/output-04.png" alt="Куда сместились ответы GPT-2 после поворота. В каждой таблице строка показывает, на сколько дней мы повернули, столбец показывает, на сколько дней сместился ответ, а число в клетке говорит, сколько было таких ответов из 42. Слева подменяли кольцо: при поворотах на 2–5 дней больше всего ответов стоит на диагонали, 20, 30, 27 и 27, а при поворотах на 1 и 6 дней около половины осталось на месте. Справа подменяли виды 3 и 4, диагонали нет, и большинство ответов стоит в первом столбце или в последнем" loading="lazy">

Каждая строка — это поворот. Слева тёмные клетки идут по диагонали: повернёшь кольцо на три дня, и ответ сдвинется на три дня, так было 30 раз из 42. Когда модель промахивается, то чаще всего на один день.

Справа никакой диагонали нет. Что ни делай с видами 3 и 4, ответ чаще всего остаётся на месте, а примерно в каждом четвёртом случае модель повторяет день, который ей дали. Только у поворота на один день нашлись там последователи, 15 из 42.

У кольца тоже есть слабые места: строки 1 и 6 слева, то есть поворот на один день вперёд или на один назад. Там за кольцом последовали только 12 и 13 ответов из 42, а около половины остались, где были. Точка сдвинулась по кольцу всего на одно место, а остальные направления продолжают твердить «понедельник».

Значит, велосипед едет. GPT-2 действительно пользуется кольцом, и два направления из 768 уводят за собой половину ответов. Для другой половины одного кольца мало, потому что ещё четыре вида по-прежнему говорят «понедельник».

Нечто похожее проделали и с моделями покрупнее. В Mistral 7B и Llama 3 8B Энгельс с коллегами передвигали день по такой же окружности, а всё, что лежит вне её, заменяли средним.

В ранних слоях оценки ответов на «Two days from Monday is» («Через два дня после понедельника будет») сдвигались почти так же сильно, как если бы заменили весь список чисел.

Не пройдёт и недели, как вам попадётся картинка из PCA, они есть в каждой второй статье. Спросите у неё, какую долю разброса она показывает, кто был в толпе и что нарисовало бы на её месте случайное блуждание. А если вам скажут, что модель пользуется тем, что там видно, спросите, пробовал ли кто-нибудь это повернуть.

Собственным векторам нужны квадратные таблицы, а полный их набор, где все перпендикулярны друг другу, обещан только симметричным. Таблицы весов языковой модели обычно и не квадратные, и не симметричные. В уроке 4 мы обойдём это препятствие с помощью сингулярного разложения и научимся отличать то, что модель выучила, от шума, с которого она начинала.

## Источники
{: id="references"}

1. {:#ref-1} Lawson, R. (2006). [The science of cycology: failures to understand how everyday objects work](https://doi.org/10.3758/BF03195929). *Memory & Cognition*, 34(8), 1667–1675. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Miller, J. [Earliest known uses of some of the words of mathematics](https://mathshistory.st-andrews.ac.uk/Miller/mathword/e/). MacTutor, University of St Andrews. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} O'Connor, J. J., & Robertson, E. F. [Matrices and determinants](https://mathshistory.st-andrews.ac.uk/HistTopics/Matrices_and_determinants/). MacTutor, University of St Andrews. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Pearson, K. (1901). [On lines and planes of closest fit to systems of points in space](https://doi.org/10.1080/14786440109462720). *Philosophical Magazine*, 2(11), 559–572. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Hotelling, H. (1933). [Analysis of a complex of statistical variables into principal components](https://doi.org/10.1037/h0071325). *Journal of Educational Psychology*, 24(6), 417–441, and 24(7), 498–520. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Brin, S., & Page, L. (1998). [The anatomy of a large-scale hypertextual Web search engine](https://snap.stanford.edu/class/cs224w-readings/Brin98Anatomy.pdf). *Computer Networks and ISDN Systems*, 30(1–7), 107–117. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Engels, J., Michaud, E. J., Liao, I., Gurnee, W., & Tegmark, M. (2025). [Not all language model features are one-dimensionally linear](https://arxiv.org/abs/2405.14860). *ICLR 2025*. <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Antognini, J. M., & Sohl-Dickstein, J. (2018). [PCA of high dimensional random walks with comparison to neural network training](https://arxiv.org/abs/1806.08805). *NeurIPS 2018*. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Novembre, J., & Stephens, M. (2008). [Interpreting principal component analyses of spatial population genetic variation](https://doi.org/10.1038/ng.139). *Nature Genetics*, 40(5), 646–649. <a class="ref-back" href="#cite-9" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} Zhang, X., Zhao, J., & LeCun, Y. (2015). [Character-level convolutional networks for text classification](https://arxiv.org/abs/1509.01626). *NeurIPS 2015*. Данные: [AG News](https://huggingface.co/datasets/fancyzhx/ag_news). <a class="ref-back" href="#cite-10" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} Karkada, D., Korchinski, D. J., Nava, A., Wyart, M., & Bahri, Y. (2026). [Symmetry in language statistics shapes the geometry of model representations](https://arxiv.org/abs/2602.15029). *ICML 2026*. <a class="ref-back" href="#cite-11" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Kimi Team (2025). [Kimi K2: open agentic intelligence](https://arxiv.org/abs/2507.20534). arXiv:2507.20534.
13. {:#ref-13} Radford, A., Wu, J., Child, R., et al. (2019). [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). Веса: [gpt2](https://huggingface.co/openai-community/gpt2), MIT.
{: .tfs-refs}

{% endraw %}
