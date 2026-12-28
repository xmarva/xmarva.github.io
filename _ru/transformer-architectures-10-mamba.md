---
layout: post
lang: ru
permalink: /ru/blog/2026/transformer-architectures-10-mamba/
title: "Как Mamba обходится без внимания"
date: 2026-10-19 19:00:00
last_updated: 2026-11-10
description: "Mamba на PyTorch с нуля и с настоящими весами. Что помнит состояние постоянного размера, чем оно лучше KV-кэша, что забывает и зачем нужны гибриды"
tags: [transformer-architectures, mamba, state-space-models, ssm, selective-scan, mamba-2, hybrids, llm]
categories: machine-learning
thumbnail: /assets/posts/arch/10/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/10/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Архитектуры трансформеров от BERT до диффузии</strong> · урок 10 из 15 · <a href="/teaching/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-10-mamba-and-hybrids">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a10_mamba.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">код на GitHub</a></p>

Внимание обходится дорого, и до сих пор за него платили все модели нашего курса. Каждый прочитанный токен приходится хранить в каждом слое до самого конца разговора (урок 8), а каждый новый сравнивать со всеми прежними (урок 9).

Счёт растёт вместе с текстом, и все ухищрения трёх последних уроков лишь замедляли этот рост.

Рекуррентная сеть такого счёта в глаза не видела. Прочла токен, обновила состояние, размер которого никогда не меняется, и о токене забыла, так что миллионный стоит ей столько же, сколько первый. Беда в том, что трансформерам рекуррентные сети проиграли по заслугам: обучать их приходится токен за токеном, а нужное состояние забывает с той же лёгкостью, что и ненужное.

В декабре 2023 года Альберт Гу и Три Дао (тот самый Три Дао, который написал FlashAttention) опубликовали *Mamba*, рекуррентную модель, избавленную от обоих недостатков. Обучается она параллельно, как трансформер, а её состояние на каждом токене решает, что оставить и с чем расстаться.

Идея пришла из теории управления, откуда языковые модели подарков не ждали. Там давно в ходу *модели пространства состояний* (state space models), и на их языке записан фильтр Калмана, который помогал вести «Аполлон» к Луне.

В этом уроке мы разберём Mamba по винтику на настоящих весах mamba-130m. Начнём с уравнения, из которого она выросла, посмотрим, как непрерывное уравнение становится слоем и что модель решает запомнить, читая живое предложение. Потом научимся считать рекуррентную формулу параллельно, с помощью сканирования (scan), и генерировать текст с состоянием, которое никогда не растёт.

Дальше выясним, чего такое состояние не умеет и какое место досталось Mamba внутри сегодняшних гибридных моделей. А под конец обучим с нуля две маленькие модели и узнаем, что даёт избирательность.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/10/ru/hero-light.png" width="760" alt="Кэш внимания растёт с каждым токеном, а состояние Mamba не растёт никогда. Одни и те же восемь токенов прочитаны вниманием и Mamba. Внимание складывает в кэш ключ и значение каждого токена, и кэш только прибывает. Mamba вписывает все токены в одно состояние: в каждом слое mamba-130m это 1536 каналов по 16 чисел, и после восьми миллионов токенов оно того же размера, что после восьми" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/10/ru/hero-dark.png" width="760" alt="Кэш внимания растёт с каждым токеном, а состояние Mamba не растёт никогда. Одни и те же восемь токенов прочитаны вниманием и Mamba. Внимание складывает в кэш ключ и значение каждого токена, и кэш только прибывает. Mamba вписывает все токены в одно состояние: в каждом слое mamba-130m это 1536 каналов по 16 чисел, и после восьми миллионов токенов оно того же размера, что после восьми" loading="lazy">

**Что мы сделаем**

1. Возьмём дифференциальное уравнение, которым описывается модель пространства состояний, и превратим его в слой двумя способами, точной дискретизацией и приближённой.
2. Сделаем модель избирательной, как Mamba, напишем с нуля весь её блок, загрузим в него mamba-130m и добьёмся тех же чисел, что у Hugging Face.
3. Подсмотрим, что обученная модель записывает в состояние и надолго ли хватает памяти каждому каналу.
4. Напишем сканирование дважды, циклом и параллельно, а потом будем генерировать текст с состоянием постоянного размера и сравним это состояние с растущим кэшем трансформера.

## Подготовка
{: id="setup"}

Маленький вспомогательный пакет `tfs` рисует графики и плашки с токенами и знает, где запущен ноутбук: в Kaggle, в Colab или у вас на компьютере. Всё, чему учит урок, написано в самом ноутбуке.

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
import time

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoTokenizer

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Состояние, которое не растёт
{: id="1-a-state-that-doesnt-grow"}

*Модель пространства состояний* описывает систему вектором чисел, который называется её состоянием, $$h(t) \in \mathbb{R}^N$$. Под действием входа $$x(t)$$ состояние меняется со временем, а по нему вычисляется выход $$y(t)$$:

$$h'(t) = A\,h(t) + B\,x(t), \qquad y(t) = C\,h(t).$$

Первое уравнение говорит, как движется состояние. Матрица $$A$$ ($$N \times N$$) задаёт, куда оно дрейфует само по себе, а $$B$$ ($$N \times 1$$) — как его подталкивает вход.

Второе говорит, что мы из состояния считываем. Рудольф Калман в 1960 году сделал такую запись языком теории управления, и с тех пор она трудится в автопилотах, в приёмниках мобильных телефонов и на космических аппаратах.

Для последовательностей удобнее всего случай, когда матрица $$A$$ диагональная и стоят на диагонали отрицательные числа $$a_1, \dots, a_N$$. Тогда система распадается на $$N$$ независимых уравнений, и каждое описывает *интегратор с утечкой* (leaky integrator):

$$h_n'(t) = a_n\,h_n(t) + b_n\,x(t).$$

Представьте дырявое ведро. Вход подливает в него воду, а через дыру она вытекает, и чем выше уровень, тем быстрее: скорость утечки составляет долю $$\lvert a_n \rvert$$ от того, что есть внутри. Перестаньте подливать, и уровень станет падать как $$e^{a_n t}$$. Ведро с маленькой дырой, у которого $$a_n$$ близко к нулю, держит воду долго, а ведро с большой забывает всё в один миг. Состояние из $$N$$ вёдер с разными дырами хранит запись о входе сразу в $$N$$ масштабах времени, от недавнего до давнего, а $$C$$ смешивает уровни воды в выход.

Вот четыре таких ведра. В момент $$t = 1$$ в каждое плеснули один раз, а с $$t = 4$$ до $$6$$ вода лилась ровной струёй. Кривые нарисованы по точному решению каждого уравнения.

```python
t = np.linspace(0, 10, 1001)
splash = (np.abs(t - 1) < 0.05) * 10.0  # a short burst whose total is 1
stream = ((t > 4) & (t < 6)) * 1.0
dt = t[1] - t[0]

fig, ax = plt.subplots(figsize=(7.4, 3.4))
colors = [COLORS["enc"], COLORS["att"], COLORS["data"], COLORS["dec"]]
for a, color in zip([-0.125, -0.25, -0.5, -1.0], colors):  # four holes, small to large
    level = np.zeros_like(t)
    for i in range(1, len(t)):  # exact step of h' = a h + x for constant x over dt
        x = splash[i - 1] + stream[i - 1]
        level[i] = level[i - 1] * math.exp(a * dt) + (math.exp(a * dt) - 1) / a * x
    ax.plot(t, level, color=color, linewidth=2, label=f"a = {a:g}")
ax.fill_between(t, 0, stream * 0.15, color=COLORS["line"], alpha=0.4, label="input")
ax.set_xlabel("time")
ax.set_ylabel("state")
ax.set_title("Four leaky buckets: the same input, four memories")
ax.legend(frameon=False, fontsize=9)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/10/ru/output-01.png" alt="Чем меньше дыра, тем дольше ведро помнит. Слева направо идёт время, снизу вверх растёт уровень в четырёх вёдрах, у которых a равно −0,125, −0,25, −0,5 и −1. После всплеска в момент 1 все четыре подскакивают до единицы и пустеют, каждое со своей скоростью. С 4 до 6 вход льётся ровно, и уровни снова растут. К моменту 10 самое дырявое ведро почти пусто, а в самом надёжном осталось около 1,4" loading="lazy">

Когда начинает литься струя, ведро с самой маленькой дырой ещё помнит тот первый всплеск. Ведро с самой большой к этому времени почти всё забыло и живёт одним настоящим. Из такого разнобоя в памяти и сделан слой пространства состояний.

## 2. Как уравнение становится слоем
{: id="2-from-an-equation-to-a-layer"}

Текст не течёт непрерывно, он приходит по одному токену. Чтобы превратить уравнение в слой, допустим, что вход не меняется в течение короткого времени $$\Delta$$, которое называется *шагом* (step), и решим уравнение на этом промежутке точно. В обработке сигналов такой приём известен как *экстраполяция нулевого порядка* (zero-order hold). При диагональной матрице $$A$$ для каждого канала получается

$$h_t = \bar a\, h_{t-1} + \bar b\, x_t,$$

где

$$\bar a = e^{\Delta a}, \qquad \bar b = \frac{e^{\Delta a} - 1}{a}\, b.$$

Число $$\bar a$$ говорит, какая доля состояния переживёт один шаг, и лежит между 0 и 1, потому что $$a < 0$$. Модель пространства состояний превратилась в линейную рекуррентную формулу, в RNN, у которой внутри цикла нет нелинейности. Запомним эту пропажу: благодаря ей в разделе 6 формулу удастся считать параллельно.

Код Mamba вычисляет $$\bar b$$ упрощённо. При малых $$\Delta a$$ верно, что $$e^{\Delta a} - 1 \approx \Delta a$$, а значит, $$\bar b \approx \Delta\, b$$, и это шаг Эйлера. Велика ли погрешность? Отношение точного значения к приближённому равно $$(e^{\Delta a} - 1)/(\Delta a)$$ и зависит только от произведения $$\Delta a$$:

```python
for product in [0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0]:
    exact_over_euler = (1 - math.exp(-product)) / product
    print(f"|Δa| = {product:<5}  exact b̄ / Euler b̄ = {exact_over_euler:.3f}")
```

<pre class="tfs-printed" markdown="0"><code>|Δa| = 0.001  exact b̄ / Euler b̄ = 1.000
|Δa| = 0.01   exact b̄ / Euler b̄ = 0.995
|Δa| = 0.1    exact b̄ / Euler b̄ = 0.952
|Δa| = 0.5    exact b̄ / Euler b̄ = 0.787
|Δa| = 1.0    exact b̄ / Euler b̄ = 0.632
|Δa| = 2.0    exact b̄ / Euler b̄ = 0.432
|Δa| = 5.0    exact b̄ / Euler b̄ = 0.199</code></pre>

Пока шаг мал рядом с тем временем, за которое канал забывает, оба значения почти совпадают. Когда шаг велик, формула Эйлера завышает вес входа. В каком из этих режимов живёт обученная модель, мы измерим в разделе 5.

Если $$A$$, $$B$$, $$C$$ и $$\Delta$$ постоянны, модель называют *линейной и стационарной* (linear time-invariant): какой бы токен ни пришёл, обойдутся с ним одинаково.

Такой была S4, модель Гу, Гоэла и Ре, с которой в 2021 году началось всё это направление, и свою стационарность она умела обратить в выгоду. Стационарная рекуррентная формула равносильна свёртке с постоянным ядром, а длинные свёртки легко считать через быстрое преобразование Фурье (FFT).

S4 поставила рекорды на Long Range Arena, наборе тестов с последовательностями длиной до 16 тысяч элементов, где тогдашним трансформерам приходилось туго. А вот на языке она отставала, и дырявое ведро подсказывает почему. Через дыру постоянного размера важное слово утекает с той же скоростью, что и пустое.

## 3. Избирательность
{: id="3-selectivity"}

Всё новшество Mamba умещается в одну фразу: пусть $$\Delta$$, $$B$$ и $$C$$ зависят от текущего токена. Теперь каждый токен сам, через собственный $$\Delta_t$$, решает, сколько прежнего состояния оставить и сколько записать от себя:

$$h_t = e^{\Delta_t a}\, h_{t-1} + \Delta_t\, b_t\, x_t, \qquad y_t = c_t^{\top} h_t.$$

Шаг $$\Delta_t$$ работает как вентиль. Большой $$\Delta_t$$ приближает $$e^{\Delta_t a}$$ к 0 и усиливает вход токена: прежнее состояние стирается, а на его место записывается токен. Если же $$\Delta_t$$ близок к нулю, состояние остаётся каким было, а токен проходит мимо, не оставив следа.

Гу и Дао назвали это *избирательностью* (selectivity), а зачем она нужна, показали на игрушечной задаче, *избирательном копировании* (selective copying). Среди шумовых токенов разбросаны цветные, и модель должна их запомнить, а в конце повторить.

Стационарной модели это не под силу, потому что цветной токен от шума она не отличает. Избирательная справится: шумовым токенам она назначит $$\Delta$$ около нуля. В разделе 11 мы обучим ту и другую и проверим.

Избирательность обходится недёшево. Рекуррентная формула перестала быть свёрткой с постоянным ядром, и приём с FFT, которым кормилась S4, больше не работает. Взамен Mamba берёт сканирование, о котором расскажет раздел 6, и программу для видеокарты, написанную специально под него.

## 4. Блок Mamba
{: id="4-the-mamba-block"}

Избирательная модель пространства состояний — сердцевина блока, к которой приделаны ещё короткая свёртка и вентиль. С последовательностью из $$L$$ векторов шириной $$D$$ один блок поступает так:

1. `in_proj` расширяет каждый вектор до $$2E$$ чисел, где $$E = 2D$$, и делит его пополам, на поток $$u$$ и вентиль $$z$$.
2. `conv1d` смешивает каждое значение в канале потока $$u$$ с тремя предыдущими. Это каузальная свёртка шириной 4, а за ней идёт SiLU. Так модели пространства состояний достаётся немного соседнего контекста, по которому она вычислит $$\Delta$$, $$B$$ и $$C$$.
3. `x_proj` превращает каждый $$u_t$$ в низкоранговую заготовку для $$\Delta_t$$ (её ранг $$R$$), а заодно в $$b_t$$ и $$c_t$$, по $$N$$ чисел в каждом, общих для всех $$E$$ каналов.
4. `dt_proj` разворачивает заготовку в шаги, по одному на канал, а softplus следит, чтобы все они были положительными.
5. Избирательное сканирование обрабатывает $$E$$ независимых каналов, у каждого из которых своё состояние из $$N$$ чисел, и прибавляет обходной путь $$D \odot u$$.
6. Выход умножается на вентиль $$\mathrm{SiLU}(z)$$, и `out_proj` сужает его обратно до $$D$$.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/10/ru/block-light.png" width="760" alt="Блок Mamba расширяет вход вчетверо, пропускает половину через сканирование и сужает обратно. Размеры указаны для mamba-130m. Вход L × 768 расширяется в in_proj до L × 3072 и делится на поток u и вентиль z, каждый L × 1536. Поток проходит через каузальную свёртку шириной 4 и SiLU. Затем x_proj превращает его в заготовку шага из 48 чисел и в B и C по 16 чисел на токен, а dt_proj и softplus дают шаг Δ для каждого из 1536 каналов. Избирательное сканирование обрабатывает 1536 каналов с состоянием из 16 чисел в каждом, пользуясь матрицей A (1536 × 16) и обходным путём D. Его выход умножается на SiLU от вентиля, и out_proj сужает результат до L × 768" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/10/ru/block-dark.png" width="760" alt="Блок Mamba расширяет вход вчетверо, пропускает половину через сканирование и сужает обратно. Размеры указаны для mamba-130m. Вход L × 768 расширяется в in_proj до L × 3072 и делится на поток u и вентиль z, каждый L × 1536. Поток проходит через каузальную свёртку шириной 4 и SiLU. Затем x_proj превращает его в заготовку шага из 48 чисел и в B и C по 16 чисел на токен, а dt_proj и softplus дают шаг Δ для каждого из 1536 каналов. Избирательное сканирование обрабатывает 1536 каналов с состоянием из 16 чисел в каждом, пользуясь матрицей A (1536 × 16) и обходным путём D. Его выход умножается на SiLU от вентиля, и out_proj сужает результат до L × 768" loading="lazy">

Матрица $$A$$ хранится как `A_log`, $$a = -e^{A_{\log}}$$, и все её числа остаются отрицательными, что бы ни вытворяло обучение. В mamba-130m $$D = 768$$, $$E = 1536$$, $$N = 16$$, $$R = 48$$, а таких блоков 24, и между ними нет ни внимания, ни MLP. Блок и есть весь слой.

```python
REPO = "state-spaces/mamba-130m-hf"
mamba_config = json.load(open(hf_hub_download(REPO, "config.json")))
for key in [
    "hidden_size",
    "intermediate_size",
    "state_size",
    "time_step_rank",
    "conv_kernel",
    "num_hidden_layers",
    "vocab_size",
]:
    print(f"{key:18} {mamba_config[key]}")
```

<pre class="tfs-printed" markdown="0"><code>hidden_size        768
intermediate_size  1536
state_size         16
time_step_rank     48
conv_kernel        4
num_hidden_layers  24
vocab_size         50280</code></pre>

Сканирование мы напишем двумя способами, и `Mixer` согласен на любой. Параллельный подождёт до раздела 6, а цикл просто повторяет определение: применяет рекуррентную формулу шаг за шагом, но сразу для всех каналов и всех $$N$$ чисел состояния.

```python
def scan_loop(decay, write, c):
    # decay, write: (batch, channels, L, N); c: (batch, L, N) -> y: (batch, channels, L)
    h = torch.zeros(decay.shape[0], decay.shape[1], decay.shape[3], device=decay.device)
    ys = []
    for t in range(decay.shape[2]):
        h = decay[:, :, t] * h + write[:, :, t]
        ys.append((h * c[:, None, t]).sum(-1))
    return torch.stack(ys, dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x32.to(x.dtype)
```

```python
class Mixer(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, e = c["hidden_size"], c["intermediate_size"]
        self.n, self.rank = c["state_size"], c["time_step_rank"]
        k = c["conv_kernel"]
        self.in_proj = nn.Linear(d, 2 * e, bias=c["use_bias"])
        self.conv1d = nn.Conv1d(e, e, k, groups=e, padding=k - 1, bias=c["use_conv_bias"])
        self.x_proj = nn.Linear(e, self.rank + 2 * self.n, bias=False)
        self.dt_proj = nn.Linear(self.rank, e, bias=True)
        self.A_log = nn.Parameter(torch.zeros(e, self.n))
        self.D = nn.Parameter(torch.ones(e))
        self.out_proj = nn.Linear(e, d, bias=c["use_bias"])
        self.scan = scan_loop
        self.keep = False  # section 5 reads the steps
        self.steps = None

    def forward(self, x):
        L = x.shape[1]
        u, gate = self.in_proj(x).transpose(1, 2).chunk(2, dim=1)  # (batch, E, L) each
        u = F.silu(self.conv1d(u)[..., :L])
        seed, b, c = self.x_proj(u.transpose(1, 2)).split(
            [self.rank, self.n, self.n], dim=-1
        )
        step = F.softplus(self.dt_proj(seed)).transpose(1, 2)  # (batch, E, L)
        if self.keep:
            self.steps = step.detach()
        a = -torch.exp(self.A_log.float())  # (E, N), every entry negative
        decay = torch.exp(step[..., None] * a[:, None, :])  # (batch, E, L, N)
        write = step[..., None] * b[:, None].float() * u[..., None].float()
        y = self.scan(decay, write, c.float()).to(u.dtype)
        y = y + u * self.D[None, :, None]
        y = y * F.silu(gate)
        return self.out_proj(y.transpose(1, 2))
```

```python
class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm = RMSNorm(c["hidden_size"], c["layer_norm_epsilon"])
        self.mixer = Mixer(c)

    def forward(self, x):
        return x + self.mixer(self.norm(x))


class Mamba(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embeddings = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.layers = nn.ModuleList([Block(c) for _ in range(c["num_hidden_layers"])])
        self.norm_f = RMSNorm(c["hidden_size"], c["layer_norm_epsilon"])
        self.lm_head = nn.Linear(c["hidden_size"], c["vocab_size"], bias=False)

    def forward(self, ids):
        x = self.embeddings(ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.norm_f(x)).float()
```

На что уходят параметры блока? Пересчитаем их прямо по классу:

```python
block = Block(mamba_config)
rows = []
for name, p in block.mixer.named_parameters():
    rows.append(
        {
            "part": name,
            "shape": " × ".join(str(s) for s in p.shape),
            "parameters": p.numel(),
        }
    )
parts = pd.DataFrame(rows)
parts["share"] = parts.parameters / parts.parameters.sum()
table(parts, digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">part</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">shape</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">parameters</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">share</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A_log</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1536 × 16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24,576</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.007</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">D</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1536</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,536</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">in_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3072 × 768</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,359,296</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.626</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">conv1d.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1536 × 1 × 4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6,144</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.002</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">conv1d.bias</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1536</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,536</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">x_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">80 × 1536</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">122,880</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.033</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">dt_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1536 × 48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">73,728</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.020</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">dt_proj.bias</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1536</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,536</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">out_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">768 × 1536</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,179,648</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.313</td></tr></tbody></table></div>

Почти всё забирают две проекции, входная и выходная, как в трансформере две матрицы MLP. На саму модель пространства состояний, на $$A$$, $$D$$, свёртку и проекции шага, остаются крохи. Выходит, что всей работой Mamba вдоль времени заведуют полторы сотни чисел на канал.

Осталось загрузить веса. Модель из библиотеки на этот раз живёт в том же процессе, что и наша: при 130 миллионах параметров две копии поместятся где угодно. А когда ноутбук проверяют вхолостую, её заменяет маленькая случайная модель того же класса.

```python
from transformers import MambaConfig, MambaForCausalLM

if SMOKE:
    small = MambaConfig(
        vocab_size=mamba_config["vocab_size"],
        hidden_size=64,
        intermediate_size=128,
        state_size=8,
        time_step_rank=4,
        num_hidden_layers=2,
    )
    torch.manual_seed(0)
    reference = MambaForCausalLM(small).eval()
    mamba_config = small.to_dict()
    state = {k.removeprefix("backbone."): v for k, v in reference.state_dict().items()}
else:
    reference = MambaForCausalLM.from_pretrained(REPO, dtype=torch.float32).eval()
    state = load_file(hf_hub_download(REPO, "model.safetensors"))
    state = {k.removeprefix("backbone."): v for k, v in state.items()}
state.setdefault("lm_head.weight", state["embeddings.weight"])  # tied to the embeddings
mamba = Mamba(mamba_config)
mamba.load_state_dict(state, strict=True)
mamba.eval()

tok = AutoTokenizer.from_pretrained(REPO)


def tokens_of(ids):
    return [tok.decode([i]) for i in ids[0]]


sentence = (
    "In December 1911 Roald Amundsen reached the South Pole with four men and fifty-two "
    "dogs; Robert Falcon Scott arrived thirty-four days later and found a Norwegian tent."
)
ids = tok(sentence, return_tensors="pt").input_ids
with torch.no_grad():
    theirs = reference(ids).logits
    ours = mamba(ids)
print("tokens:", ids.shape[1])
print("largest logit:", f"{theirs.abs().max().item():.1f}")
print("max difference from Hugging Face:", f"{(ours - theirs).abs().max().item():.1e}")
```

<pre class="tfs-printed" markdown="0"><code>tokens: 37
largest logit: 95.9
max difference from Hugging Face: 1.9e-04</code></pre>

Наш цикл и библиотека сошлись с точностью до округления 32-битных чисел, накопившегося за 24 слоя. Значит, можно вскрывать любой блок Mamba и верить тому, что увидим.

### Одно предложение внутри одного блока
{: id="one-sentence-through-one-block"}

Класс прячет размеры, поэтому проведём предложение через первый блок вручную, действие за действием. На каждом напечатаем размер тензора, а под конец и несколько чисел. Сверяйтесь со схемой блока, она стоит выше.

```python
m = mamba.layers[0].mixer
with torch.no_grad():
    x = mamba.layers[0].norm(mamba.embeddings(ids))
    print("tokens in, normalised:          ", tuple(x.shape), "  (batch, L, D)")
    both = m.in_proj(x).transpose(1, 2)
    print("in_proj, channels first:        ", tuple(both.shape), "  (batch, 2E, L)")
    u, gate = both.chunk(2, dim=1)
    print("stream u and gate z:            ", tuple(u.shape), "each")
    L = ids.shape[1]
    u = F.silu(m.conv1d(u)[..., :L])
    print("after the convolution and SiLU: ", tuple(u.shape))
    seed, b, c = m.x_proj(u.transpose(1, 2)).split([m.rank, m.n, m.n], dim=-1)
    print(
        "x_proj → step seed, B, C:       ",
        tuple(seed.shape),
        tuple(b.shape),
        tuple(c.shape),
    )
    step = F.softplus(m.dt_proj(seed)).transpose(1, 2)
    print(
        "dt_proj, softplus → Δ:          ",
        tuple(step.shape),
        "  one step per channel and token",
    )
    a = -torch.exp(m.A_log.float())
    print("A, all negative:                ", tuple(a.shape))
    decay = torch.exp(step[..., None] * a[:, None, :])
    write = step[..., None] * b[:, None] * u[..., None]
    print("decay e^(Δa) and write ΔBu:     ", tuple(decay.shape), "  (batch, E, L, N)")
    y = scan_loop(decay, write, c)
    print("the scan, read out by C:        ", tuple(y.shape))
    y = (y + u * m.D[None, :, None]) * F.silu(gate)
    out = m.out_proj(y.transpose(1, 2))
    print(
        "skip D, gate, out_proj:         ",
        tuple(out.shape),
        "  back to the width of the model",
    )
    print("same as the block's own forward:", f"{(out - m(x)).abs().max():.1e}")

print()
word = 4
print(f"channel 0 at token {word} ({tokens_of(ids)[word]!r}):")
print("  step Δ:", f"{step[0, 0, word]:.4f}", "  share of the state kept:", end=" ")
print(" ".join(f"{v:.2f}" for v in decay[0, 0, word, :6].tolist()), "…")
```

<pre class="tfs-printed" markdown="0"><code>tokens in, normalised:           (1, 37, 768)   (batch, L, D)
in_proj, channels first:         (1, 3072, 37)   (batch, 2E, L)
stream u and gate z:             (1, 1536, 37) each
after the convolution and SiLU:  (1, 1536, 37)
x_proj → step seed, B, C:        (1, 37, 48) (1, 37, 16) (1, 37, 16)
dt_proj, softplus → Δ:           (1, 1536, 37)   one step per channel and token
A, all negative:                 (1536, 16)
decay e^(Δa) and write ΔBu:      (1, 1536, 37, 16)   (batch, E, L, N)
the scan, read out by C:         (1, 1536, 37)
skip D, gate, out_proj:          (1, 37, 768)   back to the width of the model
same as the block&#x27;s own forward: 0.0e+00

channel 0 at token 4 (&#x27;ald&#x27;):
  step Δ: 0.4137   share of the state kept: 0.00 0.23 0.96 0.25 0.20 0.00 …</code></pre>

## 5. Что модель решает запомнить
{: id="5-what-the-model-writes-down"}

Для каждого токена в каждом из 1536 каналов слоя модель выбирает шаг $$\Delta_t$$. Чтобы не утонуть в числах, сведём их к одному на токен, к доле состояния, которую он *заменяет*: $$1 - e^{\Delta_t a}$$ в среднем по каналам и числам состояния.

Ноль означает, что токен прошёл, не тронув состояния. Единица — что состояние стёрли и записали вместо него токен.

```python
for layer in mamba.layers:
    layer.mixer.keep = True
with torch.no_grad():
    mamba(ids)
tokens = tokens_of(ids)
replaced = []
for layer in mamba.layers:
    m = layer.mixer
    a = -torch.exp(m.A_log.detach().float())  # (E, N)
    kept = torch.exp(m.steps[0][:, :, None] * a[:, None, :])  # (E, L, N)
    replaced.append((1 - kept).mean(dim=(0, 2)))
    m.keep = False
replaced = torch.stack(replaced)  # (layers, L)
relative = (
    replaced / replaced.mean(dim=1, keepdim=True)
).numpy()  # 1 = the layer's average

show = list(range(0, len(mamba.layers), max(1, len(mamba.layers) // 6)))
fig, ax = plt.subplots(figsize=(9.6, 3.0))
shades = LinearSegmentedColormap.from_list("shades", [COLORS["card"], COLORS["att"]])
ax.imshow(relative[show], cmap=shades, aspect="auto", vmin=0.4, vmax=1.6)
ax.set_xticks(
    range(len(tokens)), [s.strip() or "␣" for s in tokens], rotation=70, fontsize=8
)
ax.set_yticks(range(len(show)), [f"layer {i}" for i in show])
ax.set_title("How much of the state each token replaces, against the layer's average")
plt.show()

middle = relative[len(relative) // 12 : len(relative) // 2 + 2].mean(axis=0)
order = np.argsort(-middle)
print("replace most: ", " · ".join(tokens[i].strip() for i in order[:8]))
print("replace least:", " · ".join(tokens[i].strip() for i in order[-8:]))
```

<img class="tfs-output" src="/assets/posts/arch/10/ru/output-02.png" alt="Начало предложения и имён переписывает состояние сильнее, чем продолжения слов. Слева направо идут токены предложения об Амундсене и Скотте, сверху вниз каждый четвёртый слой с 0 по 20. Чем темнее клетка, тем большую долю состояния токен заменяет по сравнению со средней по слою. В глубоких слоях темнее всего In и December, с которых предложение начинается, а светлее всего two и four, которыми заканчиваются fifty-two и thirty-four" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>replace most:  In · December · the · Robert · Ro · thirty · a · four
replace least: days · en · mun · - · ds · - · four · two</code></pre>

Числа каждого слоя поделены на среднее по этому слою. Ранние слои переписывают намного большую часть состояния, чем поздние, и рядом с такой разницей всё остальное потерялось бы. Зато в том, что осталось, проступает понятный узор.

Больше всего заменяют токены, с которых что-нибудь *начинается*: первое слово предложения, первый кусочек имени, «Robert», название месяца. Меньше всего заменяют те, которыми что-нибудь *заканчивается*: хвост слова «Amundsen», разрезанного токенизатором на четыре части, и вторая половина в «fifty-two» («пятьдесят два») и «thirty-four» («тридцать четыре»).

Когда в состоянии уже лежат «Ro» и «ald», остаток имени легко предсказать, и записывать почти нечего. Никто модели об этом не рассказывал: свои шаги она нащупала сама, пока училась предсказывать следующее слово.

Те же шаги выдают и *горизонт памяти* каждого канала, то есть число токенов, после которого в нём остаётся лишь $$e^{-1}$$, чуть больше трети прежнего. Для канала с числом $$a$$ и обычным для него шагом $$\Delta$$ это $$1 / (\Delta \lvert a\rvert)$$ токенов. Измерим горизонты всех каналов и чисел состояния во всей модели на странице текста:

```python
page = tok(
    "The expedition left the Bay of Whales on 20 October with four sledges. The weather "
    "was clear, the dogs were strong, and by the end of the first week they had covered "
    "more ground than Scott's party would in a month. Amundsen had planned the depots "
    "with care: every one was marked with flags across the line of march, so that a "
    "party returning in poor light could not miss it.",
    return_tensors="pt",
).input_ids
for layer in mamba.layers:
    layer.mixer.keep = True
with torch.no_grad():
    mamba(page)
horizons = []
for layer in mamba.layers:
    m = layer.mixer
    a = torch.exp(m.A_log.detach().float())  # |a|, (E, N)
    typical_step = m.steps[0].median(dim=-1).values  # (E,)
    horizons.append((1 / (typical_step[:, None] * a)).flatten())
    m.keep = False
horizons = torch.cat(horizons).clamp(max=1e6).numpy()

fig, ax = plt.subplots(figsize=(7.2, 3.2))
bins = np.logspace(-2, 6, 50)
ax.hist(horizons, bins=bins, color=COLORS["att"])
ax.set_xscale("log")
ax.set_xlabel("memory horizon, tokens")
ax.set_ylabel("channel × state pairs")
ax.set_title("How long the channels of mamba-130m remember")
plt.show()
for q in [0.1, 0.5, 0.9, 0.99]:
    print(f"{q:.0%} of horizons are under {np.quantile(horizons, q):,.2g} tokens")
```

<img class="tfs-output" src="/assets/posts/arch/10/ru/output-03.png" alt="Большинство каналов mamba-130m забывает прочитанное за несколько токенов. Слева направо растёт горизонт памяти в токенах, шкала логарифмическая, снизу вверх растёт число пар из канала и числа состояния. Больше всего пар с горизонтом около одного токена, а редкие каналы помнят десятки и сотни тысяч" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>10% of horizons are under 0.03 tokens
50% of horizons are under 1.7 tokens
90% of horizons are under 4.2e+02 tokens
99% of horizons are under 2.7e+04 tokens</code></pre>

Большинству каналов памяти хватает на несколько токенов. Они заняты тем, что рядом, то есть синтаксисом. Но у распределения длинный хвост: есть каналы, которые хранят записанное сотни и тысячи токенов, и это они проносят через всю страницу тему или имя.

Нашёлся ответ и на вопрос из раздела 2. У каналов с короткой памятью произведение $$\Delta \lvert a \rvert$$ велико, и формула Эйлера завышает вход, но такие каналы всё равно забудут его через токен-другой. У каналов с длинной памятью произведение мало, и на практике приближение не отличить от точного значения.

## 6. Цикл, который считают параллельно
{: id="6-the-scan"}

Цикл из раздела 4 верен, но нетороплив: $$L$$ шагов, один за другим. Трансформер обрабатывает все позиции последовательности сразу, и этому он обязан половиной своей победы. Mamba догоняет его благодаря одному свойству рекуррентной формулы $$h_t = \bar a_t h_{t-1} + w_t$$. Формула линейна, поэтому два соседних шага складываются в один шаг того же вида,

$$(\bar a_2, w_2) \circ (\bar a_1, w_1) = (\bar a_2 \bar a_1,\; \bar a_2 w_1 + w_2),$$

и операция эта ассоциативна. Результат ассоциативной операции можно накопить по всей последовательности за $$\log_2 L$$ кругов вместо $$L$$ шагов: на круге $$k$$, если считать круги с нуля, каждая позиция объединяется с той, что стоит на $$2^k$$ левее.

После последнего круга на каждой позиции собрано всё, что было до неё. Это сканирование Хиллиса и Стила, параллельный алгоритм родом из 1980-х, и нужны ему только поэлементные умножения и сложения.

```python
def scan_parallel(decay, write, c):
    a, h = decay, write
    shift = 1
    while shift < a.shape[2]:
        a_left = F.pad(
            a[:, :, :-shift], (0, 0, shift, 0), value=1.0
        )  # identity beyond the start
        h_left = F.pad(h[:, :, :-shift], (0, 0, shift, 0), value=0.0)
        h = a * h_left + h
        a = a * a_left
        shift *= 2
    return (h * c[:, None]).sum(-1)


torch.manual_seed(SEED)
decay = torch.rand(1, 3, 37, 4)
write = torch.randn(1, 3, 37, 4)
c = torch.randn(1, 37, 4)
gap = (scan_parallel(decay, write, c) - scan_loop(decay, write, c)).abs().max()
print("parallel against loop:", f"{gap:.1e}")
```

<pre class="tfs-printed" markdown="0"><code>parallel against loop: 9.5e-07</code></pre>

<img class="tfs-figure tfs-light" src="/assets/posts/arch/10/ru/scan-light.png" width="760" alt="Восьми позициям хватает трёх кругов, чтобы каждая собрала всё, что было до неё. На первом круге каждая позиция объединяется с соседкой слева, на втором с той, что стоит на две левее, на третьем с той, что на четыре левее. Число кругов равно двоичному логарифму восьми, а каждый круг состоит из одной поэлементной операции над всей последовательностью. Фиолетовым отмечены позиции, которые уже собрали всё, начиная с первого шага" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/10/ru/scan-dark.png" width="760" alt="Восьми позициям хватает трёх кругов, чтобы каждая собрала всё, что было до неё. На первом круге каждая позиция объединяется с соседкой слева, на втором с той, что стоит на две левее, на третьем с той, что на четыре левее. Число кругов равно двоичному логарифму восьми, а каждый круг состоит из одной поэлементной операции над всей последовательностью. Фиолетовым отмечены позиции, которые уже собрали всё, начиная с первого шага" loading="lazy">

Даром это не даётся. Объединений вместо $$L$$ нужно $$L \log_2 L$$, а в памяти приходится держать тензор размером (батч, каналы, $$L$$, $$N$$), который в $$N$$ раз больше активаций слоя.

В коде на обычном PyTorch оба способа на T4 идут почти вровень. По каналам цикл и так параллелен: каждый его шаг обрабатывает разом все 1536 каналов и 16 чисел состояния. А всё, что параллельное сканирование выигрывает на позициях, съедают лишняя работа и перевозка данных в памяти.

Окупается параллельное сканирование, когда данные не покидают чипа. Так и устроено собственное ядро Mamba (ядром здесь называют программу для видеокарты).

```python
sizes = [256, 512] if SMOKE else [256, 1024, 4096]
timing = []
for L in sizes:
    torch.manual_seed(SEED)
    decay = torch.rand(1, 1536, L, 16, device=device)
    write = torch.randn(1, 1536, L, 16, device=device)
    c = torch.randn(1, L, 16, device=device)
    for name, scan in [("loop", scan_loop), ("parallel", scan_parallel)]:
        scan(decay, write, c)
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.time()
        scan(decay, write, c)
        if device == "cuda":
            torch.cuda.synchronize()
        timing.append({"tokens": L, "scan": name, "ms": (time.time() - start) * 1000})
ms = pd.DataFrame(timing).pivot(index="tokens", columns="scan", values="ms")
table(ms.reset_index(), digits=1)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">loop</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">parallel</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13.1</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">63.4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">62.8</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256.8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">303.8</td></tr></tbody></table></div>

Ядро идёт и дальше: к рекуррентной формуле в нём применён урок FlashAttention. Тензор всех состояний (батч, каналы, $$L$$, $$N$$) никогда не попадает в основную память видеокарты. Оно загружает $$\Delta$$, $$A$$, $$B$$, $$C$$ и $$x$$ в быструю память на самом чипе, выполняет там сканирование и записывает обратно только выходы $$y$$. При обучении состояния тоже не хранят, на обратном проходе их вычисляют заново. По словам авторов, с этим ядром сканирование идёт в 20–40 раз быстрее, чем обычное на PyTorch.

## 7. Миллион токенов в полутора мегабайтах
{: id="7-generation-with-a-state-of-fixed-size"}

Трансформер, пока пишет, тащит за собой KV-кэш. Mamba путешествует налегке: в каждом слое у неё состояние $$h$$, то есть $$E \times N$$ чисел, и три последних входа свёртки. На каждом шаге генерации модель читает новый токен, обновляет состояние и входы, а о токене забывает. Такой шаг повторяет рекуррентную формулу из раздела 3 для одной позиции:

```python
def mixer_step(m, x, state):
    window, h = (
        state  # the convolution's last inputs (batch, E, k), the state (batch, E, N)
    )
    u, gate = m.in_proj(x).chunk(2, dim=-1)  # (batch, E) each
    window = torch.cat([window[:, :, 1:], u[:, :, None]], dim=-1)
    u = F.silu((window * m.conv1d.weight[:, 0]).sum(-1) + m.conv1d.bias)
    seed, b, c = m.x_proj(u).split([m.rank, m.n, m.n], dim=-1)
    step = F.softplus(m.dt_proj(seed))  # (batch, E)
    a = -torch.exp(m.A_log.float())
    h = torch.exp(step[..., None] * a) * h + step[..., None] * b[:, None] * u[..., None]
    y = (h * c[:, None]).sum(-1) + u * m.D
    return m.out_proj(y * F.silu(gate)), (window, h)


def model_step(model, token, states):
    x = model.embeddings(token)
    new_states = []
    for layer, state in zip(model.layers, states):
        out, state = mixer_step(layer.mixer, layer.norm(x), state)
        x = x + out
        new_states.append(state)
    return model.lm_head(model.norm_f(x)).float(), new_states


def empty_states(model, batch=1):
    states = []
    for layer in model.layers:
        m = layer.mixer
        e, k = m.D.shape[0], m.conv1d.weight.shape[-1]
        dev = m.D.device
        states.append(
            (torch.zeros(batch, e, k, device=dev), torch.zeros(batch, e, m.n, device=dev))
        )
    return states


with torch.no_grad():
    full = mamba(ids)
    states = empty_states(mamba)
    stepped = []
    for t in range(ids.shape[1]):
        logits, states = model_step(mamba, ids[:, t], states)
        stepped.append(logits)
stepped = torch.stack(stepped, dim=1)
state_bytes = sum(w.numel() + h.numel() for w, h in states) * 2  # in 16-bit floats
print("step by step against the whole sequence:", f"{(stepped - full).abs().max():.1e}")
print(f"the whole state of the model: {state_bytes / 1e6:.2f} MB, at any length")
```

<pre class="tfs-printed" markdown="0"><code>step by step against the whole sequence: 3.9e-04
the whole state of the model: 1.47 MB, at any length</code></pre>

В уроке 8 мы измеряли, сколько места токен занимает в кэше трансформера. Проделаем тот же подсчёт для Pythia-160m. Этот трансформер EleutherAI обучила на тех же 300 миллиардах токенов набора Pile, на которых училась mamba-130m, и с тем же токенизатором:

```python
pythia_config = json.load(open(hf_hub_download("EleutherAI/pythia-160m", "config.json")))
per_token = (
    2 * pythia_config["num_hidden_layers"] * pythia_config["hidden_size"] * 2
)  # K and V, fp16
memory = []
for n in [2048, 32768, 131072, 1_000_000]:
    memory.append(
        {
            "tokens read": n,
            "Pythia-160m cache, MB": per_token * n / 1e6,
            "mamba-130m state, MB": state_bytes / 1e6,
        }
    )
table(pd.DataFrame(memory), digits=2)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens read</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Pythia-160m cache, MB</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">mamba-130m state, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">75.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.47</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32,768</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,207.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.47</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">131,072</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,831.84</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.47</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,000,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">36,864.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.47</td></tr></tbody></table></div>

Состояние занимает примерно столько же места, сколько кэш Pythia после нескольких десятков токенов, и дальше не прибавляет ни байта. Ради этого вся архитектура и затевалась. Но тут же напрашивается вопрос, на который ответят следующие разделы: что не помещается в состояние, которое никогда не растёт?

## 8. Mamba-2, в которой узнаётся внимание
{: id="8-mamba-2-the-same-model-as-attention"}

Через полгода после Mamba Дао и Гу опубликовали Mamba-2 под заголовком, который звучит как провокация: *Transformers are SSMs*, «Трансформеры и есть модели пространства состояний». Сама модель изменилась мало.

В $$A$$ осталось по одному числу на голову, а было по одному на каждый канал и каждое число состояния. Каналы собраны в головы по 64, как у внимания. $$B$$ и $$C$$ вычисляются одновременно со входом, тогда как раньше вычислялись после него, а состояние выросло с 16 чисел до 128.

Зато последствия большие. Развернём рекуррентную формулу, в которой на голову приходится одно число $$a$$, и выход на позиции $$t$$ окажется взвешенной суммой по всем позициям вплоть до неё самой:

$$y_t = \sum_{s \le t} \underbrace{c_t^{\top} b_s}_{\text{как } q_t^{\top} k_s}\;
\underbrace{e^{\,a(\Delta_{s+1} + \dots + \Delta_t)}}_{\text{маска}}\; \Delta_s\, x_s.$$

Перед нами внимание собственной персоной. Запросом служит $$c_t$$, ключом $$b_s$$, значением $$\Delta_s x_s$$, а softmax уступил место маске, на которую умножаются оценки. Маска затухает с расстоянием, и скорость затухания выбирают сами токены.

В статье эта равносильность названа *двойственностью пространства состояний* (state space duality). Один и тот же слой можно считать как рекуррентную формулу, и тогда каждый токен стоит дёшево. А можно как матрицу внимания с маской, и тогда всё сводится к умножению матриц, а уж матрицы видеокарта перемножает быстро.

На практике способы соединяют: внутри кусков по 64–256 токенов считают внимание, а от куска к куску переходят по рекуррентной формуле. Получается четыре действия, и все они записаны через `einsum`.

```python
def segment_sums(a):
    # a (..., T) -> (..., T, T): out[t, s] = a[s+1] + ... + a[t] for s <= t,
    # and -inf above the diagonal
    T = a.shape[-1]
    below = torch.ones(T, T, dtype=torch.bool, device=a.device).tril(-1)
    x = a[..., None].expand(*a.shape, T).masked_fill(~below, 0)
    x = torch.cumsum(x, dim=-2)
    on_or_below = torch.ones(T, T, dtype=torch.bool, device=a.device).tril()
    return x.masked_fill(~on_or_below, float("-inf"))


def ssd(x, a, b, c, chunk=64):
    # x (batch, L, heads, P), already times Δ; a (batch, L, heads) = Δ·A;
    # b and c (batch, L, heads, N)
    batch, L, heads, p = x.shape
    pad = (chunk - L % chunk) % chunk
    x, b, c = [F.pad(t, (0, 0, 0, 0, 0, pad)) for t in (x, b, c)]
    a = F.pad(a, (0, 0, 0, pad))
    n = x.shape[1] // chunk
    x, b, c = [t.reshape(batch, n, chunk, heads, -1) for t in (x, b, c)]
    a = a.reshape(batch, n, chunk, heads).permute(
        0, 3, 1, 2
    )  # (batch, heads, chunks, chunk)
    a_cum = torch.cumsum(a, dim=-1)
    # 1. inside each chunk: attention with the decay as its mask
    mask = torch.exp(segment_sums(a))
    y_inside = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", c, b, mask, x)
    # 2. the state each chunk leaves behind
    to_end = torch.exp(a_cum[..., -1:] - a_cum)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", b, to_end, x)
    # 3. the recurrence between chunks
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)
    between = torch.exp(segment_sums(F.pad(a_cum[..., -1], (1, 0))))
    states = torch.einsum("bhzc,bchpn->bzhpn", between, states)[:, :-1]
    # 4. what each position reads from the state that entered its chunk
    y_entering = torch.einsum("bclhn,bchpn,bhcl->bclhp", c, states, torch.exp(a_cum))
    return (y_inside + y_entering).reshape(batch, n * chunk, heads, p)[:, :L]


def ssd_loop(x, a, b, c):
    h = torch.zeros(x.shape[0], x.shape[2], x.shape[3], b.shape[-1], device=x.device)
    ys = []
    for t in range(x.shape[1]):
        h = (
            torch.exp(a[:, t])[..., None, None] * h
            + x[:, t, :, :, None] * b[:, t, :, None, :]
        )
        ys.append((h * c[:, t, :, None, :]).sum(-1))
    return torch.stack(ys, dim=1)


torch.manual_seed(SEED)
x = torch.randn(1, 150, 3, 8)
a = -torch.rand(1, 150, 3) * 0.3
b = torch.randn(1, 150, 3, 16)
c = torch.randn(1, 150, 3, 16)
print(
    "chunks of 32 against the step-by-step loop:",
    f"{(ssd(x, a, b, c, 32) - ssd_loop(x, a, b, c)).abs().max():.1e}",
)
```

<pre class="tfs-printed" markdown="0"><code>chunks of 32 against the step-by-step loop: 6.7e-06</code></pre>

Блок Mamba-2 похож на блок из раздела 4, если внести в него описанные перемены. Одна проекция выдаёт сразу вентиль, поток, $$B$$, $$C$$ и шаги, свёртка проходит по потоку вместе с $$B$$ и $$C$$, а вентиль применяется в самом конце, внутри RMSNorm. Веса Mamba-2 на 130 миллионов параметров выпустили сами авторы, а в формат Hugging Face их перевёл участник сообщества, `AntonV/mamba2-130m-hf`.

```python
class GatedRMSNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x, gate):
        x32 = x.float() * F.silu(gate.float())
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x32.to(x.dtype)


class Mixer2(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["hidden_size"]
        self.heads, self.p, self.n = c["num_heads"], c["head_dim"], c["state_size"]
        self.groups = c["n_groups"]
        self.e = self.heads * self.p
        conv = self.e + 2 * self.groups * self.n
        k = c["conv_kernel"]
        self.in_proj = nn.Linear(
            d, self.e + conv + self.heads, bias=c.get("use_bias", False)
        )
        self.conv1d = nn.Conv1d(conv, conv, k, groups=conv, padding=k - 1, bias=True)
        self.dt_bias = nn.Parameter(torch.zeros(self.heads))
        self.A_log = nn.Parameter(torch.zeros(self.heads))
        self.D = nn.Parameter(torch.ones(self.heads))
        self.norm = GatedRMSNorm(self.e, c["layer_norm_epsilon"])
        self.out_proj = nn.Linear(self.e, d, bias=c.get("use_bias", False))
        self.chunk = c.get("chunk_size", 64)
        self.keep = False  # the next cell reads the matrix of one head
        self.parts = None

    def select(self, dt, b, c):
        # the step, B and C of every token: what makes the layer selective (section 11)
        return F.softplus((dt + self.dt_bias).float()), b, c  # the step in 32 bits

    def forward(self, x):
        batch, L, _ = x.shape
        sizes = [self.e, self.e + 2 * self.groups * self.n, self.heads]
        gate, xbc, dt = self.in_proj(x).split(sizes, dim=-1)
        xbc = F.silu(self.conv1d(xbc.transpose(1, 2))[..., :L].transpose(1, 2))
        u, b, c = xbc.split([self.e, self.groups * self.n, self.groups * self.n], dim=-1)
        step, b, c = self.select(dt, b, c)
        a = -torch.exp(self.A_log.float())  # one number per head
        u = u.reshape(batch, L, self.heads, self.p)
        share = self.heads // self.groups
        b = b.reshape(batch, L, self.groups, self.n).repeat_interleave(share, dim=2)
        c = c.reshape(batch, L, self.groups, self.n).repeat_interleave(share, dim=2)
        if self.keep:
            self.parts = (u.detach(), step.detach(), a.detach(), b.detach(), c.detach())
        y = ssd(u.float() * step[..., None], step * a, b.float(), c.float(), self.chunk)
        y = y + u * self.D[:, None]
        y = self.norm(y.reshape(batch, L, self.e).to(x.dtype), gate)
        return self.out_proj(y)


class Mamba2(nn.Module):
    def __init__(self, c, mixer=Mixer2):
        super().__init__()
        self.embeddings = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.layers = nn.ModuleList()
        for _ in range(c["num_hidden_layers"]):
            block = nn.Module()
            block.norm = RMSNorm(c["hidden_size"], c["layer_norm_epsilon"])
            block.mixer = mixer(c)
            self.layers.append(block)
        self.norm_f = RMSNorm(c["hidden_size"], c["layer_norm_epsilon"])
        self.lm_head = nn.Linear(c["hidden_size"], c["vocab_size"], bias=False)

    def hidden(self, ids):
        x = self.embeddings(ids)
        for block in self.layers:
            x = x + block.mixer(block.norm(x))
        return self.norm_f(x)

    def forward(self, ids):
        return self.lm_head(self.hidden(ids)).float()
```

```python
from transformers import Mamba2Config, Mamba2ForCausalLM

REPO2 = "AntonV/mamba2-130m-hf"
if SMOKE:
    small2 = Mamba2Config(
        vocab_size=50288,
        hidden_size=64,
        num_heads=4,
        head_dim=32,
        state_size=16,
        n_groups=1,
        num_hidden_layers=2,
        chunk_size=16,
    )
    torch.manual_seed(0)
    reference2 = Mamba2ForCausalLM(small2).eval()
    mamba2_config = small2.to_dict()
    state = {k.removeprefix("backbone."): v for k, v in reference2.state_dict().items()}
else:
    reference2 = Mamba2ForCausalLM.from_pretrained(REPO2, dtype=torch.float32).eval()
    mamba2_config = json.load(open(hf_hub_download(REPO2, "config.json")))
    state = load_file(hf_hub_download(REPO2, "model.safetensors"))
    state = {k.removeprefix("backbone."): v for k, v in state.items()}
state.setdefault("lm_head.weight", state["embeddings.weight"])
mamba2 = Mamba2(mamba2_config)
mamba2.load_state_dict(state, strict=True)
mamba2.eval()
with torch.no_grad():
    gap = (mamba2(ids) - reference2(ids).logits).abs().max()
print("Mamba-2, max difference from Hugging Face:", f"{gap:.1e}")
for key in ["num_heads", "head_dim", "state_size", "chunk_size"]:
    print(f"{key:12} {mamba2_config[key]}")
del reference2
```

<pre class="tfs-printed" markdown="0"><code>Mamba-2, max difference from Hugging Face: 3.1e-04
num_heads    24
head_dim     64
state_size   128
chunk_size   256</code></pre>

Теперь посмотрим на матрицу внимания, которую Mamba-2 никогда не выписывает. Для предложения об Амундсене и одной головы среднего слоя вычислим $$M_{ts} = c_t^{\top} b_s\, e^{a(\Delta_{s+1} + \dots + \Delta_t)}\, \Delta_s$$, а рядом поставим внимание одной из голов Pythia-160m на тех же токенах. Но сначала проверка: умножим матрицу на значения головы и сравним с тем, что даёт сканирование.

```python
layer2 = len(mamba2.layers) // 2
mixer2 = mamba2.layers[layer2].mixer
mixer2.keep = True
with torch.no_grad():
    mamba2(ids)
mixer2.keep = False
u, step, a, b, c = mixer2.parts
head = 0
L = ids.shape[1]
decay = torch.exp(segment_sums(step[0, :, head] * a[head]))  # (L, L)
M = (c[0, :, head] @ b[0, :, head].T) * decay * step[0, None, :, head]
y_matrix = M @ u[0, :, head]
y_scan = ssd(u * step[..., None], step * a, b, c, mixer2.chunk)[0, :, head]
print("matrix form against the chunked scan:", f"{(y_matrix - y_scan).abs().max():.1e}")
```

<pre class="tfs-printed" markdown="0"><code>matrix form against the chunked scan: 7.6e-06</code></pre>

```python
from transformers import AutoModelForCausalLM

PYTHIA = (
    "EleutherAI/pythia-14m" if SMOKE else "EleutherAI/pythia-160m"
)  # 14m: same tokenizer, tiny
pythia = AutoModelForCausalLM.from_pretrained(
    PYTHIA, dtype=torch.float32, attn_implementation="eager"
).eval()
with torch.no_grad():
    attention = pythia(
        ids, output_attentions=True
    ).attentions  # one (1, heads, L, L) per layer
pythia_head = attention[len(attention) // 2][0, 0].numpy()

labels = [s.strip() or "␣" for s in tokens_of(ids)]
fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.0))
weights = M.abs().numpy()
weights = weights / weights.sum(
    axis=1, keepdims=True
)  # each row as a share, like attention
for ax, matrix, title in [
    (axes[0], weights, f"Mamba-2, layer {layer2}, head {head}: |M|, rows as shares"),
    (axes[1], pythia_head, f"Pythia-160m, layer {len(attention) // 2}, head 0: softmax"),
]:
    ax.imshow(np.sqrt(matrix), cmap=shades, vmin=0)
    ax.set_xticks(range(L), labels, rotation=90, fontsize=6)
    ax.set_yticks(range(L), labels, fontsize=6)
    ax.set_title(title, fontsize=9)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/10/ru/output-04.png" alt="Mamba-2 плавно забывает прошлое, Pythia смотрит на несколько избранных токенов. Слева матрица одной головы Mamba-2 из слоя 12, где каждая строка пересчитана в доли, справа внимание одной головы Pythia-160m из слоя 6. Строка отвечает токену, который смотрит, столбец — токену, на который смотрят, и чем темнее клетка, тем больше вес. Выше диагонали обе матрицы пусты. У Pythia во многих строках темнее всего самый первый токен" loading="lazy">

Обе матрицы нижнетреугольные, вперёд ни одна из моделей не подглядывает. Голова с softmax тратит внимание на несколько избранных токенов, и часто среди них оказывается первый, тот самый сток внимания из урока 6.

У матрицы Mamba-2 другая фактура. Каждая строка плавно затухает в прошлое, и прерывается эта плавность там, где шаг $$\Delta$$ велик, потому что большой шаг стирает всё, что было до него. Pythia заглядывает в справочник, Mamba-2 перебирает тускнеющие воспоминания. Что эта разница значит на деле, измерит следующий раздел.

## 9. Данные одни, механизмы разные
{: id="9-same-data-different-machinery"}

Пара Pythia-160m и mamba-130m годится для почти чистого эксперимента, насколько он вообще возможен с двумя готовыми моделями. У них одни и те же 300 миллиардов токенов Pile, один токенизатор, один и тот же контекст при обучении (2048 токенов) и примерно поровну параметров, если не считать эмбеддингов. Отличается только слой. Испытаний будет два.

**Чтение за пределами обучающей длины.** В уроке 9 модель с вращательными позициями срывалась с обрыва, едва текст становился длиннее, чем при обучении.

Pythia поворачивает четверть измерений каждой головы, а у Mamba позиций нет вообще, есть только порядок, в котором применяется рекуррентная формула. Измерим потерю по позициям на тех же книгах PG-19, что и в уроке 9:

```python
import pandas as pd

pg19 = pd.read_parquet(
    "hf://datasets/emozilla/pg19-test/data/test-00000-of-00001-29a571947c0b5ccc.parquet"
)
LENGTH = 512 if SMOKE else 8192
N_BOOKS = 2 if SMOKE else 6
book_ids = []
for text in pg19.text:
    t = tok(text[:120_000], return_tensors="pt").input_ids
    if t.shape[1] > LENGTH:
        book_ids.append(t[:, : LENGTH + 1])
    if len(book_ids) == N_BOOKS:
        break

for layer in mamba.layers:
    layer.mixer.scan = scan_parallel
mamba.to(device)
pythia.to(device)


@torch.no_grad()
def position_losses(model_logits, ids):
    logits = model_logits(ids[:, :-1].to(device))
    return F.cross_entropy(logits[0], ids[0, 1:].to(device), reduction="none").cpu()


curves = {"mamba-130m": torch.zeros(LENGTH), "Pythia-160m": torch.zeros(LENGTH)}
for ids_book in book_ids:
    curves["mamba-130m"] += position_losses(mamba, ids_book) / len(book_ids)
    curves["Pythia-160m"] += position_losses(
        lambda x: pythia(x).logits.float(), ids_book
    ) / len(book_ids)

fig, ax = plt.subplots(figsize=(7.4, 3.4))
width = max(4, LENGTH // 64)
for name, color in [("Pythia-160m", COLORS["muted"]), ("mamba-130m", COLORS["att"])]:
    smooth = np.convolve(curves[name].numpy(), np.ones(width) / width, mode="valid")
    ax.plot(smooth, color=color, linewidth=2, label=name)
ax.axvline(2048, color=COLORS["line"], linestyle="--", linewidth=1)
ax.set_xlabel("position in the book")
ax.set_ylabel("loss, nats per token")
ax.set_title(f"{len(book_ids)} PG-19 books, both trained on 2,048 tokens")
ax.legend(frameon=False)
plt.show()
for name in curves:
    inside = curves[name][1024:2048].mean().item()
    beyond = curves[name][-2048:].mean().item()
    print(f"{name:12} loss at 1–2k: {inside:.2f}, at the last 2k: {beyond:.2f}")
```

<img class="tfs-output" src="/assets/posts/arch/10/ru/output-05.png" alt="Pythia-160m срывается, не дойдя до трёх тысяч токенов, а mamba-130m читает дальше как ни в чём не бывало. Слева направо идут позиции в книге, снизу вверх растёт потеря в натах на токен, средняя по шести книгам, пунктир отмечает длину, на которой обучали обе модели. У Mamba потеря всё время держится около трёх, у Pythia подскакивает до семи, потом до десяти и остаётся выше семи" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>mamba-130m   loss at 1–2k: 3.05, at the last 2k: 3.16
Pythia-160m  loss at 1–2k: 3.22, at the last 2k: 7.65</code></pre>

Mamba читает текст вчетверо длиннее обучающего, а её потеря едва сдвигается. Ошибиться в позиции ей негде, у неё есть только состояние, которое обновляется дальше. Pythia упирается в ту же стену, что TinyLlama в уроке 9, и по той же причине: от вращательных пар требуют углов, которых при обучении не встречалось. В этом испытании состояние постоянного размера побеждает вчистую.

**Копирование.** Второе испытание требует ровно того, чего состояние постоянного размера обещать не может: повторить список случайных слов. Трансформер волен оглянуться на каждое показанное ему слово, а Mamba должна была заранее втиснуть их все в своё состояние.

В 2024 году Джеласси с соавторами обнаружили, что даже Pythia на 410 миллионов параметров находит номер в длинной телефонной книге лучше, чем Mamba на 2,8 миллиарда. Такой же разрыв виден и на нашей задаче, проще которой не придумать. В каждом промпте есть один разобранный пример, а за ним идёт список слов нужной длины. Ответ засчитывается, если все слова вернулись, и притом по порядку.

```python
import random

rng = random.Random(SEED)
words = sorted(
    {w.lower() for w in pg19.text.iloc[0].split() if w.isalpha() and 3 <= len(w) <= 7}
)


def copy_prompt(n_words):
    example = " ".join(rng.sample(words, 6))
    target = " ".join(rng.sample(words, n_words))
    text = f"Repeat the words exactly.\nWords: {example}\nRepeat: {example}\n\n"
    text += f"Words: {target}\nRepeat:"
    return text, target


@torch.no_grad()
def mamba_continue(model, ids, steps):
    states = empty_states(model)
    for t in range(ids.shape[1]):
        logits, states = model_step(model, ids[:, t].to(device), states)
    out = []
    for _ in range(steps):
        token = logits.argmax(-1)
        out.append(token.item())
        logits, states = model_step(model, token, states)
    return out


@torch.no_grad()
def pythia_continue(ids, steps):
    out = pythia.generate(
        ids.to(device), max_new_tokens=steps, do_sample=False, pad_token_id=tok.eos_token_id
    )
    return out[0, ids.shape[1] :].tolist()


copy_lengths = [5, 10] if SMOKE else [10, 25, 50, 100, 200]
COPY_TRIALS = 2 if SMOKE else 10
copied = {"mamba-130m": [], "Pythia-160m": []}
for n in copy_lengths:
    hits = {"mamba-130m": 0, "Pythia-160m": 0}
    for _ in range(COPY_TRIALS):
        text, target = copy_prompt(n)
        prompt = tok(text, return_tensors="pt").input_ids
        steps = len(tok(" " + target).input_ids) + 2
        said = {
            "mamba-130m": tok.decode(mamba_continue(mamba, prompt, steps)),
            "Pythia-160m": tok.decode(pythia_continue(prompt, steps)),
        }
        for name in hits:
            hits[name] += said[name].strip().startswith(target)
    for name in hits:
        copied[name].append(hits[name] / COPY_TRIALS)

fig, ax = plt.subplots(figsize=(7.2, 3.2))
for name, color in [("Pythia-160m", COLORS["muted"]), ("mamba-130m", COLORS["att"])]:
    ax.plot(copy_lengths, copied[name], color=color, marker="o", linewidth=2, label=name)
ax.set_xscale("log")
ax.set_xticks(copy_lengths, [str(n) for n in copy_lengths])
ax.set_ylim(-0.05, 1.05)
ax.set_xlabel("words to repeat")
ax.set_ylabel("lists repeated exactly")
ax.set_title(f"Repeating a list of random words, {COPY_TRIALS} lists per length")
ax.legend(frameon=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/10/ru/output-06.png" alt="На списках в 50 слов Mamba уже сдаётся, а Pythia ещё держится. Слева направо растёт число слов в списке, снизу вверх доля списков, повторённых точно; на каждую длину пришлось по десять списков. На 10 словах у mamba-130m это 0,8, у Pythia-160m 0,7, на 25 уже 0,2 против 0,4, на 50 ноль против 0,4, на 100 ноль против 0,1, а на 200 не справляется ни одна" loading="lazy">

На самых коротких списках модели идут рядом. Дальше Mamba быстро отстаёт и вскоре не может повторить ни одного списка. Pythia ещё справляется с частью длинных, потому что каждое нужное слово лежит у неё в кэше, стоит только оглянуться. Состоянию Mamba приходится держать весь список сразу в одном и том же количестве чисел, и чем список длиннее, тем меньше остаётся от каждого слова.

Переписчики при таком размере из обеих моделей неважные, и на самых длинных списках проваливаются обе. Но перевес на той же стороне, что и у Джеласси с соавторами на больших моделях. На таком размене и построена вся архитектура: состояние, которое не растёт, всего вместить не может.

Для большей части языка беды в этом нет, потому что прочитанное редко приходится вспоминать слово в слово. А там, где приходится, очень выручает даже небольшая добавка внимания.

## 10. Щепотка внимания
{: id="10-hybrids"}

Выбирать между Mamba и вниманием индустрия не стала и остановилась на смеси. Большинство слоёв рекуррентные, чтобы дёшево читать длинные тексты, и к ним добавлено несколько слоёв внимания, которые умеют найти что угодно.

В какой пропорции смешивать, измерили ещё в статье о Mamba-2, на модели в 350 миллионов параметров. Лучше всего перплексия получилась, когда на внимание заменили примерно один слой из десяти, и такая смесь обошла обе чистые архитектуры. А как сложены семь недавних моделей, видно по их конфигурациям. Каждая описывает расположение слоёв на свой лад, поэтому каждой понадобилась отдельная строка кода.

```python
def layout(repo):
    c = read_hybrid_config(repo)
    n = c.get("num_hidden_layers") or c.get("n_layer")
    if "hybrid_override_pattern" in c:  # Nemotron-H: M Mamba, * attention, - an MLP layer
        names = {"M": "ssm", "*": "attention", "-": "mlp"}
        return [names[ch] for ch in c["hybrid_override_pattern"]]
    if "layer_types" in c:  # Granite 4.0
        return ["attention" if "attention" in t else "ssm" for t in c["layer_types"]]
    if "layers_block_type" in c:  # Zamba2: "hybrid" layers add a shared attention block
        return ["attention" if t == "hybrid" else "ssm" for t in c["layers_block_type"]]
    if "attn_layer_period" in c:  # Jamba
        period, offset = c["attn_layer_period"], c["attn_layer_offset"]
        return ["attention" if i % period == offset else "ssm" for i in range(n)]
    if "full_attention_interval" in c:  # Qwen3-Next: Gated DeltaNet, then attention
        k = c["full_attention_interval"]
        return ["attention" if (i + 1) % k == 0 else "linear" for i in range(n)]
    if "linear_attn_config" in c:  # Kimi Linear: its attention layers are counted from 1
        full = c["linear_attn_config"]["full_attn_layers"]
        return ["attention" if i + 1 in full else "linear" for i in range(n)]
    if "attn_layer_idx" in c:  # Mamba-2 with attention, from the Mamba-2 paper
        return ["attention" if i in c["attn_layer_idx"] else "ssm" for i in range(n)]
    return ["ssm"] * n


def read_hybrid_config(repo):
    with open(hf_hub_download(repo, "config.json")) as f:
        c = json.load(f)
    return c.get("text_config", c)


HYBRIDS = [
    ("state-spaces/mamba2attn-2.7b", "Mamba-2 + attention, 2024"),
    ("ai21labs/Jamba-v0.1", "Jamba, AI21, 2024"),
    ("Zyphra/Zamba2-1.2B", "Zamba2, Zyphra, 2024"),
    ("nvidia/Nemotron-H-8B-Base-8K", "Nemotron-H, NVIDIA, 2025"),
    ("ibm-granite/granite-4.0-h-tiny", "Granite 4.0 H, IBM, 2025"),
    ("Qwen/Qwen3-Next-80B-A3B-Instruct", "Qwen3-Next, 2025"),
    ("moonshotai/Kimi-Linear-48B-A3B-Instruct", "Kimi Linear, 2025"),
]
layouts = {name: layout(repo) for repo, name in HYBRIDS}
colors = {
    "attention": COLORS["dec"],
    "ssm": COLORS["att"],
    "linear": COLORS["enc"],
    "mlp": COLORS["line"],
}
fig, ax = plt.subplots(figsize=(10.4, 3.6))
for row, kinds in enumerate(layouts.values()):
    for col, kind in enumerate(kinds):
        ax.add_patch(plt.Rectangle((col, -row - 0.4), 0.9, 0.8, color=colors[kind]))
ax.set_xlim(0, max(len(k) for k in layouts.values()))
ax.set_ylim(-len(layouts) + 0.4, 0.6)
ax.set_yticks([-i for i in range(len(layouts))], list(layouts))
ax.set_xlabel("layer")
for kind, label in [
    ("attention", "attention"),
    ("ssm", "Mamba"),
    ("linear", "linear attention"),
    ("mlp", "MLP only"),
]:
    ax.plot([], [], color=colors[kind], linewidth=8, label=label)
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18))
plt.show()

rows = []
for name, kinds in layouts.items():
    mixing = [k for k in kinds if k != "mlp"]
    rows.append(
        {
            "model": name,
            "layers that mix tokens": len(mixing),
            "attention": mixing.count("attention"),
            "share of attention": mixing.count("attention") / len(mixing),
        }
    )
table(pd.DataFrame(rows), digits=2)
```

<img class="tfs-output" src="/assets/posts/arch/10/ru/output-07.png" alt="В гибридных моделях слоёв внимания немного, и расставлены они по всей глубине. Каждая строка отведена одной модели, клетки идут от первого слоя к последнему. Красным отмечены слои внимания, фиолетовым Mamba, зелёным линейное внимание, серым слои с одним только MLP, какие есть у Nemotron-H. Гуще всего внимание стоит у Qwen3-Next и Kimi Linear, реже всего у Mamba-2 с вниманием и у Granite 4.0 H" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">layers that mix tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">attention</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">share of attention</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Mamba-2 + attention, 2024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.09</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Jamba, AI21, 2024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.12</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Zamba2, Zyphra, 2024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.16</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Nemotron-H, NVIDIA, 2025</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Granite 4.0 H, IBM, 2025</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3-Next, 2025</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Kimi Linear, 2025</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.26</td></tr></tbody></table></div>

Вниманию достаётся примерно от десятой доли слоёв до четверти: столько, сколько сочла лучшим статья о Mamba-2, или несколько больше. По глубине слои внимания распределены равномерно. Есть и два других решения.

Falcon-H1 от TII слоёв не чередует, внутри каждого у неё *параллельно* работают головы внимания и головы Mamba-2. А Qwen3-Next и Kimi Linear вместо Mamba берут другую рекуррентную формулу, дельта-правило с вентилем (gated delta rule), которое пишет в состояние разборчивее. Об этом семействе рассказывает [отдельная статья о гибридном внимании](https://modelsofmind.com/blog/2026/hybrid-attention/).

Впрочем, прижилось это не у всех. MiniMax поставила линейное внимание в большинство слоёв MiniMax-01, а в MiniMax-M2 передумала и вернула полное внимание в каждый слой.

## 11. Что даёт избирательность
{: id="11-what-selectivity-buys"}

В разделе 3 мы поверили на слово, что слой, у которого шаг, $$B$$ и $$C$$ зависят от токена, способен на то, чего не может стационарный: выудить из потока шума несколько токенов и сохранить только их. Пора это проверить на *избирательном копировании*, игрушечной задаче из статьи о Mamba.

Последовательность из 256 токенов почти целиком состоит из шума. На шестнадцати её позициях, выбранных наугад, стоят цветные токены, а цветов всего тоже шестнадцать. Затем идут шестнадцать меток (markers), и на них модель должна назвать цветные токены по порядку. Кто отвечает наугад, попадает один раз из шестнадцати.

Обучим с нуля две модели, в каждой по два слоя Mamba-2 шириной 64. Различаются они только одним. В первой шаг, $$B$$ и $$C$$ получаются из каждого токена, как в Mamba.

Во второй это выученные постоянные, одни на все токены. Из-за этого та часть слоя, что отвечает за пространство состояний, становится линейной и стационарной, какой была в S4. Все три величины `Mixer2` получает от своего метода `select`, и во второй модели подменён только этот метод.

```python
COLOURS, TO_COPY = 16, 16
MARKER = COLOURS + 1  # 0 is noise, 1 to 16 are the colours


def copying_batch(n, length):
    # TO_COPY coloured tokens at random places among `length` noise tokens, then markers
    where = torch.rand(n, length).argsort(dim=1)[:, :TO_COPY].sort(dim=1).values
    colours = torch.randint(1, COLOURS + 1, (n, TO_COPY))
    ids = torch.zeros(n, length + TO_COPY, dtype=torch.long)
    ids.scatter_(1, where, colours)
    ids[:, length:] = MARKER
    return ids, colours


class FixedMixer2(Mixer2):
    """The same layer with one step, B and C learned for all tokens, as in S4."""

    def __init__(self, c):
        super().__init__(c)
        self.b_fixed = nn.Parameter(torch.randn(self.groups * self.n) / self.n**0.5)
        self.c_fixed = nn.Parameter(torch.randn(self.groups * self.n) / self.n**0.5)

    def select(self, dt, b, c):
        step = F.softplus(self.dt_bias.float()).expand(dt.shape)
        return step, self.b_fixed.expand(b.shape), self.c_fixed.expand(c.shape)


def copier(mixer):
    c = dict(
        vocab_size=COLOURS + 2,
        hidden_size=64,
        num_heads=4,
        head_dim=32,
        state_size=32,
        n_groups=1,
        conv_kernel=4,
        num_hidden_layers=2,
        layer_norm_epsilon=1e-5,
        chunk_size=64,
    )
    torch.manual_seed(SEED)
    model = Mamba2(c, mixer)
    with torch.no_grad():  # Mamba's initialisation: several time scales, small steps
        for block in model.layers:
            m = block.mixer
            m.A_log.copy_(torch.log(torch.linspace(1, 16, m.heads)))
            step = torch.logspace(-3, -1, m.heads)
            m.dt_bias.copy_(step + torch.log(-torch.expm1(-step)))  # softplus inverse
    return model.to(device)


ids, colours = copying_batch(1, 64)
glyph = {0: "·", MARKER: "?"}
shown = " ".join(glyph.get(t, str(t)) for t in ids[0].tolist())
print("one sequence, 64 noise tokens shown as dots:")
print(shown[:94])
print(shown[94:])
print("the answer:", " ".join(map(str, colours[0].tolist())))
```

<pre class="tfs-printed" markdown="0"><code>one sequence, 64 noise tokens shown as dots:
13 · · · · 1 · 10 14 · 1 · · · · · 10 · · 2 · · · · · 7 · · · · · · · · · · 16 10 · 11 13 9 · 
· 2 · · · · · · · · · 2 · · · · · · · 16 · ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ?
the answer: 13 1 10 14 1 10 2 7 16 10 11 13 9 2 2 16</code></pre>

Отвечает модель так же, как языковая, на позицию вперёд: на последнем шумовом токене её выход называет первый цвет, а на каждой метке следующий. Обеим отпущено поровну: 6000 шагов по 64 последовательности, то есть по нескольку минут на T4.

```python
COPY_LENGTH = 64 if SMOKE else 256
COPY_STEPS = 40 if SMOKE else 6000


def copying_accuracy(model, length, n=512):
    ids, colours = copying_batch(n, length)
    with torch.no_grad():
        guess = model(ids.to(device))[:, length - 1 : length + TO_COPY - 1].argmax(-1)
    return (guess.cpu() == colours).float().mean().item()


def train_copier(mixer):
    model = copier(mixer)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=3e-3, total_steps=COPY_STEPS, pct_start=0.1
    )
    curve = []
    for step in range(1, COPY_STEPS + 1):
        ids, colours = copying_batch(64, COPY_LENGTH)
        logits = model(ids.to(device))[:, COPY_LENGTH - 1 : COPY_LENGTH + TO_COPY - 1]
        target = colours.to(device).reshape(-1)
        loss = F.cross_entropy(logits.reshape(-1, COLOURS + 2), target)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        schedule.step()
        if step % max(1, COPY_STEPS // 24) == 0:
            curve.append((step, copying_accuracy(model, COPY_LENGTH)))
    return model, curve


copiers, curves = {}, {}
for name, mixer in [("selective", Mixer2), ("fixed step, B and C", FixedMixer2)]:
    start = time.time()
    copiers[name], curves[name] = train_copier(mixer)
    print(f"{name:20} accuracy {curves[name][-1][1]:.3f}  in {time.time() - start:.0f} s")

fig, ax = plt.subplots(figsize=(6.4, 3.4))
for name, color in [("selective", COLORS["att"]), ("fixed step, B and C", COLORS["muted"])]:
    steps, accuracy = zip(*curves[name])
    ax.plot(steps, accuracy, color=color, marker="o", markersize=3, label=name)
ax.axhline(1 / COLOURS, color=COLORS["line"], linestyle=":", linewidth=1)
guess_y = 1 / COLOURS + 0.03
ax.text(COPY_STEPS, guess_y, "guessing", color=COLORS["muted"], ha="right", fontsize=9)
ax.set_ylim(0, 1.02)
ax.set_xlabel("training step")
ax.set_ylabel("coloured tokens copied")
ax.set_title(f"Selective copying, {COPY_LENGTH} tokens, two Mamba-2 layers")
ax.legend(frameon=False)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>selective            accuracy 0.997  in 235 s
fixed step, B and C  accuracy 0.065  in 231 s</code></pre>

<img class="tfs-output" src="/assets/posts/arch/10/ru/output-08.png" alt="Избирательная модель выучивает копирование почти без ошибок, а модель с постоянным шагом так и отвечает наугад. Слева направо идут шаги обучения, снизу вверх растёт доля верно скопированных цветных токенов. Избирательная модель проходит 0,9 после двух тысяч шагов и заканчивает рядом с единицей, модель с постоянными шагом, B и C остаётся на черте угадывания около 0,06" loading="lazy">

За отпущенное время избирательная модель выучивает задачу почти до последнего токена, а модель с постоянным шагом так и не отрывается от черты угадывания. В статье такой слой с постоянным шагом обучали намного дольше, и он дошёл примерно до половины, но не дальше. Как ни старайся, каждый токен ему приходится записывать в состояние одним и тем же способом, и шум тоже.

Почему у одной получается, а у другой нет? Ответ выдают шаги самой избирательной модели. Возьмём одну последовательность и для каждой позиции покажем шаг $$\Delta$$, который выбрал второй слой, в среднем по четырём его головам. Большой шаг записывает токен в состояние и гасит прежнее содержимое, а при шаге около нуля токен проходит, словно его и не было.

```python
model = copiers["selective"]
mixer = model.layers[1].mixer
mixer.keep = True
ids, colours = copying_batch(1, COPY_LENGTH)
with torch.no_grad():
    model(ids.to(device))
mixer.keep = False
chosen = mixer.parts[1][0].mean(-1).cpu().numpy()  # (positions,), the step of every token
kind = ids[0].numpy()

fig, ax = plt.subplots(figsize=(11, 2.8))
for which, color, label in [
    (kind == 0, COLORS["line"], "noise"),
    ((kind > 0) & (kind <= COLOURS), COLORS["dec"], "coloured"),
    (kind == MARKER, COLORS["data"], "marker"),
]:
    where = np.flatnonzero(which)
    ax.bar(where, chosen[where], width=1.0, color=color, label=label)
fixed = copiers["fixed step, B and C"].layers[1].mixer
fixed_step = F.softplus(fixed.dt_bias).mean().item()
ax.axhline(fixed_step, color=COLORS["muted"], linestyle="--", linewidth=1)
note = "the fixed model's step, the same for every token"
ax.text(2, fixed_step * 1.15, note, color=COLORS["muted"], fontsize=9)
ax.set_xlabel("position in the sequence")
ax.set_ylabel("step Δ, layer 2")
ax.set_title("What the selective model writes down: only the coloured tokens")
ax.legend(frameon=False, ncol=3, loc="upper left")
plt.show()
for name, which in [("coloured", (kind > 0) & (kind <= COLOURS)), ("noise", kind == 0)]:
    print(f"mean step on {name} tokens: {chosen[which].mean():.4f}")
```

<img class="tfs-output" src="/assets/posts/arch/10/ru/output-09.png" alt="Большие шаги избирательная модель приберегает для цветных токенов. Слева направо идут позиции в последовательности, снизу вверх растёт шаг Δ второго слоя. Красные столбики цветных токенов намного выше серых, шумовых, и лишь в самом начале шум тоже получает большие шаги. Пунктиром проведён шаг второй модели, один и тот же для всех токенов" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>mean step on coloured tokens: 0.3641
mean step on noise tokens: 0.0297</code></pre>

Какие токены важны, модели никто не говорил. Она сама научилась давать цветным большие шаги, а шумовым почти нулевые, чтобы шум проходил, не задевая состояния.

Исключение — самое начало, где большие шаги достаются и шуму. В состоянии ещё ничего нет, писать поверх пустоты можно сколько угодно, и у обучения ни разу не нашлось причины эти шаги уменьшить.

У модели с постоянным шагом он один на всё. Шум она записывает с тем же усердием, что и цвета, и шестнадцать цветов тонут в сотнях шумовых токенов.

Состоянию, которое открывается только ради важного, безразлично, сколько вокруг шума. Проверим: цветных токенов оставим шестнадцать, а шума возьмём в два, четыре и восемь раз больше, чем было при обучении.

```python
rows = []
for factor in [1, 2, 4, 8]:
    length = COPY_LENGTH * factor
    row = {"noise tokens": length}
    for name, model in copiers.items():
        row[name] = copying_accuracy(model, length, n=128)
    rows.append(row)
table(pd.DataFrame(rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">noise tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">selective</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">fixed step, B and C</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.997</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.068</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.999</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.060</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.992</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.061</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.841</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.068</td></tr></tbody></table></div>

Избирательную модель обучали на 256 токенах, но почти все цвета она копирует и при вчетверо большей длине: шум, который она пропускает мимо, почти ничего ей не стоит. Мешать он начинает только при восьмикратной длине, но и тогда большинство цветов скопировано верно. Избирательность здесь в своей стихии, ведь из длинного потока нужно сохранить совсем немногое.

Где кончаются её силы, мы видели в разделе 9. Если сохранить надо каждое слово длинного списка, состояния постоянного размера не хватает, и эту работу гибриды из раздела 10 передают вниманию.

## 12. Где Mamba прижилась
{: id="12-where-state-space-models-are-today"}

**Чистая Mamba большого размера.** В июле 2024 года Mistral выпустила Codestral Mamba 7B, а месяц спустя вышла Falcon Mamba 7B от TII. Из чистых моделей пространства состояний такого размера они первыми смогли тягаться с трансформерами на обычных тестах. Группа Гу и Дао в 2026 году дошла до Mamba-3, у которой состояние обновляется выразительнее, а декодирование идёт быстрее.

**Гибриды по умолчанию.** Там, где важны длинный контекст и дешёвая работа модели, до пользователей доходит смесь. В Jamba, Zamba2, Nemotron-H и Granite 4.0 H несколько слоёв внимания оставлены, чтобы вспоминать, а остальное отдано Mamba. Falcon-H1 держит то и другое в каждом слое.

AI21 примеряла к Jamba 1.5 вторую версию, Mamba-2, но оставила Mamba-1, которая рядом с вниманием работала лучше. Самая новая версия не всегда самый удачный напарник.

**За пределами текста.** Лучше всего моделям пространства состояний живётся там, где последовательность длинная, а алфавит простой: в ДНК, звуке и временных рядах.

Вот паспорт Mamba, с которой модели пространства состояний пришли в обработку языка, и семейное древо:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/10/ru/passport-light.png" width="760" alt="В паспорте Mamba нет ни внимания, ни позиций. Опубликована в декабре 2023 года, Альберт Гу из Университета Карнеги-Меллон и Три Дао из Принстонского университета, код и веса под лицензией Apache 2.0. Избирательная модель пространства состояний, без внимания и без MLP. Размеры от 130 млн до 2,8 млрд параметров. Предобучение: 300 млрд токенов набора Pile, контекст 2048. Состояние: в каждом слое mamba-130m 1536 каналов по 16 чисел и ещё окно из трёх входов. Позиций нет, порядок задаёт рекуррентная формула. Генерация: память и время одни и те же для каждого токена. Хороша для длинных последовательностей по линейной цене, быстрой генерации, ДНК и звука. Не годится, чтобы дословно вспоминать длинные куски, для этого к ней добавляют внимание" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/10/ru/passport-dark.png" width="760" alt="В паспорте Mamba нет ни внимания, ни позиций. Опубликована в декабре 2023 года, Альберт Гу из Университета Карнеги-Меллон и Три Дао из Принстонского университета, код и веса под лицензией Apache 2.0. Избирательная модель пространства состояний, без внимания и без MLP. Размеры от 130 млн до 2,8 млрд параметров. Предобучение: 300 млрд токенов набора Pile, контекст 2048. Состояние: в каждом слое mamba-130m 1536 каналов по 16 чисел и ещё окно из трёх входов. Позиций нет, порядок задаёт рекуррентная формула. Генерация: память и время одни и те же для каждого токена. Хороша для длинных последовательностей по линейной цене, быстрой генерации, ДНК и звука. Не годится, чтобы дословно вспоминать длинные куски, для этого к ней добавляют внимание" loading="lazy">

<img class="tfs-figure tfs-light" src="/assets/posts/arch/10/ru/family-light.png" width="760" alt="На семейном древе выделены Mamba и гибриды, десятый урок курса. Девять первых уроков, от BERT до длинного контекста, уже пройдены, впереди Whisper и модели не только для текста" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/10/ru/family-dark.png" width="760" alt="На семейном древе выделены Mamba и гибриды, десятый урок курса. Девять первых уроков, от BERT до длинного контекста, уже пройдены, впереди Whisper и модели не только для текста" loading="lazy">

## Источники
{: id="references"}

1. {:#ref-1} Kalman, R. E. (1960). [A new approach to linear filtering and prediction problems](https://doi.org/10.1115/1.3662552). *Journal of Basic Engineering*, 82(1), 35–45.
2. {:#ref-2} Gu, A., Goel, K., & Ré, C. (2022). [Efficiently modeling long sequences with structured state spaces](https://arxiv.org/abs/2111.00396). *ICLR 2022*.
3. {:#ref-3} Gu, A., & Dao, T. (2023). [Mamba: linear-time sequence modeling with selective state spaces](https://arxiv.org/abs/2312.00752). arXiv:2312.00752.
4. {:#ref-4} Dao, T., & Gu, A. (2024). [Transformers are SSMs: generalized models and efficient algorithms through structured state space duality](https://arxiv.org/abs/2405.21060). *ICML 2024*.
5. {:#ref-5} Biderman, S., Schoelkopf, H., Anthony, Q., et al. (2023). [Pythia: a suite for analyzing large language models across training and scaling](https://arxiv.org/abs/2304.01373). *ICML 2023*.
6. {:#ref-6} Jelassi, S., Brandfonbrener, D., Kakade, S. M., & Malach, E. (2024). [Repeat after me: Transformers are better than state space models at copying](https://arxiv.org/abs/2402.01032). arXiv:2402.01032.
7. {:#ref-7} Arora, S., Eyuboglu, S., Timalsina, A., et al. (2023). [Zoology: measuring and improving recall in efficient language models](https://arxiv.org/abs/2312.04927). arXiv:2312.04927.
8. {:#ref-8} Lieber, O., Lenz, B., Bata, H., et al. (2024). [Jamba: a hybrid Transformer–Mamba language model](https://arxiv.org/abs/2403.19887). arXiv:2403.19887.
9. {:#ref-9} Hillis, W. D., & Steele, G. L. (1986). [Data parallel algorithms](https://doi.org/10.1145/7902.7903). *Communications of the ACM*, 29(12), 1170–1183.
{: .tfs-refs}

{% endraw %}
