---
layout: term
permalink: /ru/glossary/adam/
term: adam
title: "Adam"
aka: "Адам, adaptive moment estimation"
seo_title: "Adam, оптимизатор со своим шагом для каждого веса"
seo_description: "Как работает оптимизатор Adam, простыми словами. Зачем он помнит прошлые градиенты, что значат его настройки и чем он лучше обычного спуска. С кодом."
answer: "Adam вместе со своими разновидностями — самый распространённый способ обучать нейросети, то есть программы, которые учатся на примерах. Сеть учится, поправляя свои веса, числа, с которыми работает, и Adam решает, какой величины будет каждая поправка. Для каждого веса он помнит, в какую сторону и насколько сильно его поправляли в последнее время. Вес, который поправляют всё время в одну сторону, движется на полной скорости, а тот, который поправляют то туда, то обратно, движется гораздо медленнее."
draw:
  label: "Доля верных ответов одной сети, обученной обычным спуском и Adam, по три скорости. Обычный спуск 22, 50 и 38 %. Adam 58, 87 и 85 %."
  rows:
    - { name: "спуск, 0,03", width: 22, text: "22 %", rest: true }
    - { name: "спуск, 0,3", width: 50, text: "50 %", rest: true }
    - { name: "спуск, 3", width: 38, text: "38 %", rest: true }
    - { name: "Adam, 0,001", width: 58, text: "58 %" }
    - { name: "Adam, 0,01", width: 87, text: "87 %" }
    - { name: "Adam, 0,1", width: 85, text: "85 %" }
  note: "Доля верных ответов одной и той же сети после одинакового числа шагов. Её обучали обычным градиентным спуском и Adam. Числа слева — это скорости обучения, для каждого способа попробовали три."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Adam при обучении модели, которая переводит тексты"
  - url: /blog/2026/transformers-from-scratch-06-sweeps/
    why: "Какую скорость и какой разогрев выбрать, проверка на серии запусков"
sources:
  - "Kingma, D. P., & Ba, J. (2014). [Adam: a method for stochastic optimization](https://arxiv.org/abs/1412.6980). ICLR 2015."
  - "Loshchilov, I., & Hutter, F. (2017). [Decoupled weight decay regularization](https://arxiv.org/abs/1711.05101). ICLR 2019."
near: [adamw, gradient-descent, learning-rate, muon]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-adam.png
og_image_alt: "Adam, оптимизатор со своим шагом для каждого веса"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Как он работает

Правило, по которому меняют веса, называют оптимизатором. Самый простой — [градиентный спуск](/glossary/gradient-descent/). В нём шаг — это градиент, умноженный на [скорость обучения](/glossary/learning-rate/), заранее выбранное число, которое задаёт размер шагов. Градиент показывает, как меняется ошибка сети, если вес чуть-чуть увеличить. Поэтому вес двигают в обратную сторону, и ошибка уменьшается. У разных весов градиенты бывают очень разными, у одного тысяча, у другого тысячная, и одна скорость не подойдёт обоим.

Adam хранит для каждого веса два средних.

$$m \leftarrow \beta_1 m + (1 - \beta_1)\, g \qquad v \leftarrow \beta_2 v + (1 - \beta_2)\, g^2$$

Здесь $$g$$ — новый градиент. Число $$m$$ — среднее последних градиентов, оно показывает направление. Число $$v$$ — среднее их квадратов, оно показывает, насколько они обычно велики. Настройки $$\beta_1 = 0{,}9$$ и $$\beta_2 = 0{,}999$$ говорят, как медленно забывается прошлое. Первое среднее помнит примерно десять последних шагов, второе — тысячу.

$$w \leftarrow w - \eta \, \frac{m}{\sqrt{v} + \epsilon}$$

Здесь $$w$$ — вес, а стрелки значат, что число слева заменяют тем, что стоит справа. Шаг — это первое среднее, делённое на корень из второго и умноженное на скорость $$\eta$$. Крошечное число $$\epsilon$$ нужно, чтобы не пришлось делить на ноль.

## Три веса

Дадим Adam три веса с разными градиентами и посмотрим, насколько сдвинется каждый за десять шагов.

```python
import math

def adam(gradients, rate=0.001, keep=0.9, keep_size=0.999, tiny=1e-8):
    mean = size = weight = 0
    for step, g in enumerate(gradients, start=1):
        # where the gradient usually points, and how large it usually is
        mean = keep * mean + (1 - keep) * g
        size = keep_size * size + (1 - keep_size) * g * g
        # both start from zero, and at first this makes them too small
        m, s = mean / (1 - keep ** step), size / (1 - keep_size ** step)
        weight -= rate * m / (math.sqrt(s) + tiny)
    return weight

for name, gradients in (("1000 each time", [1000] * 10),
                        ("0.001 each time", [0.001] * 10),
                        ("5 and -5 in turn", [5, -5] * 5)):
    plain = -0.001 * sum(gradients)
    print(f"{name:16}  plain descent {plain:9.5f}   Adam {adam(gradients):8.5f}")
```

<pre class="gl-out" markdown="0"><code>1000 each time    plain descent -10.00000   Adam -0.01000
0.001 each time   plain descent  -0.00001   Adam -0.01000
5 and -5 in turn  plain descent  -0.00000   Adam -0.00155</code></pre>

В каждой строке видно, насколько изменился один вес. Минус значит, что он уменьшился.

Первый вес каждый раз получает градиент 1000, второй 0,001 (*each time* — «каждый раз»). Скорость обучения у обоих способов 0,001. При обычном спуске (*plain descent*) первый сдвинулся на 10, а второй на 0,00001, в миллион раз меньше. С Adam оба сдвинулись на 0,01, то есть на десять шагов по 0,001. При делении величина градиента сокращается, как одинаковые множители в дроби, и остаётся только направление.

Третий вес получает по очереди 5 и −5 (*in turn* — «по очереди»). Обычный спуск сдвигает его на 0,005 в одну сторону, а потом на столько же обратно, и после десяти шагов вес там же, где был, −0.00000 — это просто ноль. Adam сдвинул его на 0,00155, примерно в шесть раз меньше, чем остальные, потому что среднее у него близко к нулю, а обычная величина большая. Если поправки противоречат друг другу, Adam делает маленькие шаги.

Одной строки программы в формулах выше нет. Оба средних начинаются с нуля и на первых шагах слишком малы, поэтому их делят на число, которое это исправляет.

## Где он помогает

Нарочно сделаем задачу, в которой весам нужны разные шаги. Сеть читает рукописные цифры, но чем ближе точка к концу картинки, тем она слабее, и последняя в тысячу раз слабее первой.

```python
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

digits = load_digits()
scale = torch.logspace(0, -3, 64)  # the last inputs are a thousand times weaker
x = torch.tensor(digits.data / 16, dtype=torch.float32) * scale
y = torch.tensor(digits.target)
x, x_new, y, y_new = train_test_split(x, y, train_size=1000, random_state=0)

for name, rates in (("SGD", (0.03, 0.3, 3)), ("Adam", (0.001, 0.01, 0.1))):
    for rate in rates:
        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
        optimizer = getattr(torch.optim, name)(net.parameters(), lr=rate)
        for epoch in range(20):
            for part in torch.randperm(1000).split(50):
                optimizer.zero_grad()
                nn.functional.cross_entropy(net(x[part]), y[part]).backward()
                optimizer.step()
        right = (net(x_new).argmax(dim=-1) == y_new).float().mean()
        print(f"{name:4} rate {rate:5}   right answers {right:.0%}")
```

<pre class="gl-out" markdown="0"><code>SGD  rate  0.03   right answers 22%
SGD  rate   0.3   right answers 50%
SGD  rate     3   right answers 38%
Adam rate 0.001   right answers 58%
Adam rate  0.01   right answers 87%
Adam rate   0.1   right answers 85%</code></pre>

*SGD* — это стохастический градиентный спуск, то есть обычный спуск по случайным порциям примеров, а *rate* — скорость. Из трёх скоростей, которые мы попробовали, лучшая дала ему 50 % верных ответов (*right answers*), а Adam доходит до 87 %. Веса, которые работают со слабыми точками, получают маленькие градиенты, и обычный спуск их почти не сдвигает.

В языковой модели похожее происходит само собой. Веса, связанные с редким словом, получают градиент, только когда оно встречается, а веса частого слова получают его постоянно.

## Чего это стоит

Adam хранит ещё по два числа на каждый вес. Для модели с 8 миллиардами весов это 64 ГБ сверх остального, если число занимает 4 байта. Это одна из причин, почему для обучения нужно гораздо больше памяти, чем для работы с готовой моделью.

Скорость всё равно нужно выбирать. В PyTorch она равна 0,001, если не указать другую, а для больших моделей её обычно берут меньше и в начале постепенно увеличивают с нуля, это называется [разогревом](/glossary/warmup/).

Adam предложили в 2014 году Дидерик Кингма и Джимми Ба. Сейчас большие модели чаще обучают его разновидностью, [AdamW](/glossary/adamw/). Среди более новых способов есть [Muon](/glossary/muon/), который рассчитывает поправку для всей таблицы весов как единого целого.
