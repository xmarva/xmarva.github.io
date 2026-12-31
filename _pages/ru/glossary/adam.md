---
layout: term
permalink: /ru/glossary/adam/
term: adam
title: "Adam"
aka: "Адам, adaptive moment estimation"
seo_title: "Adam, оптимизатор со своим шагом для каждого веса"
seo_description: "Как работает оптимизатор Adam, простыми словами. Зачем он помнит прошлые градиенты, что значат его настройки и чем он лучше обычного спуска. С кодом."
answer: "Adam — это самый распространённый способ обучать нейросети. Сеть учится, понемногу поправляя свои веса, то есть числа, с которыми работает, и Adam подбирает каждому весу свой размер шага. Он помнит, куда и как сильно этот вес толкали в последнее время. Вес, который толкают всё время в одну сторону, идёт полным шагом, а тот, который дёргают туда и обратно, еле движется."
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
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/adam.liquid %}

## Зачем каждому весу свой шаг

Для каждого веса считают градиент, то есть смотрят, как изменится ошибка сети, если этот вес чуть-чуть увеличить. Потом вес двигают в обратную сторону, и ошибка уменьшается. Самое простое правило, [градиентный спуск](/glossary/gradient-descent/), умножает градиент на [скорость обучения](/glossary/learning-rate/), одно заранее выбранное число на всю сеть.

Но у одного веса градиент бывает тысяча, а у другого тысячная. Скорость, удобная первому, второго не сдвинет с места, а удобная второму зашвырнёт первый неизвестно куда.

Adam запоминает, какими градиенты были раньше. Для каждого веса он хранит два средних.

$$m \leftarrow \beta_1 m + (1 - \beta_1)\, g \qquad v \leftarrow \beta_2 v + (1 - \beta_2)\, g^2$$

Стрелка значит, что число слева заменяют тем, что стоит справа, а $$g$$ — это новый градиент. Среднее последних градиентов $$m$$ показывает, в какую сторону вес толкают, а среднее их квадратов $$v$$ показывает, с какой силой это обычно делают. Настройки $$\beta_1 = 0{,}9$$ и $$\beta_2 = 0{,}999$$ говорят, как медленно забывается прошлое. Первое среднее помнит примерно десять последних шагов, второе тысячу. Из этих двух чисел складывается шаг.

$$w \leftarrow w - \eta \, \frac{m}{\sqrt{v} + \epsilon}$$

Вес $$w$$ сдвигают на первое среднее, делённое на корень из второго и умноженное на скорость $$\eta$$. Крошечное $$\epsilon$$ спасает от деления на ноль.

## Три веса

Дадим Adam три веса с разными градиентами и посмотрим, как далеко каждый уйдёт за десять шагов.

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

В каждой строке сдвиг одного веса, сначала при обычном спуске (*plain descent*), потом с Adam. Скорость у обоих 0,001, а минус значит, что вес уменьшился.

Первый вес каждый раз (*each time*) получает градиент 1000, второй 0,001. Обычный спуск сдвинул первый на 10, а второй на 0,00001, в миллион раз меньше. С Adam оба ушли на 0,01, то есть на десять шагов по 0,001. Величина градиента стоит и сверху, и снизу, поэтому сокращается, как одинаковые множители в дроби, и остаётся только направление.

Третий вес толкают то на 5, то на −5, по очереди (*in turn*). Обычный спуск сдвигает его на 0,005 туда, потом на столько же обратно, и через десять шагов вес стоит, где стоял (−0.00000 — это просто ноль). У Adam первое среднее здесь близко к нулю, а второе большое, и вес сдвигается на 0,00155, примерно в шесть раз меньше остальных. Когда поправки спорят друг с другом, Adam идёт мелкими шагами.

Одной строки программы в формулах выше нет. Оба средних начинаются с нуля и поначалу слишком малы, поэтому их делят на число, которое это исправляет.

## Где он помогает

Теперь нарочно сделаем задачу, в которой весам нужны разные шаги. Сеть читает рукописные цифры, но чем ближе точка к концу картинки, тем она слабее, и последняя в тысячу раз слабее первой.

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

*SGD* — это обычный спуск по случайным порциям примеров, *rate* — скорость, *right answers* — верные ответы. Лучшая из трёх скоростей дала ему 50 %, а Adam доходит до 87 %. Веса, которые работают со слабыми точками, получают маленькие градиенты, и обычный спуск их почти не сдвигает.

В языковой модели слабые точки заводятся сами, это редкие слова. Веса, связанные с редким словом, получают градиент, только когда оно встречается, а веса частого слова получают его постоянно.

## Чего это стоит

Adam хранит ещё по два числа на каждый вес. Для модели с 8 миллиардами весов это 64 ГБ сверх остального, если число занимает 4 байта. Отчасти поэтому для обучения нужно гораздо больше памяти, чем для работы с готовой моделью.

Скорость всё равно выбирать вам. В PyTorch она равна 0,001, если не указать другую. Для больших моделей её обычно берут меньше и в начале обучения постепенно поднимают с нуля, это называется [разогревом](/glossary/warmup/).

Adam предложили в 2014 году Дидерик Кингма и Джимми Ба. Сейчас большие модели чаще обучают его разновидностью, [AdamW](/glossary/adamw/). Среди более новых способов есть [Muon](/glossary/muon/), который рассчитывает поправку сразу для всей таблицы весов.
