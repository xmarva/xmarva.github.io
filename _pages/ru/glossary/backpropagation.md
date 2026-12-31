---
layout: term
permalink: /ru/glossary/backpropagation/
term: backpropagation
title: "Обратное распространение ошибки"
aka: "Backpropagation, backprop, обратный проход"
seo_title: "Обратное распространение ошибки на простом примере"
seo_description: "Обратное распространение ошибки находит, насколько каждый вес нейросети виноват в ошибке. Маленькая сеть, посчитанная вручную, и проверка в PyTorch."
answer: "Обратное распространение ошибки — это способ узнать, насколько каждый вес нейросети виноват в её ошибке. Веса — это числа, которые сеть выучивает. Вычисление идёт от ответа назад к началу сети и для каждого веса находит, как изменится ошибка, если он чуть-чуть вырастет. Весов могут быть миллиарды, и на всех хватает одного прохода."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Один шаг обучения модели, которая переводит тексты, от ошибки до новых весов"
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Почему нормализация помогает градиентам дойти до первых слоёв"
sources:
  - "Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0). Nature, 323, 533–536."
  - "Linnainmaa, S. (1976). [Taylor expansion of the accumulated rounding error](https://doi.org/10.1007/BF01931367). BIT, 16(2), 146–160."
near: [gradient-descent, gradient-clipping, residual-connection, adam]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-backpropagation.png
og_image_alt: "Обратное распространение ошибки на простом примере"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/backpropagation.liquid %}

## Сеть из двух весов

Вот самая маленькая сеть, на которой видна идея. Она умножает вход на вес $$a$$, заменяет отрицательные числа нулём (это функция [ReLU](/glossary/relu/)) и умножает результат на вес $$b$$. На входе 2, верный ответ 10, а в начале $$a = 1{,}5$$ и $$b = 2$$.

Сначала идём вперёд.

$$2 \xrightarrow{\times 1{,}5} 3 \xrightarrow{\text{ReLU}} 3 \xrightarrow{\times 2} 6$$

Сеть ответила 6, а надо было 10. Ошибкой будем считать квадрат разности, это 16.

Теперь ищем виноватых. Идём обратно и на каждом шаге спрашиваем, как ошибка зависит от одного из чисел. Результат говорит, во сколько раз изменение ошибки больше изменения этого числа. Например, −8 значит, что если ответ сети вырастет на 0,01, ошибка уменьшится примерно на 0,08.

| Шаг | Как ошибка зависит… | Результат |
|---|---|---|
| 1 | от ответа сети, 6. Ошибка — это квадрат разности, а [производная](/glossary/derivative/) квадрата — удвоенное число, которое возводили в квадрат. | 2 · (6 − 10) = −8 |
| 2 | от веса $$b$$. Ответ сети — это $$b$$, умноженное на 3. | −8 · 3 = −24 |
| 3 | от числа 3 внутри. Ответ сети — это оно, умноженное на $$b$$, то есть на 2. | −8 · 2 = −16 |
| 4 | от веса $$a$$. Число внутри — это $$a$$, умноженное на 2, а положительные числа ReLU не меняет. | −16 · 2 = −32 |

Каждый шаг, кроме первого, берёт результат одного из предыдущих и умножает его ещё на одно число. Это [цепное правило](/glossary/chain-rule/), или правило производной сложной функции.

Числа для весов, −32 и −24, вместе называют [градиентом](/glossary/gradient/). Оба отрицательные, значит, если веса вырастут, ошибка уменьшится. Увеличить нужно оба, и $$a$$ влияет сильнее. Сверимся с программой.

```python
import torch

# a network of two weights: multiply, cut the negatives off, multiply again
x, right = 2.0, 10.0
a, b = torch.tensor(1.5, requires_grad=True), torch.tensor(2.0, requires_grad=True)

inner = torch.relu(a * x)     # forward: 3
answer = b * inner            # forward: 6
error = (answer - right) ** 2  # forward: 16

# backward, by hand, from the end to the beginning
d_answer = 2 * (answer - right)     # how the error depends on the answer
d_b = d_answer * inner              # the share of the weight b
d_inner = d_answer * b              # what is passed further back
d_a = d_inner * (inner > 0) * x     # the share of the weight a
print("by hand", d_a.item(), d_b.item())

error.backward()                    # the same, done by PyTorch
print("PyTorch", a.grad.item(), b.grad.item())
```

<pre class="gl-out" markdown="0"><code>by hand -32.0 -24.0
PyTorch -32.0 -24.0</code></pre>

Первое число в строке относится к весу $$a$$, второе к $$b$$. Верхняя строка (*by hand*) посчитана вручную, а PyTorch, библиотеке для нейросетей на Python, хватило одной команды, `backward()`.

## Почему не проверить веса по одному

Можно ведь и проще. Чуть-чуть изменить один вес, посчитать ошибку заново и взяться за следующий. Можно, только для миллиона весов это миллион проходов через сеть.

```python
import time
import torch
from torch import nn

torch.manual_seed(0)
net = nn.Sequential(nn.Linear(64, 1000), nn.ReLU(), nn.Linear(1000, 1000), nn.ReLU(),
                    nn.Linear(1000, 10))
x, y = torch.randn(100, 64), torch.randint(0, 10, (100,))
weights = sum(w.numel() for w in net.parameters())

def seconds(work, times=50):
    start = time.perf_counter()
    for _ in range(times):
        work()
    return (time.perf_counter() - start) / times

def forward():
    with torch.no_grad():
        return nn.functional.cross_entropy(net(x), y)

def both():
    nn.functional.cross_entropy(net(x), y).backward()

forward(), both()
one, pair = seconds(forward), seconds(both)
print(f"{weights:,} weights")
print(f"nudging the weights one by one: {weights * one / 60:.0f} minutes")
print(f"backpropagation: {pair * 1000:.1f} milliseconds, {pair / one:.1f} forward passes")
```

<pre class="gl-out" markdown="0"><code>1,076,010 weights
nudging the weights one by one: 26 minutes
backpropagation: 4.9 milliseconds, 3.3 forward passes</code></pre>

В этой сети 1 076 010 весов (*weights*). Менять их по одному (*nudging one by one*) пришлось бы 26 минут. Время расчётное, программа измеряет один проход и умножает его на число весов. С обратным распространением путь вперёд вместе с обратным занимает 4,9 миллисекунды, примерно как три прохода вперёд (*forward passes*).

Выигрыш даёт порядок вычислений. Число −8 из первого шага нужно всем весам, а считают его один раз. Так же и с остальными: каждое находят однажды, и им пользуются все веса, которые стоят ближе к началу.

## Чего стоит дорога назад

Платят за неё памятью. На обратном пути сети нужны числа, которые получились на пути вперёд, например тройка из нашего примера, и держать их приходится до конца шага. Поэтому обучение занимает гораздо больше памяти, чем работа готовой сети.

Есть и вторая трудность. То, что передают назад, умножается на каждом слое, то есть этапе обработки. Если числа каждый раз уменьшаются, до первых слоёв доходят крохи, и эти слои почти ничему не учатся. С этим помогают [остаточные связи](/glossary/residual-connection/), которые прибавляют вход слоя к его результату, и [нормализация](/glossary/layernorm/), которая приводит числа к одному масштабу. Если же числа на каждом слое растут, поправки становятся огромными. Тогда ставят предел для размера поправки, это [ограничение градиента](/glossary/gradient-clipping/).

## Чего обратное распространение не делает

Его часто путают с оптимизатором, например с [Adam](/glossary/adam/). Обратное распространение только находит, в какую сторону менять каждый вес и насколько сильно от него зависит ошибка. Сам шаг делает оптимизатор.

## Откуда взялось обратное распространение

Математики знали этот способ ещё до того, как нейросети стали популярны. В 1970-х годах Сеппо Линнайнмаа описал его для вычислений на компьютере. Известным он стал в 1986 году, когда Дэвид Румельхарт, Джеффри Хинтон и Рональд Уильямс показали в журнале Nature, что обученные так сети сами находят в данных то, что важно для ответа.
