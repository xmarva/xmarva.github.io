---
layout: term
permalink: /ru/glossary/mixed-precision/
term: mixed-precision
title: "Смешанная точность"
aka: "Mixed precision, AMP"
seo_title: "Смешанная точность, обучение нейросети в 16 битах"
seo_description: "Смешанная точность хранит большинство чисел нейросети в 16 битах, а самые чувствительные в 32. Почему в одних 16 битах обучение встаёт, с кодом на PyTorch."
answer: "Смешанная точность — это способ обучать нейросети, при котором большую часть вычислений делают с короткими числами в 16 бит, а там, где важна точность, берут длинные, в 32 бита. Короткие числа занимают вдвое меньше памяти, и видеокарты умножают их намного быстрее. Но некоторые поправки при обучении такие маленькие, что если прибавить их к короткому числу, оно не изменится. Поэтому сами веса, то есть числа, которые сеть выучивает, хранят в 32 битах."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Смешанная точность при обучении модели, которая переводит тексты, с графиком её градиентов"
  - url: /blog/2025/inference-optimization/
    why: "Какие бывают короткие числа и сколько памяти они экономят"
sources:
  - "Micikevicius, P., Narang, S., Alben, J., et al. (2017). [Mixed precision training](https://arxiv.org/abs/1710.03740). ICLR 2018."
  - "Kalamkar, D., Mudigere, D., Mellempudi, N., et al. (2019). [A study of BFLOAT16 for deep learning training](https://arxiv.org/abs/1905.12322). arXiv."
near: [number-formats, backpropagation, adam, learning-rate]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-mixed-precision.png
og_image_alt: "Смешанная точность, обучение нейросети в 16 битах"
last_modified_at: 2026-12-29
---

{% include glossary/art/ru/mixed-precision.liquid %}

## Что теряет короткое число

Компьютер хранит дробь в определённом числе битов, то есть нулей и единиц. В нейросетях их обычно 32, и такой формат называется float32. Коротких форматов, по 16 бит, два. Первый, float16, точнее, но не может хранить очень большие и очень маленькие числа. Второй, bfloat16, охватывает почти такой же диапазон, как float32, но сохраняет только две-три значащие цифры. Подробнее о них на странице о [форматах чисел](/glossary/number-formats/).

Посмотрим, что будет с обучением, если все числа 16-битные.

```python
import torch

update = 0.0001
for name in ("float32", "float16", "bfloat16"):
    kind = getattr(torch, name)
    weight = torch.tensor(1.0, dtype=kind)
    for step in range(1000):
        weight += update                     # a thousand small steps
    tiny = torch.tensor(1e-8, dtype=kind)    # a small gradient
    large = torch.tensor(70_000, dtype=kind)
    print(f"{name:8} 1 + 1000 steps = {weight.item():.4f}   1e-8 is {tiny.item():.0e}",
          f"  70,000 is {large.item():,.0f}")
```

<pre class="gl-out" markdown="0"><code>float32  1 + 1000 steps = 1.1000   1e-8 is 1e-08   70,000 is 70,000
float16  1 + 1000 steps = 1.0000   1e-8 is 0e+00   70,000 is inf
bfloat16 1 + 1000 steps = 1.0000   1e-8 is 1e-08   70,000 is 70,144</code></pre>

Первый столбец — вес, который начинает с 1 и тысячу раз увеличивается на 0,0001. В float32 получается 1,1. В обоих коротких форматах он так и остаётся 1, потому что соседние числа, которые они могут записать, стоят слишком далеко друг от друга, и 1,0001 каждый раз округляется обратно до 1. Веса такой величины не сдвинулись бы с места, хотя поправки у них верные.

Второй столбец — маленький градиент, то есть число, которое показывает, как поправить вес. Он равен 0,00000001, Python записывает это как `1e-08`. В float16 он превращается в ноль, `0e+00`. Третий — число 70 000, оно слишком велико для float16 и становится бесконечностью (`inf`), а bfloat16 хранит его как 70 144.

## Что хранят в 32 битах

Поэтому работу делят. Умножения на большие таблицы весов занимают почти всё время, и небольшая погрешность там не вредит, так что их делают в 16 битах. Веса хранят в 32 битах, и поправки прибавляют к ним тоже в 32 битах.

В PyTorch этим занимается `autocast`, он сам выбирает формат для каждой операции.

```python
import torch
from torch import nn

torch.manual_seed(0)
net = nn.Sequential(nn.Linear(512, 512), nn.LayerNorm(512), nn.Linear(512, 10))
x, y = torch.randn(8, 512), torch.randint(0, 10, (8,))

with torch.autocast("cpu", dtype=torch.bfloat16):
    inner = net[0](x)           # multiplication by a table
    normal = net[1](inner)      # LayerNorm
    scores = net[2](normal)
    loss = nn.functional.cross_entropy(scores, y)
loss.backward()

for name, value in (("weights", net[0].weight), ("after multiplication", inner),
                    ("scores", scores), ("error", loss), ("gradient", net[0].weight.grad)):
    print(f"{name:21} {value.dtype}")
```

<pre class="gl-out" markdown="0"><code>weights               torch.float32
after multiplication  torch.bfloat16
scores                torch.bfloat16
error                 torch.float32
gradient              torch.float32</code></pre>

Программа печатает формат чисел на разных этапах одного шага обучения. Веса (*weights*) хранятся в float32. После умножения (*after multiplication*) получаются числа в bfloat16. Оценки (*scores*), числа, которые сеть даёт каждому из десяти возможных ответов, тоже в bfloat16. Ошибку (*error*) считают в float32. У градиента (*gradient*) тот же формат, что у весов, float32.

## Как спасти маленькие градиенты

С bfloat16 больше ничего делать не нужно. С float16 есть ещё одна опасность. Готовый градиент хранится в 32 битах, но числа по дороге к нему, от ошибки назад к весам, считают в 16, и маленькие превращаются в нули уже там. Поэтому применяют приём, который называется масштабированием ошибки (*loss scaling*). Ошибку умножают на большое число, например на 65 536, все градиенты вырастают во столько же раз, и маленькие уже не превращаются в ноль. Прежде чем менять веса, градиенты делят на то же число. В PyTorch это делает `GradScaler`.

В нашем [уроке об обучении переводчика](/blog/2026/transformers-from-scratch-03-training/) градиент 0,00000001 в float16 превратился в ноль, а после умножения на 65 536 сохранился.

## Что это даёт

Способ описали в 2017 году исследователи из NVIDIA и Baidu. В их опытах сети занимали почти вдвое меньше памяти, а результаты были такими же, как в 32 битах. Выигрыш в скорости зависит от видеокарты. У современных есть отдельные блоки для коротких чисел.

Сейчас большие модели обычно обучают именно так, часто с bfloat16. У готовых моделей, которые уже не обучают, веса часто сжимают ещё сильнее, до 8 или 4 бит.
