---
layout: term
permalink: /ru/glossary/gradient-clipping/
term: gradient-clipping
title: "Ограничение градиента"
aka: "Gradient clipping, отсечение градиента, клиппинг"
seo_title: "Ограничение градиента, предел для шага обучения"
seo_description: "Ограничение градиента укорачивает слишком большую поправку, чтобы одна плохая порция данных не испортила нейросеть. Формула, опыт и пример на Python."
answer: "Ограничение градиента — это предел для размера поправки, которую нейросеть получает за один шаг обучения. Поправку больше предела укорачивают, но направление оставляют прежним. Иначе одна странная или испорченная порция примеров может дать такую огромную поправку, что сеть за один шаг потеряет то, чему училась долго."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Ограничение градиента при обучении модели, которая переводит тексты"
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "То же ограничение при обучении более современной модели"
sources:
  - "Pascanu, R., Mikolov, T., & Bengio, Y. (2012). [On the difficulty of training recurrent neural networks](https://arxiv.org/abs/1211.5063). ICML 2013."
  - "Brown, T. B., Mann, B., Ryder, N., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). NeurIPS."
near: [backpropagation, learning-rate, warmup, gradient-descent]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-gradient-clipping.png
og_image_alt: "Ограничение градиента, предел для шага обучения"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/gradient-clipping.liquid %}

## Как укоротить шаг, не меняя направления

Предел работает как поводок. Пока шаг короткий, он провисает и ничему не мешает, а дальше своей длины не пустит. Ещё этот приём называют обрезкой градиента.

Градиент — это список чисел, по одному на каждый вес, то есть на каждое число, которое сеть выучивает. Он показывает, как веса поправить. Размер градиента считают как длину отрезка по теореме Пифагора: берут корень из суммы квадратов всех чисел.

$$g \leftarrow g \cdot \min\!\left(1, \frac{c}{\lVert g \rVert}\right)$$

Градиент $$g$$ заменяют тем, что стоит справа от стрелки. Если его размер $$\lVert g \rVert$$ меньше предела $$c$$, ничего не меняется. Если больше, все числа делят на одно и то же, чтобы размер стал равен $$c$$. Соотношения между ними остаются прежними, поэтому сохраняется и направление.

```python
import torch

def clip(gradients, limit):
    length = torch.sqrt(sum((g ** 2).sum() for g in gradients))
    part = min(1, limit / length)
    return [g * part for g in gradients], length

gradients = [torch.tensor([3.0, 0.0]), torch.tensor([[0.0, -4.0]])]
clipped, length = clip(gradients, limit=1)
print("length before", length.item())
print("after", [[round(v, 2) for v in g.flatten().tolist()] for g in clipped])
print("length after ", round(clip(clipped, 1)[1].item(), 2))
print("short one    ", clip([torch.tensor([0.3, 0.4])], limit=1)[0])
```

<pre class="gl-out" markdown="0"><code>length before 5.0
after [[0.6, 0.0], [0.0, -0.8]]
length after  1.0
short one     [tensor([0.3000, 0.4000])]</code></pre>

Здесь градиент состоит из двух частей, как в сети с двумя таблицами весов. Размер обеих вместе (*length before*, «длина до») равен √(3² + 4²) = 5. При пределе 1 каждое число становится в пять раз меньше (*after*, «после»), и новый размер (*length after*) равен 1. У последнего градиента (*short one*, «короткий») размер и так 0,5, и его не трогают. Словом `tensor` библиотека PyTorch обозначает список или таблицу чисел.

## Что делает одна испорченная порция

Небольшая сеть учится читать рукописные цифры порциями по 50 картинок. На шаге 300 мы подсунем ей порцию, в которой все числа в тысячу раз больше, чем надо. В жизни так бывает из-за повреждённого файла или ошибки в программе, которая готовит данные.

```python
import torch
from sklearn.datasets import load_digits
from torch import nn

digits = load_digits()
x = torch.tensor(digits.data / 16, dtype=torch.float32)
y = torch.tensor(digits.target)

for limit in (None, 1.0):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    optimizer = torch.optim.SGD(net.parameters(), lr=0.5)
    print("limit", limit, end="  ")
    for step in range(1, 401):
        part = torch.randint(0, 1000, (50,))
        inputs = x[part] * (1000 if step == 300 else 1)  # one spoiled batch
        optimizer.zero_grad()
        nn.functional.cross_entropy(net(inputs), y[part]).backward()
        if limit:
            nn.utils.clip_grad_norm_(net.parameters(), limit)
        optimizer.step()
        if step in (299, 300, 400):
            right = (net(x[1000:]).argmax(dim=-1) == y[1000:]).float().mean()
            print(f"step {step}: {right:.0%}", end="  ")
    print()
```

<pre class="gl-out" markdown="0"><code>limit None  step 299: 92%  step 300: 12%  step 400: 86%  
limit 1.0  step 299: 92%  step 300: 89%  step 400: 93%  </code></pre>

Программа печатает долю верных ответов на новых цифрах. Без предела (*limit None*) сеть за один шаг падает с 92 до 12 % и даже через сто шагов добирается только до 86 %. С пределом тот же шаг стоит ей трёх процентных пунктов, а через сто шагов верных ответов уже 93 %.

## Откуда берутся огромные поправки

Данные виноваты не всегда, иногда дело в самой сети. Градиент считают от конца сети к началу и по дороге умножают на веса каждого слоя, то есть каждого этапа обработки. Если эти произведения растут от слоя к слою, поправки для первых слоёв могут стать громадными. Это называют взрывом градиента.

Он очень мешал рекуррентным сетям. Они читают текст слово за словом и на каждом слове проходят через одни и те же веса, поэтому градиент много раз умножается на одни и те же числа. В 2012 году Разван Паскану, Томаш Миколов и Йошуа Бенджио предложили ограничивать градиент именно для таких сетей.

Большие языковые модели тоже обучают с ограничением. У GPT-3, модели 2020 года, предел был равен 1,0, как в нашем примере, и это значение берут часто.

## Как выбрать предел

В PyTorch ограничение занимает одну строку между вычислением градиента и изменением весов, `clip_grad_norm_(net.parameters(), 1.0)`. Функция возвращает размер до ограничения, и его полезно записывать. Если поводок натянут почти на каждом шаге, все шаги выходят одного размера, каким бы ни был градиент. Значит, предел слишком низкий или [скорость обучения](/glossary/learning-rate/), число, на которое умножают градиент, слишком большая. Стоит поднять первый или уменьшить вторую.

Есть вариант попроще, в котором каждое число обрезают отдельно, например до промежутка от −1 до 1. Но тогда меняется и направление поправки, потому что большие числа уменьшаются, а маленькие нет. Поэтому для нейросетей обычно ограничивают размер всего градиента.
