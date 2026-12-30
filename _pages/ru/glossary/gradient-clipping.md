---
layout: term
permalink: /ru/glossary/gradient-clipping/
term: gradient-clipping
title: "Ограничение градиента"
aka: "Gradient clipping, отсечение градиента, клиппинг"
seo_title: "Ограничение градиента, предел для шага обучения"
seo_description: "Ограничение градиента укорачивает слишком большую поправку, чтобы одна плохая порция данных не испортила нейросеть. Формула, опыт и пример на Python."
answer: "Ограничение градиента — это предел для размера поправки, которую нейросеть, то есть программа, которая учится на примерах, получает за один шаг обучения. Если поправка больше предела, её укорачивают, но направление оставляют прежним. Это нужно потому, что время от времени сети попадается странная или испорченная порция примеров, она получает огромную поправку и может за один шаг потерять то, чему училась долго."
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
last_modified_at: 2026-12-29
---

{% include glossary/art/ru/gradient-clipping.liquid %}

## Формула

$$g \leftarrow g \cdot \min\!\left(1, \frac{c}{\lVert g \rVert}\right)$$

Здесь $$g$$ — градиент, список чисел, по одному на каждый вес сети. Веса — это числа, которые сеть выучивает, а градиент показывает, как их поправить. $$\lVert g \rVert$$ — размер градиента. Его считают как длину отрезка по теореме Пифагора, то есть берут корень из суммы квадратов всех чисел. $$c$$ — предел. Стрелка значит, что градиент заменяют тем, что стоит справа.

Если размер меньше предела, ничего не меняется. Если больше, все числа делят на одно и то же, чтобы размер стал равен $$c$$. Соотношения между ними остаются прежними, это и значит, что сохраняется направление.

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

Здесь градиент состоит из двух частей, как в сети с двумя таблицами весов. Размер обеих вместе (*length before*, «длина до») равен √(3² + 4²) = 5. При пределе 1 каждое число становится в пять раз меньше (*after*, «после»), и новый размер (*length after*) равен 1. Размер последнего градиента (*short one*, «короткий») 0,5, и он остаётся каким был. Словом `tensor` библиотека PyTorch, которой мы пользуемся, обозначает список или таблицу чисел.

## Одна испорченная порция

Небольшая сеть учится читать рукописные цифры. Она смотрит их порциями по 50 картинок. На шаге 300 мы даём ей порцию, в которой все числа в тысячу раз больше, чем надо. В жизни так бывает из-за повреждённого файла или ошибки в программе, которая готовит данные.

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

Программа печатает долю верных ответов на новых цифрах. Без предела (*limit None*) сеть за один шаг падает с 92 до 12 % и даже через сто шагов отвечает верно только в 86 % случаев. С пределом она теряет три процентных пункта, а через сто шагов отвечает верно уже в 93 % случаев.

## Откуда берутся огромные поправки

Испорченные данные — это одна причина. Другая — сама сеть. Градиент считают от конца сети к началу и по дороге умножают на веса каждого слоя, то есть каждого этапа обработки. Если эти произведения растут от слоя к слою, поправки для первых слоёв могут стать громадными. Это называют взрывом градиента.

Он очень мешал рекуррентным сетям, которые читают текст слово за словом и на каждом слове проходят через одни и те же веса, поэтому градиент много раз умножается на одни и те же числа. В 2012 году Разван Паскану, Томаш Миколов и Йошуа Бенджио предложили ограничивать градиент именно для таких сетей.

Большие языковые модели тоже обучают с ограничением. У GPT-3, модели 2020 года, предел был равен 1,0, как в нашем примере, и это значение берут часто.

## Как им пользоваться

В PyTorch это одна строка между вычислением градиента и изменением весов, `clip_grad_norm_(net.parameters(), 1.0)`. Функция возвращает размер до ограничения, и его полезно записывать во время обучения. Если укорачивать приходится почти каждый раз, все шаги выходят одного размера, каким бы ни был градиент. Значит, предел слишком низкий или [скорость обучения](/glossary/learning-rate/), число, на которое умножают градиент, слишком большая. Стоит поднять первый или уменьшить вторую.

Есть вариант попроще, в котором каждое число обрезают отдельно, например до промежутка от −1 до 1. Но он меняет и направление поправки, потому что большие числа уменьшаются, а маленькие нет. Поэтому для нейросетей обычно ограничивают размер всего градиента.
