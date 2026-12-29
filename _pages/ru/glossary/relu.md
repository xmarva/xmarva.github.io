---
layout: term
permalink: /ru/glossary/relu/
term: relu
title: "ReLU"
aka: "Rectified linear unit"
seo_title: "ReLU, простая функция активации и мёртвые нейроны"
seo_description: "Что ReLU делает с числами внутри нейросети, почему она потеснила сигмоиду и как слишком высокая скорость обучения убивает нейроны. С примерами кода."
answer: "ReLU — это простая функция внутри нейросети. Отрицательные числа она превращает в ноль, а положительные оставляет прежними. Нейросеть состоит из слоёв, и каждый умножает числа на свои веса и складывает. Два таких слоя подряд умеют не больше, чем один, а с ReLU между ними — больше. Функции, которые ставят между слоями, называют функциями активации. ReLU из них самая простая, и сети с ней быстро учатся."
draw:
  label: "Шесть чисел до ReLU и после. Минус 3, минус 2 и минус 1 стали нулями, а 1, 2 и 3 не изменились."
  cells:
    - { name: "до", cells: ["-−3", "-−2", "-−1", "+1", "+2", "+3"] }
    - { name: "после", cells: ["-0", "-0", "-0", "+1", "+2", "+3"] }
  note: "Шесть чисел до ReLU и после неё. Положительные (закрашенные клетки) не изменились, а отрицательные стали нулями."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Где ReLU стоит в трансформере 2017 года"
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "Что получает модель-переводчик, если заменить ReLU на SwiGLU"
sources:
  - "Nair, V., & Hinton, G. E. (2010). [Rectified linear units improve restricted Boltzmann machines](https://www.cs.toronto.edu/~hinton/absps/reluICML.pdf). ICML."
  - "Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). [ImageNet classification with deep convolutional neural networks](https://proceedings.neurips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html). NeurIPS."
  - "Li, Z., You, C., Bhojanapalli, S., et al. (2023). [The lazy neuron phenomenon: on emergence of activation sparsity in transformers](https://arxiv.org/abs/2210.06313). ICLR."
  - "Mirzadeh, I., Alizadeh, K., Mehta, S., et al. (2024). [ReLU strikes back: exploiting activation sparsity in large language models](https://arxiv.org/abs/2310.04564). ICLR."
near: [gelu, activation-functions, learning-rate, feed-forward]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-relu.png
og_image_alt: "ReLU, простая функция активации и мёртвые нейроны"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Формула

ReLU выбирает большее из двух чисел, нуля и того, которое ей дали.

$$\text{ReLU}(x) = \max(0, x)$$

```python
import torch

x = torch.tensor([-3., -1., -0.1, 0.1, 1., 3.], requires_grad=True)
y = torch.relu(x)
y.sum().backward()
print("ReLU ", [round(v, 1) for v in y.tolist()])
print("slope", x.grad.tolist())
```

<pre class="gl-out" markdown="0"><code>ReLU  [0.0, 0.0, 0.0, 0.1, 1.0, 3.0]
slope [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]</code></pre>

Во второй строке вывода стоит наклон (*slope*). Он показывает, насколько изменится результат, если чуть-чуть изменить число на входе.

Наклон важен при обучении. Сеть учится, поправляя свои веса, то есть числа, из которых она состоит. Поправку вычисляют от конца сети к началу и в каждом слое умножают на наклон. Где наклон равен 1, поправка проходит целиком. Где он равен 0, не проходит ничего.

## Почему она стала популярной

До ReLU в сетях обычно стояли плавные кривые. Сигмоида переводит любое число в промежуток от 0 до 1, гиперболический тангенс — от −1 до 1. Вдали от нуля обе почти плоские, то есть их наклон близок к нулю. Поправка уменьшалась в каждом слое, и первые слои учились очень медленно.

В 2012 году Алекс Крижевский, Илья Суцкевер и Джеффри Хинтон поставили ReLU в AlexNet, сеть, которая узнавала предметы на фотографиях. В их опыте небольшая сеть с ReLU дошла до 25 % ошибок в шесть раз быстрее, чем такая же с гиперболическим тангенсом.

## Мёртвые нейроны

Нейрон — это одно из чисел внутри слоя. Если на всех примерах оно отрицательное, ReLU всегда выдаёт ноль, и наклон тоже нулевой. До весов такого нейрона поправка больше не доходит. Его называют мёртвым.

Часто это случается из-за слишком высокой [скорости обучения](/blog/2026/transformers-from-scratch-06-sweeps/#3-the-learning-rate-first), то есть когда за один шаг обучения веса сдвигают слишком далеко. Проверим это на маленькой сети из 128 нейронов, которая учится узнавать рукописные цифры.

```python
import torch
from sklearn.datasets import load_digits
from torch import nn

x, y = load_digits(return_X_y=True)  # 1,797 handwritten digits, 8 x 8
x, y = torch.tensor(x / 16).float(), torch.tensor(y)

def train(activation, rate, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(64, 128), activation, nn.Linear(128, 10))
    optimizer = torch.optim.SGD(net.parameters(), lr=rate)
    for _ in range(500):
        optimizer.zero_grad()
        nn.functional.cross_entropy(net(x), y).backward()
        optimizer.step()
    silent = (net[0](x) <= 0).all(dim=0).sum().item()  # never above zero
    right = (net(x).argmax(dim=1) == y).float().mean().item()
    return f"{silent:3} silent, {right:4.0%} right"

for activation in (nn.ReLU(), nn.GELU()):
    for rate in (1, 2):
        for seed in (0, 1, 2):
            print(type(activation).__name__, "rate", rate,
                  train(activation, rate, seed))
```

<pre class="gl-out" markdown="0"><code>ReLU rate 1   2 silent, 100% right
ReLU rate 1   7 silent, 100% right
ReLU rate 1   7 silent, 100% right
ReLU rate 2 128 silent,  10% right
ReLU rate 2 126 silent,  32% right
ReLU rate 2 127 silent,  10% right
GELU rate 1   0 silent, 100% right
GELU rate 1   2 silent, 100% right
GELU rate 1   4 silent, 100% right
GELU rate 2  98 silent,  98% right
GELU rate 2 101 silent,  98% right
GELU rate 2 101 silent,  98% right</code></pre>

*Rate* — это скорость обучения, 1 или 2. С каждой кривой и каждой скоростью сеть обучали три раза, каждый раз с других случайных весов. *Silent* («молчат») — сколько нейронов ни на одной из 1797 цифр не поднялись выше нуля. *Right* («верно») — доля цифр, которые сеть узнала правильно. Это те же цифры, на которых она училась, так что число показывает только, удалось ли ей научиться.

Со скоростью 1 всё работает. Со скоростью 2 почти все нейроны с ReLU замолчали. В двух запусках из трёх сеть узнаёт 10 % цифр. Всего цифр десять, так что это всё равно что угадывать.

[GELU](/glossary/gelu/) — похожая кривая, но небольшие отрицательные числа она частично пропускает. С ней многие нейроны тоже ушли ниже нуля, и всё же сеть узнаёт 98 % цифр.

Если в вашей сети умирают нейроны, сначала уменьшите скорость обучения. Ещё можно взять Leaky ReLU. Она умножает отрицательные числа на 0,01, и наклон у неё нигде не равен нулю. Или GELU, у неё наклон исчезает только вдали от нуля.

## Нули экономят работу

Ноль не нужно умножать дальше, поэтому сеть, в которой много нулей, может работать быстрее. В T5-Base, языковой модели Google, после ReLU больше нуля всего 3 % чисел.

В 2023 году Иман Мирзаде с коллегами подсчитали, что благодаря таким нулям вычислений, нужных языковой модели для ответа, может стать меньше в три раза.

## Где она встречается

| Функция активации | Модели |
|---|---|
| ReLU | трансформер 2017 года, T5, сети для картинок, например ResNet |
| GELU | BERT, GPT-2 |
| [SwiGLU](/glossary/swiglu/) | Llama, Qwen, Mistral |
