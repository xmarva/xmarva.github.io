---
layout: term
permalink: /ru/glossary/texture-bias/
term: texture-bias
title: "Склонность к текстуре"
aka: "Texture bias, shape bias, предпочтение текстуры"
seo_title: "Склонность к текстуре, когда кошку принимают за слона"
seo_description: "Склонность к текстуре — это привычка нейросетей узнавать предметы по поверхности, хотя люди смотрят на форму. Кошка с кожей слона, как это измеряют, код."
answer: "Склонность к текстуре — это привычка нейросетей узнавать предмет по поверхности, по узору шерсти, коры или чешуи. Люди смотрят прежде всего на форму, поэтому кошка со слоновьей кожей для них всё равно кошка, а для многих сетей уже слон. Пока фотографии обычные, привычка не мешает. Но в тумане или на рисунке поверхность меняется, и сеть начинает ошибаться."
lessons:
  - url: /blog/2026/cognitive-science-04-ventral-stream/
    why: "Люди и нейросеть смотрят на одни и те же 1280 перерисованных картинок"
sources:
  - "Geirhos, R., Rubisch, P., Michaelis, C., Bethge, M., Wichmann, F. A., & Brendel, W. (2018). [ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness](https://arxiv.org/abs/1811.12231). ICLR 2019."
  - "Dehghani, M., Djolonga, J., Mustafa, B., et al. (2023). [Scaling vision transformers to 22 billion parameters](https://arxiv.org/abs/2302.05442). ICML."
near: [ventral-stream, vision-transformer, typographic-attack, data-leakage]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-texture-bias.png
og_image_alt: "Склонность к текстуре, когда кошку принимают за слона"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/texture-bias.liquid %}

## Кошка с кожей слона

В 2018 году Роберт Гейрос с коллегами из Тюбингена дали кошке на картинке серую морщинистую кожу слона, а контур оставили кошачьим. Так они перерисовали предметы 16 видов, каждый с поверхностью другого, и спросили людей и несколько нейросетей, что они видят.

По ответам считают *shape bias*, «склонность к форме». Берут все случаи, где назвали либо форму, либо текстуру, и смотрят, какую долю составила форма. У людей вышло около 96 %, у сети ResNet-50 около 22 %. Поверхность была для неё важнее контура.

## Откуда берётся привычка

Сеть ищет самый лёгкий способ дать верный ответ. Если на учебных фотографиях хватает поверхности, форма ей не нужна.

Это видно на маленьком примере. На учебных картинках круги всегда в полоску, а квадраты всегда в точку, и различить их можно по любому из двух признаков. Потом узоры меняются местами. Мы показываем круги в точку и квадраты в полоску и смотрим, за какой признак держалась сеть.

```python
import numpy as np, torch
from torch import nn

torch.manual_seed(0); rng = np.random.default_rng(0)
y, x = np.mgrid[-16:16, -16:16]

def picture(shape, texture):                                 # 0 is a circle or stripes, 1 is a square or dots
    a, b, size = rng.integers(-5, 6, 2).tolist() + [rng.integers(7, 11)]
    u, v = x - a, y - b
    inside = u ** 2 + v ** 2 < size ** 2 if shape == 0 else np.maximum(abs(u), abs(v)) < size * 0.89
    p = rng.integers(0, 4)
    paint = (x + y + p) % 4 < 2 if texture == 0 else ((x + p) % 4 < 2) & ((y + p) % 4 < 2)
    return (inside * (0.3 + 0.7 * paint)).astype("float32")

def batch(shapes, textures):
    return torch.tensor(np.stack([picture(s, t) for s, t in zip(shapes, textures)]))[:, None]

net = nn.Sequential(nn.Conv2d(1, 16, 5, 2), nn.ReLU(), nn.Conv2d(16, 32, 5, 2), nn.ReLU(), nn.Flatten(), nn.Linear(32 * 25, 2))
steps = torch.optim.Adam(net.parameters(), 1e-3)
for _ in range(300):                                         # circles are always striped, squares are always dotted
    kind = rng.integers(0, 2, 64)
    loss = nn.functional.cross_entropy(net(batch(kind, kind)), torch.tensor(kind))
    steps.zero_grad(); loss.backward(); steps.step()

kind = rng.integers(0, 2, 1000)
usual = net(batch(kind, kind)).argmax(1).numpy()
mixed = net(batch(kind, 1 - kind)).argmax(1).numpy()         # a dotted circle, a striped square
print(f"usual pictures   right answers {np.mean(usual == kind):.0%}")
print(f"mixed pictures   named by shape {np.mean(mixed == kind):.0%}   named by texture {np.mean(mixed != kind):.0%}")
```

<pre class="gl-out" markdown="0"><code>usual pictures   right answers 100%
mixed pictures   named by shape 0%   named by texture 100%</code></pre>

На обычных картинках (*usual pictures*) она не ошибается. На смешанных (*mixed pictures*) она все до одной назвала по текстуре (*named by texture*) и ни одной по форме (*named by shape*). Мелкий узор найти легче, чем контур всей фигуры, вот она за него и держалась.

И по обычным картинкам об этом никак не догадаться. Верных ответов 100 %, а что такое круг, сеть не узнала.

## Как сеть приучают к форме

- **Сделать текстуру бесполезной при обучении.** Гейрос с коллегами учили сеть на фотографиях, перерисованных в стиле разных картин. Поверхность больше не подсказывала ответ, и сеть стала смотреть на форму. Заодно ей меньше стали мешать шум и другие искажения картинки.
- **Взять намного больше данных и модель побольше.** [Зрительный трансформер](/glossary/vision-transformer/) ViT-22B, обученный на миллиардах картинок, дошёл до 87 % ответов по форме.
- **Случайно менять картинки**, их цвета, контраст и резкость, чтобы сеть не могла положиться на один признак.

## Корова на пляже

Случайный признак выручает, только пока он на месте. Модель, которая привыкла узнавать корову по зелёной траве, может не узнать её на пляже. Поэтому модель проверяют на картинках, непохожих на учебные, например снятых в другом месте, в плохую погоду или нарисованных от руки.

Мозг узнаёт предметы скорее по форме, и занята этим цепочка областей, которую называют [вентральным путём](/glossary/ventral-stream/). Привычка эта ранняя: уже в два-три года дети, когда учат названия вещей, смотрят на форму.
