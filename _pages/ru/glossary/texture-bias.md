---
layout: term
permalink: /ru/glossary/texture-bias/
term: texture-bias
title: "Склонность к текстуре"
aka: "Texture bias, shape bias, предпочтение текстуры"
seo_title: "Склонность к текстуре, когда кошку принимают за слона"
seo_description: "Склонность к текстуре — это привычка нейросетей узнавать предметы по поверхности, хотя люди смотрят на форму. Кошка с кожей слона, как это измеряют, код."
answer: "Склонность к текстуре — это привычка нейросети узнавать предметы по поверхности, по узору шерсти, коры или чешуи, тогда как люди смотрят прежде всего на форму. Если картинку с кошкой перерисовать так, чтобы шкура стала слоновьей, человек всё равно скажет, что это кошка, а многие сети скажут, что слон. Пока фотографии обычные, привычка не мешает. Но когда поверхность меняется, например в тумане или на рисунке, сеть начинает ошибаться."
draw:
  label: "Доля ответов по форме на картинках, где форма и текстура спорят. Люди 96 процентов, очень большой зрительный трансформер 87, ResNet-50 22."
  rows:
    - { name: "люди", width: 96, text: "96 %" }
    - { name: "ViT-22B", width: 87, text: "87 %", rest: true }
    - { name: "ResNet-50", width: 22, text: "22 %", rest: true }
  note: "Доля ответов по форме среди всех, где назвали форму или текстуру, когда они не совпадали. ResNet-50 — распространённая сеть 2015 года для узнавания фотографий, а ViT-22B — очень большая сеть 2023 года."
lessons:
  - url: /blog/2026/cognitive-science-04-ventral-stream/
    why: "Люди и нейросеть смотрят на одни и те же 1280 перерисованных картинок"
sources:
  - "Geirhos, R., Rubisch, P., Michaelis, C., Bethge, M., Wichmann, F. A., & Brendel, W. (2018). [ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness](https://arxiv.org/abs/1811.12231). ICLR 2019."
  - "Dehghani, M., Djolonga, J., Mustafa, B., et al. (2023). [Scaling vision transformers to 22 billion parameters](https://arxiv.org/abs/2302.05442). ICML."
near: [ventral-stream, vision-transformer, typographic-attack, data-leakage]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-texture-bias.png
og_image_alt: "Склонность к текстуре, когда кошку принимают за слона"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Кошка с кожей слона

В 2018 году Роберт Гейрос с коллегами из Тюбингена взяли картинки 16 видов предметов и перерисовали каждую с поверхностью другого. У одной был контур кошки и серая морщинистая кожа слона. Потом спросили людей и несколько нейросетей, что на картинке.

По ответам считают *shape bias*, «склонность к форме», — долю ответов по форме среди всех, где назвали либо форму, либо текстуру. У людей вышло около 96 %, у сети ResNet-50 около 22 %. Поверхность была для сети важнее контура.

## Откуда берётся привычка

Сеть ищет самый лёгкий способ дать верный ответ. Если на учебных фотографиях хватает поверхности, форма ей не нужна.

Это видно на маленьком примере. На учебных картинках круги всегда в полоску, а квадраты всегда в точку. Различить их можно по любому из двух признаков. Потом мы показываем круги в точку и квадраты в полоску и смотрим, что сеть выбрала.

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

На обычных картинках (*usual pictures*) она не ошибается. На смешанных (*mixed pictures*) она все назвала по текстуре (*named by texture*) и ни одной по форме (*named by shape*). Никто не просил её смотреть на текстуру, но мелкий узор найти легче, чем контур всей фигуры.

И по обычным картинкам об этом никак не догадаться. Верных ответов 100 %, а что такое круг, сеть не узнала.

## Как это исправляют

- **Сделать текстуру бесполезной при обучении.** Гейрос с коллегами учили сеть на фотографиях, перерисованных в стиле разных картин. Поверхность больше не помогала, и сеть стала смотреть на форму. Заодно ей меньше стали мешать шум и другие искажения картинки.
- **Взять намного больше данных и модель побольше.** Трансформер ViT-22B, обученный на миллиардах картинок, дошёл до 87 % ответов по форме.
- **Случайно менять картинки**, их цвета, контраст и резкость, чтобы сеть не могла опираться на один признак.

## Зачем об этом знать

Если сеть узнаёт предмет по случайному признаку, она подведёт там, где этот признак другой. Модель, которая привыкла узнавать корову по зелёной траве, может не узнать корову на пляже. Поэтому модель проверяют на картинках, непохожих на учебные, например снятых в другом месте, в плохую погоду или нарисованных от руки.

Это одно из ясных отличий нынешних сетей от [вентрального пути](/glossary/ventral-stream/) в мозге. Дети, когда учат названия предметов, уже в два-три года смотрят на форму.
