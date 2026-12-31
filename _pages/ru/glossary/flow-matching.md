---
layout: term
permalink: /ru/glossary/flow-matching/
term: flow-matching
title: "Flow matching"
aka: "Rectified flow, сопоставление потоков"
seo_title: "Flow matching, как шум приводят к картинке"
seo_description: "При flow matching нейросеть учится, в какую сторону двигать случайный шум, чтобы он стал картинкой. Как её обучают, почему нужно меньше шагов, код на Python."
answer: "Flow matching («сопоставление потоков») — это способ научить нейросеть превращать случайный шум в картинки или звук. Для компьютера и шум, и картинка — наборы чисел, и сеть учится говорить, в какую сторону изменить каждое число. Потом берут новый шум и делают несколько шагов туда, куда она указывает. Так работают генератор картинок Stable Diffusion 3 и многие модели для видео."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "Откуда диффузионные модели понимают, что их попросили нарисовать"
sources:
  - "Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2022). [Flow matching for generative modeling](https://arxiv.org/abs/2210.02747). ICLR 2023."
  - "Liu, X., Gong, C., & Liu, Q. (2022). [Flow straight and fast: learning to generate and transfer data with rectified flow](https://arxiv.org/abs/2209.03003). ICLR 2023."
near: [diffusion-model, latent-diffusion, classifier-free-guidance]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-flow-matching.png
og_image_alt: "Flow matching, как шум приводят к картинке"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/flow-matching.liquid %}

## Как сеть учат направлению

Прийти от шума к картинке можно множеством путей, и flow matching берёт самый простой, прямую линию. Для обучения наугад составляют пару, шум $$x_0$$ и настоящую картинку $$x_1$$, и смешивают их.

$$x_t = (1 - t)\, x_0 + t\, x_1, \qquad v = x_1 - x_0$$

Число $$t$$ от 0 до 1 говорит, какая часть пути пройдена. При $$t = 0$$ есть только шум, при $$t = 1$$ только картинка, а при $$t = 0{,}5$$ того и другого поровну. У диффузии обозначения обратные, там $$x_0$$ — картинка, а с ростом $$t$$ прибавляется шума. Сети дают эту смесь $$x_t$$ и само $$t$$, а она должна назвать $$v$$, направление от шума к картинке. Ошибкой считают квадрат разницы между её ответом и верным.

Пар много, и линии между ними пересекаются. На пересечении сеть не может знать, какой из них принадлежит смесь, поэтому выучивает среднее направление. Этого хватает, чтобы привести шум туда, где лежат настоящие картинки. Такое движение всех чисел сразу и называют потоком.

## Самый простой поток

Вместо картинок возьмём обычные числа. Настоящие данные лежат двумя кучками, около −2 и около 2, а шум — это случайные числа вокруг нуля.

```python
import torch

torch.manual_seed(0)
data = torch.cat([torch.randn(5000, 1) * 0.2 - 2, torch.randn(5000, 1) * 0.2 + 2])     # two heaps, at -2 and 2
net = torch.nn.Sequential(torch.nn.Linear(2, 128), torch.nn.SiLU(), torch.nn.Linear(128, 128), torch.nn.SiLU(), torch.nn.Linear(128, 1))
optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3)

for step in range(3000):
    x = data[torch.randint(len(data), (1024,))]
    noise, t = torch.randn(1024, 1), torch.rand(1024, 1)
    point = (1 - t) * noise + t * x                       # a place on the straight line from noise to data
    loss = ((net(torch.cat([point, t], 1)) - (x - noise)) ** 2).mean()        # learn the direction
    optimizer.zero_grad(); loss.backward(); optimizer.step()

def draw(x, steps):
    path = [x]
    for k in range(steps):
        with torch.no_grad():
            x = x + net(torch.cat([x, torch.full_like(x, k / steps)], 1)) / steps
        path.append(x)
    return path

path = draw(torch.tensor([[-1.0], [-0.2], [0.5]]), 8)
for start in range(3):
    print("from", f"{path[0][start, 0]:5.2f}", "to", " ".join(f"{p[start, 0]:5.2f}" for p in path[1:]))
for steps in (1, 2, 4, 8, 32):
    x = draw(torch.randn(10_000, 1), steps)[-1]
    print(f"{steps:2} steps   {((x.abs() - 2).abs() < 0.5).float().mean():.0%} of the points got into a heap")
```

<pre class="gl-out" markdown="0"><code>from -1.00 to -0.85 -0.80 -0.87 -1.05 -1.29 -1.52 -1.76 -1.99
from -0.20 to -0.15 -0.14 -0.17 -0.29 -0.59 -1.03 -1.42 -1.74
from  0.50 to  0.43  0.41  0.46  0.64  0.96  1.30  1.61  1.89
 1 steps   0% of the points got into a heap
 2 steps   44% of the points got into a heap
 4 steps   86% of the points got into a heap
 8 steps   94% of the points got into a heap
32 steps   97% of the points got into a heap</code></pre>

Первые три строки показывают путь трёх чисел за восемь шагов. Число −1,00 сначала сдвинулось к середине, до −0,80, и только потом повернуло к −1,99. Число 0,50 тоже сперва качнулось к нулю, а пришло к 1,89. В начале число — это в основном шум, и сеть не знает, в какую кучку оно попадёт, поэтому ведёт его к среднему между ними, к нулю. Позже становится ясно, какая ближе, и число движется к ней.

Ниже видно, какая доля чисел попала в кучку (*got into a heap*) при разном числе шагов (*steps*). За один шаг не попало ни одно, ведь первое направление ведёт к нулю, в пустое место между кучками. За четыре шага попало 86 %, за 32 — 97 %.

## Чем flow matching отличается от диффузии

[Диффузионная модель](/glossary/diffusion-model/) учится угадывать, какой шум добавили. Добавляют его там по более сложному правилу, и путь от шума к картинке получается изогнутым. При flow matching линии на обучении прямые, поэтому и готовый путь обычно выходит прямее, хотя тоже может изгибаться, как в примере выше. А чем он прямее, тем меньше нужно шагов.

Разницу мы измерили на странице о [диффузионной модели](/glossary/diffusion-model/#flow-matching), где две маленькие сети складывают точки в рисунок мозга. При 16 шагах на его линии легло 72 % точек у flow matching и 66 % у диффузии, а у чистого шума 24 %. При 64 шагах разница уже невелика, 77 и 75 %. Эти подходы — близкие родственники, один можно перевести в другой.

## Откуда взялся rectified flow

Flow matching описали в 2022 году Ярон Липман с коллегами. Почти одновременно к нему другим путём пришли Синчао Лю с коллегами и назвали его *rectified flow*, «выпрямленный поток». Они же предложили обучить сеть ещё раз, на парах, которые она сделала сама. Тогда пути становятся почти прямыми, и картинку можно получить за один-два шага, хотя и с некоторой потерей качества.

## Где применяют flow matching

Картинки так делают Stable Diffusion 3 и Flux. Тем же способом пользуются модели для видео, голоса и движений роботов, а в биологии модели, которые предсказывают форму белков. Сети всё равно, что означают числа, она ведёт их от случайных к похожим на настоящие данные.
