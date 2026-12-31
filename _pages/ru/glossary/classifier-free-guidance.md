---
layout: term
permalink: /ru/glossary/classifier-free-guidance/
term: classifier-free-guidance
title: "Усиление подсказки"
aka: "Classifier-free guidance, CFG, guidance scale"
seo_title: "Classifier-free guidance (CFG), как картинка слушается слов"
seo_description: "Classifier-free guidance (CFG) задаёт, насколько точно картинка следует запросу. Что делает guidance scale и почему высокое значение портит картинки, с кодом."
answer: "Усиление подсказки (classifier-free guidance, CFG) — это способ заставить генератор картинок точнее следовать словам запроса. На каждом шаге работы сеть отвечает дважды, с запросом и без него, и разницу между ответами увеличивают в несколько раз. Во сколько именно, задаёт число guidance scale. При слишком малом картинка не слушается слов, при слишком большом картинки выходят одинаковыми и ненатуральными."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "Как текст запроса становится числами, понятными сети для рисования"
sources:
  - "Ho, J., & Salimans, T. (2022). [Classifier-free diffusion guidance](https://arxiv.org/abs/2207.12598). arXiv."
near: [diffusion-model, flow-matching, latent-diffusion, clip]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-classifier-free-guidance.png
og_image_alt: "Classifier-free guidance (CFG), как картинка слушается слов"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/classifier-free-guidance.liquid %}

## Зачем спрашивать сеть дважды

Генератор картинок начинает со случайного шума и шаг за шагом его убирает. Если дать ему запрос «кот в шляпе», слова он учтёт, но часто слабо. Картинка выйдет правдоподобной, а кот может остаться без шляпы. Поэтому влияние запроса, или подсказки, усиливают. На каждом шаге сеть предлагает, как изменить картинку, один раз с запросом, $$v_{\text{с}}$$, другой раз без него, $$v_{\text{без}}$$.

$$\hat v = v_{\text{без}} + w \, (v_{\text{с}} - v_{\text{без}})$$

В скобках разница между двумя ответами, то, что добавил сам запрос. Её увеличивают в $$w$$ раз, прибавляют к ответу без запроса и получают шаг $$\hat v$$, который и сделают.

- При $$w = 0$$ запрос не слышен.
- При $$w = 1$$ это обычный ответ сети на запрос.
- При $$w = 3$$ влияние запроса втрое сильнее.

Отвечать без запроса сеть тоже учат, для этого примерно в 10 % примеров подпись заменяют пустой.

Пустой запрос можно заменить описанием того, чего вы не хотите, например «размыто, лишние пальцы». Тогда картинку уводят от него, и это называют негативным промптом.

## Что делает guidance scale

Проверим на числах. У нас две группы чисел, «слева» около −1 и «справа» около 1, и они сильно перекрываются. Маленькая сеть учится делать из шума число названной группы, а потом мы просим «справа» (*request: right*) с разной силой.

```python
import torch

torch.manual_seed(0)
label = torch.randint(0, 2, (20_000, 1)).float() * 2 - 1              # -1 is "left", 1 is "right"
data = label + torch.randn(20_000, 1)                                 # the two groups overlap a lot
net = torch.nn.Sequential(torch.nn.Linear(3, 128), torch.nn.SiLU(), torch.nn.Linear(128, 128), torch.nn.SiLU(), torch.nn.Linear(128, 1))
optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3)

for step in range(2000):
    pick = torch.randint(len(data), (1024,))
    x, word, noise, t = data[pick], label[pick], torch.randn(1024, 1), torch.rand(1024, 1)
    word = word * (torch.rand(1024, 1) > 0.1)                         # in 10% of cases the request is hidden
    loss = ((net(torch.cat([(1 - t) * noise + t * x, t, word], 1)) - (x - noise)) ** 2).mean()
    optimizer.zero_grad(); loss.backward(); optimizer.step()

print("request: right")
for w in (0, 1, 3, 8):
    x = torch.randn(10_000, 1)
    for k in range(50):
        t = torch.full_like(x, k / 50)
        with torch.no_grad():
            free = net(torch.cat([x, t, torch.zeros_like(x)], 1))     # a step without the request
            asked = net(torch.cat([x, t, torch.ones_like(x)], 1))     # a step with the request
        x = x + (free + w * (asked - free)) / 50
    print(f"w = {w}   on the right {(x > 0).float().mean():4.0%}   average place {x.mean():.1f}   variety {x.std():.2f}")
```

<pre class="gl-out" markdown="0"><code>request: right
w = 0   on the right  52%   average place 0.1   variety 1.37
w = 1   on the right  88%   average place 1.2   variety 0.98
w = 3   on the right 100%   average place 2.3   variety 0.62
w = 8   on the right 100%   average place 3.9   variety 0.48</code></pre>

В строках доля чисел справа от нуля (*on the right*), среднее всех чисел (*average place*) и их разнообразие (*variety*), то есть разброс. У настоящей правой группы среднее и разброс равны 1, а больше нуля 84 % чисел.

При $$w = 0$$ запроса не слышно, и справа только половина. При $$w = 1$$ сеть близка к настоящей группе, среднее 1,2, разнообразие 0,98. При $$w = 3$$ справа все числа, но среднее сместилось до 2,3, а разнообразие упало до 0,62. При $$w = 8$$ среднее уже 3,9, хотя среди настоящих таких чисел почти нет. Просили «справа», а сеть слышит «как можно правее».

С картинками то же самое. Большая сила даёт слишком яркие цвета, резкий контраст и лица, похожие одно на другое.

## Какое значение CFG выбрать

| Сила | Что получается |
|---|---|
| 1–3 | разнообразно и спокойно, часть запроса может пропасть |
| 4–8 | обычный диапазон для первых версий Stable Diffusion |
| больше 8 | чем выше, тем ярче, грубее и однообразнее |

В программах для рисования это число называется guidance scale или CFG scale. У каждой модели диапазон свой, поэтому начните со значения, которое советуют её авторы.

Усиление стоит времени, ведь на каждом шаге сеть запускают дважды. Модели, которые рисуют за несколько шагов, часто обучены работать без него, для них силу ставят равной 1.

## При чём тут классификатор

Сначала генератору помогала отдельная сеть, классификатор. Она смотрела на недорисованную картинку и подсказывала, как сделать её больше похожей на кота. В 2022 году Джонатан Хо и Тим Салиманс показали, что генератор справится и сам, отсюда слова *classifier-free*, «без классификатора».
