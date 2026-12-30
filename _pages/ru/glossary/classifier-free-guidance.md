---
layout: term
permalink: /ru/glossary/classifier-free-guidance/
term: classifier-free-guidance
title: "Усиление подсказки"
aka: "Classifier-free guidance, CFG, guidance scale"
seo_title: "Classifier-free guidance (CFG), как картинка слушается слов"
seo_description: "Classifier-free guidance (CFG) задаёт, насколько точно картинка следует запросу. Что делает guidance scale и почему высокое значение портит картинки, с кодом."
answer: "Усиление подсказки, classifier-free guidance или CFG, — это способ заставить генератор картинок точнее следовать словам запроса. Генератор делает картинку из случайного шума, шаг за шагом убирая его, и на каждом шаге сеть отвечает дважды, с запросом и без него. Разница между ответами показывает, что именно добавляет запрос, и эту разницу увеличивают в несколько раз. В программах для рисования силу задаёт число, которое называют guidance scale или CFG scale. Если оно слишком мало, картинка не слушается слов, а если слишком велико, картинки выходят одинаковыми и ненатуральными."
draw:
  label: "Доля точек, которые послушались запроса, при разной силе усиления. w = 0 52 %, w = 1 88 %, w = 3 100 %, w = 8 100 %."
  rows:
    - { name: "w = 0", width: 52, text: "52 %", rest: true }
    - { name: "w = 1", width: 88, text: "88 %", rest: true }
    - { name: "w = 3", width: 100, text: "100 %" }
    - { name: "w = 8", width: 100, text: "100 %" }
  note: "Какая доля чисел оказалась справа, когда маленькую сеть попросили «справа». Буквой w обозначена сила усиления. Когда w равно 0, сеть не учитывает запрос. Когда w равно 3, она слушается всегда, но числа становятся менее разнообразными."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "Как текст запроса становится числами, понятными сети для рисования"
sources:
  - "Ho, J., & Salimans, T. (2022). [Classifier-free diffusion guidance](https://arxiv.org/abs/2207.12598). arXiv."
near: [diffusion-model, flow-matching, latent-diffusion, clip]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-classifier-free-guidance.png
og_image_alt: "Classifier-free guidance (CFG), как картинка слушается слов"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Два ответа вместо одного

Генератор картинок шаг за шагом убирает с картинки шум. Если дать ему запрос, например «кот в шляпе», он учитывает слова, но часто слабо. Картинка выходит правдоподобной, а кот может оказаться без шляпы.

$$\hat v = v_{\text{без}} + w \, (v_{\text{с}} - v_{\text{без}})$$

Здесь $$v_{\text{с}}$$ — как сеть предлагает изменить картинку, когда видит запрос, а $$v_{\text{без}}$$ — что она предлагает без запроса. В скобках разница между ними, то, что добавляет сам запрос. Число $$w$$ говорит, во сколько раз её увеличить, а $$\hat v$$ — шаг, который в итоге сделают.

- При $$w = 0$$ запрос не слышен.
- При $$w = 1$$ это обычный ответ сети на запрос.
- При $$w = 3$$ влияние запроса втрое сильнее.

Чтобы сеть умела отвечать и без запроса, её учат обоим способам. Примерно в 10 % примеров подпись заменяют пустой.

## Что происходит, когда сила растёт

Проверим на числах. У нас две группы, «слева» около −1 и «справа» около 1, и они сильно перекрываются. Маленькая сеть учится делать из шума число названной группы. Потом мы просим «справа» (*request: right*) с разной силой.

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

Настоящие числа правой группы лежат вокруг 1, их разброс, мера разнообразия, равен 1, и 84 % из них больше нуля. В выводе указаны доля чисел справа (*on the right*), среднее (*average place*) и разнообразие (*variety*).

При $$w = 1$$ сеть делает почти то же самое, среднее 1,2, разнообразие 0,98. При $$w = 3$$ справа все числа, но среднее сместилось до 2,3, а разнообразие упало до 0,62. При $$w = 8$$ среднее равно 3,9. Среди настоящих таких чисел почти нет. Сеть преувеличивает.

То же видно и на картинках. Большая сила даёт слишком яркие цвета, резкий контраст и лица, похожие одно на другое.

## Какое значение выбрать

| Сила | Что получается |
|---|---|
| 1–3 | разнообразно и спокойно, часть запроса может пропасть |
| 4–8 | обычный диапазон для первых версий Stable Diffusion |
| больше 8 | чем выше, тем ярче, грубее и однообразнее |

У каждой модели диапазон свой, поэтому начните со значения, которое советуют её авторы. Модели, которые рисуют за несколько шагов, часто обучены обходиться без этого приёма, для них силу ставят равной 1.

Цена — время, ведь на каждом шаге сеть запускают дважды.

## Откуда название

Сначала использовали отдельную сеть, классификатор. Она смотрела на недорисованную картинку и подсказывала, как сделать её больше похожей на кота. В 2022 году Джонатан Хо и Тим Салиманс показали, что генератор справится и сам, отсюда слова *classifier-free*, «без классификатора».

Пустой запрос можно заменить описанием того, чего вы не хотите, например «размыто, лишние пальцы». Тогда картинку уводят от него, и это называют негативным промптом.
