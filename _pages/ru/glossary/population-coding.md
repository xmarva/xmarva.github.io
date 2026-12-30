---
layout: term
permalink: /ru/glossary/population-coding/
term: population-coding
title: "Популяционное кодирование"
aka: "Population coding, популяционный код"
seo_title: "Популяционное кодирование, как клетки голосуют вместе"
seo_description: "При популяционном кодировании одно значение хранят сразу много нервных клеток. Каждая говорит неточно, а сумма голосов точна. Модель движения руки на Python."
answer: "Популяционное кодирование — это способ хранить информацию в мозге, при котором одно значение передаёт сразу много нервных клеток. Каждая отвечает на широкий диапазон и с шумом, поэтому сама по себе говорит мало. Но если соединить ответы всех, результат получается точным. Так мозг записывает направление движения, цвет предмета и место, откуда идёт звук."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Что говорят отдельные клетки и почему их читают вместе"
sources:
  - "Georgopoulos, A. P., Schwartz, A. B., & Kettner, R. E. (1986). [Neuronal population coding of movement direction](https://doi.org/10.1126/science.3749885). Science, 233(4771), 1416–1419."
  - "Pouget, A., Dayan, P., & Zemel, R. (2000). [Information processing with population codes](https://doi.org/10.1038/35039062). Nature Reviews Neuroscience, 1(2), 125–132."
near: [motor-cortex, sparse-coding, brain-computer-interface, embedding]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-population-coding.png
og_image_alt: "Популяционное кодирование, как клетки голосуют вместе"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/population-coding.liquid %}

## У каждой клетки есть любимое направление

В 1980-х Апостолос Георгопулос научил обезьян двигать руку к лампочкам, расположенным вокруг неё. Он записывал сигналы клеток [моторной коры](/glossary/motor-cortex/), одной за другой.

У каждой нашлось любимое направление. У одной вверх, у другой вниз и влево. Но строгими они не были. Клетка, которая любила «вверх», отвечала и на «вверх и влево», только немного слабее. По её импульсам нельзя было сказать, куда пойдёт рука.

Тогда он дал каждой клетке проголосовать за её любимое направление, и чем активнее была клетка, тем больше весил её голос. Сумма голосов показывала направление почти точно, причём ещё до того, как рука двинулась.

## Сколько нужно клеток

Построим модель. Каждая клетка получает случайное любимое направление, а число импульсов у неё с шумом, как в живом мозге.

```python
import numpy as np

rng = np.random.default_rng(0)

def guess(direction, n):
    """n cells with a favourite direction each; their pulses are noisy; every cell votes for its own direction."""
    favourite = rng.uniform(0, 2 * np.pi, n)
    pulses = rng.poisson(20 + 15 * np.cos(direction - favourite))
    votes = pulses - 20
    return np.arctan2((votes * np.sin(favourite)).sum(), (votes * np.cos(favourite)).sum())

for n in (1, 10, 100, 1000):
    errors = []
    for _ in range(2000):
        truth = rng.uniform(0, 2 * np.pi)
        miss = guess(truth, n) - truth
        errors.append(abs(np.angle(np.exp(1j * miss))))
    print(f"{n:4d} cells: mistaken by {np.degrees(np.mean(errors)):5.1f} degrees on average")
```

<pre class="gl-out" markdown="0"><code>   1 cells: mistaken by  46.7 degrees on average
  10 cells: mistaken by  12.2 degrees on average
 100 cells: mistaken by   3.8 degrees on average
1000 cells: mistaken by   1.2 degrees on average</code></pre>

*Mistaken by … degrees on average* — в среднем ошибаются на столько-то градусов. Одна клетка ошибается на 47 градусов, это половина прямого угла. Десять снижают ошибку до 12, сто до 4. Если клеток вдесятеро больше, ошибка становится примерно втрое меньше. По тому же закону работают опросы, об этом на странице про [закон больших чисел](/glossary/law-of-large-numbers/).

## Чем это хорошо

**Надёжностью.** Тысячи нервных клеток гибнут или замолкают, а мы этого не замечаем.

**Точностью.** Глаз различает линии, которые сдвинуты меньше, чем на расстояние между его светочувствительными клетками.

**Умением сказать «я не уверен».** Если голоса разбегаются, мозг видит, что ответ сомнителен.

## Люди двигают курсор силой мысли

Так работают [нейроинтерфейсы](/glossary/brain-computer-interface/). Около сотни электродов слышат малую часть клеток, программа складывает их голоса и двигает курсор или роботизированную руку.

Нечто похожее происходит в языковых моделях. Смысл слова распределён по тысячам чисел, и ни одно из них по отдельности ничего определённого не значит. Об этом написано на странице про [эмбеддинги](/glossary/embedding/).
