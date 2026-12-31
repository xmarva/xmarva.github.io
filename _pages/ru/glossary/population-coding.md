---
layout: term
permalink: /ru/glossary/population-coding/
term: population-coding
title: "Популяционное кодирование"
aka: "Population coding, популяционный код"
seo_title: "Популяционное кодирование, как клетки голосуют вместе"
seo_description: "При популяционном кодировании одно значение хранят сразу много нервных клеток. Каждая говорит неточно, а сумма голосов точна. Модель движения руки на Python."
answer: "Популяционное кодирование — это способ, которым мозг записывает одно значение сразу во множестве нервных клеток. Каждая клетка отвечает неточно и с шумом, поэтому в одиночку говорит мало. Но если сложить ответы всех, результат получается точным. Так мозг записывает направление движения, цвет предмета и место, откуда идёт звук."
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

В 1980-х Апостолос Георгопулос научил обезьян двигать руку к лампочкам, расположенным вокруг неё, и записывал сигналы клеток [моторной коры](/glossary/motor-cortex/), одной за другой.

У каждой нашлось любимое направление, у одной вверх, у другой вниз и влево. Но строгими клетки не были. Та, что любила «вверх», отвечала и на «вверх и влево», только немного слабее, и по её импульсам нельзя было сказать, куда пойдёт рука.

Тогда Георгопулос устроил голосование. Каждая клетка голосовала за своё любимое направление, и чем активнее она была, тем больше весил её голос. Сумма голосов показывала направление почти точно, причём ещё до того, как рука двинулась.

## Сколько нужно клеток

Возьмём модель, в которой у каждой клетки случайное любимое направление, а число импульсов колеблется от шума, как в живом мозге.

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

Справа средняя ошибка в градусах (*mistaken by … degrees on average*). Одна клетка промахивается на 47 градусов, это половина прямого угла. Десять снижают ошибку до 12, сто до 4. Если клеток вдесятеро больше, ошибка становится примерно втрое меньше. По тому же [закону больших чисел](/glossary/law-of-large-numbers/) растёт и точность опросов.

## Зачем мозгу столько голосов

**Чтобы переживать потери.** Тысячи нервных клеток гибнут или замолкают, а мы этого не замечаем.

**Чтобы различать мелочи.** Глаз замечает, что две линии сдвинуты, даже если сдвиг меньше расстояния между его светочувствительными клетками, потому что положение линии складывается из ответов многих клеток.

**Чтобы сомневаться.** Если голоса разбегаются, мозг видит, что ответ ненадёжен.

## Популяционный код в нейроинтерфейсах и языковых моделях

На том же голосовании держатся [нейроинтерфейсы](/glossary/brain-computer-interface/), устройства, которые превращают сигналы мозга в команды. Около сотни электродов слышат малую часть клеток, программа складывает их голоса и двигает курсор или роботизированную руку.

Нечто похожее происходит в языковых моделях. Смысл слова распределён по тысячам чисел, и ни одно из них по отдельности ничего определённого не значит. Такой список чисел называют [эмбеддингом](/glossary/embedding/).
