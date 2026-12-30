---
layout: term
permalink: /ru/glossary/encoding-model/
term: encoding-model
title: "Модель кодирования"
aka: "Encoding model, voxelwise encoding model"
seo_title: "Модель кодирования, как предсказывают ответ мозга"
seo_description: "Модель кодирования предсказывает, как каждая точка мозга ответит на звук, картинку или рассказ. Как её обучают, как проверяют и что из неё следует, с кодом."
answer: "Модель кодирования — это программа, которая предсказывает, как мозг ответит на то, что человек видит или слышит. Ей дают описание рассказа или картинки в числах, а она выдаёт ожидаемую активность каждой точки мозга. Обучают её на многочасовых записях одного человека. Если модель хорошо предсказывает ответ на новый рассказ, значит, числа, которые ей дали, описывают что-то такое, на что этот участок мозга действительно откликается."
lessons:
  - url: /blog/2026/cognitive-science-01-fmri-encoding/
    why: "Модель кодирования на основе GPT-2 для настоящей записи мозга"
sources:
  - "Kay, K. N., Naselaris, T., Prenger, R. J., & Gallant, J. L. (2008). [Identifying natural images from human brain activity](https://doi.org/10.1038/nature06713). Nature, 452, 352–355."
  - "Huth, A. G., de Heer, W. A., Griffiths, T. L., Theunissen, F. E., & Gallant, J. L. (2016). [Natural speech reveals the semantic maps that tile human cerebral cortex](https://doi.org/10.1038/nature17637). Nature, 532, 453–458."
  - "Tang, J., LeBel, A., Jain, S., & Huth, A. G. (2023). [Semantic reconstruction of continuous language from non-invasive brain recordings](https://doi.org/10.1038/s41593-023-01304-9). Nature Neuroscience, 26, 858–866."
near: [fmri, noise-ceiling, language-network, linear-probe]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-encoding-model.png
og_image_alt: "Модель кодирования, как предсказывают ответ мозга"
last_modified_at: 2026-12-29
---

{% include glossary/art/ru/encoding-model.liquid %}

## Как её делают

Допустим, человек несколько часов слушал рассказы в сканере [фМРТ](/glossary/fmri/). Мы знаем, что он слышал в каждый момент и как отвечала каждая точка его мозга. Точка здесь — маленький кубик со стороной 2–3 миллиметра, его называют вокселем.

1. **Описать рассказ числами.** Для каждого момента записывают, например, насколько громкая речь, сколько слов звучит в секунду и о чём они.
2. **Найти веса.** Для каждой точки мозга компьютер выясняет, как сильно она отвечает на каждое из этих чисел.
3. **Проверить на новом рассказе.** Модель предсказывает ответ на рассказ, которого не было в обучении, и предсказание сравнивают с записью.

Главный шаг — третий. Модель, где много чисел, можно подогнать под любую старую запись, и только новая покажет, научилась ли она чему-нибудь.

## Придуманный мозг

Придумаем три точки. Первая отвечает на звук, вторая на людей и места в рассказе, третья ни на что. Добавим много шума, как в настоящей записи, и посмотрим, разберётся ли модель.

```python
import numpy as np
from sklearn.linear_model import Ridge

rng = np.random.default_rng(0)
names = ["loudness", "words a second", "people", "food", "places"]
story = rng.normal(size=(600, 5))                      # what was in the story at 600 moments
truth = np.array([[2, 1, 0, 0, 0],                     # a point of the brain that listens to sound
                  [0, 0, 2, 0, 1],                     # one that answers to people and places
                  [0, 0, 0, 0, 0]])                    # one that has nothing to do with the story
brain = story @ truth.T + rng.normal(0, 3, (600, 3))   # its activity, with a lot of noise

model = Ridge(alpha=10).fit(story[:500], brain[:500])  # learn on 500 moments
guess = model.predict(story[500:])                     # and predict the other 100
for point in range(3):
    found = ", ".join(f"{n} {w:.1f}" for n, w in zip(names, model.coef_[point]) if abs(w) > 0.5) or "nothing"
    match = np.corrcoef(guess[:, point], brain[500:, point])[0, 1]
    print(f"point {point + 1}   match with the recording {match:5.2f}   answers to: {found}")
```

<pre class="gl-out gl-told" markdown="0"><code>point 1   match with the recording  0.65   answers to: loudness 2.0, words a second 1.1
point 2   match with the recording  0.60   answers to: people 1.7, places 1.0
point 3   match with the recording -0.12   answers to: nothing</code></pre>

Для первой точки (*point 1*) модель нашла, что важны громкость (*loudness*) и скорость речи (*words a second*), 2,0 и 1,1. Мы закладывали 2 и 1. Для второй она нашла людей (*people*) и места (*places*). Для третьей ничего (*nothing*), и её предсказание с записью не совпадает совсем.

Совпадение (*match with the recording*) измеряют корреляцией, где 1 — полное согласие. Оно остаётся 0,65, хотя веса найдены почти точно, потому что шум предсказать не может никто. Наибольшее возможное значение называют [потолком шума](/glossary/noise-ceiling/).

## Для чего она нужна

**Узнать, чем занят участок мозга.** Сравнивают несколько описаний одного рассказа. Если смысл слов предсказывает точку лучше, чем громкость, она больше связана со смыслом. Так в 2016 году Александр Хут с коллегами построил карту, где видно, какие места коры, наружного слоя мозга, отвечают на слова о людях, о числах или о местах.

**Сравнить мозг с нейросетью.** Числа для описания можно взять изнутри языковой модели, программы, которая предсказывает следующее слово текста. В нашем уроке мы взяли их из модели GPT-2, и ответы на рассказ они предсказали лучше, чем скорость речи.

**Угадать, что человек видит или слышит.** В 2008 году Кендрик Кей с коллегами предсказали ответ мозга на каждую из 120 новых фотографий и смотрели, какое предсказание ближе к записи. У одного из двух участников верная фотография нашлась в 92 % случаев, у другого в 72 %, а наугад было бы 0,8 %.

## Чего из неё не следует

Если числа языковой модели хорошо предсказывают мозг, это не доказывает, что мозг устроен как эта модель. Оба могут просто зависеть от одного и того же, например от значения слов или от длины предложения. Поэтому хорошее исследование проверяет и простые описания и показывает, что добавляет к ним сложное.

Модель подходит одному человеку. Для другого записи нужно делать заново. В опытах Джерри Тана с коллегами в 2023 году человек мог и помешать расшифровке, например если про себя перечислял животных.
