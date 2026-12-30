---
layout: term
permalink: /ru/glossary/mean-squared-error/
term: mean-squared-error
title: "Средняя квадратичная ошибка"
aka: "MSE, mean squared error"
seo_title: "Средняя квадратичная ошибка и влияние одного выброса"
seo_description: "Средняя квадратичная ошибка возводит каждый промах в квадрат и берёт среднее. Пять квартир и пентхаус на Python показывают, чем она удобна и чем опасна."
answer: "Средняя квадратичная ошибка — это среднее квадратов всех промахов. Промах на 1 добавляет к сумме 1, промах на 10 добавляет 100. Поэтому больше всего она следит за крупными ошибками и ради них соглашается на много мелких. Её легко вычислять и дифференцировать. Слабое место в том, что одно странное значение в данных может перетянуть к себе весь ответ."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Где в обучении модели нужны квадраты ошибок"
sources:
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
  - "Stigler, S. M. (1981). [Gauss and the invention of least squares](https://doi.org/10.1214/aos/1176345451). The Annals of Statistics, 9(3), 465–474."
near: [loss-function, linear-regression, normal-distribution, variance]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-mean-squared-error.png
og_image_alt: "Средняя квадратичная ошибка и влияние одного выброса"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/mean-squared-error.liquid %}

## Назвать аренду одним числом

В доме пять квартир. Четыре сдают за 700–850 в месяц, а пятая — пентхаус за 4000. Вас просят назвать одно число, которое как можно ближе ко всем пяти ценам. Что вы скажете?

```python
import numpy as np

rents = np.array([700, 750, 800, 850, 4000])     # five flats, one of them a penthouse

guesses = np.arange(600, 4001)
squares = [((rents - guess) ** 2).mean() for guess in guesses]
absolute = [np.abs(rents - guess).mean() for guess in guesses]
print("one number with the smallest squared error ", guesses[np.argmin(squares)], "  mean  ", rents.mean())
print("one number with the smallest absolute error", guesses[np.argmin(absolute)], "  median", np.median(rents))

miss = rents - rents.mean()
print("share of the penthouse in the squared error", round((miss ** 2)[-1] / (miss ** 2).sum(), 2))
```

<pre class="gl-out" markdown="0"><code>one number with the smallest squared error  1420   mean   1420.0
one number with the smallest absolute error 800   median 800.0
share of the penthouse in the squared error 0.8</code></pre>

*Rents* — цены аренды, *one number with the smallest squared error* — одно число с самой маленькой квадратичной ошибкой, *absolute error* — ошибка без квадратов, просто расстояние.

Всё зависит от того, как измерять близость. Если считать квадраты, лучшее число 1420, и это среднее. Если считать сами расстояния, лучшее число 800, и это медиана, средняя по порядку цена из пяти.

Последняя строка объясняет, почему ответы так далеко друг от друга. Один пентхаус даёт 80 % всей квадратичной ошибки. Чтобы уменьшить эту часть, ответ сдвигается к нему и бросает четыре обычные квартиры.

$$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

Здесь $$y_i$$ — настоящее значение, $$\hat{y}_i$$ — предсказание, а $$n$$ — число примеров.

## Почему квадраты

Во-первых, исчезает знак. Промах на 5 в любую сторону даёт 25, и промахи не могут погасить друг друга.

Во-вторых, кривая гладкая. [Производная](/glossary/derivative/) квадрата — это удвоенный промах, поэтому вдали от цели обучение делает большие шаги, а рядом с ней маленькие. У простого расстояния шаг везде одинаков, а в нуле он скачком меняет направление.

В-третьих, есть причина из теории вероятностей. Если ошибки в данных распределены [нормально](/glossary/normal-distribution/), ответ с самой маленькой квадратичной ошибкой ещё и самый правдоподобный.

Методу больше двухсот лет. Адриен-Мари Лежандр опубликовал его в 1805 году, чтобы вычислять орбиты комет, а Карл Фридрих Гаусс писал, что пользуется им с 1795 года. Они спорили, кто был первым.

## Когда выбрать другое

Если в данных могут быть странные значения, например сломался датчик или к цене приписали лишний ноль, берут расстояние без квадрата или функцию Хьюбера. Она считает квадраты для маленьких промахов и простое расстояние для больших.

Ещё из-за квадратов выходят размытыми картинки, которые рисует модель. Если она не может выбрать между двумя положениями края, самую маленькую квадратичную ошибку даёт что-то среднее, а оно выглядит как размытое пятно. [Диффузионные модели](/glossary/diffusion-model/) тоже обучают с квадратичной ошибкой, но они предсказывают шум, который примешали к картинке, и убирают его за много маленьких шагов.
