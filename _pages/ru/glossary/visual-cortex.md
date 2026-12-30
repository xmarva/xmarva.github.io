---
layout: term
permalink: /ru/glossary/visual-cortex/
term: visual-cortex
title: "Зрительная кора"
aka: "Visual cortex, V1"
seo_title: "Зрительная кора, где мозг собирает картину мира"
seo_description: "Зрительная кора разбирает изображение на края и собирает заново. Открытие Хьюбела и Визеля, почему мы резко видим только центр взгляда, и расчёт на Python."
answer: "Зрительная кора — область на затылке, которая получает сигналы от глаз. Её первая часть, V1, находит в картинке маленькие края и полоски. Следующие области собирают формы, цвета, движение и целые предметы. Почти половина места в ней отдана центру взгляда, маленькой части того, что мы видим."
lessons:
  - url: /blog/2026/cognitive-science-04-ventral-stream/
    why: "Через какие области проходит изображение, пока мозг узнаёт предмет"
sources:
  - "HUBEL, D. H., & WIESEL, T. N. (1959). [Receptive fields of single neurones in the cat's striate cortex](https://doi.org/10.1113/jphysiol.1959.sp006308). Journal of Physiology, 148, 574–591."
  - "HUBEL, D. H., & WIESEL, T. N. (1962). [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex](https://doi.org/10.1113/jphysiol.1962.sp006837). Journal of Physiology, 160, 106–154."
  - "Horton, J. C., & Hoyt, W. F. (1991). [The representation of the visual field in human striate cortex. A revision of the classic Holmes map](https://doi.org/10.1001/archopht.1991.01080060080030). Archives of Ophthalmology, 109(6), 816–824."
  - "Zihl, J., von Cramon, D., & Mai, N. (1983). [Selective disturbance of movement vision after bilateral brain damage](https://doi.org/10.1093/brain/106.2.313). Brain, 106 (Pt 2), 313–340."
near: [receptive-field, ventral-stream, convolution, blindsight]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-visual-cortex.png
og_image_alt: "Зрительная кора, где мозг собирает картину мира"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/visual-cortex.liquid %}

## Край стекла

В 1958 году Дэвид Хьюбел и Торстен Визель показывали кошке точки и через динамик слушали одну клетку её зрительной коры. Клетка часами молчала. И вдруг, когда они меняли стеклянную пластинку, затрещала как пулемёт. Точка была ни при чём. Клетка ответила на тень от края стекла, тонкую линию, которая двигалась по экрану.

Оказалось, что каждая клетка V1 отвечает на линию определённого наклона в определённом месте. Одной нравятся вертикальные, соседней чуть наклонённые. В 1981 году оба учёных получили за эту работу Нобелевскую премию.

## Карта, на которой центр огромен

Соседние точки того, что вы видите, попадают в соседние точки V1. То есть в коре лежит карта поля зрения. Но она сильно растянута. В 1991 году Джонатан Хортон и Уильям Хойт вывели для неё формулу по травмам пациентов.

```python
from math import log

def cortex(edge):
    """The area for the field of view from the centre to the edge, in degrees, by the formula of Horton and Hoyt."""
    return log((edge + 0.75) / 0.75) + 0.75 / (edge + 0.75) - 1

whole = cortex(90)
start = 0
for edge, what in ((2.5, "a word under the gaze"), (10, "a page around it"), (30, "a desk"), (90, "everything else")):
    print(f"{start:4.1f}–{edge:4.1f} degrees  {what:22s} {(cortex(edge) - cortex(start)) / whole:4.0%} of the cortex, {(edge**2 - start**2) / 90**2:6.2%} of the view")
    start = edge
```

<pre class="gl-out gl-told" markdown="0"><code> 0.0– 2.5 degrees  a word under the gaze   18% of the cortex,  0.08% of the view
 2.5–10.0 degrees  a page around it        27% of the cortex,  1.16% of the view
10.0–30.0 degrees  a desk                  26% of the cortex,  9.88% of the view
30.0–90.0 degrees  everything else         28% of the cortex, 88.89% of the view</code></pre>

*Degrees* — градусы от центра взгляда, *a word under the gaze* — слово под взглядом, *a page around it* — страница вокруг, *a desk* — стол, *everything else* — всё остальное, *of the cortex* — доля коры, *of the view* — доля поля зрения. Слово под взглядом занимает меньше тысячной доли картины, а работает над ним 18 % V1. Формула считает поле зрения кругом, поэтому доли приблизительные.

Это легко проверить. Посмотрите на это слово и попробуйте, не двигая глазами, прочитать то, что стоит на десять слов дальше. Не получится. Мы этого не замечаем, потому что глаза прыгают на новое место примерно три раза в секунду.

## Области за областями

Из V1 сигнал идёт дальше, ещё в десятки областей. Один путь ведёт к вискам, и там мозг узнаёт лица и вещи. О нём есть отдельная страница, [вентральный путь](/glossary/ventral-stream/). Другой ведёт вверх и помогает видеть, где находятся вещи, и дотягиваться до них.

Что бывает, если пропало одно звено, показала пациентка, которую описали в 1983 году. После инсульта она хорошо видела цвета и лица, но не видела движения. Когда она наливала чай, струя казалась ей застывшей, и она не успевала вовремя остановиться. Машина, которая только что была далеко, вдруг оказывалась рядом.

## Что общего с нейросетью

[Свёрточная сеть](/glossary/convolution/), которую учили узнавать фотографии, сама приходит почти к тому же. Её первый слой заполняется детекторами краёв с разным наклоном. Следующие слои находят текстуры, части и целые предметы.

Сходство неполное. Обычная сеть видит всю картинку одинаково резко и передаёт сигнал только вперёд. А зрительная кора получает от областей, которые стоят выше, не меньше сигналов, чем снизу. Они подсказывают, чего ожидать.
