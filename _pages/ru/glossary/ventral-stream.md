---
layout: term
permalink: /ru/glossary/ventral-stream/
term: ventral-stream
title: "Вентральный путь"
aka: "Ventral stream, вентральный зрительный путь, путь «что»"
seo_title: "Вентральный путь, как мозг узнаёт предметы"
seo_description: "Вентральный путь — это цепочка областей мозга, которая распознаёт, что мы видим. Его ступени от линий до лиц и сходство с нейросетями, пример на Python."
answer: "Вентральный путь — это цепочка областей мозга, которая распознаёт, что перед нами: чашка, слово или лицо друга. Она начинается в затылке и идёт вперёд по нижней стороне мозга. В начале клетки отвечают на простое, например на наклонную линию, а в конце на целые предметы и лица, где бы те ни находились. Вся дорога занимает одну-две десятых секунды."
lessons:
  - url: /blog/2026/cognitive-science-04-ventral-stream/
    why: "Опыт Хьюбела и Визеля и записи клеток обезьяны, повторённые на нейросети"
sources:
  - "Goodale, M. A., & Milner, A. D. (1992). [Separate visual pathways for perception and action](https://doi.org/10.1016/0166-2236%2892%2990344-8). Trends in Neurosciences, 15(1), 20–25."
  - "Goodale, M. A., Milner, A. D., Jakobson, L. S., & Carey, D. P. (1991). [A neurological dissociation between perceiving objects and grasping them](https://doi.org/10.1038/349154a0). Nature, 349, 154–156."
  - "Yamins, D. L. K., Hong, H., Cadieu, C. F., et al. (2014). [Performance-optimized hierarchical models predict neural responses in higher visual cortex](https://doi.org/10.1073/pnas.1403112111). PNAS, 111(23), 8619–8624."
near: [receptive-field, face-cells, texture-bias, vision-transformer]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-ventral-stream.png
og_image_alt: "Вентральный путь, как мозг узнаёт предметы"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/ventral-stream.liquid %}

## От линий к лицам

Сигнал от глаз приходит в затылок, в область V1, и ничего похожего на чашку там ещё нет. Клетки V1 видят крошечные кусочки картинки и отвечают на линии и края. Дальше, в областях V2 и V4, важны уже текстура и изгибы контура. А в последней области, нижней височной коре, или IT, есть клетки, которые отвечают на руку или на [лицо](/glossary/face-cells/).

С каждой ступенью клетки смотрят на больший кусок картинки, и им всё менее важно, где именно находится предмет. Поэтому чашку мы узнаём и слева, и справа, и вблизи, и вдали.

И всё это быстро. Если показать людям фотографию на одну пятидесятую секунды, они могут сказать, есть ли на ней животное, а судя по записям электрической активности, мозг знает ответ примерно через 0,15 секунды.

## Узнавание по точкам и по фигуре

Почему бы сразу не запомнить картинку и не сравнивать с ней? Посмотрим, что из этого выйдет. На поле 9 × 9 точек стоит одна из трёх букв, T, L или X. Каждую программа видела один раз, в середине, а узнавать должна во всех остальных местах.

```python
import numpy as np

letters = {"T": ["###", ".#.", ".#."], "L": ["#..", "#..", "###"], "X": ["#.#", ".#.", "#.#"]}
def place(name, row, column):                             # a letter in some place of a field of 9 x 9 dots
    field = np.zeros((9, 9), int)
    field[row:row + 3, column:column + 3] = [[c == "#" for c in line] for line in letters[name]]
    return field

def early(field):                                         # the beginning: which dots are light, and where
    return field.flatten()

def late(field):                                          # the end: is there such a shape anywhere
    found = []
    for name in letters:
        shape = place(name, 0, 0)[:3, :3] * 2 - 1
        found.append(max((field[r:r + 3, c:c + 3] * shape).sum() for r in range(7) for c in range(7)))
    return np.array(found)

for title, look in (("early area", early), ("late area", late)):
    seen = {name: look(place(name, 3, 3)) for name in letters}            # each letter was seen once, in the middle
    right = [min(seen, key=lambda s: np.abs(look(place(name, r, c)) - seen[s]).sum()) == name
             for name in letters for r in range(7) for c in range(7) if (r, c) != (3, 3)]
    print(f"{title:12} recognised in other places {np.mean(right):4.0%}")
```

<pre class="gl-out" markdown="0"><code>early area   recognised in other places  33%
late area    recognised in other places 100%</code></pre>

Ранняя область (*early area*) запомнила, какие точки были светлыми. Букву сдвинули, точки уже другие, и узнать удаётся 33 %, столько же, сколько наугад из трёх букв. Поздняя (*late area*) спрашивает иначе, есть ли такая фигура где-нибудь на поле. Она узнаёт все буквы на новых местах (*recognised in other places*), но не может сказать, где они.

В мозге между этими двумя способами много ступеней, и переход идёт постепенно.

## Второй путь, для руки

Но чтобы взять чашку, мало её узнать. В 1982 году Лесли Унгерлейдер и Мортимер Мишкин описали два зрительных пути. Вентральный, нижний, выясняет, *что* перед нами, а дорсальный, верхний, — *где* это.

В 1991 году Мелвин Гудейл и Дэвид Милнер изучали пациентку, известную как D. F., у которой вентральный путь пострадал от отравления угарным газом. Она не могла сказать, под каким углом повёрнута щель, похожая на прорезь почтового ящика. Но когда её просили опустить туда карточку, рука поворачивала карточку правильно. Значит, дорсальный путь управляет движениями и может работать, даже когда человек не в силах описать, что видит.

## Сходство с нейросетями

[Свёрточные](/glossary/convolution/) нейросети, которые узнают фотографии, устроены похоже: от слоя к слою их элементы видят всё больший кусок картинки. В 2014 году Дэниел Яминс, Джеймс Дикарло и коллеги показали, что сходство не только внешнее. Чем лучше сеть узнавала предметы, тем лучше её последние слои предсказывали ответы клеток в области IT у обезьяны. Быть похожей на мозг её никто не учил.

Позже эта связь нарушилась. Новейшие сети узнают фотографии лучше прежних, но клетки лучше уже не предсказывают. Кроме того, многие сети больше опираются на [текстуру](/glossary/texture-bias/), а люди на форму.
