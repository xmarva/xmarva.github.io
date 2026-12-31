---
layout: term
permalink: /ru/glossary/place-cells/
term: place-cells
title: "Клетки места"
aka: "Place cells, нейроны места"
seo_title: "Клетки места, как мозг знает, где вы находитесь"
seo_description: "Клетки места в гиппокампе отвечают только в определённой точке комнаты. Как их нашли, как программа узнаёт по ним, где крыса, и почему карта меняется."
answer: "Клетки места — это нервные клетки, каждая из которых активна, только когда животное находится в определённой точке. Вместе они составляют карту местности, и по их сигналам можно сказать, где животное, даже не видя его. В другой комнате из тех же клеток складывается другая карта. Нашли их в гиппокампе, части мозга, от которой зависит и память."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "Как животное находит дорогу и чему здесь учатся программы"
sources:
  - "O'Keefe, J., & Dostrovsky, J. (1971). [The hippocampus as a spatial map. Preliminary evidence from unit activity in the freely-moving rat](https://doi.org/10.1016/0006-8993(71)90358-1). Brain Research, 34(1), 171–175."
  - "Wilson, M. A., & McNaughton, B. L. (1993). [Dynamics of the hippocampal ensemble code for space](https://doi.org/10.1126/science.8351520). Science, 261(5124), 1055–1058."
  - "Ekstrom, A. D., Kahana, M. J., Caplan, J. B., et al. (2003). [Cellular networks underlying human spatial navigation](https://doi.org/10.1038/nature01964). Nature, 425(6954), 184–188."
near: [grid-cells, hippocampus, population-coding, memory-consolidation]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-place-cells.png
og_image_alt: "Клетки места, как мозг знает, где вы находитесь"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/place-cells.liquid %}

## Клетка, которой нравится один угол

В 1971 году крыса свободно ходила по комнате, а Джон О’Киф и Джонатан Достровский записывали отдельные клетки её [гиппокампа](/glossary/hippocampus/). Одна клетка молчала во всей комнате и отвечала только в определённом углу, соседняя отвечала у стены. Что крыса там делала и часто даже куда смотрела, было почти неважно.

О’Киф понял, что это карта. В 2014 году он получил за неё Нобелевскую премию вместе с Мэй-Бритт и Эдвардом Мозерами, которые нашли [клетки решётки](/glossary/grid-cells/), отмечающие в комнате равноудалённые точки.

## Как узнать по клеткам, где крыса

Если каждая клетка означает своё место, карту можно читать и в обратную сторону, от сигналов к месту. В нашей программе 80 клеток, и их места разбросаны по комнате. Берём сигналы за полсекунды и считаем среднее по местам. Чем больше сигналов дала клетка, тем больше весит её место.

```python
import numpy as np

rng = np.random.default_rng(1)
places = rng.uniform(0, 100, size=(80, 2))              # 80 cells, each one has its place in a room of 100 by 100 cm

def activity(rat):
    """How many signals each cell gives in half a second: many near its place, almost none far away."""
    distance = np.linalg.norm(places - rat, axis=1)
    return rng.poisson(8 * np.exp(-(distance / 15) ** 2 / 2))

misses = []
for name, rat in (("by the door", (10, 20)), ("in the middle", (50, 55)), ("by the food", (85, 70))):
    a = activity(np.array(rat))
    guess = a @ places / a.sum()                        # the average of the places, busy cells count for more
    print(f"{name:14s} the rat is at {rat}, the cells say ({guess[0]:.0f}, {guess[1]:.0f}), {np.count_nonzero(a)} of 80 active")
```

<pre class="gl-out gl-told" markdown="0"><code>by the door    the rat is at (10, 20), the cells say (22, 24), 17 of 80 active
in the middle  the rat is at (50, 55), the cells say (50, 54), 28 of 80 active
by the food    the rat is at (85, 70), the cells say (83, 69), 20 of 80 active</code></pre>

В каждой строке написано, где крыса стоит (*the rat is at*), где она по словам клеток (*the cells say*) и сколько клеток из 80 активно (*active*). В середине комнаты (*in the middle*) и у еды (*by the food*) ошибка сантиметр-два, а у двери (*by the door*) около двенадцати. За стеной мест уже нет, поэтому среднее сдвигается к середине комнаты.

С настоящей крысой это тоже получилось. В 1993 году Мэтью Уилсон и Брюс Макнотон записали 73–148 клеток и смогли проследить по ним её путь.

## Что происходит с картой в другой комнате

Когда крыса попадает в другую комнату, карта меняется. Клетка, которой нравился угол, теперь отвечает в центре или совсем молчит. Новая карта устанавливается за минуты, а стоит крысе вернуться, возвращается и прежняя.

Выходит, клетки не закреплены за местами навсегда. Они больше похожи на буквы, из которых складываются разные слова. Может быть, такая гибкость нужна гиппокампу и для [памяти о событиях](/glossary/episodic-memory/).

## Клетки места у людей

Некоторым людям с тяжёлой эпилепсией перед операцией вводят в мозг тонкие электроды. В 2003 году такие пациенты играли в игру, где надо водить такси по виртуальному городу. В их гиппокампе нашлись клетки, которые отвечали в определённых местах города.

Похожие клетки появляются и в программах. У сети, которую учат предсказывать, где она окажется после следующего шага, часто возникают элементы, отвечающие на места, хотя никто её об этом не просит. Похоже, карта — просто удобный способ решить такую задачу.
