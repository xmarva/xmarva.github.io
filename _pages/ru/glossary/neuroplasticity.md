---
layout: term
permalink: /ru/glossary/neuroplasticity/
term: neuroplasticity
title: "Нейропластичность"
aka: "Neuroplasticity, пластичность мозга"
seo_title: "Нейропластичность, как практика меняет мозг человека"
seo_description: "Нейропластичность — это способность мозга менять свои связи. Таксисты Лондона, скрипачи, потерянный палец и модель на Python, в которой всего 60 клеток."
answer: "Нейропластичность — это способность мозга менять свои связи из-за того, что мы делаем и что с нами происходит. Контакты между нервными клетками усиливаются или слабеют, вырастают новые, а участки мозга берутся за другую работу. Так мы учимся, и так люди восстанавливаются после инсульта. Мозг меняется всю жизнь, просто в детстве быстрее."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Как один нейрон меняет свои связи, пока учится"
sources:
  - "Maguire, E. A., Gadian, D. G., Johnsrude, I. S., et al. (2000). [Navigation-related structural change in the hippocampi of taxi drivers](https://doi.org/10.1073/pnas.070039597). PNAS, 97(8), 4398–4403."
  - "Woollett, K., & Maguire, E. A. (2011). [Acquiring \"the Knowledge\" of London's layout drives structural brain changes](https://doi.org/10.1016/j.cub.2011.11.018). Current Biology, 21(24), 2109–2114."
  - "Merzenich, M. M., Nelson, R. J., Stryker, M. P., et al. (1984). [Somatosensory cortical map changes following digit amputation in adult monkeys](https://doi.org/10.1002/cne.902240408). Journal of Comparative Neurology, 224(4), 591–605."
  - "Elbert, T., Pantev, C., Wienbruch, C., et al. (1995). [Increased cortical representation of the fingers of the left hand in string players](https://doi.org/10.1126/science.270.5234.305). Science, 270(5234), 305–307."
near: [long-term-potentiation, critical-period, hippocampus, hebbian-learning]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-neuroplasticity.png
og_image_alt: "Нейропластичность, как практика меняет мозг человека"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/neuroplasticity.liquid %}

## Как экзамен меняет мозг таксиста

Чтобы стать водителем чёрного кэба в Лондоне, надо выучить наизусть около 25 тысяч улиц. На это уходит три-четыре года, и примерно половина кандидатов сходит с дистанции.

В 2000 году Элеанор Магуайр с коллегами сравнили мозг таксистов и других людей. У таксистов была больше задняя часть [гиппокампа](/glossary/hippocampus/), который помогает находить дорогу, и чем дольше человек работал за рулём, тем она была больше. Правда, люди с таким мозгом могли просто чаще идти в таксисты.

Чтобы это проверить, 79 новичков обследовали до обучения и через несколько лет. Сначала разницы не было. Потом задняя часть гиппокампа выросла у тех, кто сдал экзамен, а у тех, кто не сдал, осталась прежней. Похоже, дело всё-таки в учёбе.

## Кому достаётся место потерянного пальца

Поверхность тела разложена в коре, наружном слое мозга, как карта, и у каждого пальца есть своя часть. В 1984 году Майкл Мерцених с коллегами посмотрели, что происходит у обезьяны, потерявшей палец. Через несколько месяцев его часть отвечала на прикосновения к соседним пальцам.

Для этого хватает простого правила. У каждой клетки есть точка на руке, на которую она отвечает сильнее всего. При каждом касании у клетки, которая ответила лучше всех, и у её соседок эта точка чуть сдвигается к месту касания.

```python
import numpy as np

rng = np.random.default_rng(0)
cells = np.linspace(0, 5, 60)                       # 60 cells in a row, each answers to one place on the hand

def live(cells, touches):
    """The cell that answers best, and its neighbours in the row, move a little towards every touch."""
    cells = cells.copy()
    for touch in touches:
        best = np.argmin(abs(cells - touch))
        near = np.exp(-((np.arange(len(cells)) - best) ** 2) / 8)
        cells += 0.05 * near * (touch - cells)
    return cells

def share(cells):
    return [int(((cells >= f) & (cells < f + 1)).sum()) for f in range(5)]

hand = live(cells, rng.uniform(0, 5, 20_000))
no_third = [t for t in rng.uniform(0, 5, 20_000) if not 2 <= t < 3]
print("fingers               1   2   3   4   5")
print("an ordinary hand  ", "".join(f"{n:4d}" for n in share(hand)))
print("the third is gone ", "".join(f"{n:4d}" for n in share(live(hand, no_third))))
second = np.where(rng.random(20_000) < 0.6, rng.uniform(1, 2, 20_000), rng.uniform(0, 5, 20_000))
print("much work for 2   ", "".join(f"{n:4d}" for n in share(live(hand, second))))
```

<pre class="gl-out" markdown="0"><code>fingers               1   2   3   4   5
an ordinary hand     11  13  12  13  11
the third is gone    14  14   3  15  14
much work for 2       6  29   8   9   8</code></pre>

В столбцах номера пальцев (*fingers*), в строках число клеток у каждого. Обычная рука (*an ordinary hand*) поделена примерно поровну. Когда третьего пальца нет (*the third is gone*), 9 из 12 его клеток переходят к остальным. А если большую часть работы делает второй (*much work for 2*), ему достаётся 29 клеток из 60.

Нечто похожее видно у скрипачей. Пальцы левой руки прижимают струны, и область этой руки у них больше, чем у тех, кто не играет.

## Чего нейропластичность не может

Отсюда часто делают вывод, что мозг можно перестроить как угодно. Нельзя.

После инсульта люди действительно заново учатся ходить и говорить, но редко полностью. Погибшие клетки почти никогда не возвращаются. Часть их работы берут на себя здоровые участки, и для этого нужно очень много практики.

Да и улучшение обычно узкое. Кто тренируется в играх на память, лучше играет в эти игры, но почти ни в чём другом. И не каждое изменение полезно. Хроническая боль и зависимость — это тоже следы обучения.

## Почему нейросеть забывает старое

Веса нейросети, числа, в которых хранится всё, чему она научилась, тоже меняются, но обычно только во время обучения. Потом их замораживают, и чат-бот не учится на разговоре с вами. Если продолжить обучение на новых данных, сеть быстро теряет старые умения. Это называют катастрофическим забыванием.

Мозг учится всю жизнь, и новое обычно не стирает в нём старого. Как ему это удаётся, хотят понять обе науки, и о мозге, и об ИИ.
