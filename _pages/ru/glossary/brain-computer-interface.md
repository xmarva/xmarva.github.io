---
layout: term
permalink: /ru/glossary/brain-computer-interface/
term: brain-computer-interface
title: "Нейроинтерфейс"
aka: "Brain-computer interface, BCI, интерфейс мозг-компьютер"
seo_title: "Нейроинтерфейс, как мысль двигает курсор на экране"
seo_description: "Нейроинтерфейс превращает сигналы нервных клеток в движение курсора или в слова. Как учится программа-переводчик и что пациенты уже умеют."
answer: "Нейроинтерфейс — это устройство, которое записывает сигналы мозга и превращает их в команды для компьютера, роботизированной руки или голоса. Его делают прежде всего для людей, у которых мозг работает, а тело не слушается. Переводит сигналы программа, которая училась на записях этого человека."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "Что общего у языковых областей мозга и языковой модели"
sources:
  - "Hochberg, L. R., Serruya, M. D., Friehs, G. M., et al. (2006). [Neuronal ensemble control of prosthetic devices by a human with tetraplegia](https://doi.org/10.1038/nature04970). Nature, 442(7099), 164–171."
  - "Hochberg, L. R., Bacher, D., Jarosiewicz, B., et al. (2012). [Reach and grasp by people with tetraplegia using a neurally controlled robotic arm](https://doi.org/10.1038/nature11076). Nature, 485(7398), 372–375."
  - "Willett, F. R., Kunz, E. M., Fan, C., et al. (2023). [A high-performance speech neuroprosthesis](https://doi.org/10.1038/s41586-023-06377-x). Nature, 620(7976), 1031–1036."
  - "Card, N. S., Wairagkar, M., Iacobacci, C., et al. (2024). [An Accurate and Rapidly Calibrating Speech Neuroprosthesis](https://doi.org/10.1056/NEJMoa2314132). New England Journal of Medicine, 391(7), 609–618."
  - "Kunz, E. M., Abramovich Krasa, B., Kamdar, F., et al. (2025). [Inner speech in motor cortex and implications for speech neuroprostheses](https://doi.org/10.1016/j.cell.2025.06.015). Cell, 188(17), 4658–4673."
  - "MIT Technology Review (2026). [Brain-computer interface trials are taking off](https://www.technologyreview.com/2026/06/19/1139270/)."
near: [motor-cortex, eeg, population-coding, linear-regression]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-brain-computer-interface.png
og_image_alt: "Нейроинтерфейс, как мысль двигает курсор на экране"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/brain-computer-interface.liquid %}

## Путь от желания к движению

Когда вы хотите двинуть рукой, клетки [моторной коры](/glossary/motor-cortex/) дают сигналы, и те бегут по спинному мозгу к мышцам. Если спинной мозг повреждён, сигналам некуда идти. Но они по-прежнему есть. Человек, парализованный много лет назад, представляет движение, и клетки отвечают почти как раньше.

Поэтому электроды ставят на кору или прямо в неё. Самая известная решётка электродов — это квадрат четыре на четыре миллиметра с 96 иголками. Каждая слышит одну или несколько клеток. Сигналы идут в компьютер, и он определяет, какого движения хочет человек.

## Как программа учится понимать клетки

Сначала идёт урок. По экрану движется курсор, а человек представляет, что ведёт его рукой. Программа смотрит, какие клетки при каком движении активнее. Одна предпочитает движение вправо, другая вверх, и каждая ошибается. Вместе они дают хороший ответ, это называют [популяционным кодом](/glossary/population-coding/).

В самом простом случае программа умножает сигнал каждой клетки на подобранный вес и всё складывает. Это обычная [линейная регрессия](/glossary/linear-regression/).

```python
import numpy as np

rng = np.random.default_rng(0)
cells = rng.normal(size=(96, 2))                                # how each of 96 cells reacts to a wish to go right and up

def activity(wish):
    return cells @ wish + rng.normal(size=96)                   # every cell is noisy

# lesson: the person imagines movements that are shown on the screen, and the program looks at the cells
wishes = rng.normal(size=(300, 2))
seen = np.array([activity(w) for w in wishes])
decoder = np.linalg.lstsq(seen, wishes, rcond=None)[0]          # ordinary linear regression

for name, wish in (("right", (1, 0)), ("up", (0, 1)), ("left and down", (-1, -1))):
    x, y = activity(np.array(wish)) @ decoder
    print(f"wants to go {name:14s} {wish}   the cursor goes ({x:.1f}, {y:.1f})")
```

<pre class="gl-out" markdown="0"><code>wants to go right          (1, 0)   the cursor goes (1.0, -0.2)
wants to go up             (0, 1)   the cursor goes (0.0, 0.8)
wants to go left and down  (-1, -1)   the cursor goes (-1.0, -0.8)</code></pre>

*Wants to go* — куда человек хочет, *the cursor goes* — куда идёт курсор. *Right, up, left and down* — это вправо, вверх, влево и вниз. Программе не говорили, что значит каждая из 96 клеток. Она разобралась по трём сотням примеров и теперь ведёт курсор почти туда, куда хочет человек.

## Что пациенты уже умеют

В 2006 году парализованный мужчина так двигал курсор, открывал письма на учебном экране и включал телевизор. В 2012 году женщина, парализованная много лет назад, взяла роботизированной рукой бутылку и сама выпила из неё кофе.

Потом дошло до речи. Человек с БАС, болезнью, при которой мышцы постепенно перестают слушаться, пытается произнести фразу. Губы почти не двигаются, но кора посылает им команды. В 2023 году такие команды превращали в текст со скоростью 62 слова в минуту, и примерно каждое четвёртое слово было ошибочным. В 2024 году у другого пациента верными были уже 97,5 % слов при словаре в 125 тысяч. Компьютер произносил их голосом, похожим на его собственный до болезни.

Здесь участвует и языковая модель. Клетки приблизительно сообщают, какие звуки имелись в виду, а модель подбирает слова, из которых получается вероятная фраза.

## Читает ли он мысли?

Эти устройства слушают области, которые управляют рукой или ртом. Они ловят прежде всего попытку двинуться или что-то сказать. Но в 2025 году в тех же областях нашли и след внутренней речи, то есть слов, которые человек произносит про себя. Поэтому исследователи предлагают защиту, например кодовую фразу, без которой программа такую речь не расшифровывает.

Бывают и шапочки с электродами, которые надевают без операции. В них используют [ЭЭГ](/glossary/eeg/), а она гораздо менее точна. С их помощью можно выбрать букву или направление, но медленно.

У имплантов свои трудности. Нужна операция на мозге, ткань вокруг иголок со временем меняется, и программу приходится учить заново. По оценке, сделанной летом 2026 года, людей с такими электродами во всём мире всего около 150.
