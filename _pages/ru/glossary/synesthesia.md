---
layout: term
permalink: /ru/glossary/synesthesia/
term: synesthesia
title: "Синестезия"
aka: "Synesthesia"
seo_title: "Синестезия, почему некоторые видят буквы цветными"
seo_description: "При синестезии одно ощущение вызывает другое, и у буквы есть цвет, а у слова вкус. Как её отличают от фантазии и откуда она берётся."
answer: "Синестезия — это особенность восприятия, при которой одно ощущение само собой вызывает другое. Буква может быть красной, хотя напечатана чёрным, у слова бывает вкус, а музыка видится движущимися фигурами. От фантазии её отличает постоянство, и через год у той же буквы будет тот же цвет. Это не болезнь, и встречается она примерно у четырёх человек из ста."
lessons:
  - url: /blog/2026/cognitive-science-05-attention-binding/
    why: "Как мозг соединяет цвет, форму и место в один предмет"
sources:
  - "Simner, J., Mulvenna, C., Sagiv, N., et al. (2006). [Synaesthesia: the prevalence of atypical cross-modal experiences](https://doi.org/10.1068/p5469). Perception, 35(8), 1024–1033."
  - "Eagleman, D. M., Kagan, A. D., Nelson, S. S., et al. (2007). [A standardized test battery for the study of synesthesia](https://doi.org/10.1016/j.jneumeth.2006.07.012). Journal of Neuroscience Methods, 159(1), 139–145."
  - "Nunn, J. A., Gregory, L. J., Brammer, M., et al. (2002). [Functional magnetic resonance imaging of synesthesia: activation of V4/V8 by spoken words](https://doi.org/10.1038/nn818). Nature Neuroscience, 5(4), 371–375."
  - "Witthoft, N., & Winawer, J. (2013). [Learning, memory, and synesthesia](https://doi.org/10.1177/0956797612452573). Psychological Science, 24(3), 258–265."
  - "Witthoft, N., Winawer, J., & Eagleman, D. M. (2015). [Prevalence of learned grapheme-color pairings in a large online sample of synesthetes](https://doi.org/10.1371/journal.pone.0118996). PloS One, 10(3), e0118996."
near: [visual-cortex, qualia, binding-problem, inverted-spectrum]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-synesthesia.png
og_image_alt: "Синестезия, почему некоторые видят буквы цветными"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/synesthesia.liquid %}

## Буква, у которой есть цвет

Для многих людей с синестезией буква А всегда, скажем, красная. Они прекрасно знают, что напечатана она чёрным. Красный цвет просто есть, так же как у слова «лимон» есть для вас смысл, который нельзя выключить.

Цвета у разных людей разные, и они спорят, чья А «правильная». Писатель Владимир Набоков в воспоминаниях подробно описал, какого цвета его буквы. Цветными они были и у его матери, но совпадали только некоторые оттенки.

Буквами дело не ограничивается. Самый частый вид синестезии — цвет у дней недели. У других людей числа стоят в пространстве вдоль линии или музыка движется перед глазами. А вкус у слов встречается редко.

## Как отличить синестезию от фантазии

Заглянуть в чужое восприятие нельзя, но можно проверить, насколько оно постоянно. Человека просят выбрать цвет для каждой буквы, а спустя время без предупреждения спрашивают ещё раз. В модели цвет — это место на круге в 360 градусов.

```python
import random

random.seed(4)
letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def chooses(own, slip):
    """The colour of a letter on a wheel of 360 degrees, with a small slip each time."""
    return {k: v + random.gauss(0, slip) for k, v in own.items()}

def difference(a, b):
    return sum(abs((a[k] - b[k] + 180) % 360 - 180) for k in letters) / len(letters)

own = {k: random.uniform(0, 360) for k in letters}
synesthete = [chooses(own, 6) for _ in range(2)]                # the letter really has a colour
others = [{k: random.uniform(0, 360) for k in letters} for _ in range(2)]   # each time a new guess
print(f"synesthete: between two tests the colour moved by {difference(*synesthete):.0f} degrees")
print(f"others:     between two tests the colour moved by {difference(*others):.0f} degrees")
```

<pre class="gl-out" markdown="0"><code>synesthete: between two tests the colour moved by 6 degrees
others:     between two tests the colour moved by 104 degrees</code></pre>

Между двумя проверками у человека с синестезией (*synesthete*) цвет сместился всего на 6 градусов. У остальных (*others*) он уехал на 104, больше чем на четверть круга, потому что 26 случайных выборов они не запомнили и во второй раз гадали заново. Настоящие тесты устроены так же, и люди, у которых просто богатая фантазия, их не проходят.

В 2006 году Джулия Симнер с коллегами проверила пятьсот человек, которых никто заранее не отбирал. Синестезия встречалась в 88 раз чаще, чем считали раньше, причём у женщин и мужчин примерно одинаково часто.

## Что происходит в мозге

В 2002 году людей, которые видят цвета, когда слышат слова, положили в томограф. Когда они слушали речь, у них включалась область [зрительной коры](/glossary/visual-cortex/), которая работает с цветом, хотя перед глазами ничего цветного не было. Выглядит так, будто сигнал из одного отдела приходит заодно и в другой.

Почему так выходит, пока не решено. Возможно, с детства, когда связей между областями гораздо больше, остаются лишние. А может быть, такие связи есть у всех, но у большинства людей они подавлены.

## Буквы с дверцы холодильника

Синестезия встречается в семьях, так что наследственность играет роль. Но сами цвета могут быть выучены. Натан Уиттхофт и Джонатан Уинавер нашли одиннадцать человек, у которых цвета совпали с набором магнитных букв из их детства. Позже просмотрели цвета 6588 человек, и не меньше чем у 6 % узнавался тот же набор.

Похоже, склонность врождённая, а что именно с чем соединится, может зависеть от игрушки.
