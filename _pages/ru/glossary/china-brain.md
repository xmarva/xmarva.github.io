---
layout: term
permalink: /ru/glossary/china-brain/
term: china-brain
title: "Китайский мозг"
aka: "China brain, Chinese nation, китайская нация"
seo_title: "Китайский мозг, миллиард людей вместо нейронов"
seo_description: "В 1978 году Нед Блок спросил, появится ли разум, если миллиард людей с рациями выполнит работу мозга. Довод, ответы на него и толпа в программе на Python."
answer: "Китайский мозг — это мысленный опыт, в котором миллиард людей выполняет работу мозга. Каждый получает рацию и простое правило, например «услышал такой сигнал — передай вот этот». Вместе они повторяют всё, что происходит в голове одного человека. Почувствует ли такая толпа боль или радость? Опыт придумал философ Нед Блок в 1978 году. Если вам кажется, что она ничего не почувствует, вы сомневаетесь, что для появления разума достаточно правильно выполнять его работу, кто бы это ни делал."
lessons:
  - url: /blog/2026/theories-of-consciousness/
    why: "Этот опыт рядом с соседними и что он говорит о машинах"
sources:
  - "Block, N. (1978). [Troubles with functionalism](https://doi.org/10.4159/harvard.9780674594623.c31). Reprinted in Readings in Philosophy of Psychology, 1, 268–305."
  - "Chalmers, D. J. (1995). [Absent qualia, fading qualia, dancing qualia](https://consc.net/papers/qualia.html). Conscious Experience."
near: [functionalism, chinese-room, inverted-spectrum, global-workspace]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-china-brain.png
og_image_alt: "Китайский мозг, миллиард людей вместо нейронов"
last_modified_at: 2026-12-29
---

{% include glossary/art/ru/china-brain.liquid %}

## Против чего он направлен

Многие философы считают, что разум — это вопрос устройства. Боль — это состояние, которое вызвано повреждением, заставляет отдёрнуть руку и портит настроение. Кто выполняет эту работу, нервные клетки, микросхема или что-то ещё, неважно. Это называют [функционализмом](/glossary/functionalism/).

Блок предложил отнестись к этому всерьёз. Если материал не важен, пусть работу выполнит население Китая. Эту страну Блок выбрал потому, что в ней живёт миллиард человек, отсюда и название опыта. Люди переговариваются по рации, а спутники показывают в небе буквы, по которым каждый видит, в каком состоянии сейчас вся система. В течение часа толпа управляет искусственным телом, и тело ведёт себя так, как вели бы себя вы.

По функционализму, на этот час в мире появится ещё один разум. Большинству людей трудно в это поверить.

## Толпа, которая узнаёт цифры

Миллиард людей в программу не поместить, а небольшой «мозг» можно. Мы взяли нейросеть из 40 клеток, которая узнаёт рукописные цифры, и каждую клетку заменили «человеком». Он знает только свой список чисел, умножает на них то, что услышал по рации, и складывает всё. Первые тридцать человек передают результат дальше, а если он меньше нуля, передают ноль. Последние десять соответствуют цифрам от 0 до 9, хотя сами об этом не знают. Ответом толпы считается та цифра, у чьего человека результат самый большой.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier

x, y = load_digits(return_X_y=True)
x = x / 16
network = MLPClassifier((30,), max_iter=600, random_state=0).fit(x[:1200], y[:1200])

class Person:                                                # knows only a list of numbers and what is heard by radio
    def __init__(self, weights, add):
        self.weights, self.add = weights, add
    def reply(self, heard):
        total = self.add
        for number, weight in zip(heard, self.weights):
            total += number * weight
        return total

first = [Person(w, b) for w, b in zip(network.coefs_[0].T, network.intercepts_[0])]
last = [Person(w, b) for w, b in zip(network.coefs_[1].T, network.intercepts_[1])]

def crowd(picture):
    heard = [max(0, person.reply(picture)) for person in first]       # thirty people listen to the picture
    votes = [person.reply(heard) for person in last]                  # ten people listen to these thirty
    return int(np.argmax(votes))

answers = [crowd(p) for p in x[1200:]]
print(f"people in the crowd: {len(first) + len(last)}")
print(f"digits recognised by the crowd   {np.mean(answers == y[1200:]):.0%}")
print(f"digits recognised by the network {network.score(x[1200:], y[1200:]):.0%}")
print(f"same answers: {np.mean(answers == network.predict(x[1200:])):.0%}")
```

<pre class="gl-out" markdown="0"><code>people in the crowd: 40
digits recognised by the crowd   93%
digits recognised by the network 93%
same answers: 100%</code></pre>

Толпа из 40 человек (*people in the crowd*) узнаёт (*digits recognised by the crowd*) 93 % цифр и во всех случаях отвечает так же, как нейросеть (*same answers*). Никто из сорока не знает, какая это была цифра и даже что речь шла о цифрах. Значит, умение узнавать принадлежит целому. С этим никто не спорит. Вопрос в том, может ли целому принадлежать и *чувство*.

## Что отвечают

**Чувство было бы у толпы.** Ни одна клетка вашего мозга тоже не чувствует боли, а вы чувствуете. Если никто из людей ничего не заметил, это ничего не доказывает.

**Нас подводит воображение.** Система слишком велика и медленна для нашей интуиции. Нам трудно увидеть в ней разум, как не увидело бы его крошечное существо, гуляющее среди наших нервных клеток.

**Чего-то не хватает.** Возможно, важно, из чего разум сделан. Тогда не подойдёт ни толпа, ни компьютер.

## Почему о нём вспоминают сейчас

Работа большой языковой модели — это тоже множество простых действий, умножений и сложений. В принципе их могли бы выполнить люди с карандашами, только это заняло бы у них целую вечность. Если вы уверены, что толпа с карандашами ничего не чувствует, придётся объяснить, почему те же вычисления на микросхеме что-то почувствуют. А если вы думаете, что микросхема может чувствовать, то может и толпа.

Близкий сосед этого опыта — [китайская комната](/glossary/chinese-room/) Джона Сёрла. Там один человек работает по книге правил, и спрашивают о понимании. Здесь людей очень много, и спрашивают о чувствах.
