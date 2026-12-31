---
layout: term
permalink: /ru/glossary/china-brain/
term: china-brain
title: "Китайский мозг"
aka: "China brain, Chinese nation, китайская нация"
seo_title: "Китайский мозг, миллиард людей вместо нейронов"
seo_description: "В 1978 году Нед Блок спросил, появится ли разум, если миллиард людей с рациями выполнит работу мозга. Довод, ответы на него и толпа в программе на Python."
answer: "Китайский мозг — это мысленный опыт философа Неда Блока, в котором работу мозга выполняет миллиард людей с рациями. Каждый следует простому правилу, например «услышал такой сигнал — передай вот этот», а вместе они повторяют всё, что происходит в голове одного человека. Если вам кажется, что толпа ничего не почувствует, вы сомневаетесь, что для разума достаточно правильно выполнять его работу."
lessons:
  - url: /blog/2026/theories-of-consciousness/
    why: "Этот опыт рядом с соседними и что он говорит о машинах"
sources:
  - "Block, N. (1978). [Troubles with functionalism](https://doi.org/10.4159/harvard.9780674594623.c31). Reprinted in Readings in Philosophy of Psychology, 1, 268–305."
  - "Chalmers, D. J. (1995). [Absent qualia, fading qualia, dancing qualia](https://consc.net/papers/qualia.html). Conscious Experience."
near: [functionalism, chinese-room, inverted-spectrum, global-workspace]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-china-brain.png
og_image_alt: "Китайский мозг, миллиард людей вместо нейронов"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/china-brain.liquid %}

## Против чего придуман китайский мозг

Боль вызвана повреждением, заставляет отдёрнуть руку и портит настроение. Многие философы считают, что любое состояние, которое делает такую работу, и есть боль, а кто её выполняет, нервные клетки, микросхема или что-то ещё, неважно. Этот взгляд называют [функционализмом](/glossary/functionalism/).

В 1978 году Блок предложил отнестись к нему всерьёз. Раз материал не важен, пусть работу мозга выполнит население Китая. Эту страну он выбрал потому, что в ней живёт миллиард человек, отсюда и название. Люди переговариваются по рации, а спутники показывают в небе буквы, по которым каждый видит, в каком состоянии сейчас вся система. В течение часа толпа управляет искусственным телом, и тело ведёт себя так, как вели бы себя вы.

По функционализму, на этот час в мире появится ещё один разум. Большинству людей трудно в это поверить.

## Толпа, которая узнаёт цифры

Миллиард людей в программу не поместится, но небольшой «мозг» собрать можно. Мы взяли нейросеть из 40 клеток, которая узнаёт рукописные цифры, и каждую клетку заменили «человеком». Он знает только свой список чисел, умножает на них то, что услышал по рации, и складывает всё.

Первые тридцать человек передают результат дальше, а если он меньше нуля, передают ноль. Последние десять соответствуют цифрам от 0 до 9, хотя сами об этом не знают. Ответом толпы считается та цифра, у чьего человека результат самый большой.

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

Толпа из 40 человек (*people in the crowd*) узнаёт 93 % цифр (*digits recognised by the crowd*) и во всех случаях отвечает так же, как нейросеть (*same answers*). При этом никто из сорока не знает, какая это была цифра, и даже не догадывается, что речь шла о цифрах. Значит, умение узнавать принадлежит толпе целиком, и с этим никто не спорит. Спорят о том, может ли ей целиком принадлежать и *чувство*.

## Что отвечают Блоку

**Чувство было бы у толпы.** Ни одна клетка вашего мозга тоже не чувствует боли, хотя вы её чувствуете. Поэтому, если никто из людей ничего не заметил, это ничего не доказывает.

**Нас подводит воображение.** Система слишком велика и медленна для нашей интуиции. Крошечное существо, гуляющее среди наших нервных клеток, тоже не увидело бы там никакого разума.

**Чего-то не хватает.** Возможно, важно, из чего разум сделан. Тогда не подойдёт ни толпа, ни компьютер.

## Чем толпа похожа на языковую модель

Большая языковая модель тоже выполняет множество простых действий, умножений и сложений. В принципе их могли бы проделать люди с карандашами, только ушла бы на это целая вечность. Если вы уверены, что толпа с карандашами ничего не чувствует, трудно верить, что при тех же вычислениях чувствует микросхема. А если микросхема чувствовать может, то может и толпа.

Китайский мозг легко спутать с [китайской комнатой](/glossary/chinese-room/) Джона Сёрла. Там один человек работает по книге правил, и спрашивают о понимании. Здесь людей миллиард, и спрашивают о чувствах.
