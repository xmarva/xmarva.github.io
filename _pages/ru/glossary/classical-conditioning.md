---
layout: term
permalink: /ru/glossary/classical-conditioning/
term: classical-conditioning
title: "Классическое обусловливание"
aka: "Classical conditioning, условный рефлекс"
seo_title: "Условный рефлекс, собаки Павлова и сила удивления"
seo_description: "При классическом обусловливании сигнал начинает означать то, что за ним следует. Собаки Павлова, почему второй сигнал не замечают и правило в коде на Python."
answer: "Классическое обусловливание — это вид обучения, при котором сигнал, прежде ничего не значивший, начинает предвещать важное событие. Собаки Ивана Павлова слышали звук перед каждой едой, и вскоре слюна у них текла от одного звука. Такой выученный ответ называют условным рефлексом. Учится животное, только пока событие его удивляет."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "Как в мозге и в программах работает обучение на удивлении"
sources:
  - "Pavlov, P. I. (2010). [Conditioned reflexes: An investigation of the physiological activity of the cerebral cortex](https://doi.org/10.5214/ans.0972-7531.1017309). Annals of Neurosciences, 17(3), 136–141."
  - "Rescorla, R. A. (1988). [Pavlovian conditioning. It's not what you think it is](https://doi.org/10.1037//0003-066x.43.3.151). American Psychologist, 43(3), 151–160."
  - "Steinberg, E. E., Keiflin, R., Boivin, J. R., et al. (2013). [A causal link between prediction errors, dopamine neurons and learning](https://doi.org/10.1038/nn.3413). Nature Neuroscience, 16(7), 966–973."
  - "Garcia, J., & Koelling, R. A. (1966). [Relation of cue to consequence in avoidance learning](https://doi.org/10.3758/bf03342209). Psychonomic Science, 4, 123–124."
near: [reward-prediction-error, dopamine, amygdala, gradient-descent]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-classical-conditioning.png
og_image_alt: "Условный рефлекс, собаки Павлова и сила удивления"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/classical-conditioning.liquid %}

## Собаки Павлова

Иван Павлов изучал пищеварение и в 1904 году получил за это Нобелевскую премию. Опытам мешали сами собаки. Слюна у них начинала течь ещё до еды, когда они видели миску или слышали шаги того, кто их кормил.

Павлов решил исследовать саму помеху. Собаке давали звук, потом еду, и так раз за разом, пока слюна не потекла от одного звука. Обычно это был метроном или зуммер, а знаменитый звонок использовали только в части опытов.

Если потом много раз давать звук без еды, слюна постепенно перестаёт течь. Но связь не стёрта, и на следующее утро собака может снова пустить слюну на звук.

## Почему второй сигнал ничего не значит

Долго думали, что сигналу и еде достаточно часто идти вместе. В 1968 году Леон Кеймин показал, что этого мало. Сначала крысы узнали, что шум означает удар током. Потом к шуму добавили свет, и ток шёл после обоих, но одного света крысы не боялись. О токе их уже предупреждал шум, и свет не сообщал ничего нового.

В 1972 году Роберт Рескорла и Аллан Вагнер записали это одной строкой. Сила связи меняется на долю удивления, то есть разницы между тем, что пришло, и тем, чего ждали. Проверим на звонке и лампе.

```python
def train(expect, signals, food, times, rate=0.2):
    """Every signal that was there changes by a share of the surprise."""
    for _ in range(times):
        surprise = food - sum(expect[s] for s in signals)
        for s in signals:
            expect[s] += rate * surprise
    return expect

def show(expect):
    return ", ".join(f"{s} {v:.2f}" for s, v in expect.items())

print("bell, 5 times:               ", show(train({"bell": 0}, ["bell"], 1, 5)))
print("bell, 20 times:              ", show(train({"bell": 0}, ["bell"], 1, 20)))
print("then 20 times without food:  ", show(train({"bell": 1}, ["bell"], 0, 20)))
print("bell and light from the start:", show(train({"bell": 0, "light": 0}, ["bell", "light"], 1, 20)))
print("the bell is known, add light: ", show(train({"bell": 0.99, "light": 0}, ["bell", "light"], 1, 20)))
```

<pre class="gl-out" markdown="0"><code>bell, 5 times:                bell 0.67
bell, 20 times:               bell 0.99
then 20 times without food:   bell 0.01
bell and light from the start: bell 0.50, light 0.50
the bell is known, add light:  bell 0.99, light 0.00</code></pre>

Число показывает, насколько сильно собака ждёт еду: 0 — не ждёт совсем, 1 — уверена. После пяти обедов звонок (*bell*) набирает 0,67, после двадцати 0,99, а если дальше звонить без еды (*without food*), ожидание падает почти до нуля.

В двух последних строках к звонку добавлена лампа (*light*). Если они вместе с самого начала (*from the start*), каждому достаётся половина. А если звонок уже знаком (*the bell is known*), лампа не получает ничего, как свет у крыс Кеймина.

По той же формуле в машинном обучении учат простую сеть из одного слоя. А в мозге разницу между полученным и ожидаемым передают клетки, которые выделяют [дофамин](/glossary/dopamine/), и называют её [ошибкой предсказания награды](/glossary/reward-prediction-error/).

## Когда хватает одного раза

В программе все сигналы равны, в жизни нет. В 1966 году Джон Гарсия давал крысам сладкую воду, а позже вызывал у них тошноту. После одного раза они избегали этого вкуса. Связать с тошнотой свет или звук так не удавалось.

Значит, к некоторым связям мозг готов заранее. Животному, которое ест что попало, полезно подозревать именно еду.

## Условный рефлекс в медицине

**Фобии.** Здесь повторяют опыт со звуком без еды. Человека осторожно, раз за разом, сводят с тем, что его пугает, и ничего плохого не происходит.

**Плацебо.** Сигналом бывает и таблетка. Если человек много раз принимал настоящее лекарство, похожая на него пустышка иногда вызывает часть того же действия.

**Зависимость.** Чтобы вызвать тягу, хватает вида знакомого места или шприца. Поэтому могут помочь переезд или новое окружение.
