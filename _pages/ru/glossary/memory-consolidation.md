---
layout: term
permalink: /ru/glossary/memory-consolidation/
term: memory-consolidation
title: "Консолидация памяти"
aka: "Memory consolidation, закрепление памяти"
seo_title: "Консолидация памяти, как сон помогает помнить"
seo_description: "Консолидация превращает свежее воспоминание в прочное. Как мозг повторяет день во сне и почему без повторения нейросети забывают старое, с примером на Python."
answer: "Консолидация памяти — это процесс, при котором свежее и хрупкое воспоминание становится прочным. Гиппокамп, небольшая часть мозга в глубине виска, запоминает событие сразу, а потом много раз повторяет его для коры, наружного слоя мозга, в основном в глубоком сне. Кора учится медленно, но в конце концов может хранить воспоминание без гиппокампа."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "Почему мозг и нейросеть забывают старое, когда учат новое"
sources:
  - "Wilson, M. A., & McNaughton, B. L. (1994). [Reactivation of hippocampal ensemble memories during sleep](https://doi.org/10.1126/science.8036517). Science, 265(5172), 676–679."
  - "Lee, A. K., & Wilson, M. A. (2002). [Memory of sequential experience in the hippocampus during slow wave sleep](https://doi.org/10.1016/S0896-6273(02)01096-6). Neuron, 36(6), 1183–1194."
  - "McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C. (1995). [Why there are complementary learning systems in the hippocampus and neocortex: insights from the successes and failures of connectionist models of learning and memory](https://doi.org/10.1037/0033-295X.102.3.419). Psychological Review, 102(3), 419–457."
  - "Peigneux, P., Laureys, S., Fuchs, S., et al. (2004). [Are spatial memories strengthened in the human hippocampus during slow wave sleep?](https://doi.org/10.1016/j.neuron.2004.10.007). Neuron, 44(3), 535–545."
  - "Rasch, B., Büchel, C., Gais, S., & Born, J. (2007). [Odor cues during slow-wave sleep prompt declarative memory consolidation](https://doi.org/10.1126/science.1138581). Science, 315(5817), 1426–1429."
  - "Rasch, B., & Born, J. (2013). [About sleep's role in memory](https://doi.org/10.1152/physrev.00032.2012). Physiological Reviews, 93(2), 681–766."
near: [hippocampus, place-cells, rem-sleep, long-term-potentiation]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-memory-consolidation.png
og_image_alt: "Консолидация памяти, как сон помогает помнить"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/memory-consolidation.liquid %}

## Крыса бежит ещё раз, во сне

Когда крыса бежит по дорожке, её [клетки места](/glossary/place-cells/) отвечают одна за другой, каждая в своей точке пути. В 1994 году Мэтью Уилсон и Брюс Макнотон продолжили записывать те же клетки, когда крыса уснула. Те, что были активны вместе на дорожке, снова оказались активны вместе. Позже выяснилось, что во сне повторяются целые маршруты в том же порядке, только во много раз быстрее.

У людей происходит похожее. Если днём человек учил дорогу в компьютерной игре, то в глубоком сне его гиппокамп активнее, и чем он активнее, тем лучше человек находит дорогу утром.

## Почему нельзя сразу записать всё в кору

Ночные повторения кажутся лишней работой, ведь кора могла бы запомнить всё сразу. В 1995 году Джеймс Макклелланд, Брюс Макнотон и Рэндалл О’Рейли с помощью нейросетей объяснили, чем это грозит. Если сеть быстро учит новое, она портит то, что знала раньше.

Проверим. Маленькая сеть учит 15 пар, в каждой картинка и ответ к ней, а потом 15 других.

```python
import numpy as np

rng = np.random.default_rng(0)

def world(n):
    """Pairs that a small network has to remember: a picture of 40 random numbers and an answer of 5."""
    return rng.normal(size=(n, 40)), rng.normal(size=(n, 5))

def learn(w, x, y, steps=2000):
    for _ in range(steps):
        i = rng.integers(len(x))
        w += 0.01 * np.outer(x[i], y[i] - x[i] @ w)     # one example at a time
    return w

def recall(w, x, y):
    """How well the answers of the network agree with the right ones, 100% is perfect."""
    return np.corrcoef((x @ w).ravel(), y.ravel())[0, 1]

old, new = world(15), world(15)
w = learn(np.zeros((40, 5)), *old)
print(f"old things right after learning:  {recall(w, *old):4.0%} recalled")
plain = learn(w.copy(), *new)
print(f"after new ones, nothing repeated: {recall(plain, *old):4.0%} recalled")
both = [np.concatenate(p) for p in zip(old, new)]
mixed = learn(w.copy(), *both)
print(f"after new ones mixed with old:    {recall(mixed, *old):4.0%} recalled")
```

<pre class="gl-out" markdown="0"><code>old things right after learning:  100% recalled
after new ones, nothing repeated:  29% recalled
after new ones mixed with old:     98% recalled</code></pre>

Проценты показывают, насколько точно сеть помнит старые пары (*recalled*). Сразу после обучения (*right after learning*) она помнит всё. Потом она учит новые, старых ей не повторяют (*nothing repeated*), и от них остаётся 29 %. А если старые подмешивать к новым (*mixed with old*), не теряется почти ничего.

Похоже, так поступает и мозг. Гиппокамп берёт новое событие сразу, а потом передаёт его коре маленькими порциями, вперемешку со старым.

## Что даёт ночь

В опытах люди вечером учат пары слов, потом одни спят, а другие столько же времени бодрствуют. Те, кто поспал, вспоминают больше. Словам и событиям сильнее всего помогает первая половина ночи, где много глубокого сна.

Мозгу можно даже подсказать, что повторять. Если во время учёбы в комнате был запах и его вернуть в глубоком сне, люди помнят лучше. В [быстром сне](/glossary/rem-sleep/) или наяву запах не помогает.

Выучить язык в наушниках, пока спишь, всё же не получится. Сон укрепляет то, что вы выучили днём, а нового почти не добавляет.

## Сколько длится консолидация

Одной ночи мало. Люди с повреждённым гиппокампом обычно теряют последние годы перед травмой, а детство остаётся. Значит, передача в кору растягивается на годы. Становятся ли яркие воспоминания когда-нибудь совсем независимыми от гиппокампа, спорят до сих пор.
