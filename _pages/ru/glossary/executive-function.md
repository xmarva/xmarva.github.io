---
layout: term
permalink: /ru/glossary/executive-function/
term: executive-function
title: "Исполнительные функции"
aka: "Executive function, когнитивный контроль"
seo_title: "Исполнительные функции, как мозг сдерживает привычку"
seo_description: "Исполнительные функции удерживают цель, сдерживают привычки и переключают задачи. Тест Струпа с моделью на Python, три главных умения и можно ли их развить."
answer: "Исполнительные функции — это умения, с помощью которых человек управляет собственным поведением. Главных три: сдерживать привычку или порыв, держать задачу в уме и переключаться на другое. Они во многом зависят от префронтальной коры и требуют усилий, поэтому слабеют, когда вы устали или спешите."
lessons:
  - url: /blog/2025/creative-ai/
    why: "Как мозг взвешивает идеи и выбирает среди них"
sources:
  - "Stroop, J. R. (1935). [Studies of interference in serial verbal reactions](https://doi.org/10.1037/h0054651). Journal of Experimental Psychology, 18(6), 643–662."
  - "Miyake, A., Friedman, N. P., Emerson, M. J., et al. (2000). [The unity and diversity of executive functions and their contributions to complex \"Frontal Lobe\" tasks: a latent variable analysis](https://doi.org/10.1006/cogp.1999.0734). Cognitive Psychology, 41(1), 49–100."
  - "Diamond, A. (2013). [Executive functions](https://doi.org/10.1146/annurev-psych-113011-143750). Annual Review of Psychology, 64, 135–168."
  - "McKenzie, I. R., Lyzhov, A., Pieler, M., et al. (2023). [Inverse scaling: when bigger isn’t better](https://arxiv.org/abs/2306.09479). TMLR."
near: [prefrontal-cortex, working-memory, selective-attention, default-mode-network]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-executive-function.png
og_image_alt: "Исполнительные функции, как мозг сдерживает привычку"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/executive-function.liquid %}

## Опыт с цветными словами

Слово «красный» написано синим. Назовите цвет букв. Хочется сказать «красный», и нужно усилие, чтобы сказать «синий».

В 1935 году Джон Ридли Струп просил студентов назвать цвета ста таких слов. С простыми цветными квадратами это занимало 63 секунды, а со словами 110. Читать никто не просил, но чтение не выключается.

## Два пути в одной голове

Чтение — привычка многих лет, и идёт оно по широкой дороге. Называть цвета приходится редко, и путь этот узкий. Сделаем маленькую модель. Оба пути продвигают свой ответ, два разных ответа мешают друг другу, а цель «назвать цвет» ослабляет привычку читать.

```python
READING, NAMING = 1.0, 0.4                              # a habit of many years and a rare exercise

def answer(word, ink, goal):
    """Both paths push towards their own answer until one of them collects enough."""
    score, moment = {}, 0
    while max(score.values(), default=0) < 10:
        moment += 1
        score[word] = score.get(word, 0) + READING * (0.2 if goal else 1)   # the goal weakens the habit
        score[ink] = score.get(ink, 0) + NAMING
        if len(score) == 2:                                                 # two answers get in each other's way
            score = {k: max(v - 0.15, 0) for k, v in score.items()}
    return max(score, key=score.get), moment

for word, ink in (("red", "red"), ("red", "blue")):
    for goal in (True, False):
        said, moments = answer(word, ink, goal)
        print(f'the word "{word}" in {ink:4s} ink, goal kept: {"yes" if goal else "no ":3s} says {said}, {moments} moments')
```

<pre class="gl-out" markdown="0"><code>the word "red" in red  ink, goal kept: yes says red, 17 moments
the word "red" in red  ink, goal kept: no  says red, 8 moments
the word "red" in blue ink, goal kept: yes says blue, 40 moments
the word "red" in blue ink, goal kept: no  says red, 12 moments</code></pre>

*The word "red" in blue ink* — слово «красный», написанное синим, *goal kept* — помнит ли человек о задаче, *says* — что он говорит, *moments* — сколько шагов понадобилось. Когда о цели помнят, ответ верный, но с неподходящим словом на него уходит 40 шагов вместо 17. Когда о ней забыли, ответ приходит быстро, и он неверный. Сила путей подобрана для примера, но настоящие люди ведут себя так же.

## Три умения

В 2000 году Акира Мияке с коллегами дали 137 студентам набор тестов и посмотрели, какие результаты связаны между собой. Выделились три умения: сдерживать, обновлять то, что лежит в [рабочей памяти](/glossary/working-memory/), и переключаться между задачами. Они связаны между собой, но это разные умения. Человек может быть силён в одном и слабее в другом.

Мы пользуемся ими постоянно. Вы удерживаете резкое слово. По дороге в магазин держите в уме три покупки. Отвечаете на сообщение и возвращаетесь к тому, на чём остановились.

Все они во многом зависят от [префронтальной коры](/glossary/prefrontal-cortex/). Она созревает поздно, поэтому детям такие вещи даются труднее.

## Можно ли их развить?

В отдельном упражнении легко стать лучше. Но на жизнь это почти не переносится. Игры «для мозга» учат играть в эти игры. Больше помогают сон, спорт и привычки, которые делают выбор за вас. Если телефон в другой комнате, сдерживать нечего.

## Есть ли они у программ?

У языковых моделей тоже есть своя привычка. Попросите модель закончить известную цитату по-новому, и она всё равно может дать знакомый конец. В таких тестах большие модели иногда справлялись хуже маленьких, потому что лучше знали цитаты. Это та же ловушка, что и с цветными словами.
