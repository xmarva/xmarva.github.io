---
layout: term
permalink: /ru/glossary/executive-function/
term: executive-function
title: "Исполнительные функции"
aka: "Executive function, когнитивный контроль"
seo_title: "Исполнительные функции, как мозг сдерживает привычку"
seo_description: "Исполнительные функции удерживают цель, сдерживают привычки и переключают задачи. Тест Струпа с моделью на Python, три главных умения и можно ли их развить."
answer: "Исполнительные функции — это умения, с помощью которых человек управляет собственным поведением. Главных три: сдерживать привычку или порыв, держать задачу в уме и переключаться на другое. Они требуют усилий, поэтому слабеют, когда вы устали или спешите. Зависят они во многом от префронтальной коры, части мозга прямо за лбом."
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

Насколько это труднее, в 1935 году измерил Джон Ридли Струп. Студенты называли цвета ста простых квадратов за 63 секунды, а цвета ста таких слов за 110. Читать никто не просил, но чтение не выключается.

## Как цель спорит с привычкой

Чтение — привычка многих лет, и идёт оно по широкой дороге. Цвета мы называем редко, и этот путь узкий. Сделаем маленькую модель. Оба пути продвигают свой ответ, два разных ответа мешают друг другу, а цель «назвать цвет» ослабляет привычку читать.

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

В каждой строке слово и цвет его букв (*ink*), потом помнит ли человек о задаче (*goal kept*), что он говорит (*says*) и сколько шагов понадобилось (*moments*). Когда о цели помнят, ответ верный, но на слово «красный» синими буквами уходит 40 шагов вместо 17. Когда о ней забыли, ответ приходит быстро, но для синих букв он неверный. Сила путей подобрана для примера, но настоящие люди ведут себя так же.

## Три умения

Сдержать чтение — только одно из них. В 2000 году Акира Мияке с коллегами дали 137 студентам набор тестов и посмотрели, какие результаты связаны между собой. Выделились три умения: сдерживать, обновлять то, что лежит в [рабочей памяти](/glossary/working-memory/), и переключаться между задачами. Они родственные, но человек может быть силён в одном и слабее в другом.

Синхронному переводчику нужны сразу все. Он не повторяет за оратором на чужом языке, держит в уме начало фразы и всё время переходит от одного языка к другому.

Детям всё это даётся труднее, потому что [префронтальная кора](/glossary/prefrontal-cortex/), от которой эти умения во многом зависят, созревает поздно.

## Можно ли развить исполнительные функции

В отдельном упражнении легко стать лучше, но на жизнь это почти не переносится. Игры «для мозга» учат играть в эти игры. Больше помогают сон, спорт и привычки, которые делают выбор за вас, например оставлять телефон в другой комнате.

## Привычки языковой модели

У нейросетей привычка тоже бывает сильнее задания. Попросите языковую модель закончить известную цитату по-новому, и она всё равно может дать знакомый конец. В таких тестах большие модели иногда справлялись хуже маленьких, потому что лучше знали цитаты. Это та же ловушка, что и с цветными словами.
