---
layout: term
permalink: /ru/glossary/language-of-thought/
term: language-of-thought
title: "Язык мысли"
aka: "Language of thought, ментальный язык, Mentalese"
seo_title: "Язык мысли, думаем ли мы предложениями"
seo_description: "Язык мысли — это идея Джерри Фодора, что мысли устроены как предложения, из частей и по правилам. Доводы за и против и небольшой пример на Python."
answer: "Язык мысли — это идея о том, что мысли собраны из частей по правилам, как предложения. Поэтому тот, кто может подумать «Иван любит Марию», может подумать и «Мария любит Ивана». Философ Джерри Фодор считал, что этот внутренний язык отличается и от русского, и от английского. Думать на нём могли бы и животное, и младенец, который ещё не знает слов."
lessons:
  - url: /blog/2025/minds-as-computers/
    why: "Спор о том, компьютер ли разум, и маленькая логическая машина"
sources:
  - "Fodor, J. A. (1975). [The language of thought](https://archive.org/details/languageofthough0000fodo). Harvard University Press."
  - "Fodor, J. A., & Pylyshyn, Z. W. (1988). [Connectionism and cognitive architecture: a critical analysis](https://doi.org/10.1016/0010-0277%2888%2990031-5). Cognition, 28(1–2), 3–71."
  - "Lake, B. M., & Baroni, M. (2018). [Generalization without systematicity: on the compositional skills of sequence-to-sequence recurrent networks](https://proceedings.mlr.press/v80/lake18a.html). ICML."
  - "Lake, B. M., & Baroni, M. (2023). [Human-like systematic generalization through a meta-learning neural network](https://doi.org/10.1038/s41586-023-06668-3). Nature, 623, 115–121."
near: [physical-symbol-system, symbol-grounding, marrs-levels, language-network]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-language-of-thought.png
og_image_alt: "Язык мысли, думаем ли мы предложениями"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/language-of-thought.liquid %}

## Два довода за язык мысли

**Мысль можно перевернуть.** Странно было бы встретить человека, который понимает «Иван любит Марию», но не понимает «Мария любит Ивана». Если мысль собрана из частей, это легко объяснить, ведь части те же, изменились только их места.

**Мыслям нет конца.** Из небольшого числа слов и правил можно построить сколько угодно предложений, в том числе таких, которых никто никогда не говорил. Точно так же мы можем подумать о чём-то впервые в жизни.

## Как рассуждать, не понимая слов

Фодора, который высказал эту идею в 1975 году, занимал и другой вопрос. Мозг состоит из материи, а материя смысла не понимает. Как же тогда одна мысль вызывает другую? Ответ подсказала логика: правило может смотреть только на форму фраз и всё равно вести от верного к верному.

Проверим на придуманных словах, чтобы смысл не подсказывал. Никто не знает, что такое «бликет» (*blicket*), и сделать вывод это не мешает.

```python
from itertools import product

facts = {("every", "blicket", "dax"), ("is", "Rex", "blicket")}      # made-up words, so the meaning can't help
print("every blicket is a dax, Rex is a blicket")
for a, b in product(facts, facts):
    if a[0] == "every" and b[0] == "is" and b[2] == a[1]:              # the rule looks only at the shape
        print("so", b[1], "is a", a[2])

names, verbs = ["John", "Mary", "Anna"], ["loves", "fears"]
thoughts = [f"{a} {v} {b}" for a, v, b in product(names, verbs, names) if a != b]
print("\nthoughts from 5 words:", len(thoughts), "  for example", thoughts[0] + ", " + thoughts[4])
for depth in range(1, 4):
    thoughts = [f"{name} knows that {t}" for name in names for t in thoughts]
    print(f"with {depth} x 'knows that':", len(thoughts))
print("one of them:", thoughts[100])
```

<pre class="gl-out" markdown="0"><code>every blicket is a dax, Rex is a blicket
so Rex is a dax

thoughts from 5 words: 12   for example John loves Mary, Mary loves John
with 1 x 'knows that': 36
with 2 x 'knows that': 108
with 3 x 'knows that': 324
one of them: John knows that Anna knows that Anna knows that Mary loves John</code></pre>

Программе сказали, что каждый бликет — это «дакс» (*dax*), а Рекс — бликет. Глядя только на места слов, она вывела, что Рекс — дакс. Кто такие даксы, не знает ни она, ни мы.

Дальше видно, как множатся мысли. Из пяти слов их выходит 12 (*thoughts from 5 words*). Если ставить впереди «такой-то знает, что» (*knows that*) с любым из трёх имён, после трёх раз их уже 324, например такая: Джон знает, что Анна знает, что Анна знает, что Мэри любит Джона.

## Язык мысли против нейросетей

В 1988 году Фодор и Зенон Пилишин обратили первый довод против нейросетей. Сеть запоминает связи между примерами, говорили они, и ничто в ней не гарантирует, что она поймёт перевёрнутую фразу.

Об этом спорили тридцать лет, а в 2018 году Бренден Лейк и Марко Барони проверили сети на простых командах вроде «прыгни дважды и иди налево». На новых командах знакомого вида сети были правы в 99,8 % случаев. Затем слово «прыгни» в обучении показали только отдельно, а на проверке вставили в знакомые фразы. Человек справился бы сразу, а у сетей результат упал до 1,2 %.

В 2023 году те же авторы обучили сеть на множестве маленьких задач такого рода, каждая со своими правилами, и она стала справляться не хуже людей. Значит, соединять части сеть может научиться, хотя с рождения этого не умеет. Намного более длинные фразы ей всё ещё не давались.

## Что говорят против языка мысли

- **Не всякая мысль похожа на предложение.** Чтобы сравнить две фигуры, люди поворачивают их в уме как картинки, и чем больше угол, тем больше уходит времени.
- **Неясно, откуда взялся этот язык.** Фодор считал большинство простых понятий врождёнными, но мало кто согласен, что человек рождается с понятием карбюратора.
- **В мозге его никто не видел.** Есть данные, что мозг по-разному обрабатывает того, кто действует, и того, на кого действие направлено, но до предложений внутреннего языка отсюда далеко.

На язык мысли похожа гипотеза [физической символьной системы](/glossary/physical-symbol-system/), по которой любой разум работает с символами.
