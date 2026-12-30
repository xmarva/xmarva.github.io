---
layout: term
permalink: /ru/glossary/zero-shot/
term: zero-shot
title: "Zero-shot"
aka: "Zero-shot learning, решение без примеров"
seo_title: "Zero-shot, как модель решает задачу без примеров"
seo_description: "Zero-shot значит, что модель справляется с задачей, для которой ей не показали ни одного примера. Как это устроено в CLIP и языковых моделях, с кодом."
answer: "Zero-shot («без единого примера») говорят о модели, которая справляется с задачей, хотя ей не дали ни одного примера этой задачи с верным ответом. Задачу просто объясняют словами. Например, модель никогда не учили различать отзывы, но она понимает просьбу «скажи, хороший это отзыв или плохой». Так получается потому, что при обучении она узнала очень много о языке или картинках, и слова просьбы связаны с тем, что она знает."
draw:
  label: "Сколько слов из 30 программа отнесла к верному классу без всякого обучения. 29 с векторами GPT-2, 6 наугад."
  rows:
    - { name: "без примеров", width: 97, text: "29 из 30" }
    - { name: "наугад", width: 20, text: "6 из 30", rest: true }
  note: "Сколько слов из 30 программа верно разложила на животных, фрукты, инструменты, транспорт и погоду. Ей не дали ни одного примера. Она сравнивала каждое слово с названиями классов."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "Как CLIP узнаёт страну на фотографии, хотя странам его не учили"
sources:
  - "Radford, A., Kim, J. W., Hallacy, C., et al. (2021). [Learning transferable visual models from natural language supervision](https://arxiv.org/abs/2103.00020). ICML."
  - "Brown, T. B., Mann, B., Ryder, N., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). NeurIPS."
near: [clip, in-context-learning, fine-tuning, cosine-similarity]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-zero-shot.png
og_image_alt: "Zero-shot, как модель решает задачу без примеров"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Как можно обойтись без примеров

Обычный классификатор — это программа, которая раскладывает вещи по классам. Ему обычно показывают десятки или сотни примеров с верным ответом на каждый класс, а сами классы он знает только по номерам.

Модель zero-shot знает, что значит название класса. Поэтому достаточно сравнить вещь с названием.

Попробуем на словах. В языковой модели GPT-2 у каждого слова есть вектор, список чисел, и у близких по смыслу слов эти списки похожи. Возьмём векторы названий *animal* («животное»), *fruit* («фрукт») и *instrument* («музыкальный инструмент») и отдадим каждое слово тому классу, чьё название ближе.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
table = AutoModelForCausalLM.from_pretrained("gpt2").transformer.wte.weight.detach()
table = torch.nn.functional.normalize(table - table.mean(0), dim=-1)

def vector(word):                                    # a word may consist of several tokens
    return torch.nn.functional.normalize(table[tokenizer.encode(" " + word)].mean(0), dim=-1)

words = {"animal": "tiger horse rabbit dolphin eagle sheep", "fruit": "banana orange peach lemon cherry grape",
         "instrument": "violin piano guitar flute trumpet drums", "vehicle": "truck bus motorcycle tractor taxi van",
         "weather": "rain snow storm fog thunder wind"}

def test(classes):
    names = torch.stack([vector(c) for c in classes])
    right = [classes[int((names @ vector(w)).argmax())] == c for c in classes for w in words[c].split()]
    print(f"{len(classes)} classes   right {sum(right)} of {len(right)}   at random {len(right) // len(classes)}")

test(["animal", "fruit", "instrument"])
test(["animal", "fruit", "instrument", "vehicle", "weather"])      # two new classes, nothing is trained again
```

<pre class="gl-out" markdown="0"><code>3 classes   right 17 of 18   at random 6
5 classes   right 29 of 30   at random 6</code></pre>

В первой строке вывода три класса, верно (*right*) разложены 17 слов из 18, а наугад (*at random*) было бы 6. Потом мы добавили ещё два класса, транспорт и погоду, просто написав их названия. Заново ничего не обучали, и верными вышли 29 из 30.

## Два вида zero-shot

**В моделях для картинок.** [CLIP](/glossary/clip/) сравнивает фотографию с фразами вроде *a photo of a dog*, «фотография собаки». В нашем уроке он выбирал страну снимка из 211 и был прав в 17 % случаев, а выбор наугад даёт полпроцента.

**В языковых моделях.** Задачу пишут в запросе, например «переведи на французский» или «найди в этом тексте имена». Если после просьбы стоят несколько решённых примеров, это называют few-shot, а обучение по ним — [обучением в контексте](/glossary/in-context-learning/).

| | Сколько примеров с ответами |
|---|---|
| Zero-shot | ни одного, только задача словами |
| Few-shot | несколько в запросе |
| [Дообучение](/glossary/fine-tuning/) | сотни или тысячи, и меняется сама модель |

## Что помнить

**Zero-shot не значит, что модель никогда не видела ничего похожего.** В интернете, на котором она училась, есть и отзывы, и переводы, и снимки собак. Это значит только, что именно для этой задачи никто не готовил примеров.

**Слова важны.** Для CLIP фраза *a photo i took in Italy* («фото, которое я сделал в Италии») работает лучше, чем слово *Italy*. Языковой модели помогает, если перечислить возможные ответы и сказать, как быть в сомнительном случае.

**Проверяйте на настоящих данных.** Разметьте вручную сотню своих случаев и посчитайте, как часто модель права. Если этого мало, добавьте в запрос несколько примеров, и только если не помогло, обучайте.

Zero-shot хорош для начала, когда данных ещё нет. Часто первую тысячу случаев модель решает так, люди исправляют её ошибки, а потом на этих случаях обучают маленькую и дешёвую модель.
