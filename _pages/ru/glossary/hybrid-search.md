---
layout: term
permalink: /ru/glossary/hybrid-search/
term: hybrid-search
title: "Гибридный поиск"
aka: "Hybrid search, reciprocal rank fusion, RRF"
seo_title: "Гибридный поиск, по словам и по смыслу сразу"
seo_description: "Гибридный поиск объединяет поиск по словам и поиск по смыслу. Что упускает каждый из них и как формула RRF складывает два списка, с примером на Python."
answer: "Гибридный поиск ищет документы сразу двумя способами и объединяет результаты. Один способ ищет те же слова, что в вопросе. Другой сравнивает смысл и может найти текст, где о том же сказано иначе. Первый силён в точных названиях и номерах, второй в пересказах. Вместе они обычно находят нужный документ чаще, чем каждый по отдельности, поэтому поиск для языковых моделей обычно так и устроен."
draw:
  label: "Как часто нужная статья была среди первых пяти. По словам 45 %, по смыслу 51 %, вместе 56 %."
  rows:
    - { name: "по словам", width: 80, text: "45 %", rest: true }
    - { name: "по смыслу", width: 91, text: "51 %", rest: true }
    - { name: "вместе", width: 100, text: "56 %" }
  note: "Как часто нужная статья оказывалась среди первых пяти результатов в нашем уроке. Задали 593 вопроса, поиск шёл по 57 986 статьям. По словам искали с помощью формулы BM25, а смысл сравнивала небольшая нейросеть, обученная на таких статьях."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Как построили и измерили гибридный поиск по 57 986 статьям"
sources:
  - "Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). [Reciprocal rank fusion outperforms Condorcet and individual rank learning methods](https://doi.org/10.1145/1571941.1572114). SIGIR, 758–759."
near: [bm25, vector-database, reranking, rag]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-hybrid-search.png
og_image_alt: "Гибридный поиск, по словам и по смыслу сразу"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Что упускает каждый способ

**Поиск по словам** считает, сколько общих слов у вопроса и документа, и сильнее учитывает редкие. Обычно для этого берут формулу [BM25](/glossary/bm25/). «Ошибку E-4012» он найдёт сразу, но на вопрос «экран чёрный» не найдёт текста о тёмном дисплее.

**Поиск по смыслу** превращает вопрос и документы в [векторы](/glossary/embedding/), списки чисел, причём похожие тексты получают похожие числа. Он понимает пересказы, но может перепутать два кода, которые отличаются одной цифрой, потому что употребляют их одинаково.

## Как объединяют два списка

Способы дают оценки в разных шкалах, и просто сложить их нельзя. Поэтому обычно берут места. Такой способ называют *reciprocal rank fusion*, или RRF, «слияние по обратным местам».

$$S(d) = \frac{1}{60 + r_1(d)} + \frac{1}{60 + r_2(d)}$$

Здесь $$r_1$$ — место документа $$d$$ в первом списке, $$r_2$$ — во втором, а $$S$$ — итоговая оценка. Если документа в списке нет, эту часть пропускают. Число 60 подобрали опытом. С ним разница между первым и третьим местом невелика, поэтому документ, который стоит высоко в обоих списках, обходит тот, который первый только в одном.

Формулу предложили в 2009 году Гордон Кормак с коллегами, и в их проверках она оказалась лучше более сложных способов объединять списки.

## Проверка на стиральной машине

У нас десять заметок из инструкции к стиральной машине, на английском, и четыре вопроса. Для каждого посмотрим, на каком месте нужная заметка. Поиск по словам здесь простой, он считает общие слова. Смысл сравнивает часть небольшой сети-переводчика, которая превращает предложение в числа. Из каждого вектора мы вычитаем средний по всем заметкам, чтобы различия были заметнее.

```python
import re
import torch
from transformers import AutoTokenizer, MarianMTModel

tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-ru")
encoder = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-ru").get_encoder().eval()

notes = ["Error E-4012 means that the pump is blocked.",
         "Error E-4017 means that the filter is full of dust.",
         "Error E-4018 means that the door is open.",
         "Error E-4027 means that the water is too hot.",
         "Error E-4071 means that the motor has stopped.",
         "The display stays dark when the cable is loose.",
         "Clean the drum with a soft cloth once a month.",
         "The machine shakes if the floor is not level.",
         "Water stays inside when the hose is bent.",
         "A burning smell means that the belt is worn."]

def vector(text):
    ids = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        return encoder(**ids).last_hidden_state[0, :-1].mean(0)

table = torch.stack([vector(n) for n in notes])
center = table.mean(0)
words = lambda text: set(re.findall(r"[\w-]+", text.lower())) - {"the", "a", "is", "it", "what", "of", "my", "and", "does"}

def by_words(question):
    return [len(words(question) & words(n)) for n in notes]

def by_meaning(question):
    return torch.cosine_similarity(table - center, vector(question) - center).tolist()

def places(scores):                    # 1 for the best note, 2 for the next one; no place without any score
    order = sorted((i for i in range(len(notes)) if scores[i] > 0), key=lambda i: -scores[i])
    return {i: order.index(i) + 1 for i in order}

for question, right in (("E-4012, is it dangerous?", 0), ("The drum smells", 6),
                        ("The screen is black", 5), ("It is jumping and trembling", 7)):
    a, b = places(by_words(question)), places(by_meaning(question))
    both = places([sum(1 / (60 + p[i]) for p in (a, b) if i in p) for i in range(len(notes))])
    print(f"{question:28} words {a.get(right, '-')}   meaning {b.get(right, '-')}   both {both.get(right, '-')}")
```

<pre class="gl-out" markdown="0"><code>E-4012, is it dangerous?     words 1   meaning 4   both 1
The drum smells              words 1   meaning 2   both 1
The screen is black          words -   meaning 1   both 1
It is jumping and trembling  words -   meaning 1   both 1</code></pre>

В столбце *words* место при поиске по словам, в *meaning* — по смыслу, в *both* — у гибридного поиска. Прочерк значит, что нужная заметка вообще не нашлась.

Вопросы были такие: «E-4012, это опасно?», «Барабан пахнет», «Экран чёрный» и «Она прыгает и трясётся». Для барабана нужна заметка о том, что его раз в месяц протирают мягкой тканью, а для последнего вопроса — о том, что машина трясётся на неровном полу. Код ошибки и барабан нашлись по словам, а поиск по смыслу поставил нужные заметки на четвёртое и второе места. Служебные слова вроде *the* и *is* программа не считает, а других общих слов у вопроса «Экран чёрный» и заметки «Дисплей остаётся тёмным, если кабель отошёл» нет. Здесь помог только смысл. Гибридный поиск во всех четырёх случаях поставил нужную заметку первой.

Так бывает не всегда. Если один из способов сильно ошибся, хороший результат после объединения может немного опуститься. Но в среднем по многим вопросам выигрыш есть, это видно на рисунке сверху.

## Когда это нужно

Почти всегда, если в документах есть имена, артикулы, коды или термины. Многие [векторные базы данных](/glossary/vector-database/) умеют искать обоими способами и сами объединяют результаты.

Если время позволяет, первые несколько десятков результатов потом заново упорядочивает более точная сеть. Это называют [переранжированием](/glossary/reranking/).
