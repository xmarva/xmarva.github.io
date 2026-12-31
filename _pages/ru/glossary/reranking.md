---
layout: term
permalink: /ru/glossary/reranking/
term: reranking
title: "Переранжирование"
aka: "Reranking, реранкер, двухэтапный поиск"
seo_title: "Переранжирование, внимательный второй шаг поиска"
seo_description: "Переранжирование заново упорядочивает результаты быстрого поиска более точной моделью. Сколько документов брать, сколько это стоит и когда не помогает."
answer: "Переранжирование — это второй, более внимательный шаг поиска. Сначала быстрый способ проходит по всем документам и отбирает несколько десятков подходящих. Потом медленная, но более точная модель читает каждый из них вместе с вопросом и расставляет заново. Она только меняет порядок, поэтому документ, который первый шаг пропустил, не найдёт и она."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Что дало переранжирование в настоящем поиске по статьям и сколько времени заняло"
sources:
  - "Nogueira, R., & Cho, K. (2019). [Passage re-ranking with BERT](https://arxiv.org/abs/1901.04085). arXiv."
near: [cross-encoder, hybrid-search, rag, recall]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-reranking.png
og_image_alt: "Переранжирование, внимательный второй шаг поиска"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/reranking.liquid %}

## Зачем поиску два шага

Точная модель слишком медленная, чтобы читать всю библиотеку, а быстрый поиск часто ошибается с порядком. Поэтому работу делят на два шага.

**Первый шаг не должен ничего потерять.** Он проходит по всей библиотеке, поэтому должен быть быстрым. Это поиск [по словам](/glossary/bm25/), по смыслу или [обоими способами сразу](/glossary/hybrid-search/). Среди отобранного может быть и лишнее, лишь бы там было нужное.

**Второй шаг должен поднять лучшее наверх.** Модель читает вопрос и каждый документ вместе и ставит оценку. Обычно это [кросс-энкодер](/glossary/cross-encoder/), небольшая сеть, которую учили только этому. Большая языковая модель тоже справится, но медленнее и дороже.

Если по найденному отвечает языковая модель, ей отдают только первые несколько документов из нового списка.

## Кто может отменить полёт бесплатно?

Поищем ответ в правилах авиакомпании, их восемь, все на английском. На первом шаге берём четыре, у которых больше всего общих слов с вопросом. На втором GPT-2, небольшая языковая модель, смотрит, насколько каждое подходит к вопросу.

```python
import re, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def careful(question, text):                              # slow, reads the question and the text together
    start = tokenizer(text + "\nQuestion:", return_tensors="pt").input_ids
    end = tokenizer(" " + question, return_tensors="pt").input_ids
    with torch.no_grad():
        logits = model(torch.cat([start, end], 1)).logits[0, start.shape[1] - 1:-1]
    return logits.log_softmax(-1).gather(1, end[0, :, None]).mean().item()

words = lambda text: set(re.findall(r"\w+", text.lower()))
question = "Who can cancel a flight for free?"
library = ["A flight for a child under two is free.", "If you cancel a flight a week before, you get half of the money back.",
           "Passengers with a flexible ticket pay nothing if they cancel.", "Water is served on every flight.",
           "Bags over 20 kg cost extra.", "The airline has flown to Oslo since 1998.",
           "A seat by the window can be chosen for 10 euros.", "Pets travel in the cabin if they weigh less than 8 kg."]

first = sorted(library, key=lambda text: -len(words(question) & words(text)))[:4]      # fast, over everything
second = sorted(first, key=lambda text: -careful(question, text))                      # slow, over four texts
print("after the first step");  print("\n".join(f"  {i} {t}" for i, t in enumerate(first, 1)))
print("after reranking");       print("\n".join(f"  {i} {t}" for i, t in enumerate(second, 1)))
```

<pre class="gl-out" markdown="0"><code>after the first step
  1 A flight for a child under two is free.
  2 If you cancel a flight a week before, you get half of the money back.
  3 A seat by the window can be chosen for 10 euros.
  4 Passengers with a flexible ticket pay nothing if they cancel.
after reranking
  1 If you cancel a flight a week before, you get half of the money back.
  2 Passengers with a flexible ticket pay nothing if they cancel.
  3 A flight for a child under two is free.
  4 A seat by the window can be chosen for 10 euros.</code></pre>

Нужное правило — «Пассажиры с гибким билетом ничего не платят, если отменяют». Слов *flight* («полёт») и *free* («бесплатно») в нём нет, поэтому после первого шага (*after the first step*) оно последнее. После переранжирования (*after reranking*) оно второе, и выше только другое правило об отмене, по которому возвращают половину денег. А правило о бесплатном полёте для детей, где есть и *flight*, и *free*, съехало с первого места на третье.

Поставить нужное правило первым GPT-2 не сумела. Она слаба, и этой задаче её не учили, специальные модели справляются лучше.

## Сколько документов переранжировать

Модель читает каждый документ, поэтому время растёт вместе с их числом. В нашем [уроке о поиске](/blog/2026/transformer-architectures-03-search/) небольшая сеть тратила на один около 2,6 тысячной секунды.

| Сколько переранжируют | Время на вопрос |
|---|---|
| 10 | 0,03 секунды |
| 50 | 0,13 секунды |
| 200 | 0,5 секунды |
| все 57 986 | около 2,5 минуты |

Часто берут от 30 до 100. Чем больше, тем реже теряется нужный документ, но тем дольше ждать. В статье 2019 года, с которой начались такие сети, переранжировали по тысяче отрывков.

## Когда переранжирование не помогает

**Нужный документ не нашёлся на первом шаге.** Взять его второму шагу неоткуда. Поэтому сначала смотрите, как часто нужное вообще попадает в отобранные документы, и только потом на их порядок.

**Первый шаг и так хорош.** В уроке поиск по смыслу ставил нужную статью в первую пятёрку для 42 % вопросов, а с переранжированием для 54 %. Потом сеть доучили на таких же статьях и добавили поиск по словам. Вместе они и без переранжирования дали 56 %, и там оно уже ничего не прибавило.

**Модель учили на другом.** Тогда её порядок может оказаться хуже первого, но выбирать между ними не обязательно. Лучший результат в уроке, 59 %, вышел, когда место документа до переранжирования и место после него объединили в одну оценку.
