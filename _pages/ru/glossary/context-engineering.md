---
layout: term
permalink: /ru/glossary/context-engineering/
term: context-engineering
title: "Инженерия контекста"
aka: "Context engineering, промпт-инжиниринг"
seo_title: "Инженерия контекста, что показать модели сейчас"
seo_description: "Инженерия контекста решает, что положить в запрос к языковой модели, а что убрать. Почему лишние факты приводят к ошибкам, с измерением на GPT-2 и кодом."
answer: "Инженерия контекста — это выбор того, что языковая модель видит в каждом запросе. Всё, что она знает о вашей задаче, лежит в контексте, то есть в тексте, который ей дали. Если нужного там нет, модель может его придумать, а если лишнего слишком много, запутаться. Поэтому для каждого шага отбирают только то, что нужно именно на нём."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Как к языковым моделям добавили инструменты, а их результаты — к контексту"
sources:
  - "Liu, N. F., Lin, K., Hewitt, J., et al. (2023). [Lost in the middle: how language models use long contexts](https://arxiv.org/abs/2307.03172). TACL."
near: [context-window, ai-agent, agent-harness, prompt-caching]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-context-engineering.png
og_image_alt: "Инженерия контекста, что показать модели сейчас"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/context-engineering.liquid %}

## Почему лишнее в контексте мешает

Документы, переписку, инструкции на все случаи хочется отдать модели сразу, вдруг пригодятся. Проверим, что от этого бывает, на GPT-2, небольшой языковой модели 2019 года.

Она получит строки вроде *Anna lives in Paris*, «Анна живёт в Париже», а потом вопрос, где живёт Анна. Нужная строка есть всегда, мы только добавляем к ней строки о других людях. Городов десять, поэтому случайный ответ был бы верным в 10 % случаев.

```python
import random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
names = ["Anna", "Peter", "Maria", "Paul", "Laura", "Mark", "Julia", "Simon", "Alice", "Martin", "Sarah", "Daniel",
         "Emma", "Frank", "Helen", "George", "Linda", "Oscar", "Nina", "Victor", "Clara", "Henry", "Diana", "Philip"]
cities = [" London", " Paris", " Berlin", " Madrid", " Rome", " Vienna", " Moscow", " Tokyo", " Boston", " Chicago"]
city_ids = [tokenizer.encode(c)[0] for c in cities]

def right_answers(others, tries=200):
    random.seed(0)
    right = 0
    for _ in range(tries):
        people = random.sample(names, others + 1)
        homes = [random.randrange(len(cities)) for _ in people]
        lines = [f"{p} lives in{cities[h]}." for p, h in zip(people, homes)]
        random.shuffle(lines)
        prompt = " ".join(lines) + f" So the city where {people[0]} lives is"
        ids = tokenizer(prompt, return_tensors="pt").input_ids
        with torch.no_grad():
            scores = model(ids).logits[0, -1, city_ids]
        right += int(scores.argmax()) == homes[0]
    return right / tries

for others in (0, 1, 3, 7, 15, 23):
    print(f"{others:2} other people in the context   right answers {right_answers(others):4.0%}")
```

<pre class="gl-out" markdown="0"><code> 0 other people in the context   right answers  95%
 1 other people in the context   right answers  50%
 3 other people in the context   right answers  32%
 7 other people in the context   right answers  16%
15 other people in the context   right answers  16%
23 other people in the context   right answers  14%</code></pre>

Слева число лишних людей (*other people in the context*), справа доля верных ответов (*right answers*). Пока строка одна, модель отвечает верно в 95 % случаев. Достаточно добавить вторую, и остаётся 50 %, столько же, сколько вышло бы, если бы она наугад выбирала один из двух названных городов. С семью лишними верных ответов уже 16 %.

Модель почти всегда называла город из контекста, но не могла понять, чей он. Мешало именно сходство. Мы проверили и это, хотя в программу выше такой опыт не вошёл: вместо других людей добавили семь строк о погоде, супе и поездах, и верных ответов осталось 90 %.

GPT-2 слаба, и сегодняшние модели, скорее всего, решили бы эту задачу без ошибок. Но длинный текст мешал и гораздо более сильным. В 2023 году Нельсон Лю с коллегами показали, что модели хуже находят факт в середине длинного контекста, чем в начале или в конце.

## Из чего складывается контекст

Значит, каждую часть контекста стоит урезать до того, что понадобится сейчас.

| Часть | Что с ней делать |
|---|---|
| Инструкции | писать коротко и ставить в начало |
| Примеры | обычно хватает двух-трёх разных |
| Документы | только отрывки, подходящие к вопросу |
| Результаты программ | важное оставить, остальное выбросить |
| Прежний разговор | старую часть заменить кратким пересказом |

Раньше вручную оттачивали фразу для одного запроса, и это называли промпт-инжинирингом. Но [агент](/glossary/ai-agent/), то есть модель, которая работает над задачей по шагам, отправляет десятки запросов подряд, и каждый раз его контекст собирает программа. Поэтому теперь думают о правилах, по которым она это делает.

## Как не дать контексту разрастись

**Доставать вовремя.** Не кладите заранее все документы. Дайте модели список файлов и инструмент для чтения, пусть сама откроет нужное.

**Сжимать.** Когда разговор стал длинным, попросите модель записать, что решено и что осталось, и продолжайте с этого пересказа.

**Записывать снаружи.** План и заметки держат в файле. Модель перечитывает их, когда нужно, а в остальное время места они не занимают.

**Делить.** Отдельную часть работы, например чтение двадцати статей, поручают другой модели с чистым контекстом, и она возвращает только вывод.

## Как проверить контекст

Прежде чем винить модель, прочитайте целиком текст, который она получила. Читайте глазами человека, который ничего не знает о вашей задаче. Если он о чём-то спросил бы, того же не хватает и модели. Если он потерялся бы в подробностях, модель, скорее всего, тоже потеряется.

Заодно посмотрите, с чего этот текст начинается. Если инструкции стоят первыми и не меняются, сервис читает их один раз для многих запросов, и это экономит деньги. Такой приём называют [кэшированием промпта](/glossary/prompt-caching/).
