---
layout: term
permalink: /ru/glossary/structured-output/
term: structured-output
title: Структурированный вывод
aka: Structured output, constrained decoding, JSON schema
seo_title: Структурированный вывод, как заставить модель писать JSON
seo_description: "Как грамматика запрещает токены и почему JSON всегда выходит правильным, а содержание не всегда. Настоящие вероятности GPT-2 шаг за шагом и код."
answer: Структурированный вывод заставляет модель отвечать в заданном формате, например в JSON. На каждом шаге ей запрещают все токены (слова и кусочки слов), которые сломали бы формат, и она выбирает из оставшихся. Поэтому JSON всегда правильный по форме, но написано в нём может быть и неверное.
play:
  without: Без примера
  with: С одним примером
  token: Токен
  under: меньше 0,01 %
  says: "Грамматика разрешает токенов: {allowed} из 50 257. Модель берёт {pick}, хотя сама давала ему {chance}."
  note: Зачёркнутые токены модель хотела бы написать, но грамматика не пускает. Разрешены только три ответа, positive, negative и neutral. Вероятности настоящие, их дала GPT-2 на 124 млн параметров.
lessons:
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "Маленькая модель учится превращать голосовые команды в JSON"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "Как GPT пишет текст, токен за токеном"
sources:
  - "Willard, B. T., & Louf, R. (2023). [Efficient guided generation for large language models](https://arxiv.org/abs/2307.09702). arXiv."
  - "Dong, Y., Ruan, C. F., Cai, Y., et al. (2024). [XGrammar: flexible and efficient structured generation engine for large language models](https://arxiv.org/abs/2411.15100). MLSys 2025."
near: [softmax, greedy-decoding, mcp, in-context-learning]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-structured-output.png
og_image_alt: Структурированный вывод, как заставить модель писать JSON
last_modified_at: 2026-12-29
---

{% include glossary/structured-output.liquid %}

## Как это работает

Сначала описывают, каким должен быть ответ, какие в нём поля и какие у них бывают значения. Это описание называют схемой. Программа превращает схему в набор строгих правил, его называют грамматикой. По этим правилам на каждом шаге видно, какие символы сейчас допустимы. Токены, которые правилам не подходят, получают вероятность ноль.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
vocabulary = [tokenizer.decode([i]) for i in range(50_257)]
valid = [' {"sentiment": "%s"}' % word for word in ("positive", "negative", "neutral")]

def write(prompt):
    text = ""
    while text not in valid:
        rest = [v[len(text):] for v in valid if v.startswith(text)]
        allowed = torch.tensor([t != "" and any(r.startswith(t) for r in rest) for t in vocabulary])
        ids = tokenizer(prompt + text, return_tensors="pt").input_ids
        logits = model(ids).logits[0, -1].masked_fill(~allowed, -torch.inf)
        text += vocabulary[logits.argmax()]
    return text

question = "Review: The soup was cold and the waiter was rude.\nSentiment as JSON:"
example = 'Review: I loved every minute of this film.\nSentiment as JSON: {"sentiment": "positive"}\n'
print("no example: ", write(question))
print("one example:", write(example + question))
```

<pre class="gl-out" markdown="0"><code>no example: {"sentiment": "positive"}
one example: {"sentiment": "negative"}</code></pre>

## Форма и содержание

В отзыве жалуются на холодный суп и грубого официанта, а GPT-2 без примера в промпте написала positive. JSON при этом безупречен. Сама она вообще не собиралась писать JSON, и фигурной скобке давала две сотых процента. Все токены перед словом positive ей навязала грамматика, а само это слово модель выбрала почти наугад.

Стоило показать один готовый ответ, и на фигурную скобку пришлось 94 %, а отзыв она поняла правильно. Поэтому формат сначала объясняют в запросе, а грамматику ставят для страховки.

| Способ | Сломанный JSON | Поля, которых нет в схеме |
|---|---|---|
| Попросить в запросе | бывает | бывают |
| Режим JSON (JSON mode), где проверяют только форму | не бывает | бывают |
| Схема и грамматика | не бывает | не бывают |

Даже с грамматикой ответ может оборваться на полуслове, если он дошёл до предела длины, заданного в токенах. Поэтому полон ли ответ, нужно проверять отдельно.
