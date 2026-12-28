---
layout: term
permalink: /ru/glossary/structured-output/
term: structured-output
title: Структурированный вывод
aka: Structured output, constrained decoding, JSON schema
seo_title: Структурированный вывод, как заставить модель писать JSON
seo_description: "Как грамматика запрещает токены и почему JSON всегда выходит правильным, а содержание не всегда. Настоящие вероятности GPT-2 шаг за шагом и код."
answer: Перед каждым словом у модели отбирают все токены, которые сломали бы формат. Выбирает она только из оставшихся, поэтому JSON выходит правильным всегда. Правдивым его это не делает.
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
last_modified_at: 2026-12-28
---

{% include glossary/structured-output.liquid %}

## Как это работает

Схему переводят в грамматику, а грамматика на каждом шаге знает, какие символы сейчас допустимы. Все остальные токены получают вероятность ноль.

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

Суп холодный, официант грубый, а GPT-2 без примера написала positive. JSON при этом безупречен. Сама она вообще не собиралась писать JSON, и фигурной скобке давала две сотых процента. Грамматика вела её за руку, и к последнему слову модель шла уже наугад.

Стоило показать один готовый ответ, и на фигурную скобку пришлось 94 %, а отзыв она поняла правильно. Поэтому формат сначала объясняют в запросе, а грамматику ставят для страховки.

| Способ | Сломанный JSON | Чужие поля |
|---|---|---|
| Попросить в запросе | бывает | бывают |
| JSON mode | не бывает | бывают |
| Схема и грамматика | не бывает | не бывают |

Даже с грамматикой ответ может оборваться на полуслове, если кончился запас токенов. Это проверяют отдельно.
