---
layout: term
permalink: /ru/glossary/structured-output/
term: structured-output
title: Структурированный вывод
aka: Structured output, constrained decoding, JSON schema
seo_title: Структурированный вывод, как заставить модель писать JSON
seo_description: "Как грамматика запрещает токены и почему JSON всегда выходит правильным, а содержание не всегда. Настоящие вероятности GPT-2 шаг за шагом и код."
answer: "Структурированный вывод — это способ получить от языковой модели ответ в заданном формате, например в JSON, обычном способе записывать данные для программ. На каждом шаге модели запрещают все слова и знаки, которые сломали бы формат, и она выбирает из оставшихся. Поэтому законченный ответ всегда правилен по форме, но сведения в нём могут быть и неверными."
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
last_modified_at: 2026-12-30
---

{% include glossary/structured-output.liquid %}

## Как грамматика запрещает токены

Программа, которая ждёт от модели JSON, споткнётся на первой же лишней запятой. Поэтому сначала описывают, каким должен быть ответ, какие в нём поля и какие у них бывают значения. Это описание называют схемой, а программа превращает его в грамматику, набор строгих правил.

Модель пишет [токенами](/glossary/token/), то есть словами и кусочками слов. По грамматике на каждом шаге видно, какие символы сейчас допустимы, и токены, которые правилам не подходят, получают вероятность ноль. Остальные соревнуются как обычно.

Испытаем такую грамматику на GPT-2. Ей дают отзыв «Суп был холодный, а официант грубый» и просят записать в JSON, какое у автора настроение (*sentiment*). Грамматика разрешает три ответа, *positive*, *negative* и *neutral*, «хорошее», «плохое» и «нейтральное». Спросим дважды, без примера и с одним готовым ответом перед вопросом.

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

Холодный суп и грубый официант, по мнению GPT-2 без примера (*no example*), это *positive*. JSON при этом безупречен. Сама она вообще не собиралась его писать и фигурной скобке давала две сотых процента. Начало строки ей навязала грамматика, а слово *positive* модель выбрала почти наугад.

Стоило показать один готовый ответ (*one example*), и на фигурную скобку пришлось 94 %, а отзыв она поняла правильно. Поэтому формат сначала объясняют в запросе, а грамматику ставят для страховки.

| Способ | Сломанный JSON | Поля, которых нет в схеме |
|---|---|---|
| Попросить в запросе | бывает | бывают |
| Режим JSON (JSON mode), где проверяют только форму | не бывает | бывают |
| Схема и грамматика | не бывает | не бывают |

Одна дыра остаётся и у грамматики. Если ответ дошёл до предела длины, заданного в токенах, он может оборваться на полуслове. Поэтому полон ли ответ, нужно проверять отдельно.
