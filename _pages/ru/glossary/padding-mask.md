---
layout: term
permalink: /ru/glossary/padding-mask/
term: padding-mask
title: "Маска дополнения"
aka: "Padding mask, attention_mask, key_padding_mask"
seo_title: "Padding mask и attention_mask, что они прячут"
seo_description: "Что прячет маска дополнения, с какой стороны ставить пустые токены и как меняется ответ GPT-2 без маски. Код для transformers и PyTorch с выводом."
answer: "Видеокарта обрабатывает фразы пачками. Пачка — это таблица, где в каждой строке одна фраза, а строки таблицы должны быть одной длины. Поэтому к коротким фразам добавляют пустые токены. Маска дополнения показывает, какие токены пустые, и внимание отдаёт им ровно ноль."
draw:
  label: "Три фразы одной пачки. В первой два токена и пять пустых, во второй четыре и три, третья занимает все семь мест."
  cells:
    - { cells: ["+Да", "+!", "-", "-", "-", "-", "-"] }
    - { cells: ["+Жду", "+вас", "+к", "+шести", "-", "-", "-"] }
    - { cells: ["+Кот", "+опять", "+спит", "+на", "+моём", "+стуле", "+."] }
  note: "Три фразы в одной пачке. Пустые клетки — это пустые токены, их добавили, чтобы все строки были одной длины. Маска говорит модели не обращать на них внимания."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Маска дополнения и каузальная маска в коде и с проверками"
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Как собирают фразы в пачки, когда обучают модель-переводчик"
sources:
  - "Krell, M. M., Kosec, M., Perez, S. P., & Fitzgibbon, A. (2021). [Efficient sequence packing without cross-contamination: accelerating large language models without impacting performance](https://arxiv.org/abs/2107.02027). arXiv."
  - "Hugging Face. [Padding and truncation](https://huggingface.co/docs/transformers/pad_truncation). Transformers documentation."
  - "PyTorch. [MultiheadAttention](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html). Documentation."
near: [causal-mask, token, special-tokens, continuous-batching]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-padding-mask.png
og_image_alt: "Padding mask и attention_mask, что они прячут"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Что отвечает GPT-2 без маски

Отправим GPT-2 сразу две фразы. В первой пять токенов, во второй семнадцать, поэтому перед первой добавляются двенадцать пустых.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2", padding_side="left")
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()

prompts = ["The capital of France is",
           "My grandmother kept her recipes in a tin box, and the first card in it said"]
batch = tokenizer(prompts, return_tensors="pt", padding=True)
print(batch.attention_mask[0].tolist())

def write(**inputs):
    ids = model.generate(**inputs, max_new_tokens=8, do_sample=False, pad_token_id=50256)
    return repr(tokenizer.decode(ids[0, inputs["input_ids"].shape[1]:]))

print("alone        ", write(**tokenizer(prompts[0], return_tensors="pt")))
print("with the mask", write(**batch))
print("without it   ", write(input_ids=batch.input_ids, attention_mask=torch.ones_like(batch.input_ids)))
```

<pre class="gl-out" markdown="0"><code>[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
alone         ' the capital of the French Republic, and'
with the mask ' the capital of the French Republic, and'
without it    " now home to the world's largest concentration"</code></pre>

Первая строка вывода — это маска первой фразы. Нули обозначают пустые токены, единицы настоящие. Ниже три продолжения фразы «The capital of France is» («Столица Франции — это»). Первое получено, когда фразу отправили одну (alone), второе — в пачке с маской (with the mask), третье — в пачке без маски (without it).

С маской продолжение такое же, как у фразы, отправленной отдельно. Без маски GPT-2 принимает двенадцать пустых токенов за часть текста и пишет другое. Программа при этом не сообщает об ошибке, а неверный ответ выглядит обычным текстом, поэтому заметить её трудно.

## Как это работает

[Внимание](/glossary/self-attention/) — это часть модели, с помощью которой каждое слово собирает сведения о других. Сначала оно выставляет каждому токену оценку, а потом [softmax](/glossary/softmax/) превращает оценки в доли внимания. Между этими шагами оценки пустых токенов заменяют на минус бесконечность. Softmax возводит число *e* в степень, равную оценке, и для минус бесконечности получается ноль.

```python
import torch

scores = torch.tensor([2.0, 0.5, 1.0, 1.0])              # the last two are blanks
hide = torch.tensor([False, False, True, True])
print(scores.softmax(0))
print(scores.masked_fill(hide, float("-inf")).softmax(0))
```

<pre class="gl-out" markdown="0"><code>tensor([0.5105, 0.1139, 0.1878, 0.1878])
tensor([0.8176, 0.1824, 0.0000, 0.0000])</code></pre>

Здесь четыре токена, и последние два пустые. Первая строка показывает доли без маски, вторая с маской. Пустые токены получают ноль, а их доля переходит к настоящим.

## Слева или справа

Когда модель пишет, она продолжает текст с последнего места. Если там стоит пустой токен, продолжать придётся его. Поэтому при генерации пустые токены ставят перед текстом. В `transformers` для этого есть настройка `padding_side="left"`.

При обучении их обычно ставят в конец. Там модель учится угадывать следующее слово на каждом месте, а места с пустыми токенами просто не учитывают, когда считают ошибку. В PyTorch на такие места вместо правильного ответа ставят число −100, и функция, которая считает ошибку, их пропускает.

У GPT-2 и Llama нет отдельного пустого токена. Вместо него берут токен, который обозначает конец текста. В коде для этого пишут `tokenizer.pad_token = tokenizer.eos_token`. После этого один и тот же токен означает и конец текста, и пустое место, и различить их можно только по маске. Поэтому всегда передавайте её модели.

## В разных функциях маска записана по-разному

| Функция | Аргумент | Как отмечен настоящий токен |
|---|---|---|
| модели в `transformers` | `attention_mask` | 1 |
| `nn.MultiheadAttention` | `key_padding_mask` | False |
| `nn.Transformer` | `src_key_padding_mask`, `tgt_key_padding_mask` | False |
| `F.scaled_dot_product_attention` | `attn_mask` | True |

Две последние строки — это одна и та же библиотека, PyTorch, но обозначения в них противоположные. Маску легко передать наоборот и спрятать от модели настоящие слова. Подробнее об этом написано на странице о [каузальной маске](/glossary/causal-mask/).

## Пустые токены отнимают время

Благодаря маске пустые токены не влияют на ответ, но видеокарта всё равно тратит на них время. Марио Крелль с коллегами измерили это на текстах Википедии, на которых обучали языковую модель BERT. Тексты разложили по строкам в 512 токенов, и половина всех токенов оказалась пустой. Когда в каждую строку стали укладывать по нескольку коротких текстов, обучение пошло вдвое быстрее.

Есть и более простой способ. Если отсортировать фразы по длине, в одну пачку попадут фразы почти одинаковой длины, и пустых токенов понадобится мало.
