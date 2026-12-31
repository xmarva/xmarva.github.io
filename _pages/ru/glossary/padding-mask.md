---
layout: term
permalink: /ru/glossary/padding-mask/
term: padding-mask
title: "Маска дополнения"
aka: "Padding mask, attention_mask, key_padding_mask"
seo_title: "Padding mask и attention_mask, что они прячут"
seo_description: "Что прячет маска дополнения, с какой стороны ставить пустые токены и как меняется ответ GPT-2 без маски. Код для transformers и PyTorch с выводом."
answer: "Маска дополнения — это пометки, по которым модель отличает настоящие слова на входе от пустых. Видеокарта читает фразы пачкой, в таблице со строками одной длины, поэтому короткие фразы дополняют пустыми словами до самой длинной. Маска запрещает смотреть на пустые. Без неё модель примет их за часть текста и ответит иначе."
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
last_modified_at: 2026-12-30
---

{% include glossary/still.liquid %}

## Что отвечает GPT-2 без маски

Отправим GPT-2 сразу две фразы. В первой пять токенов (слов или кусочков слов), во второй семнадцать, поэтому перед первой встанут двенадцать пустых.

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

Первая строка вывода — маска короткой фразы, нули стоят на пустых местах, единицы на настоящих. Ниже GPT-2 трижды продолжает «The capital of France is» («Столица Франции — это»). Когда фразу отправили одну (*alone*) и когда в пачке с маской (*with the mask*), вышло одно и то же, «столица Французской Республики, и». Без маски (*without it*) двенадцать пустых токенов сошли за часть текста, и столица превратилась в «место крупнейшего в мире скопления». Скопления чего, мы не узнали, у модели кончились отведённые восемь токенов.

Поймать такую ошибку трудно. Программа о ней не сообщает, а неверный ответ выглядит обычным текстом.

## Как маска убирает пустые токены из внимания

[Внимание](/glossary/self-attention/) — это часть модели, с помощью которой каждое слово собирает сведения о других. Сначала оно выставляет каждому токену оценку, а потом [softmax](/glossary/softmax/) превращает оценки в доли внимания. Маска вмешивается между этими шагами и заменяет оценки пустых токенов на минус бесконечность. Softmax берёт число *e* в степени оценки, а в степени минус бесконечность это ноль.

```python
import torch

scores = torch.tensor([2.0, 0.5, 1.0, 1.0])              # the last two are blanks
hide = torch.tensor([False, False, True, True])
print(scores.softmax(0))
print(scores.masked_fill(hide, float("-inf")).softmax(0))
```

<pre class="gl-out" markdown="0"><code>tensor([0.5105, 0.1139, 0.1878, 0.1878])
tensor([0.8176, 0.1824, 0.0000, 0.0000])</code></pre>

Здесь четыре токена, и последние два пустые. Без маски (первая строка) они забирают больше трети внимания. С маской (вторая) получают ноль, а их доля переходит к настоящим.

## Слева или справа

Когда модель пишет, она продолжает текст с последнего места. Если там стоит пустой токен, продолжать придётся пустоту. Поэтому при генерации фразу дополняют слева, в `transformers` для этого есть настройка `padding_side="left"`.

При обучении пустые токены обычно ставят в конец. Модель там угадывает следующее слово на каждом месте, но пустые места в счёт ошибки не идут. В PyTorch на них вместо правильного ответа ставят число −100, и функция ошибки их пропускает.

У GPT-2 и Llama отдельного пустого токена нет. Вместо него берут токен, который обозначает конец текста, в коде это `tokenizer.pad_token = tokenizer.eos_token`. После этого один и тот же токен означает и конец текста, и пустое место, и различить их можно только по маске. Поэтому всегда передавайте её модели.

## Как записать маску в transformers и PyTorch

| Функция | Аргумент | Как отмечен настоящий токен |
|---|---|---|
| модели в `transformers` | `attention_mask` | 1 |
| `nn.MultiheadAttention` | `key_padding_mask` | False |
| `nn.Transformer` | `src_key_padding_mask`, `tgt_key_padding_mask` | False |
| `F.scaled_dot_product_attention` | `attn_mask` | True |

Три последние строки — это одна библиотека, PyTorch, но в самой нижней True и False значат обратное. Маску легко передать наоборот и спрятать от модели настоящие слова. Та же ловушка разобрана на странице о [каузальной маске](/glossary/causal-mask/).

## Пустые токены отнимают время

На ответ пустые токены под маской не влияют, но видеокарта всё равно тратит на них время. Марио Крелль с коллегами измерили это на текстах Википедии, на которых обучали языковую модель BERT. Тексты разложили по строкам в 512 токенов, и половина всех токенов оказалась пустой. Когда в каждую строку стали укладывать по нескольку коротких текстов, обучение пошло вдвое быстрее.

Есть способ и проще. Отсортируйте фразы по длине, и в одну пачку попадут фразы почти одинаковой длины, а пустых токенов понадобится мало.
