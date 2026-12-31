---
layout: term
permalink: /ru/glossary/gptq/
term: gptq
title: "GPTQ"
aka: "Один из способов квантования после обучения (PTQ)"
seo_title: "GPTQ, как округлить веса, чтобы ошибки погасли"
seo_description: "GPTQ сжимает веса готовой модели до 3–4 бит. Он округляет их по очереди и поправляет остальные, чтобы возместить ошибку. Пример с числами и код на Python."
answer: "GPTQ — это способ сжать готовую языковую модель до трёх-четырёх бит на вес, то есть на каждое выученное число. Веса округляют по очереди и после каждого немного сдвигают те, до которых очередь ещё не дошла, чтобы они возместили ошибку. Некоторые веса уходят от исходных дальше, чем при обычном округлении, но ответы модели остаются ближе к прежним."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Какие ещё есть способы хранить веса в меньшем числе байтов"
sources:
  - "Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2022). [GPTQ: accurate post-training quantization for generative pre-trained transformers](https://arxiv.org/abs/2210.17323). ICLR 2023."
near: [awq, quantization, gguf, nvfp4]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-gptq.png
og_image_alt: "GPTQ, как округлить веса, чтобы ошибки погасли"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/gptq.liquid %}

## Как второй вес платит за первый

На вход сети приходят числа $$a$$ и $$b$$, а вычисляет она $$0{,}4a + 0{,}4b$$. Хранить веса ей разрешили только целыми. Оба веса, по 0,4, ближе к нулю, чем к единице, поэтому обычное округление сделает из них нули, и сеть всегда будет выдавать 0.

Но пусть во всех текстах, которые читает модель, $$a$$ и $$b$$ почти равны. Тогда точный ответ — примерно $$0{,}8a$$, и GPTQ этим пользуется. Первый вес округляется до 0, и от суммы пропадает 0,4. Эту потерю GPTQ прибавляет ко второму весу, тот становится равен 0,8 и округляется до 1. Теперь сеть выдаёт $$b$$, а это намного ближе к точному ответу, чем ноль.

Второй вес изменился с 0,4 на 1, сильнее, чем при обычном округлении. Но сети нужны суммы, а сумма стала лучше.

## Зачем нужна сотня текстов

Всё получилось только потому, что $$a$$ и $$b$$ растут и падают вместе. Настоящая модель состоит из слоёв, этапов обработки, и у каждого много входов. Сначала надо узнать, какие из них ведут себя так же. Для этого через неё пропускают около сотни обычных текстов и для каждой пары входов записывают, насколько сильно они связаны. Обучать ничего не нужно, правильные ответы тоже не нужны.

Потом модель сжимают слой за слоем и по этим связям вычисляют поправку для всех оставшихся весов.

## Проверка на слое GPT-2

Возьмём один слой GPT-2, небольшой языковой модели 2019 года. У него 768 входов и 3072 выхода. Округлим его веса двумя способами и сравним выходы на тексте, которого GPTQ не видел.

```python
import torch
from pydoc_data.topics import topics  # the manual that comes with Python
from transformers import AutoModelForCausalLM, AutoTokenizer

def scale_for(w, bits):
    return w.abs().amax(1, keepdim=True) / (2 ** (bits - 1) - 1)

def simple(w, bits):                    # every weight goes to the nearest step
    s = scale_for(w, bits)
    return (w / s).round() * s

def gptq(w, bits, x):                   # x is what comes into the layer on some text
    w, s = w.clone(), scale_for(w, bits)[:, 0]
    h = x.T @ x                         # how the inputs go together
    h += 0.01 * h.diagonal().mean() * torch.eye(len(h))
    u = torch.linalg.cholesky(torch.linalg.inv(h), upper=True)
    for i in range(w.shape[1]):
        before = w[:, i].clone()
        w[:, i] = (before / s).round() * s
        error = (before - w[:, i]) / u[i, i]
        w[:, i + 1:] -= error[:, None] * u[i, i + 1:]     # the rest make up for it
    return w

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
text = tokenizer("\n".join(topics.values())[:60000], return_tensors="pt").input_ids[0, :12000].view(24, 500)
layer = gpt2.transformer.h[5].mlp.c_fc
seen = []
layer.register_forward_hook(lambda module, inputs, output: seen.append(inputs[0].detach()))
with torch.no_grad():
    gpt2(text)
x = seen[0].reshape(-1, 768).double()
known, new = x[:9000], x[9000:]         # the first part is for GPTQ, the second for the check
w = layer.weight.detach().T.double()    # 3072 rows of 768 weights

for bits in (4, 3):
    for name, packed in (("simple rounding", simple(w, bits)), ("GPTQ", gptq(w, bits, known))):
        print(f"{bits} bits  {name:16} weights off by {(packed - w).norm() / w.norm():4.0%}"
              f"   output off by {(new @ (packed - w).T).norm() / (new @ w.T).norm():4.0%}")
```

<pre class="gl-out" markdown="0"><code>4 bits  simple rounding  weights off by  14%   output off by   8%
4 bits  GPTQ             weights off by  18%   output off by   5%
3 bits  simple rounding  weights off by  33%   output off by  20%
3 bits  GPTQ             weights off by  42%   output off by  11%</code></pre>

*Simple rounding* — это обычное округление. Столбец *weights off by* показывает, насколько веса отличаются от исходных, а *output off by* — насколько отличается выход слоя.

С четырьмя битами сами веса после GPTQ ушли дальше, 18 % против 14 %, а выход стал ближе, 5 % против 8 %. С тремя битами выигрыш больше, 11 % вместо 20 %.

## Какие модели так сжимают

Элиас Франтар с коллегами опубликовали способ в 2022 году. Модели со 175 миллиардами весов они сжимали до 3–4 бит примерно за четыре часа на одной видеокарте, и качество почти не падало. В трёх битах такая модель впервые поместилась на одну карту с 80 ГБ памяти.

Сейчас модели с GPTQ в названии легко найти на Hugging Face, сайте, где делятся моделями. Их запускают на видеокарте с помощью [vLLM](/glossary/vllm/), программы для серверов, или Transformers, библиотеки для Python. Если видеокарты нет, лучше подойдут файлы [GGUF](/glossary/gguf/).

## Почему важно, на каких текстах сжимали

Поправка зависит от текстов, которые пропустили через модель. Если они были только на английском, а вы спрашиваете на финском, ошибки могут быть больше. Тогда поищите версию, сжатую на более разных текстах, или возьмите [AWQ](/glossary/awq/), он зависит от них меньше.
