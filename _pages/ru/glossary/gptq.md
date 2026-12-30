---
layout: term
permalink: /ru/glossary/gptq/
term: gptq
title: "GPTQ"
aka: "Один из способов квантования после обучения (PTQ)"
seo_title: "GPTQ, как округлить веса, чтобы ошибки погасли"
seo_description: "GPTQ сжимает веса готовой модели до 3–4 бит. Он округляет их по очереди и поправляет остальные, чтобы возместить ошибку. Пример с числами и код на Python."
answer: "GPTQ — это способ сжать готовую языковую модель, оставив на каждый её вес три или четыре бита. Веса — это числа, которые модель выучила, и при округлении появляются ошибки. GPTQ округляет веса по очереди и после каждого немного меняет те, что ещё не округлены, чтобы они возместили ошибку. Некоторые веса уходят от исходных дальше, чем при обычном округлении, зато ответы модели остаются ближе к прежним."
draw:
  label: "Насколько выход слоя отличается от точного после округления. 4 бита, обычное округление 8 %, GPTQ 5 %. 3 бита, обычное 20 %, GPTQ 11 %."
  rows:
    - { name: "обычное, 4 бита", width: 40, text: "8 %", rest: true }
    - { name: "GPTQ, 4 бита", width: 25, text: "5 %" }
    - { name: "обычное, 3 бита", width: 100, text: "20 %", rest: true }
    - { name: "GPTQ, 3 бита", width: 55, text: "11 %" }
  note: "Насколько числа, которые выдаёт один слой (этап обработки) языковой модели GPT-2, отличаются от точных после того, как веса округлили обычным способом и с помощью GPTQ. Чем меньше, тем лучше."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Какие ещё есть способы хранить веса в меньшем числе байтов"
sources:
  - "Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2022). [GPTQ: accurate post-training quantization for generative pre-trained transformers](https://arxiv.org/abs/2210.17323). ICLR 2023."
near: [awq, quantization, gguf, nvfp4]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-gptq.png
og_image_alt: "GPTQ, как округлить веса, чтобы ошибки погасли"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Пример с двумя весами

Допустим, сеть вычисляет $$0{,}4a + 0{,}4b$$, а хранить можно только целые числа. Оба веса ближе к нулю, чем к единице, поэтому обычное округление превращает их в нули. Сеть всегда будет выдавать 0.

Пусть теперь во всех текстах, которые читает модель, $$a$$ и $$b$$ почти равны. Тогда точный ответ — примерно $$0{,}8a$$. GPTQ округляет первый вес до 0 и видит, что от суммы пропало 0,4. Он прибавляет это ко второму весу, тот становится равен 0,8 и округляется до 1. Точный ответ $$0{,}8a$$, а сеть теперь выдаёт $$b$$. Это намного ближе к нему, чем ноль.

Второй вес изменился с 0,4 на 1, сильнее, чем при обычном округлении. Но сети нужны суммы, а сумма стала лучше.

## Что ему нужно знать

Чтобы поправить соседей, нужно знать, какие входы, то есть числа вроде $$a$$ и $$b$$, которые приходят в слой, растут и падают вместе. Для этого через модель пропускают около сотни обычных текстов и для каждой пары входов записывают, насколько сильно они связаны. Обучать ничего не нужно, правильные ответы тоже не нужны.

Поправку для всех оставшихся весов потом находят по формуле. Модель сжимают слой за слоем, то есть один этап обработки за другим.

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

*Simple rounding* — это обычное округление. Столбец *weights off by* показывает, насколько веса отличаются от исходных, а *output off by* — насколько отличается выход слоя. После GPTQ сами веса ушли дальше, 18 % против 14 %. Зато выход ближе, 5 % против 8 %. С тремя битами выигрыш больше, 11 % вместо 20 %.

## Что это даёт

Элиас Франтар с коллегами опубликовали способ в 2022 году. Модели со 175 миллиардами весов они сжимали до 3–4 бит примерно за четыре часа на одной видеокарте, и качество почти не падало. В трёх битах такая модель впервые поместилась на одну карту с 80 ГБ памяти.

Готовые модели с GPTQ в названии легко найти на Hugging Face, сайте, где делятся моделями. Их запускают на видеокарте с помощью [vLLM](/glossary/vllm/), программы для серверов, или Transformers, библиотеки для Python. Для обычного компьютера без неё лучше подходят файлы [GGUF](/glossary/gguf/).

Есть и слабое место. Поправка зависит от текстов, которые пропустили через модель. Если они были только на английском, а ваши вопросы на финском, ошибки могут быть больше. Тогда поищите версию, сжатую на более разных текстах, или возьмите [AWQ](/glossary/awq/), он зависит от них меньше.
