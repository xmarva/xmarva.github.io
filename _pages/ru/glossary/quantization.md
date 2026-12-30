---
layout: term
permalink: /ru/glossary/quantization/
term: quantization
title: "Квантование"
aka: "Quantization, int8, 4-битные модели"
seo_title: "Квантование, как сделать модель ИИ в несколько раз легче"
seo_description: "Квантование хранит веса модели в 8 или 4 битах вместо 16 или 32. Как округляют числа и сколько теряется качества, с замерами на GPT-2 и кодом на Python."
answer: "Квантование — это способ облегчить нейросеть, храня её веса менее точно. Веса — это числа, которые сеть выучила, и их миллиарды. Обычно каждое занимает 16 или 32 бита. Если оставить 8 или 4, модель займёт в несколько раз меньше памяти, запустится на обычном компьютере и часто будет отвечать быстрее. Числа становятся грубее, но примерно до четырёх бит ответы почти не портятся."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Что даёт уменьшение числа байтов на вес и какие бывают способы"
  - url: /blog/2026/transformers-from-scratch-08-serving/
    why: "Как модель-переводчик перевели на 8 бит и что из этого вышло"
sources:
  - "Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022). [LLM.int8(): 8-bit matrix multiplication for transformers at scale](https://arxiv.org/abs/2208.07339). NeurIPS."
  - "Dettmers, T., & Zettlemoyer, L. (2022). [The case for 4-bit precision: k-bit inference scaling laws](https://arxiv.org/abs/2212.09720). ICML 2023."
near: [gguf, gptq, awq, number-formats]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-quantization.png
og_image_alt: "Квантование, как сделать модель ИИ в несколько раз легче"
last_modified_at: 2026-12-29
---

{% include glossary/art/ru/quantization.liquid %}

## Как число становится легче

Возьмём пять весов: 0,31; −0,08; 0,52; 0,02 и −0,44. Четырьмя битами можно записать только шестнадцать разных значений. Возьмём из них пятнадцать, целые числа от −7 до 7.

Поэтому веса делят на одно общее число, масштаб. Его выбирают так, чтобы самый большой вес, 0,52, превратился в 7. Масштаб равен 0,52 / 7 = 0,0743. После деления веса округляют, и получается 4, −1, 7, 0 и −6. Модель хранит эти маленькие числа и масштаб, а при работе умножает их обратно.

$$q = \text{round}\!\left(\frac{w}{s}\right), \qquad w' = q \cdot s$$

Здесь $$w$$ — исходный вес, $$s$$ — масштаб, $$q$$ — маленькое целое число, которое хранят, а $$w'$$ — вес, который модель получает обратно. Слово round значит «округлить». От исходного веса новый отличается не больше чем на половину масштаба.

## Что происходит с целой моделью

Округлим все веса GPT-2, небольшой языковой модели 2019 года, и посмотрим, как она справится. У каждых 32 весов свой масштаб. Таблица слов, где у каждого знакомого модели слова своя строка, никогда не опускается ниже 8 бит, потому что она самая чувствительная. Если округлить до четырёх бит и её, модель перестаёт работать.

Проверять будем на нескольких страницах справки, которая поставляется вместе с Python. Качество измеряют [перплексией](/glossary/perplexity/). Она показывает, между сколькими одинаково вероятными словами модель колеблется, когда продолжает текст. Чем она меньше, тем лучше.

```python
import torch
from pydoc_data.topics import topics  # the manual that comes with Python
from transformers import AutoModelForCausalLM, AutoTokenizer

def rounded(weights, bits, group=32):  # every 32 weights share one scale
    top = 2 ** (bits - 1) - 1
    parts = weights.reshape(-1, group)
    scale = parts.abs().amax(1, keepdim=True) / top
    whole = (parts / scale.clamp(min=1e-9)).round()     # small whole numbers, these are stored
    return (whole * scale).reshape(weights.shape), whole

row = torch.tensor([0.31, -0.08, 0.52, 0.02, -0.44])
back, whole = rounded(row, bits=4, group=5)
print("before", [round(x, 2) for x in row.tolist()])
print("stored", whole[0].int().tolist(), "and the scale", round(0.52 / 7, 4))
print("after ", [round(x, 2) for x in back.tolist()])

tokenizer = AutoTokenizer.from_pretrained("gpt2")
text = tokenizer("\n".join(topics.values())[:16000], return_tensors="pt").input_ids[:, :3000].view(6, 500)
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
tables = [p for name, p in model.named_parameters() if p.dim() == 2 and "wpe" not in name]
original = [p.clone() for p in tables]
for bits in (32, 8, 6, 5, 4, 3):
    size = 0
    with torch.no_grad():
        for p, first in zip(tables, original):
            own = max(bits, 8) if len(p) == 50257 else bits      # the table of words keeps 8 bits
            if own < 32:
                p.copy_(rounded(first, own)[0])
            size += p.numel() * (own + (0 if own == 32 else 16 / 32)) / 8   # a 16-bit scale for every 32
        loss = model(text, labels=text).loss
    print(f"{bits:2} bits   {size / 1e6:4.0f} MB   perplexity {loss.exp():5.1f}")
```

<pre class="gl-out" markdown="0"><code>before [0.31, -0.08, 0.52, 0.02, -0.44]
stored [4, -1, 7, 0, -6] and the scale 0.0743
after  [0.3, -0.07, 0.52, 0.0, -0.45]
32 bits    494 MB   perplexity  26.0
 8 bits    131 MB   perplexity  26.0
 6 bits    110 MB   perplexity  25.7
 5 bits     99 MB   perplexity  27.7
 4 bits     89 MB   perplexity  29.1
 3 bits     78 MB   perplexity 141.6</code></pre>

Сверху наш пример с пятью весами, до округления (*before*), в памяти (*stored*, рядом масштаб, *scale*) и после (*after*). Вес 0,31 стал 0,3, а 0,02 превратился в ноль.

Ниже число бит (*bits*), размер модели и её перплексия (*perplexity*). С 8 битами модель почти в четыре раза легче и работает как раньше, 26,0. С 6 битами вышло даже 25,7, но округление модель не улучшает. На коротком тексте такая маленькая разница случайна. С 4 битами перплексия выросла до 29,1, это небольшая потеря. С 3 битами она равна 141,6, и после такого простого округления маленькая модель уже не годится. Большие модели и более хитрые способы выдерживают три бита лучше.

## Зачем нужны группы

Один большой вес портит округление всем, у кого с ним общий масштаб. Добавим к нашим пяти весам шестой, равный 5. Масштаб вырастет с 0,07 до 0,71. Теперь 0,31, −0,08 и 0,02 превратятся в нули, а 0,52 и −0,44 станут 0,71 и −0,71.

Поэтому веса делят на небольшие группы, обычно от 32 до 128, и у каждой свой масштаб. В 2022 году Тим Деттмерс и Люк Зеттлмойер поставили больше 35 тысяч опытов с моделями разного размера. Из всех улучшений помогли только два, маленькие группы и подходящий формат чисел, а четыре бита оказались лучшим выбором, когда память ограничена.

Есть и более хитрые способы. [GPTQ](/glossary/gptq/) подправляет ещё не округлённые веса, чтобы возместить ошибку. [AWQ](/glossary/awq/) находит самые важные веса и округляет их бережнее.

## Что выбрать

| Биты | Когда |
|---|---|
| 16 | памяти хватает, а качество важнее всего |
| 8 | нужно вдвое меньше памяти почти без потерь |
| 4 | большая модель должна поместиться в домашний компьютер |
| 2–3 | только если иначе никак |

Модель с 8 миллиардами весов занимает 16 ГБ при 16 битах и около 4,5 ГБ при 4 битах, из них полгигабайта занимают масштабы. Такие файлы для домашних компьютеров обычно хранят в формате [GGUF](/glossary/gguf/).

Модель покрупнее в 4 битах обычно лучше, чем модель поменьше в 16, если места они занимают одинаково. Прежде чем выбрать, сравните их ответы на ваши собственные вопросы, потому что средние числа скрывают ошибки в редких языках и в длинных вычислениях.
