---
layout: term
permalink: /ru/glossary/number-formats/
term: number-formats
title: Форматы чисел
aka: FP32, BF16, FP16, FP8, NVFP4
seo_title: BF16, FP16 и FP8, чем отличаются форматы чисел
seo_description: "Из чего состоит число в памяти видеокарты и что теряют BF16, FP16, FP8 и NVFP4. Биты, которые можно переключать, таблица и код на PyTorch."
answer: Число в памяти — это знак, порядок и мантисса. Порядок отвечает за размах, мантисса за точность, а бит на всех немного. Форматы отличаются тем, как их поделили.
play:
  values:
    - { name: π, value: "3.14159265" }
    - { name: "0,1", value: "0.1" }
    - { name: "0,00001", value: "0.00001" }
    - { name: 70 000, value: "70000" }
  sign: знак
  exponent: порядок
  mantissa: мантисса
  kept: Запомнилось
  error: Ошибка
  most: Наибольшее число
  none: почти никакой
  much: не поместилось
  note: Нажмите на бит, чтобы его переключить. FP8 здесь в варианте E4M3, а FP4 — это кирпичик NVFP4. Сам по себе он знает восемь величин, от нуля до шести, и без общего масштаба бесполезен.
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Обучение в половинной точности, где FP16 споткнулся бы о маленькие градиенты"
  - url: /blog/2025/inference-optimization/
    why: "Почему скорость генерации упирается в байты на вес"
sources:
  - "Micikevicius, P., Stosic, D., Burgess, N., et al. (2022). [FP8 formats for deep learning](https://arxiv.org/abs/2209.05433). arXiv."
  - "NVIDIA (2025). [Pretraining large language models with NVFP4](https://arxiv.org/abs/2509.25149). arXiv."
  - "NVIDIA (2025). [Introducing NVFP4 for efficient and accurate low-precision inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)."
  - "DeepSeek-AI (2024). [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437). arXiv."
near: [quantization, mixed-precision, gguf, memory-wall]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-number-formats.png
og_image_alt: BF16, FP16 и FP8, чем отличаются форматы чисел
last_modified_at: 2026-12-28
---

{% include glossary/number-formats.liquid %}

## Сколько стоит бит

```python
import torch

x = torch.tensor([3.14159265, 1e-5, 70_000.0, 0.1])
for name in ("float32", "bfloat16", "float16"):
    t = getattr(torch, name)
    i = torch.finfo(t)
    print(f"{name:9} max {i.max:<9.4g} smallest normal {i.smallest_normal:<9.3g}", x.to(t).float().tolist())
for t in (torch.float8_e4m3fn, torch.float8_e5m2):
    print(t, "max", torch.finfo(t).max, x.to(t).float().tolist())
```

<pre class="gl-out" markdown="0"><code>float32 max 3.403e+38 smallest normal 1.18e-38 [3.1415927410125732, 9.999999747378752e-06, 70000.0, 0.10000000149011612]
bfloat16 max 3.39e+38 smallest normal 1.18e-38 [3.140625, 1.0013580322265625e-05, 70144.0, 0.10009765625]
float16 max 6.55e+04 smallest normal 6.1e-05 [3.140625, 1.0013580322265625e-05, inf, 0.0999755859375]
torch.float8_e4m3fn max 448.0 [3.25, 0.0, 448.0, 0.1015625]
torch.float8_e5m2 max 57344.0 [3.0, 1.52587890625e-05, inf, 0.09375]</code></pre>

| Формат | Порядок | Мантисса | Для чего |
|---|---|---|---|
| FP32 | 8 | 23 | эталон, накопление сумм |
| BF16 | 8 | 7 | обучение и запуск |
| FP16 | 5 | 10 | запуск, картинки |
| FP8 | 4 | 3 | обучение и запуск больших моделей |
| FP4 | 2 | 1 | запуск, внутри NVFP4 |

## BF16 {#bf16}

BF16 — это FP32, у которого отрезали две трети мантиссы. Размах остался прежним, поэтому ничего не взрывается, а число π превратилось в 3,140625. FP16 точнее, но 70 000 в нём уже бесконечность, а маленькие градиенты становятся нулём. Придумали BF16 в Google Brain, отсюда и буква B.

## FP8 {#fp8}

У байта два варианта. E4M3 точнее, и в нём хранят веса и активации. E5M2 размашистее, его оставляют градиентам. Числа приходится умножать на масштаб, чтобы они попали в узкое окно. На FP8 обучали DeepSeek-V3.

## NVFP4 {#nvfp4}

Четыре бита сами по себе почти ничего не помнят. Поэтому каждые шестнадцать чисел получают общий масштаб в формате FP8, и ещё один масштаб достаётся всему тензору. Выходит 4,5 бита на число. Считать в нём умеют видеокарты NVIDIA начиная с Blackwell, а в 2025 году NVIDIA обучила в NVFP4 модель на 12 млрд параметров.
