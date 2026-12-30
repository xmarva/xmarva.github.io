---
layout: term
permalink: /glossary/fp8/
term: fp8
title: "FP8"
aka: "8-bit floating point, E4M3, E5M2"
seo_title: "FP8, a number in one byte and how AI models use it"
seo_description: "FP8 writes a fractional number in a single byte. What its versions E4M3 and E5M2 can hold, why scales are needed and which models were trained in it."
answer: "FP8 is a way of writing a fractional number in one byte, that is, in eight bits. Only 256 combinations fit into a byte, so there are very few numbers. From 1 up to 2, for example, there are eight or even four of them, depending on the version. All others are rounded to the nearest one. For neural networks this turned out to be enough. On graphics cards that support FP8 calculations go about twice as fast as in 16 bits, and large models are already trained in it."
draw:
  label: "How many numbers different formats have from 1 up to 2. E5M2 4, E4M3 8, BF16 128."
  rows:
    - { name: "E5M2", width: 3, text: "4" }
    - { name: "E4M3", width: 6, text: "8" }
    - { name: "BF16", width: 100, text: "128", rest: true }
  note: "How many different numbers there are from 1 up to 2 in the two versions of FP8 and in the 16-bit format BF16."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "What fewer bytes per number give when a model answers"
sources:
  - "Micikevicius, P., Stosic, D., Burgess, N., et al. (2022). [FP8 formats for deep learning](https://arxiv.org/abs/2209.05433). arXiv."
  - "DeepSeek-AI. (2024). [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437). arXiv."
near: [number-formats, bf16, nvfp4, quantization]
og_image: https://modelsofmind.com/assets/img/glossary/card-fp8.png
og_image_alt: "FP8, a number in one byte and how AI models use it"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Two versions of one byte

A fractional number is written in three parts, the sign, the power of two, which sets the size, and the digits. A byte has only eight bits for all of this, and there are two ways to share them out.

One bit always goes to the sign, and seven are left. **E4M3** gives four of them to the power and three to the digits. It is more precise, but its largest number is 448. **E5M2** gives five bits to the power and two to the digits. It holds numbers up to 57,344, but more roughly. The letter E stands for *exponent*, the power, and M for *mantissa*, the digits.

Let us print what these formats can do.

```python
import torch

for name, kind in (("E4M3", torch.float8_e4m3fn), ("E5M2", torch.float8_e5m2)):
    values = torch.arange(256, dtype=torch.uint8).view(kind).float()  # all the 256 bytes
    values = values[values.isfinite()].unique()
    between = values[(values >= 1) & (values < 2)].tolist()
    print(f"{name}: {len(values)} numbers, the largest {values.max():,.0f}, the smallest above zero {values[values > 0].min():.2g}")
    print("   from 1 to 2:", between)
    print("   3.14159 becomes", torch.tensor(3.14159).to(kind).item(), "and 100 becomes", torch.tensor(100.0).to(kind).item())
```

<pre class="gl-out" markdown="0"><code>E4M3: 253 numbers, the largest 448, the smallest above zero 0.002
   from 1 to 2: [1.0, 1.125, 1.25, 1.375, 1.5, 1.625, 1.75, 1.875]
   3.14159 becomes 3.25 and 100 becomes 96.0
E5M2: 247 numbers, the largest 57,344, the smallest above zero 1.5e-05
   from 1 to 2: [1.0, 1.25, 1.5, 1.75]
   3.14159 becomes 3.0 and 100 becomes 96.0</code></pre>

E4M3 has 253 different numbers, and from 1 up to 2 there are eight of them. There are fewer than 256 because zero is written twice, with a plus and with a minus, and some combinations stand for “not a number” and, in E5M2, for infinity. The number 3.14159 becomes 3.25, and 100 becomes 96. In E5M2 there are only four numbers between 1 and 2, and 3.14159 turns into 3.

| | E4M3 | E5M2 |
|---|---|---|
| Better at | precision | range |
| Largest number | 448 | 57,344 |
| Used for | weights and the numbers inside the network | gradients, the numbers that say how to correct the weights in training |

## Why it works at all

Rounding 100 to 96 looks like a terrible mistake. But a network adds up thousands of such numbers. Some are rounded up, others down, and most of the errors cancel out.

The range is a more serious matter. If all the numbers in a table are around 0.0001, in E4M3 they turn into zeros. So before writing them down, the table is multiplied by a suitable number, a scale, and then the result is divided by it. The scale is one for a whole table or for each of its rows.

In 2022 engineers from NVIDIA, Arm and Intel showed that networks for pictures and for texts can be trained in FP8 with the same quality as in 16 bits. The largest of them had 175 billion weights.

## Where it is used

NVIDIA’s graphics cards can calculate in FP8 directly, starting with the H100. One such number takes half the memory of a 16-bit one, and moving it takes half the time.

The best-known example is DeepSeek-V3, a model of 2024 with 671 billion weights. It was trained in FP8, and its weights were published in the same format. The most sensitive calculations were left in 16 and 32 bits.

## FP8 and INT8

INT8 is also a byte, but it holds whole numbers from −128 to 127. The steps between them are equal. In FP8 the steps are small near zero and large far from it.

In the weights of a network there are many small numbers and a few large ones. If one scale serves a whole table, FP8 handles this better, because it keeps the small ones apart. On five tables of weights of GPT-2 its average error was 2.2%, and that of INT8 from 3 to 12%. If every row has its own scale, INT8 is more exact, from 1.1 to 1.4%. It is also simpler and works on almost any processor, so it is often chosen for phones and for [quantization](/glossary/quantization/) of ready models.

When a byte is too much, people go down to four bits. How this is done is told on the page about [NVFP4](/glossary/nvfp4/).
