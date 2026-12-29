---
layout: term
permalink: /glossary/number-formats/
term: number-formats
title: Number formats
aka: FP32, BF16, FP16, FP8, NVFP4
seo_title: BF16 vs FP16 vs FP8, number formats in neural networks
seo_description: "What a number in the memory of a GPU is made of and what BF16, FP16, FP8 and NVFP4 lose. Bits you can switch, a table and code in PyTorch."
answer: A number is stored in memory in three parts, a sign, an exponent and a mantissa. The mantissa holds the digits of the number and gives it precision. The exponent is a power of two, and it decides how large and how small a number can be. There are few bits, and the formats differ in how they share them between the parts.
play:
  values:
    - { name: π, value: "3.14159265" }
    - { name: "0.1", value: "0.1" }
    - { name: "0.00001", value: "0.00001" }
    - { name: "70,000", value: "70000" }
  sign: sign
  exponent: exponent
  mantissa: mantissa
  kept: What was kept
  error: Error
  most: Largest number
  none: almost none
  much: didn’t fit
  note: Click a bit to switch it. FP8 is shown in the version E4M3, with four bits of exponent and three of mantissa. FP4 is the four-bit number from which the format NVFP4 is built. Apart from the sign it has only eight values, from zero to six, so a group of such numbers is multiplied by a common number, the scale.
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Training with 16-bit numbers, and why small gradients would turn into zero in FP16"
  - url: /blog/2025/inference-optimization/
    why: "Why the speed of generation depends on how many bytes each weight takes"
sources:
  - "Micikevicius, P., Stosic, D., Burgess, N., et al. (2022). [FP8 formats for deep learning](https://arxiv.org/abs/2209.05433). arXiv."
  - "NVIDIA (2025). [Pretraining large language models with NVFP4](https://arxiv.org/abs/2509.25149). arXiv."
  - "NVIDIA (2025). [Introducing NVFP4 for efficient and accurate low-precision inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)."
  - "DeepSeek-AI (2024). [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437). arXiv."
near: [quantization, mixed-precision, gguf, memory-wall]
og_image: https://modelsofmind.com/assets/img/glossary/card-number-formats.png
og_image_alt: BF16 vs FP16 vs FP8, number formats in neural networks
last_modified_at: 2026-12-29
---

{% include glossary/number-formats.liquid %}

## What each format loses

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

The square brackets show what became of the numbers π, 0.00001, 70,000 and 0.1. The word max stands before the largest number of the format, and smallest normal before the smallest one it still keeps with full precision. The entry inf means that the number didn’t fit. The version e4m3 has no infinity, so 70,000 turned into its largest number, 448.

| Format | Exponent, bits | Mantissa, bits | What for |
|---|---|---|---|
| FP32 | 8 | 23 | exact results to compare the others with, and long sums, in which small errors pile up |
| BF16 | 8 | 7 | training and running |
| FP16 | 5 | 10 | running models, including those that make images |
| FP8 | 4 | 3 | training and running large models |
| FP4 | 2 | 1 | running, inside NVFP4 |

## BF16 {#bf16}

BF16 is FP32 with two thirds of the mantissa cut off. The exponent stayed the same, so large numbers still fit into BF16. The precision fell, and π became 3.140625. FP16 is more precise, but 70,000 no longer fits into it and turns into infinity, and small [gradients](/glossary/gradient-descent/) turn into zero. BF16 was made at Google Brain, which is where the B comes from.

## FP8 {#fp8}

FP8 comes in two versions. E4M3 has four bits of exponent and three of mantissa. It is more precise, and it holds weights and activations, the numbers that layers pass on to one another. E5M2 has five bits of exponent and two of mantissa. Larger numbers fit into it, and it is left for the gradients.

Both have a narrow range, so numbers are first multiplied by a scale to fit into it. DeepSeek-V3 was trained in FP8.

## NVFP4 {#nvfp4}

Four bits on their own remember almost nothing. So every sixteen numbers get a common factor, a scale written in FP8. The whole matrix has one more scale. The eight bits of a scale are shared by sixteen numbers, and it comes to 4.5 bits per number. NVIDIA’s GPUs have been able to compute in NVFP4 since the Blackwell generation, and in 2025 NVIDIA trained a model with 12 billion parameters in NVFP4.
