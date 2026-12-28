---
layout: term
permalink: /glossary/number-formats/
term: number-formats
title: Number formats
aka: FP32, BF16, FP16, FP8, NVFP4
seo_title: BF16 vs FP16 vs FP8, number formats in neural networks
seo_description: "What a number in the memory of a GPU is made of and what BF16, FP16, FP8 and NVFP4 lose. Bits you can switch, a table and code in PyTorch."
answer: A number in memory is a sign, an exponent and a mantissa. The exponent gives it range, the mantissa precision, and there are few bits for both. The formats differ in how they share them.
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
  note: Click a bit to switch it. FP8 is shown as E4M3, and FP4 is the brick of NVFP4. On its own it knows eight magnitudes, from zero to six, and is useless without a common scale.
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Training in half precision, where FP16 would trip over small gradients"
  - url: /blog/2025/inference-optimization/
    why: "Why the speed of generation comes down to bytes per weight"
sources:
  - "Micikevicius, P., Stosic, D., Burgess, N., et al. (2022). [FP8 formats for deep learning](https://arxiv.org/abs/2209.05433). arXiv."
  - "NVIDIA (2025). [Pretraining large language models with NVFP4](https://arxiv.org/abs/2509.25149). arXiv."
  - "NVIDIA (2025). [Introducing NVFP4 for efficient and accurate low-precision inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)."
  - "DeepSeek-AI (2024). [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437). arXiv."
near: [quantization, mixed-precision, gguf, memory-wall]
og_image: https://modelsofmind.com/assets/img/glossary/card-number-formats.png
og_image_alt: BF16 vs FP16 vs FP8, number formats in neural networks
last_modified_at: 2026-12-28
---

{% include glossary/number-formats.liquid %}

## What a bit is worth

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

| Format | Exponent | Mantissa | What for |
|---|---|---|---|
| FP32 | 8 | 23 | the reference, long sums |
| BF16 | 8 | 7 | training and running |
| FP16 | 5 | 10 | running, images |
| FP8 | 4 | 3 | training and running large models |
| FP4 | 2 | 1 | running, inside NVFP4 |

## BF16 {#bf16}

BF16 is FP32 with two thirds of the mantissa cut off. The range stayed the same, so nothing blows up, and π became 3.140625. FP16 is more precise, but 70,000 is already infinity in it, and small gradients turn into zero. BF16 was made at Google Brain, which is where the B comes from.

## FP8 {#fp8}

A byte comes in two versions. E4M3 is more precise and holds weights and activations. E5M2 has more range and is left to the gradients. Numbers have to be multiplied by a scale to fall into the narrow window. DeepSeek-V3 was trained in FP8.

## NVFP4 {#nvfp4}

Four bits on their own remember almost nothing. So every sixteen numbers get a common scale in FP8, and the whole tensor gets one more. It comes to 4.5 bits per number. NVIDIA’s GPUs can compute in it since Blackwell, and in 2025 NVIDIA trained a model with 12 billion parameters in NVFP4.
