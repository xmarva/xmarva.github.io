---
layout: term
permalink: /glossary/nvfp4/
term: nvfp4
title: "NVFP4"
aka: "NVIDIA’s version of FP4, 4-bit floating point"
seo_title: "NVFP4, how four bits per number can be enough"
seo_description: "NVFP4 is NVIDIA’s 4-bit number format for AI. Only eight sizes of number and a common scale for every sixteen, with a check on GPT-2 weights in Python."
answer: "NVFP4 is a format of numbers from NVIDIA that spends only four bits on each. With so few bits one can write just eight sizes of number, 0, 0.5, 1, 1.5, 2, 3, 4 and 6, with a plus or a minus. So the numbers are taken in groups of sixteen, and every group gets a common factor, a scale. A model in this format takes about 3.5 times less memory than in 16 bits, and new graphics cards calculate with it faster."
draw:
  label: "Error of rounding to four bits for a table of GPT-2 weights. One scale for the whole table 76%, for a row 15.9%, for 16 numbers 8.9%."
  rows:
    - { name: "whole table", width: 100, text: "76%", rest: true }
    - { name: "one row", width: 21, text: "15.9%", rest: true }
    - { name: "16 numbers", width: 12, text: "8.9%" }
  note: "How far weights of the language model GPT-2 are from the original ones on average after rounding to four bits. The scale was common to the whole table, to a row of it or to every sixteen numbers, as in NVFP4."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Why a model answers faster when each number takes fewer bytes"
sources:
  - "NVIDIA. (2025). [Pretraining large language models with NVFP4](https://arxiv.org/abs/2509.25149). arXiv."
near: [number-formats, fp8, quantization, awq]
og_image: https://modelsofmind.com/assets/img/glossary/card-nvfp4.png
og_image_alt: "NVFP4, how four bits per number can be enough"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Eight sizes of number

One of the four bits is the sign. The other three give eight combinations, and in NVFP4 they stand for 0, 0.5, 1, 1.5, 2, 3, 4 and 6. Near zero these numbers stand closer together, and far from it they are more sparse.

Any other number has to be replaced by the nearest of these. For the weights of a network, the numbers it learned in training, this is too rough on its own, because weights are often around 0.1. All of them would turn into zeros.

So a group of numbers is first stretched, so that the largest becomes 6. Then the numbers are rounded, and the scale is stored next to them, the number by which they will be multiplied to bring them back to their size.

## One scale or many

One large number spoils this for its neighbours. Let us take eight numbers, seven of which are small and one is 0.60. First they share one scale, then every four of them have their own. After that we check the same thing on real weights of GPT-2, a small language model from 2019.

```python
import torch
from transformers import AutoModelForCausalLM

levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])  # all that three bits can say, the fourth is the sign

def nearest(x):
    return levels[(x.abs()[..., None] - levels).abs().argmin(-1)] * x.sign()

def fp4(weights, block):  # each block is stretched so that its largest number becomes 6
    parts = weights.reshape(-1, block)
    scale = parts.abs().amax(1, keepdim=True) / 6
    return (nearest(parts / scale) * scale).reshape(weights.shape)

numbers = torch.tensor([0.01, -0.02, 0.05, 0.12, -0.03, 0.08, 0.60, -0.04])
print("numbers      ", [round(x, 3) for x in numbers.tolist()])
print("one scale    ", [round(x, 3) for x in fp4(numbers, 8).tolist()])
print("two scales   ", [round(x, 3) for x in fp4(numbers, 4).tolist()])

gpt2 = AutoModelForCausalLM.from_pretrained("gpt2")
weights = gpt2.transformer.h[0].mlp.c_fc.weight.detach()   # 768 x 3072 weights of GPT-2
for block in (weights.numel(), 3072, 128, 16):
    error = (fp4(weights, block) - weights).abs().mean() / weights.abs().mean()
    print(f"one scale for {block:9,} numbers   error {error:.1%}   bits per number {4 + 8 / block:.2f}")
```

<pre class="gl-out" markdown="0"><code>numbers       [0.01, -0.02, 0.05, 0.12, -0.03, 0.08, 0.6, -0.04]
one scale     [0.0, -0.0, 0.05, 0.1, -0.05, 0.1, 0.6, -0.05]
two scales    [0.01, -0.02, 0.04, 0.12, -0.05, 0.1, 0.6, -0.05]
one scale for 2,359,296 numbers   error 76.1%   bits per number 4.00
one scale for     3,072 numbers   error 15.9%   bits per number 4.00
one scale for       128 numbers   error 11.9%   bits per number 4.06
one scale for        16 numbers   error 8.9%   bits per number 4.50</code></pre>

With one scale the first two numbers, 0.01 and −0.02, turned into zeros (*-0.0* is also zero), and −0.03 became −0.05. With two scales the first four numbers no longer depend on 0.60, and they were kept almost exactly, only 0.05 turned into 0.04.

On the weights of GPT-2 the difference is larger still. If one scale is taken for the whole table of 2.4 million numbers, the error is 76%, because a few very large weights turn 84% of the others into zeros. With a scale for every sixteen numbers it is 8.9%.

The scales take up space too. Each is written in eight bits, in the format [FP8](/glossary/fp8/), and is shared by sixteen numbers. So it comes to 4.5 bits per number. Our program didn’t round the scales, and with FP8 the error is 9.3%.

## What it gives

A model with 8 billion weights takes 16 GB in 16 bits and about 4.5 GB in NVFP4. The weights are read from memory faster, and for language models this is what usually sets the speed of an answer.

NVIDIA’s graphics cards have been able to multiply such numbers directly since the Blackwell generation, released in 2024–2025. On older ones they have to be turned into 16-bit numbers first, so memory is saved there, but calculation isn’t faster.

## Training in four bits

It is easier to compress a finished model than to train one in this format. In training a weight is changed by tiny amounts, and four bits don’t notice them.

In 2025 NVIDIA described how it got round this. The main copy of the weights was kept in a precise format, and the multiplications in most of the layers were done in NVFP4, while about a sixth of the layers stayed in 16 bits. The gradients, the numbers that say how to correct the weights, were rounded at random. A number between two steps goes up or down, more often to the nearer one, so that on average there is no error. A model with 12 billion weights trained in this way on 10 trillion tokens, that is, words and pieces of words, was about as accurate as one trained in FP8.

## How it differs from other four-bit formats

| | What is stored | Numbers per scale |
|---|---|---|
| INT4 | whole numbers from −8 to 7, equal steps | usually 32–128 |
| MXFP4 | the same eight sizes as in NVFP4 | 32, the scale is a power of two |
| NVFP4 | 0, 0.5, 1, 1.5, 2, 3, 4, 6 | 16, the scale is in FP8 |

MXFP4 is an open standard of several companies. Its scale is rougher and its groups are twice as large, so it loses a little more. What is common to all these formats is described on the page about [quantization](/glossary/quantization/).
