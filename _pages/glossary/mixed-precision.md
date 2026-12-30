---
layout: term
permalink: /glossary/mixed-precision/
term: mixed-precision
title: "Mixed precision"
aka: "Mixed-precision training, half precision, AMP"
seo_title: "Mixed precision, training a network in 16 bits"
seo_description: "Mixed precision stores most numbers of a neural network in 16 bits and the delicate ones in 32. Why pure 16-bit training stops learning, with PyTorch code."
answer: "Mixed precision is a way of training neural networks in which most calculations are done with short numbers of 16 bits, and those where accuracy matters with long numbers of 32 bits. Short numbers take half the memory, and graphics processors multiply them much faster. But some corrections during training are so small that adding them to a short number changes nothing. So the weights, the numbers the network learns, are kept in 32 bits."
draw:
  label: "Which numbers have 32 bits in training with mixed precision and which have 16. Weights, error and gradients have 32. Results of multiplication and scores have 16."
  rows:
    - { name: "weights", width: 100, text: "32 bits" }
    - { name: "multiplication", width: 50, text: "16 bits", rest: true }
    - { name: "scores", width: 50, text: "16 bits", rest: true }
    - { name: "error", width: 100, text: "32 bits" }
    - { name: "gradient", width: 100, text: "32 bits" }
  note: "How many bits the numbers take in one training step of a small network. Multiplications, which take most of the time, are done in 16 bits. The weights and their corrections, called the gradient, have 32."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Half precision in the training of a translator, with a chart of its gradients"
  - url: /blog/2025/inference-optimization/
    why: "The kinds of short numbers and how much memory they save"
sources:
  - "Micikevicius, P., Narang, S., Alben, J., et al. (2017). [Mixed precision training](https://arxiv.org/abs/1710.03740). ICLR 2018."
  - "Kalamkar, D., Mudigere, D., Mellempudi, N., et al. (2019). [A study of BFLOAT16 for deep learning training](https://arxiv.org/abs/1905.12322). arXiv."
near: [number-formats, backpropagation, adam, learning-rate]
og_image: https://modelsofmind.com/assets/img/glossary/card-mixed-precision.png
og_image_alt: "Mixed precision, training a network in 16 bits"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What a short number loses

A computer stores a fraction in a certain number of bits, that is, zeros and ones. In neural networks the usual size is 32 bits, and this format is called float32. There are two short formats of 16 bits. The first, float16, is more accurate but can’t store very large and very small numbers. The second, bfloat16, stores almost the same range as float32 but keeps only two or three significant digits. More about them is on the page about [number formats](/glossary/number-formats/).

Let us see what happens to training if everything is 16-bit.

```python
import torch

update = 0.0001
for name in ("float32", "float16", "bfloat16"):
    kind = getattr(torch, name)
    weight = torch.tensor(1.0, dtype=kind)
    for step in range(1000):
        weight += update                     # a thousand small steps
    tiny = torch.tensor(1e-8, dtype=kind)    # a small gradient
    large = torch.tensor(70_000, dtype=kind)
    print(f"{name:8} 1 + 1000 steps = {weight.item():.4f}   1e-8 is {tiny.item():.0e}",
          f"  70,000 is {large.item():,.0f}")
```

<pre class="gl-out" markdown="0"><code>float32  1 + 1000 steps = 1.1000   1e-8 is 1e-08   70,000 is 70,000
float16  1 + 1000 steps = 1.0000   1e-8 is 0e+00   70,000 is inf
bfloat16 1 + 1000 steps = 1.0000   1e-8 is 1e-08   70,000 is 70,144</code></pre>

The first column is a weight that starts from 1 and grows by 0.0001 a thousand times. In float32 it becomes 1.1. In both short formats it is still 1, because the neighbouring numbers they can store are too far apart, and 1.0001 is rounded back to 1 every time. Weights of this size would never move, though their corrections are right.

The second column is a small gradient, that is, a number that shows how to correct a weight. It is 0.00000001, which Python writes as `1e-08`. In float16 it turns into zero, `0e+00`. The third is the number 70,000, which is too large for float16 and becomes infinity (`inf`), and bfloat16 stores it as 70,144.

## What is kept in 32 bits

So the calculation is divided. Multiplications by the large tables of weights take most of the time, and a small error does no harm there, so they are done in 16 bits. The weights are kept in 32 bits, and the corrections are added to them in 32 bits too.

In PyTorch this is done by `autocast`, which chooses the format for each operation itself.

```python
import torch
from torch import nn

torch.manual_seed(0)
net = nn.Sequential(nn.Linear(512, 512), nn.LayerNorm(512), nn.Linear(512, 10))
x, y = torch.randn(8, 512), torch.randint(0, 10, (8,))

with torch.autocast("cpu", dtype=torch.bfloat16):
    inner = net[0](x)           # multiplication by a table
    normal = net[1](inner)      # LayerNorm
    scores = net[2](normal)
    loss = nn.functional.cross_entropy(scores, y)
loss.backward()

for name, value in (("weights", net[0].weight), ("after multiplication", inner),
                    ("scores", scores), ("error", loss), ("gradient", net[0].weight.grad)):
    print(f"{name:21} {value.dtype}")
```

<pre class="gl-out" markdown="0"><code>weights               torch.float32
after multiplication  torch.bfloat16
scores                torch.bfloat16
error                 torch.float32
gradient              torch.float32</code></pre>

The program prints the format of the numbers at each stage of one training step. The weights are in float32. The multiplication gives results in bfloat16. The scores, the numbers the network gives to each of the ten possible answers, are in bfloat16 too. The error is computed in float32, and the gradient has the format of the weights, float32.

## How to save small gradients

With bfloat16 nothing else is needed. With float16 there is one more danger. The finished gradient is stored in 32 bits, but the numbers on the way to it, from the error back to the weights, are computed in 16, and small ones turn into zero already there. So a trick called loss scaling is used, and *loss* is another name for the error. The error is multiplied by a large number, for example 65,536, and then all the gradients grow as many times, and the small ones no longer turn into zero. Before the weights are changed, the gradients are divided by the same number. In PyTorch this is done by `GradScaler`.

In our [lesson about training a translator](/blog/2026/transformers-from-scratch-03-training/) a gradient of 0.00000001 turned into zero in float16, and after multiplication by 65,536 it was kept.

## What one gains

The method was described in 2017 by Paulius Micikevicius and colleagues from NVIDIA and Baidu. In their experiments networks needed nearly two times less memory, and the results were the same as with 32 bits. The gain in speed depends on the graphics processor. Modern ones have special units for short numbers.

Today large models are usually trained in this way, often with bfloat16. The weights of finished models, which are no longer trained, are often squeezed further, to 8 or 4 bits.
