---
layout: term
permalink: /glossary/quantization/
term: quantization
title: "Quantization"
aka: "Weight quantization, int8, 4-bit models"
seo_title: "Quantization, how an AI model is made several times lighter"
seo_description: "Quantization stores the weights of a model in 8 or 4 bits in place of 16 or 32. How numbers are rounded, how much quality is lost, measured on GPT-2 in Python."
answer: "Quantization is a way of making a neural network lighter by storing its weights less precisely. Weights are the numbers a network has learned, and there are billions of them. Usually each takes 16 or 32 bits. If 8 or 4 are left, the model takes several times less memory, starts on an ordinary computer and often answers faster. The numbers become rougher, but down to about four bits the answers hardly get worse."
draw:
  label: "Size of GPT-2 with different precision. 32 bits 494 MB, 8 bits 131, 4 bits 89, 3 bits 78 MB."
  rows:
    - { name: "32 bits", width: 100, text: "494 MB", rest: true }
    - { name: "8 bits", width: 27, text: "131 MB" }
    - { name: "4 bits", width: 18, text: "89 MB" }
    - { name: "3 bits", width: 16, text: "78 MB", rest: true }
  note: "How much memory the small language model GPT-2 takes with weights of different precision. The table of words is kept in at least 8 bits everywhere. With 8 and 4 bits the model works almost as before, with 3 its quality falls sharply."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "What is saved by fewer bytes per weight and which methods there are"
  - url: /blog/2026/transformers-from-scratch-08-serving/
    why: "How a translation model was moved to 8 bits and what came of it"
sources:
  - "Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022). [LLM.int8(): 8-bit matrix multiplication for transformers at scale](https://arxiv.org/abs/2208.07339). NeurIPS."
  - "Dettmers, T., & Zettlemoyer, L. (2022). [The case for 4-bit precision: k-bit inference scaling laws](https://arxiv.org/abs/2212.09720). ICML 2023."
near: [gguf, gptq, awq, number-formats]
og_image: https://modelsofmind.com/assets/img/glossary/card-quantization.png
og_image_alt: "Quantization, how an AI model is made several times lighter"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How a number becomes lighter

Take five weights: 0.31, −0.08, 0.52, 0.02 and −0.44. With four bits only sixteen different values can be written down. We take fifteen of them, the whole numbers from −7 to 7.

So the weights are divided by one common number, the scale. We choose it so that the largest weight, 0.52, becomes 7. The scale is 0.52 / 7 = 0.0743. After division the weights are rounded, and we get 4, −1, 7, 0 and −6. The model stores these small numbers and the scale, and when it works it multiplies them back.

$$q = \text{round}\!\left(\frac{w}{s}\right), \qquad w' = q \cdot s$$

Here $$w$$ is the original weight, $$s$$ is the scale, $$q$$ is the small whole number that is stored, and $$w'$$ is the weight that the model gets back. It differs from the original by no more than half the scale.

## What happens to a whole model

Let us round all the weights of GPT-2, a small language model from 2019, and see how it copes. Every 32 weights get their own scale. The table of words, where each word the model knows has its own row, never goes below 8 bits, because it is the most sensitive. If it is rounded to four bits as well, the model stops working.

Quality is measured on a few pages of the manual that comes with Python, by [perplexity](/glossary/perplexity/). It shows between how many equally likely words the model hesitates when it continues a text. The smaller it is, the better.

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

At the top is our example with five weights. *0.31* became *0.3*, and *0.02* turned into zero.

Below are the size of the model and its perplexity. With 8 bits the model is almost four times lighter and works as before, 26.0. With 6 bits it came out as 25.7, but this doesn’t mean that rounding helps. On a short text such small differences are chance. With 4 bits perplexity grew to 29.1, a small loss. With 3 bits it is 141.6. After such simple rounding this small model is no longer usable. Large models and cleverer methods stand three bits better.

## Why groups are needed

One large weight spoils the rounding for all those that share a scale with it. Let us add a sixth weight, 5, to our five. The scale grows from 0.07 to 0.71. Now 0.31, −0.08 and 0.02 turn into zeros, and 0.52 and −0.44 become 0.71 and −0.71.

So weights are divided into small groups, usually from 32 to 128, and each has its own scale. In 2022 Tim Dettmers and Luke Zettlemoyer made more than 35,000 experiments with models of different sizes. Of all the improvements they tried only two helped, small groups and a suitable format of numbers, and four bits turned out to be the best choice when memory is limited.

There are also cleverer methods. [GPTQ](/glossary/gptq/) corrects the weights that aren’t rounded yet to make up for the error. [AWQ](/glossary/awq/) finds the most important weights and rounds them with more care.

## What to choose

| Bits | When |
|---|---|
| 16 | there is enough memory and quality matters most |
| 8 | one needs half the memory with almost no loss |
| 4 | a large model has to fit into a home computer |
| 2–3 | only if there is no other way |

A model with 8 billion weights takes 16 GB in 16 bits and about 4.5 GB in 4 bits, half a gigabyte of which goes to the scales. Such files for home computers are usually in the [GGUF](/glossary/gguf/) format.

A larger model in 4 bits is usually better than a smaller one in 16 bits that takes the same memory. Before choosing, compare their answers to your own questions, because averages hide mistakes in rare languages and in long calculations.
