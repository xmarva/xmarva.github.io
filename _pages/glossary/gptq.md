---
layout: term
permalink: /glossary/gptq/
term: gptq
title: "GPTQ"
aka: "A method of post-training quantization (PTQ)"
seo_title: "GPTQ, rounding weights so that the errors cancel out"
seo_description: "GPTQ compresses the weights of a finished model to 3–4 bits. It rounds them in turn and corrects the rest to make up for the error. An example in Python."
answer: "GPTQ is a method of compressing a finished language model by storing its weights in three or four bits. The weights are the numbers the model learned, and rounding them brings in errors. GPTQ rounds them in turn, and after each one it slightly changes those that aren’t rounded yet, so that they make up for the error. Some weights end up further from the original than with ordinary rounding, but the answers of the model are closer to what they were."
draw:
  label: "How far the output of a layer is from the exact one after rounding. 4 bits, simple rounding 8%, GPTQ 5%. 3 bits, simple 20%, GPTQ 11%."
  rows:
    - { name: "simple, 4 bits", width: 40, text: "8%", rest: true }
    - { name: "GPTQ, 4 bits", width: 25, text: "5%" }
    - { name: "simple, 3 bits", width: 100, text: "20%", rest: true }
    - { name: "GPTQ, 3 bits", width: 55, text: "11%" }
  note: "How far the numbers given out by one layer, a stage of processing, of the language model GPT-2 are from the exact ones after its weights were rounded in the ordinary way and with GPTQ. The smaller, the better."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Which other ways there are of storing weights in fewer bytes"
sources:
  - "Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2022). [GPTQ: accurate post-training quantization for generative pre-trained transformers](https://arxiv.org/abs/2210.17323). ICLR 2023."
near: [awq, quantization, gguf, nvfp4]
og_image: https://modelsofmind.com/assets/img/glossary/card-gptq.png
og_image_alt: "GPTQ, rounding weights so that the errors cancel out"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## An example with two weights

Suppose a network calculates $$0.4a + 0.4b$$, and we may store only whole numbers. Both weights are nearer to zero than to one, so ordinary rounding makes them zeros. The network will always give 0.

Now suppose that $$a$$ and $$b$$ are nearly equal in all the texts the model reads. Then the exact answer is about $$0.8a$$. GPTQ rounds the first weight to 0 and sees that 0.4 of the sum is lost. It adds this to the second weight, which becomes 0.8, and rounds it to 1. The exact answer is $$0.8a$$, and the network now gives $$b$$. This is much closer to it than zero.

The second weight changed from 0.4 to 1, further than with ordinary rounding. But a network needs sums, and the sum got better.

## What it has to know

To correct the neighbours, one has to know which inputs, the numbers like $$a$$ and $$b$$ that come into a layer, grow and fall together. For this about a hundred ordinary texts are passed through the model, and for each pair of inputs it is recorded how strongly they are connected. No training is needed, and no right answers have to be prepared.

The correction for all the remaining weights is then found by a formula. The model is compressed layer by layer, that is, one stage of processing after another.

## A check on a layer of GPT-2

Let us take one layer of GPT-2, a small language model from 2019. It has 768 inputs and 3,072 outputs. We round its weights in two ways and compare the outputs on a text that GPTQ hasn’t seen.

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

The column *weights off by* shows how far the weights are from the original ones, and *output off by* shows the same for the output of the layer. After GPTQ the weights are further off, 18% as against 14%. But the output is closer, 5% as against 8%. With three bits the gain is larger, 11% in place of 20%.

## What it gives

Elias Frantar and colleagues published the method in 2022. They compressed models with 175 billion weights to 3–4 bits in about four hours on one graphics card, and the quality hardly fell. In three bits such a model fitted for the first time on a single card with 80 GB of memory.

Ready models with GPTQ in the name are easy to find on Hugging Face, a site where models are shared. They are started on a graphics card with [vLLM](/glossary/vllm/), a program for servers, or Transformers, a Python library. For an ordinary computer without one, [GGUF](/glossary/gguf/) files suit better.

There is a weak point. The correction depends on the texts that were passed through the model. If they were only in English and your questions are in Finnish, the errors may be larger. In this case look for a version compressed on more varied texts, or use [AWQ](/glossary/awq/), which depends on them less.
