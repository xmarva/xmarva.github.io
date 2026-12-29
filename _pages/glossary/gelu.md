---
layout: term
permalink: /glossary/gelu/
term: gelu
title: "GELU"
aka: "Gaussian error linear unit"
seo_title: "GELU, the smooth activation function of BERT and GPT-2"
seo_description: "How GELU works, how it differs from ReLU, why it has three versions, and what happens to GPT-2 if its curve is replaced with a similar one. With code."
answer: "GELU is an activation function, a curve through which a neural network passes every number between two layers. Without such a curve two layers in a row could do no more than one. Large positive numbers go through GELU almost unchanged, large negative ones become almost zero, and near zero the curve bends smoothly. The language models BERT and GPT-2 use it, and so do many models that work with images and sound."
draw:
  label: "Four numbers after ReLU and after GELU. Minus 3 becomes 0 and minus 0.004, minus 1 becomes 0 and minus 0.16, 1 becomes 1 and 0.84, 3 becomes 3 and 2.996."
  cells:
    - { name: "before", cells: ["-−3", "-−1", "-1", "-3"] }
    - { name: "ReLU", cells: ["-0", "-0", "+1", "+3"] }
    - { name: "GELU", cells: ["-−0.004", "+−0.16", "+0.84", "+2.996"] }
  note: "Four numbers before the curve, after ReLU and after GELU. ReLU, the simpler function, makes every negative number zero. GELU turned −1 into −0.16, so a part of it got through. Filled cells show where a noticeable part of the number got through."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "Where GELU stands in BERT"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "GPT-2 written from scratch, with its GELU"
sources:
  - "Hendrycks, D., & Gimpel, K. (2016). [Gaussian error linear units (GELUs)](https://arxiv.org/abs/1606.08415). arXiv."
  - "PyTorch. [GELU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GELU.html). Documentation."
  - "OpenCLIP. [Notes on QuickGELU](https://github.com/mlfoundations/open_clip). GitHub."
near: [relu, activation-functions, swiglu, bert]
og_image: https://modelsofmind.com/assets/img/glossary/card-gelu.png
og_image_alt: "GELU, the smooth activation function of BERT and GPT-2"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## The formula

$$\text{GELU}(x) = x \cdot \Phi(x)$$

The number $$x$$ is multiplied by a share from zero to one, $$\Phi(x)$$. To see what this share is, imagine that we draw random numbers from the standard normal distribution. This is the bell curve with mean 0 and standard deviation 1. Most of the numbers lie near zero, and the further from zero, the rarer they are. $$\Phi(x)$$ is the share of random numbers that are smaller than $$x$$.

Almost all of them are smaller than 3, so 3 is multiplied by 0.999, which gives 2.996. Almost none are smaller than −3, so −3 is multiplied by 0.00135, and only −0.004 is left.

```python
import math
import torch
import torch.nn.functional as F

x = torch.tensor([-3., -2., -1., -0.5, 0., 0.5, 1., 2., 3.])
# the share of random numbers that are smaller than x
below = (1 + torch.erf(x / math.sqrt(2))) / 2
show = lambda v: [round(n, 3) for n in v.tolist()]
print("share", show(below))
print("GELU ", show(x * below))
print("tanh ", show(F.gelu(x, approximate="tanh")))
assert torch.allclose(x * below, F.gelu(x), atol=1e-6)
```

<pre class="gl-out" markdown="0"><code>share [0.001, 0.023, 0.159, 0.309, 0.5, 0.691, 0.841, 0.977, 0.999]
GELU  [-0.004, -0.046, -0.159, -0.154, 0.0, 0.346, 0.841, 1.954, 2.996]
tanh  [-0.004, -0.045, -0.159, -0.154, 0.0, 0.346, 0.841, 1.955, 2.996]</code></pre>

The first line is the share for each of the nine numbers, rounded to three digits. The second is GELU itself. The third comes from an approximate formula, more about it below.

## Where the idea came from

Dan Hendrycks and Kevin Gimpel proposed GELU in 2016. They started from [dropout](/blog/2026/transformers-from-scratch-02-transformer/#9-the-rest-of-a-layer), a method in which some of the numbers inside a network are replaced with zeros at random during training.

They proposed to decide at random whether to keep a number or replace it with zero, and to keep it with probability $$\Phi(x)$$. The number 1 is then kept in 84% of cases and becomes zero in the rest, which gives 0.84 on average. This average is GELU.

## How it differs from ReLU

[ReLU](/glossary/relu/) makes every negative number zero, and its graph has a sharp corner at zero. The graph of GELU is smooth, and small negative numbers partly get through. The lowest point of the curve is about −0.17, near $$x = -0.75$$.

This helps in training. A network learns by small corrections of its weights, the numbers it multiplies by, and a correction passes only where the curve has a slope. Below zero ReLU is flat, and nothing passes. GELU still has a slope just below zero, and the correction gets through.

## Three versions of one function

GELU has an exact formula, the one above, and BERT was trained with it. There are also two approximate ones, which used to be quicker to compute.

The first contains the hyperbolic tangent $$\tanh$$, a smooth curve that turns any number into one between −1 and 1. GPT-2 was trained with this version.

$$\begin{aligned} y &= x + 0.044715\,x^3 \\ \text{GELU}(x) &\approx \frac{x}{2}\,\big(1 + \tanh(y\sqrt{2/\pi})\big) \end{aligned}$$

The second is called QuickGELU. Its formula is $$x \cdot \sigma(1.702x)$$, where $$\sigma$$ is the sigmoid, a smooth curve that turns any number into one between 0 and 1.

In PyTorch the exact version is `nn.GELU()`, and the one with the tangent is `nn.GELU(approximate="tanh")`.

When you run a trained model, take the version it was trained with. For example, CLIP, OpenAI’s model that matches pictures with captions, was trained with QuickGELU. The authors of OpenCLIP, its open version, warn that such a model is less accurate with the ordinary GELU.

## Can it be replaced in a trained model?

Let us replace the curve in GPT-2 and leave everything else as it is. We try the exact GELU, [ReLU](/glossary/relu/) and SiLU, another smooth curve, $$x \cdot \sigma(x)$$. The model reads a long text and guesses each next token, and the error shows how badly it does so. The smaller the error, the better.

```python
import torch
import torch.nn.functional as F
from pydoc_data.topics import topics  # Python's own help, a long text
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

class Curve(nn.Module):
    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, x):
        return self.function(x)

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
text = "\n".join(topics.values())[:20_000]
ids = tokenizer(text, return_tensors="pt").input_ids[:, :2048].view(2, 1024)

curves = {"GELU, tanh formula": lambda x: F.gelu(x, approximate="tanh"),
          "GELU, exact": F.gelu, "SiLU": F.silu, "ReLU": F.relu}
for name, function in curves.items():
    for layer in gpt2.transformer.h:
        layer.mlp.act = Curve(function)
    with torch.no_grad():
        print(f"{name:20} error {gpt2(ids, labels=ids).loss:.3f}")
```

<pre class="gl-out" markdown="0"><code>GELU, tanh formula   error 3.045
GELU, exact          error 3.045
SiLU                 error 5.772
ReLU                 error 7.262</code></pre>

Between the two versions of GELU there is no difference here. With SiLU the error almost doubles, although this curve is similar to GELU. It is just as smooth and only goes lower, down to −0.28. With ReLU the error is even larger.

SiLU is still a good function. The language model Llama was trained with SiLU from the start, and Llama works well. The weights of a model are fitted to one particular curve, and with another they would have to be trained further.
