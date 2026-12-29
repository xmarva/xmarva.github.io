---
layout: term
permalink: /glossary/swiglu/
term: swiglu
title: "SwiGLU"
aka: "Swish-gated linear unit, GLU"
seo_title: "SwiGLU, the feed-forward network of Llama and Qwen"
seo_description: "How SwiGLU differs from an ordinary feed-forward network, what its gate does, why its lists in Llama 2 are 11,008 numbers long, and code in PyTorch."
answer: "SwiGLU is a way to build the feed-forward network, the part of a language model that processes tokens (words or pieces of words) one at a time. The list of numbers that describes a token is multiplied by two tables of learned numbers, called weights. The first result goes through a smooth curve and is called a gate. It is multiplied by the second result. Where the gate is close to zero, almost nothing goes further. The models Llama, Qwen, Mistral and DeepSeek are built this way."
draw:
  label: "Four numbers inside SwiGLU. The gate is 2, 0, 1, 0, the content is 3, 5, minus 4, 6, and their product is 6, 0, minus 4, 0."
  cells:
    - { name: "gate", cells: ["+2", "-0", "+1", "-0"] }
    - { name: "content", cells: ["-3", "-5", "-−4", "-6"] }
    - { name: "product", cells: ["+6", "-0", "+−4", "-0"] }
  note: "Four numbers inside SwiGLU, made round for the example. The gate is multiplied by the content, number by number. Where the gate is zero, nothing goes further, and where it is above one, the number becomes larger."
lessons:
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "What SwiGLU gave the translation model of the course"
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "Qwen3 written in PyTorch, with SwiGLU in every layer"
sources:
  - "Shazeer, N. (2020). [GLU variants improve transformer](https://arxiv.org/abs/2002.05202). arXiv."
  - "Dauphin, Y. N., Fan, A., Auli, M., & Grangier, D. (2017). [Language modeling with gated convolutional networks](https://arxiv.org/abs/1612.08083). ICML."
  - "Narang, S., Chung, H. W., Tay, Y., et al. (2021). [Do transformer modifications transfer across implementations and applications?](https://arxiv.org/abs/2102.11972). EMNLP."
  - "Touvron, H., Lavril, T., Izacard, G., et al. (2023). [LLaMA: open and efficient foundation language models](https://arxiv.org/abs/2302.13971). arXiv."
near: [feed-forward, gelu, activation-functions, rmsnorm]
og_image: https://modelsofmind.com/assets/img/glossary/card-swiglu.png
og_image_alt: "SwiGLU, the feed-forward network of Llama and Qwen"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## The formula

The [feed-forward network](/glossary/feed-forward/) of the first transformer, in 2017, has two tables of weights. The first makes a longer list out of the vector of a token, the list of numbers that describes it. Then negative numbers are replaced with zeros, and the second table brings back the old length. SwiGLU has three tables.

$$\text{SwiGLU}(x) = \big(\text{SiLU}(x W_{\mathrm{gate}}) \odot x W_{\mathrm{up}}\big)\, W_{\mathrm{down}}$$

Here $$x$$ is the vector of the token. The tables $$W_{\mathrm{gate}}$$ and $$W_{\mathrm{up}}$$ make two long lists out of it. The sign $$\odot$$ means that the lists are multiplied number by number. The table $$W_{\mathrm{down}}$$ makes the result short again.

SiLU is a smooth curve. Large positive numbers pass through it almost unchanged, large negative ones become almost zero. Another name for it is Swish, and GLU stands for *gated linear unit*. That is how the name SwiGLU came about.

## Why the lists in Llama 2 are 11,008 numbers long

In an ordinary feed-forward network the inner list is four times longer than the vector of the token. For a vector of 4,096 numbers, as in Llama 2 7B, that is 16,384. Llama 2 itself has 11,008. Let us count how many weights each version needs.

```python
import torch
import torch.nn.functional as F
from torch import nn

class SwiGLU(nn.Module):
    def __init__(self, width, inner):
        super().__init__()
        self.gate = nn.Linear(width, inner, bias=False)
        self.up = nn.Linear(width, inner, bias=False)
        self.down = nn.Linear(inner, width, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

def count(net):
    return sum(p.numel() for p in net.parameters())

ordinary = nn.Sequential(nn.Linear(4096, 16384, bias=False), nn.ReLU(),
                         nn.Linear(16384, 4096, bias=False))
print(f"two matrices, 16,384 inside {count(ordinary):,}")
print(f"SwiGLU, 16,384 inside       {count(SwiGLU(4096, 16384)):,}")
print(f"SwiGLU, 11,008 inside       {count(SwiGLU(4096, 11008)):,}")
```

<pre class="gl-out" markdown="0"><code>two matrices, 16,384 inside 134,217,728
SwiGLU, 16,384 inside       201,326,592
SwiGLU, 11,008 inside       135,266,304</code></pre>

The first line is the ordinary network with two tables (*two matrices*), the other two are SwiGLU.

A third table with the same width would make the network half as large again. So the long lists are cut to about two thirds. Two thirds of 16,384 is 10,923, and Llama 2 rounds this up to 11,008, the nearest number divisible by 256. Processors work faster with such numbers. The number of weights is then almost the same as in the ordinary network.

## What the multiplication adds

A network with [ReLU](/glossary/relu/) multiplies the input numbers only by its weights, adds them up and replaces negative ones with zeros. SwiGLU can also multiply one input number by another. Let us check this on a small task, in which a network has to learn to multiply two numbers between −1 and 1.

```python
import torch
import torch.nn.functional as F
from torch import nn

class SwiGLU(nn.Module):
    def __init__(self, width, inner, out):
        super().__init__()
        self.gate, self.up = nn.Linear(width, inner), nn.Linear(width, inner)
        self.down = nn.Linear(inner, out)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

def train(net):
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(3000):
        x = torch.rand(256, 2) * 2 - 1  # pairs of numbers from -1 to 1
        loss = ((net(x)[:, 0] - x[:, 0] * x[:, 1]) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    x = torch.rand(10_000, 2) * 2 - 1
    miss = (net(x)[:, 0] - x[:, 0] * x[:, 1]).abs().mean().item()
    weights = sum(p.numel() for p in net.parameters())
    return f"{weights} weights, off by {miss:.4f}"

for seed in (0, 1, 2):
    torch.manual_seed(seed)
    relu = nn.Sequential(nn.Linear(2, 12), nn.ReLU(), nn.Linear(12, 1))
    print("ReLU  ", train(relu))
    print("SwiGLU", train(SwiGLU(2, 7, 1)))
```

<pre class="gl-out" markdown="0"><code>ReLU   49 weights, off by 0.0249
SwiGLU 50 weights, off by 0.0007
ReLU   49 weights, off by 0.0234
SwiGLU 50 weights, off by 0.0007
ReLU   49 weights, off by 0.0220
SwiGLU 50 weights, off by 0.0019</code></pre>

Both networks have about 50 weights, and each was trained three times. The last number shows how far the answer is from the correct one on average. SwiGLU is more than ten times closer in every run.

We chose a task that suits SwiGLU. It shows what such a network does easily. Whether language models get better for the same reason is still an open question.

## Does it help language models?

In 2020 Noam Shazeer compared several versions of the feed-forward network in a language model. Those with a gate did better than the ones without. The paper says that it has no explanation and jokingly attributes the success to “divine benevolence”.

A year later Sharan Narang and colleagues tested dozens of changes to the transformer under equal conditions. Most made no difference. SwiGLU was among the few that helped. On SuperGLUE, a set of tasks on understanding text, the score rose from 71.66 to 76.00.

## Where it is used

| Model | Numbers in a vector | Inside SwiGLU |
|---|---|---|
| Llama 2 7B | 4,096 | 11,008 |
| Llama 3.1 8B | 4,096 | 14,336 |
| Mistral 7B | 4,096 | 14,336 |
| Qwen3 0.6B | 1,024 | 3,072 |
| DeepSeek-V3, first three layers | 7,168 | 18,432 |

Two thirds is not a strict rule. Llama 3.1 and Mistral take a longer list, 14,336 numbers, and their networks have more weights. After its third layer DeepSeek-V3 has a [mixture of experts](/blog/2026/mixture-of-experts/), many small SwiGLU networks, of which a few are chosen for each token.

The same network with [GELU](/glossary/gelu/) in place of SiLU is called GEGLU. ModernBERT, a newer version of the BERT model, uses it.
