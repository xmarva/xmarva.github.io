---
layout: term
permalink: /glossary/expert-router/
term: expert-router
title: "Router"
aka: "Expert router, gating network"
seo_title: "Router in a mixture of experts, how it picks the experts"
seo_description: "How the router of a mixture of experts scores the experts, why it tends to favour the same few, and how DeepSeek-V3 keeps the load even. With code."
answer: "A router is a small part of a language model that is built as a mixture of experts. In such a model every layer, that is, every step of processing, contains many networks, the experts, and each token, a word or a piece of a word, is processed by only a few of them. The router decides which ones. It gives every expert a score for this token and chooses the highest scores. It learns to do this together with the rest of the model."
draw:
  label: "The chances of eight experts for one token. Expert 4 has 38% and expert 6 has 28%, these two are chosen. The others have from 2 to 9%."
  rows:
    - { name: "expert 1", width: 8, text: "8%", rest: true }
    - { name: "expert 2", width: 2, text: "2%", rest: true }
    - { name: "expert 3", width: 6, text: "6%", rest: true }
    - { name: "expert 4", width: 38, text: "38%" }
    - { name: "expert 5", width: 9, text: "9%", rest: true }
    - { name: "expert 6", width: 28, text: "28%" }
    - { name: "expert 7", width: 3, text: "3%", rest: true }
    - { name: "expert 8", width: 7, text: "7%", rest: true }
  note: "The chances a router gives to eight experts for one token. The numbers are made up and rounded. The two experts with the highest chances process the token, and the other six do nothing."
lessons:
  - url: /blog/2026/mixture-of-experts/
    why: "How routers behave when the work is shared evenly and when it isn’t"
  - url: /blog/2026/transformer-architectures-07-moe/
    why: "The router of OLMoE, a real model with 64 experts in a layer"
sources:
  - "Shazeer, N., Mirhoseini, A., Maziarz, K., et al. (2017). [Outrageously large neural networks: the sparsely-gated mixture-of-experts layer](https://arxiv.org/abs/1701.06538). ICLR."
  - "Fedus, W., Zoph, B., & Shazeer, N. (2022). [Switch transformers: scaling to trillion parameter models with simple and efficient sparsity](https://arxiv.org/abs/2101.03961). JMLR."
  - "Wang, L., Gao, H., Zhao, C., Sun, X., & Dai, D. (2024). [Auxiliary-loss-free load balancing strategy for mixture-of-experts](https://arxiv.org/abs/2408.15664). arXiv."
  - "DeepSeek-AI (2024). [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437). arXiv."
near: [mixture-of-experts, softmax, feed-forward, transformer]
og_image: https://modelsofmind.com/assets/img/glossary/card-expert-router.png
og_image_alt: "Router in a mixture of experts, how it picks the experts"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How it chooses

A router is one table of weights, that is, of learned numbers. The model multiplies the vector of a token, the list of numbers that describes it, by this table and gets one score for each expert.

$$p = \text{softmax}(W x)$$

Here $$x$$ is the vector of the token and $$W$$ is the table. The [softmax](/glossary/softmax/) function turns the scores into chances $$p$$ that add up to 1. Nothing is drawn at random here. The experts with the highest chances are always chosen, here two of eight.

```python
import torch

# one score for each expert
scores = torch.tensor([0.4, -1.1, 0.1, 2.0, 0.6, 1.7, -0.5, 0.3])
chances = scores.softmax(dim=-1)
top, experts = chances.topk(2)
shares = top / top.sum()
print("chances", [round(p, 2) for p in chances.tolist()])
print("experts", (experts + 1).tolist())
print("shares ", [round(p, 2) for p in shares.tolist()])
```

<pre class="gl-out" markdown="0"><code>chances [0.08, 0.02, 0.06, 0.38, 0.09, 0.28, 0.03, 0.07]
experts [4, 6]
shares  [0.57, 0.43]</code></pre>

The scores are made up. Experts 4 and 6 have the highest chances, 0.38 and 0.28. The program divides both, before rounding, by their sum and gets the shares 0.57 and 0.43. So 57% of the result for this token comes from expert 4 and 43% from expert 6.

The number of experts differs from model to model. Here are three published language models.

| Model | Experts in a layer | Chosen for a token |
|---|---|---|
| Mixtral 8x7B | 8 | 2 |
| OLMoE | 64 | 8 |
| DeepSeek-V3 | 256 | 8 |

## Why it keeps choosing the same experts

A router may send almost all the tokens to one or two experts. It comes about like this. At the start of training one of the experts happens to be slightly better than the others. The router sends it more tokens. It learns from more examples, becomes better still, and gets even more tokens. The others receive few examples and learn almost nothing. Noam Shazeer and colleagues, who used mixtures in language models in 2017, wrote that this imbalance reinforces itself.

In our [lesson about mixtures](/blog/2026/mixture-of-experts/#keeping-the-experts-busy) we trained a small model with six such layers and eight experts in each. In three layers one expert received from 94 to 98% of the tokens.

## How to share the work evenly

The first way is a penalty. In training a model tries to make its error smaller. A number is added to the error that grows when a few experts do most of the work, so the router learns to use the others too.

DeepSeek-V3 does it differently. Every expert has a correction, a number that is added to its chance only when the experts are being chosen. After every step of training it goes down a little for busy experts and up for idle ones.

```python
import torch

torch.manual_seed(0)
# 4,096 vectors that have something in common
tokens = torch.randn(4096, 64) + 0.5 * torch.randn(64)
router = torch.randn(8, 64) / 8
chances = (tokens @ router.T).softmax(dim=-1)
bias = torch.zeros(8)

def load():  # how many tokens each expert receives, 1024 is an equal share
    return torch.bincount((chances + bias).topk(2).indices.flatten(), minlength=8)

print("before", load().tolist())
for step in range(2000):
    bias += 0.001 * torch.sign(1024 - load())  # busy experts down, idle ones up
print("after ", load().tolist())
```

<pre class="gl-out" markdown="0"><code>before [226, 1108, 1139, 1877, 1457, 863, 680, 842]
after  [1030, 1022, 1020, 1019, 1025, 1041, 1019, 1016]</code></pre>

Here 4,096 tokens go to two of eight experts each, so an equal share is 4,096 · 2 / 8 = 1,024 tokens. The vectors of the tokens were made similar on purpose, so that the router prefers some experts to others. Before the corrections (*before*) the idlest expert gets 226 and the busiest 1,877. After 2,000 small corrections (*after*) each gets about 1,024.

The shares with which the results of the experts are added up are computed without the correction. It affects only the choice of experts.

## Another router

The word has a second meaning. A program that sends a user’s request to one of several models, for example a simple question to a cheap one, is also called a router. It looks at the whole request once. The router on this page works inside one model and chooses again for every token in every layer.
