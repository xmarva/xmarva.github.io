---
layout: term
permalink: /glossary/mixture-of-experts/
term: mixture-of-experts
title: "Mixture of experts"
aka: "MoE"
seo_title: "Mixture of experts, why a model uses few of its weights"
seo_description: "How a mixture of experts works, how many of its weights DeepSeek-V3 uses for one token, what the experts specialise in, and a layer in PyTorch."
answer: "A mixture of experts is a way to build a language model that holds a lot and computes little. Its layers contain many small networks, called experts. For each token, that is, a word or a piece of a word, the model chooses a few of them, and the others do nothing. So it can have many more learned numbers than an ordinary model without needing more time for each word. Mixtral, OLMoE and DeepSeek-V3 are built this way."
draw:
  label: "Mixtral has 47 billion weights and uses 13 billion for one token. DeepSeek-V3 has 671 billion and uses 37 billion for one token."
  rows:
    - { name: "Mixtral", width: 100, text: "47 billion", rest: true }
    - { name: "for a token", width: 28, text: "13 billion" }
    - { name: "DeepSeek-V3", width: 100, text: "671 billion", rest: true }
    - { name: "for a token", width: 6, text: "37 billion" }
  note: "How many weights, that is, learned numbers, two models have in all (grey) and how many of them they use for one token."
lessons:
  - url: /blog/2026/mixture-of-experts/
    why: "We train mixtures and ordinary models and compare them"
  - url: /blog/2026/transformer-architectures-07-moe/
    why: "OLMoE in PyTorch, and which tokens each of its experts works on"
sources:
  - "Jacobs, R. A., Jordan, M. I., Nowlan, S. J., & Hinton, G. E. (1991). [Adaptive mixtures of local experts](https://doi.org/10.1162/neco.1991.3.1.79). Neural Computation, 3(1), 79–87."
  - "Shazeer, N., Mirhoseini, A., Maziarz, K., et al. (2017). [Outrageously large neural networks: the sparsely-gated mixture-of-experts layer](https://arxiv.org/abs/1701.06538). ICLR."
  - "Jiang, A. Q., Sablayrolles, A., Roux, A., et al. (2024). [Mixtral of experts](https://arxiv.org/abs/2401.04088). arXiv."
  - "DeepSeek-AI (2024). [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437). arXiv."
  - "Muennighoff, N., Soldaini, L., Groeneveld, D., et al. (2024). [OLMoE: open mixture-of-experts language models](https://arxiv.org/abs/2409.02060). arXiv."
near: [expert-router, feed-forward, transformer, softmax]
og_image: https://modelsofmind.com/assets/img/glossary/card-mixture-of-experts.png
og_image_alt: "Mixture of experts, why a model uses few of its weights"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What is inside a layer

Language models are built of layers, and a text goes through them one after another. In each layer [attention](/glossary/self-attention/) collects information for a token from the other tokens, and then a [feed-forward network](/glossary/feed-forward/) processes every token separately. The feed-forward networks hold most of the model’s weights, the numbers it has learned.

In a mixture of experts one such network is replaced with many, for example 8 or 256. A small [router](/glossary/expert-router/) gives every expert a score for the token. Those with the highest scores work, and their results are added up.

$$y = \sum_{i \in \text{chosen}} g_i \, E_i(x)$$

Here $$x$$ is the vector of a token, the list of numbers that describes it. $$E_i(x)$$ is what expert number $$i$$ made of it, and $$g_i$$ is the share the router gave to this expert. The shares of the chosen experts add up to 1.

```python
import torch
from torch import nn

class Mixture(nn.Module):
    def __init__(self, width, inner, experts, chosen):
        super().__init__()
        self.router = nn.Linear(width, experts, bias=False)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(width, inner), nn.GELU(), nn.Linear(inner, width))
            for _ in range(experts))
        self.chosen = chosen

    def forward(self, x):  # x: one vector for each token
        chances = self.router(x).softmax(dim=-1)
        top, numbers = chances.topk(self.chosen, dim=-1)
        shares = top / top.sum(dim=-1, keepdim=True)
        out = torch.zeros_like(x)
        for number, expert in enumerate(self.experts):
            # the tokens that were sent to this expert
            token, place = torch.where(numbers == number)
            out[token] += shares[token, place, None] * expert(x[token])
        return out, numbers

torch.manual_seed(0)
layer = Mixture(width=64, inner=256, experts=8, chosen=2)
out, numbers = layer(torch.randn(5, 64))
for token, pair in enumerate(numbers.tolist()):
    print(f"token {token} goes to experts {sorted(pair)}")
one = sum(p.numel() for p in layer.experts[0].parameters())
print(f"weights in the experts {8 * one:,}, used for a token {2 * one:,}")
```

<pre class="gl-out" markdown="0"><code>token 0 goes to experts [3, 6]
token 1 goes to experts [2, 5]
token 2 goes to experts [1, 2]
token 3 goes to experts [1, 7]
token 4 goes to experts [3, 6]
weights in the experts 264,704, used for a token 66,176</code></pre>

This layer has eight experts and chooses two for each token. The line *token 0 goes to experts [3, 6]* means that the first token is processed by experts 3 and 6, counting from zero. The layer hasn’t been trained, so its choice means nothing yet, but the pairs come out different. The eight experts hold 264,704 weights together, and each token uses a quarter of them.

## How much of a large model works

Let us count the weights of the experts in two published models from the files with their settings. An expert there consists of three tables of weights, so its size is three times the size of one table.

```python
import json
from huggingface_hub import hf_hub_download

for name in ("allenai/OLMoE-1B-7B-0924", "deepseek-ai/DeepSeek-V3"):
    with open(hf_hub_download(name, "config.json")) as file:
        c = json.load(file)
    experts = c.get("n_routed_experts") or c["num_experts"]
    width = c.get("moe_intermediate_size") or c["intermediate_size"]
    plain = c.get("first_k_dense_replace", 0)  # the first layers without experts
    layers = c["num_hidden_layers"] - plain
    one = 3 * c["hidden_size"] * width  # an expert has three tables of weights
    used = c["num_experts_per_tok"]
    print(f"{name.split('/')[1]:19} {layers} layers, {used} of {experts} experts,",
          f"{layers * used * one / 1e9:.1f} of {layers * experts * one / 1e9:.0f} billion")
```

<pre class="gl-out" markdown="0"><code>OLMoE-1B-7B-0924    16 layers, 8 of 64 experts, 0.8 of 6 billion
DeepSeek-V3         58 layers, 8 of 256 experts, 20.4 of 654 billion</code></pre>

In OLMoE, a small model, 0.8 of 6 billion weights work, one eighth. In DeepSeek-V3 58 of 61 layers have experts, 256 in each, and every token goes to 8 of them. So 20 of 654 billion weights work, about 3%. Together with attention and the rest, the model has 671 billion weights and uses 37 billion for each token.

It computes about as much as an ordinary model with 37 billion weights, and there is room for much more knowledge in it. The authors of Mixtral compared it with Llama 2 70B, an ordinary model that uses all of its 70 billion weights for every token. Mixtral uses 13 billion, five times fewer, and did at least as well on most of the tests.

## What the experts specialise in

The name suggests that one expert knows medicine and another knows law. But nobody assigns them subjects. The model learns by itself which tokens to send where.

The authors of Mixtral looked for experts on particular subjects and found none. In small models a division by language is easy to see. We trained [one such model](/blog/2026/mixture-of-experts/#what-the-experts-learn) on English, Russian and code in Python. In its last layer five of the eight experts received mostly one thing, two of them code, two Russian and one English. It made up from 83 to 96% of their tokens.

## What it costs

All the experts have to be in memory, because any of them may be needed for the next token. With one byte for each weight DeepSeek-V3 takes 671 GB, more than eight graphics cards with 80 GB each can hold.

Training is harder too. If the router sends almost everything to a few favourites, the others learn nothing, so the work has to be shared out on purpose.

Robert Jacobs, Michael Jordan, Steven Nowlan and Geoffrey Hinton described the idea in 1991. In 2017 Noam Shazeer and colleagues built a language model with it, and today many of the largest models that anyone can download are mixtures.
