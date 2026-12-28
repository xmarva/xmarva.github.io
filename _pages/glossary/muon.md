---
layout: term
permalink: /glossary/muon/
term: muon
title: Muon
aka: Muon optimizer, MomentUm Orthogonalized by Newton–Schulz
seo_title: Muon optimizer explained, how it differs from AdamW
seo_description: "How Muon evens out the directions of a gradient and why it is used instead of AdamW. A real gradient of GPT-2 over eight steps, and code in PyTorch."
answer: In the update of a large matrix a few directions usually shout, and the rest can’t be heard. Before every step Muon evens out their strength, and the model learns along all of them at once.
play:
  loud: loud directions
  quiet: quiet ones
  steps: Steps of evening out
  share: The ten loudest directions of 768 take
  note: The height of a column is the strength of a direction, and every twenty-fifth is shown. The matrix is real, a gradient of the sixth layer of GPT-2 on a piece of an article of this blog. Muon itself takes five steps.
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Adam with a warm-up, which trains the translator of the first course"
sources:
  - "Jordan, K. (2024). [Muon: an optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/)."
  - "Liu, J., Su, J., Yao, X., et al. (2025). [Muon is scalable for LLM training](https://arxiv.org/abs/2502.16982). arXiv."
  - "Loshchilov, I., & Hutter, F. (2017). [Decoupled weight decay regularization](https://arxiv.org/abs/1711.05101). ICLR 2019."
  - "Kimi Team (2025). [Kimi K2: open agentic intelligence](https://arxiv.org/abs/2507.20534). arXiv."
near: [adam, svd, gradient-descent, learning-rate]
og_image: https://modelsofmind.com/assets/img/glossary/card-muon.png
og_image_alt: Muon optimizer explained, how it differs from AdamW
last_modified_at: 2026-12-28
---

{% include glossary/muon.liquid %}

## The formula

$$X \leftarrow a\,X - b\,X X^{\top} X + c\,(X X^{\top})^2 X$$

Here $$a = 3.4445$$, $$b = 4.7750$$ and $$c = 2.0315$$. Repeated a few times, this leaves the strong directions almost as they were, and the weak ones grow until they catch up. Nobody waits for exact equality. All it takes is matrix multiplication, and a GPU does that fast.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
ids = tokenizer(open("article.txt").read(), return_tensors="pt").input_ids[:, :512]
model(ids, labels=ids).loss.backward()
G = model.transformer.h[5].attn.c_proj.weight.grad            # 768 x 768

def orthogonalize(G, steps=5):
    X = G / G.norm()
    for _ in range(steps):
        X = 3.4445 * X - 4.7750 * X @ X.T @ X + 2.0315 * X @ X.T @ X @ X.T @ X
    return X

for name, M in (("gradient", G), ("after five steps", orthogonalize(G))):
    s = torch.linalg.svdvals(M) ** 2
    print(f"{name}: the ten strongest directions hold {s[:10].sum() / s.sum():.1%}")
```

<pre class="gl-out" markdown="0"><code>gradient: the ten strongest directions hold 87.0%
after five steps: the ten strongest directions hold 4.1%</code></pre>

The gradient rested almost entirely on ten directions of 768. After five steps they hold 4.1%.

## AdamW {#adamw}

Adam keeps an account for every weight separately and gives a longer step to those that rarely moved. AdamW also pulls all the weights a little towards zero, and does it apart from the gradient, so that one doesn’t disturb the other. It is still the default almost everywhere.

| | AdamW | Muon |
|---|---|---|
| What it looks at | each weight on its own | the whole matrix |
| What it remembers | two numbers per weight | one number per weight |
| What it trains | everything | the matrices inside the layers |

Embeddings, normalizations and the output layer are usually left to AdamW, and the two work together.

## Who trains with it

Keller Jordan described Muon in December 2024, when it was setting speed records on a small GPT. In February 2025 Moonshot showed that it suits large models as well and spends about half the computation of AdamW. Kimi K2, with a trillion parameters, was trained this way later.
