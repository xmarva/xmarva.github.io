---
layout: term
permalink: /glossary/multi-head-attention/
term: multi-head-attention
title: Multi-head attention
aka: Several attentions side by side
seo_title: What multi-head attention is and what each head does
seo_description: "Why a Transformer needs several heads and what each one does in a trained translator. The formula, PyTorch code and a comparison with self- and cross-attention."
answer: Multi-head attention is several attentions working side by side, each looking at the text in its own way. They split a word’s vector equally between them, so four heads weigh as much as one large one.
play:
  heads: The twelve heads of an encoder
  name: "Layer {layer}, head {head}"
  says: "The token “{a}” looks at “{b}”, weight {n}."
  kinds:
    - It almost always looks at the previous token.
    - Most often it looks at the next token.
    - It has found out who is meant and leads she to the last piece of researcher.
    - It sends many tokens to the full stop at the end.
    - It looks ahead and links she with exhausted.
    - The map doesn’t tell what it is busy with.
  note: This is the encoder of the small translator of the course, three layers of four heads. In a map, the row is the token that looks and the column the token it looks at. Choose a head, then a token. Nobody assigned the jobs, the heads took them up by themselves.
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "The heads in code, checked against PyTorch"
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "The translator whose heads are shown on this page"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Voita, E., Talbot, D., Moiseev, F., Sennrich, R., & Titov, I. (2019). [Analyzing multi-head self-attention: specialized heads do the heavy lifting, the rest can be pruned](https://arxiv.org/abs/1905.09418). ACL."
  - "Michel, P., Levy, O., & Neubig, G. (2019). [Are sixteen heads really better than one?](https://arxiv.org/abs/1905.10650) NeurIPS."
near: [self-attention, cross-attention, grouped-query-attention, causal-mask]
og_image: https://modelsofmind.com/assets/img/glossary/card-multi-head-attention.png
og_image_alt: What multi-head attention is and what each head does
last_modified_at: 2026-12-28
---

{% include glossary/multi-head-attention.liquid %}

## The formula

$$\operatorname{head}_i = \operatorname{softmax}\!\left(\frac{(XW^Q_i)(XW^K_i)^\top}{\sqrt{d_k}}\right) XW^V_i$$

$$\operatorname{MultiHead}(X) = [\operatorname{head}_1; \dots; \operatorname{head}_h]\, W^O$$

Say a word’s vector has 256 numbers and there are four heads. Then every head works with 64 numbers. The four answers are laid end to end, and the matrix $$W^O$$ mixes them into one vector.

## In PyTorch

```python
import torch
import torch.nn.functional as F
from torch import nn


class MultiHeadAttention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.out = nn.Linear(d, d)

    def split(self, x):  # (batch, tokens, d) -> (batch, heads, tokens, d / heads)
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def forward(self, x, memory=None, mask=None):
        memory = x if memory is None else memory  # another text makes it cross-attention
        q, k, v = self.split(self.q(x)), self.split(self.k(memory)), self.split(self.v(memory))
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(h.transpose(1, 2).flatten(2))  # the heads side by side again


for heads in (1, 4, 8):
    attention = MultiHeadAttention(256, heads)
    weights = sum(p.numel() for p in attention.parameters())
    print(heads, attention(torch.randn(1, 9, 256)).shape, weights)
```

<pre class="gl-out" markdown="0"><code>1 torch.Size([1, 9, 256]) 263168
4 torch.Size([1, 9, 256]) 263168
8 torch.Size([1, 9, 256]) 263168</code></pre>

The shape and the number of weights are the same for any number of heads. All that changes is how many pieces the vector is cut into.

## Self-attention vs cross-attention vs multi-head attention

Self-attention and cross-attention differ in where the keys and values come from. Either of them can be multi-head, with as many heads as you like.

| | Queries | Keys and values |
|---|---|---|
| Self-attention | from the text itself | from the same text |
| Masked self-attention | from the text being written | from the same text, only to the left |
| Cross-attention | from the text being written | from the text being read |

The Transformer of 2017 has all three, with eight heads each. The feed-forward network that comes after attention has no heads. It works on every token whole.

## How many heads are really needed

- Elena Voita and colleagues removed 38 of the 48 encoder heads from an English–Russian translator and lost only 0.15 BLEU. The heads that held out longest had jobs one could name, such as watching the neighbouring word.
- Paul Michel, Omer Levy and Graham Neubig switched heads off in trained models and found that in some layers a single one was enough.
