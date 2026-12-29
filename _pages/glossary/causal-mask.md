---
layout: term
permalink: /glossary/causal-mask/
term: causal-mask
title: Causal mask
aka: Also called a look-ahead mask, tgt_mask in PyTorch
seo_title: Causal mask and tgt_mask in PyTorch
seo_description: "How to set tgt_mask in nn.Transformer: its shape, 0 and −∞ or True and False, and a test that the future doesn’t leak. With code that runs and a picture to try."
answer: A causal mask hides from every word whatever stands to its right. In training a model gets the whole text at once, and without the mask it would peek at the word it has to guess. With the mask it sees only what comes before.
play:
  words: [She, said, she, was, tired, today]
  hides: bool, nn.Transformer
  shows: bool, F.scaled_dot_product_attention
  says: "The model has read “{seen}” and guesses what comes next. Next comes “{next}”."
  note: A row belongs to the word on its left, and the columns show which words it may look at. Point at another row. The buttons write the same mask in three ways. In the second, True hides a word, and in the third it lets the word be seen.
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Masks and the whole decoder in code, checked against PyTorch"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "A model that rests entirely on this mask"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "PyTorch. [torch.nn.Transformer](https://docs.pytorch.org/docs/stable/generated/torch.nn.Transformer.html)."
  - "PyTorch. [torch.nn.functional.scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)."
near: [self-attention, multi-head-attention, cross-attention, kv-cache]
og_image: https://modelsofmind.com/assets/img/glossary/card-causal-mask.png
og_image_alt: Causal mask and tgt_mask in PyTorch
last_modified_at: 2026-12-29
---

{% include glossary/causal-mask.liquid %}

## The code

```python
import torch
from torch import nn

T = 5
mask = nn.Transformer.generate_square_subsequent_mask(T)
print(mask)

layer = nn.TransformerDecoderLayer(d_model=256, nhead=4, batch_first=True)
target, memory = torch.randn(2, T, 256), torch.randn(2, 9, 256)
print(layer(target, memory, tgt_mask=mask).shape)
```

<pre class="gl-out" markdown="0"><code>tensor([[0., -inf, -inf, -inf, -inf],
        [0., 0., -inf, -inf, -inf],
        [0., 0., 0., -inf, -inf],
        [0., 0., 0., 0., -inf],
        [0., 0., 0., 0., 0.]])
torch.Size([2, 5, 256])</code></pre>

`generate_square_subsequent_mask(T)` builds a square where 0 allows a look and −∞ forbids it. Its numbers are added to the scores of [attention](/glossary/self-attention/), which say how much one word matters to another. Then [softmax](/glossary/softmax/) turns the scores into weights, and wherever −∞ stood the weight comes out as exactly zero. The last line of the output is the size of what the layer returned, two sentences of five words with 256 numbers for each word.

## tgt_mask shape and semantics in nn.Transformer

| Argument | Shape | What it hides |
|---|---|---|
| `tgt_mask` | (T, T) or (N·heads, T, T) | the future of the text being written |
| `memory_mask` | (T, S) | part of the original, rarely needed |
| `tgt_key_padding_mask` | (N, T) | the padding after short sentences |

T is the length of the text the model writes, S the length of the text it has read, for example the original in a translation (`memory` in the code), N the number of sentences in the batch, that is in the group processed at one time and heads the number of [heads of attention](/glossary/multi-head-attention/). A float mask is added to the scores, so it holds 0 and −∞. In a bool mask True forbids.

## Where True hides and where it shows

In `nn.Transformer` and `nn.MultiheadAttention` True hides a word. In `F.scaled_dot_product_attention` the same True lets it through. PyTorch raises no error if you mix them up, and the model quietly learns from what it was never meant to see.

```python
import torch
import torch.nn.functional as F
from torch import nn

T = 5
forbidden = torch.ones(T, T, dtype=torch.bool).triu(1)  # True above the diagonal
minus_inf = nn.Transformer.generate_square_subsequent_mask(T)
x = torch.randn(1, T, 256)

attention = nn.MultiheadAttention(256, num_heads=4, batch_first=True)
a = attention(x, x, x, attn_mask=minus_inf)[0]
b = attention(x, x, x, attn_mask=forbidden)[0]  # here True hides
print(torch.allclose(a, b, atol=1e-6))

c = F.scaled_dot_product_attention(x, x, x, attn_mask=~forbidden)  # here True shows
d = F.scaled_dot_product_attention(x, x, x, is_causal=True)
print(torch.allclose(c, d, atol=1e-6))
```

<pre class="gl-out" markdown="0"><code>True
True</code></pre>

The first True means that in `nn.MultiheadAttention` a mask of −∞ and a mask in which True hides gave the same answer. The second means that in `F.scaled_dot_product_attention` the inverted mask worked just like the built-in `is_causal=True`.

## A test that the future doesn’t leak

Change the last word and see whether the outputs before it have changed. Under a mask they must stay the same.

```python
import torch
from torch import nn

T = 5
mask = nn.Transformer.generate_square_subsequent_mask(T)
layer = nn.TransformerDecoderLayer(256, 4, batch_first=True).eval()
target, memory = torch.randn(1, T, 256), torch.randn(1, 9, 256)

changed = target.clone()
changed[0, -1] = torch.randn(256)  # another last word

for name, m in (("with the mask", mask), ("without it", None)):
    before, after = layer(target, memory, tgt_mask=m), layer(changed, memory, tgt_mask=m)
    print(name, torch.allclose(before[:, :-1], after[:, :-1], atol=1e-5))
```

<pre class="gl-out" markdown="0"><code>with the mask True
without it False</code></pre>

## What usually goes wrong

- **A float mask of ones and zeros.** The one is simply added to the score, and the future stays in plain sight. Use −∞ or the bool type.
- **`tgt_is_causal=True` alone.** It is a hint that speeds up the computation. Without `tgt_mask` itself, PyTorch answers with a RuntimeError.
- **A mask with four dimensions.** The module won’t accept (N, heads, T, T). Merge the first two dimensions into one.
- **A float `tgt_mask` next to a bool `tgt_key_padding_mask`.** It works, with a warning. Make both of them bool.
