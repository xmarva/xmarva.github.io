---
layout: term
permalink: /glossary/cross-attention/
term: cross-attention
title: Cross-attention
aka: Also called encoder–decoder attention
seo_title: What is cross-attention in a Transformer
seo_description: "Cross-attention explained: where the queries, keys and values come from and how it differs from self-attention, with the formula, PyTorch code and a picture to try."
answer: Cross-attention connects two sequences, such as a translation and its original. The queries come from the one being written, the keys and values from the one being read, so every new word can consult the whole original.
play:
  writing: Russian, being written
  reading: English, being read
  note: Choose a Russian piece to see which English piece it looks at most. The weights come from the small translator of the course, trained on half a million sentence pairs. Nobody told it which word translates which. This is decoder layer 2 of 3, averaged over its four heads.
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Cross-attention in code, checked against PyTorch"
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "The model behind the picture on this page"
sources:
  - "Bahdanau, D., Cho, K., & Bengio, Y. (2015). [Neural machine translation by jointly learning to align and translate](https://arxiv.org/abs/1409.0473). ICLR."
  - "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
near: [self-attention, multi-head-attention, causal-mask, kv-cache]
og_image: https://modelsofmind.com/assets/img/glossary/card-cross-attention.png
og_image_alt: What is cross-attention in a Transformer
last_modified_at: 2026-12-28
---

{% include glossary/cross-attention.liquid %}

## The formula

Let $$X$$ hold the vectors of the text being written and $$M$$ the encoder’s output, one row per token.

$$\operatorname{softmax}\!\left(\frac{(XW_Q)(MW_K)^\top}{\sqrt{d_k}}\right) MW_V$$

The softmax runs along each row, so every new token has exactly one unit of attention to hand out among the tokens of the original. Put $$X$$ in place of $$M$$ and the same formula gives self-attention.

## In PyTorch

```python
import torch
from torch import nn

english = torch.randn(1, 9, 256)  # the text being read: 9 tokens
russian = torch.randn(1, 12, 256)  # the text being written: 12 tokens

attention = nn.MultiheadAttention(256, num_heads=4, batch_first=True)
out, weights = attention(query=russian, key=english, value=english)

print(out.shape)  # one new vector for every Russian token
print(weights.shape)  # how much each of them took from each English token
```

<pre class="gl-out" markdown="0"><code>torch.Size([1, 12, 256])
torch.Size([1, 12, 9])</code></pre>

## Cross-attention vs self-attention

| | Cross-attention | Self-attention |
|---|---|---|
| Queries | from the text being written | from the text itself |
| Keys and values | from the text being read | from the same text |
| Weights | 12 × 9 in the example above | 12 × 12, always a square |
| Causal mask | not needed, the original is all there | needed in a decoder |
| While writing | keys and values are computed once | one more of each with every token |

## Where it works

- [T5](/blog/2026/transformer-architectures-05-t5/) reads a question together with the schema of a database and writes the SQL query. In every layer of its decoder, cross-attention comes right after self-attention.
- [Whisper](/blog/2026/transformer-architectures-14-whisper/) writes text while looking at 1,500 vectors of sound. In the small whisper-tiny, six heads follow the speech so closely that they give the time of every word.
- GPT and Llama have none. The question and the answer lie in one sequence there, and self-attention is enough.
