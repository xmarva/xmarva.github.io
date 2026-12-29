---
layout: term
permalink: /glossary/cross-attention/
term: cross-attention
title: Cross-attention
aka: Also called encoder–decoder attention
seo_title: What is cross-attention in a Transformer
seo_description: "What cross-attention is, where its queries, keys and values come from and how it differs from self-attention, with the formula, PyTorch code and a picture."
answer: Cross-attention connects two sequences, such as a translation and its original. Every new word of a translation can look at the whole original and take what it needs. For this attention computes three vectors. The query says what a word is looking for, and it comes from the text being written. The key helps to find a word and the value holds what the word gives, and both come from the text being read.
play:
  writing: Russian, being written
  reading: English, being read
  note: Choose a Russian piece to see which English piece it looks at most. The weights come from the small translator of the course, trained on half a million sentence pairs. Nobody told it which word translates which. This is the second of the three layers of the decoder, the part of the model that writes. In every layer four attentions work side by side, they are called heads, and the weights here are the average of the four.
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
last_modified_at: 2026-12-29
---

{% include glossary/cross-attention.liquid %}

## The formula

Let $$X$$ hold the vectors of the text being written and $$M$$ the vectors of the original, which come from the encoder, the part of the model that reads. Both have one row per token. The learned matrices $$W_Q$$, $$W_K$$ and $$W_V$$ turn them into [queries, keys and values](/glossary/query-key-value/), and $$d_k$$ is the length of a key. The sign ⊤ means that the rows of a table have been turned into columns.

$$\operatorname{softmax}\!\left(\frac{(XW_Q)(MW_K)^\top}{\sqrt{d_k}}\right) MW_V$$

The [softmax](/glossary/softmax/) runs along each row, so the weights that a new token gives to the tokens of the original add up to one. Put $$X$$ in place of $$M$$ and the same formula gives [self-attention](/glossary/self-attention/), in which words look at their own text.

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
| [Causal mask](/glossary/causal-mask/) | not needed, the original is all there | needed in a decoder |
| While writing | keys and values are computed once | one more key and one more value with every token |

## Where it works

- [T5](/blog/2026/transformer-architectures-05-t5/) reads a question together with the schema of a database and writes the SQL query. In every layer of its decoder, cross-attention comes right after self-attention.
- [Whisper](/blog/2026/transformer-architectures-14-whisper/) writes text while looking at 1,500 vectors of sound. The small whisper-tiny has six [heads of attention](/glossary/multi-head-attention/) that look exactly at the place in the recording where a word sounds. They show at which second it was spoken.
- GPT and Llama have none. The question and the answer lie in one sequence there, and self-attention is enough.
