---
layout: term
permalink: /glossary/positional-encoding/
term: positional-encoding
title: Positional encoding
aka: Also called sinusoidal position encoding
seo_title: Positional encoding and why it needs both sine and cosine
seo_description: "How a Transformer learns the order of words. The sine and cosine formula, why only sine is not enough, a check in PyTorch and what BERT and Llama use instead."
answer: Positional encoding tells a Transformer where each word stands. Attention by itself doesn’t notice order, so another vector is added to that of every word, built from sines and cosines of the word’s number.
play:
  both: Sine and cosine
  sine: Only sine
  table: Positions run from left to right, with sines at the top and cosines below
  alike: How similar the chosen position is to the others
  position: Position
  place: Position
  says_both: "Position {p} has a similarity of {own} with itself and {next} with its neighbour. Move the slider, and the numbers stay the same."
  says_sine: "Position {p} has a similarity of {own} with itself and {next} with its neighbour. Move the slider, and the numbers change."
  says_zero: At the very beginning every sine is zero. Position 0 resembles nothing, not even itself.
  note: Similarity here is the one attention uses, the dot product of two vectors. The vectors have 256 numbers, as in the translator of the course. The picture shows the faster half of the waves, the others hardly change over such a stretch.
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Word order in code and in pictures"
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "How the sines gave way to RoPE"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). [RoFormer: enhanced transformer with rotary position embedding](https://arxiv.org/abs/2104.09864). arXiv."
near: [rope, embedding, self-attention, context-window]
og_image: https://modelsofmind.com/assets/img/glossary/card-positional-encoding.png
og_image_alt: Positional encoding and why it needs both sine and cosine
last_modified_at: 2026-12-28
---

{% include glossary/positional-encoding.liquid %}

## The formula

$$PE_{(p,\,2i)} = \sin\!\left(\frac{p}{10000^{2i/d}}\right) \qquad PE_{(p,\,2i+1)} = \cos\!\left(\frac{p}{10000^{2i/d}}\right)$$

Here $$p$$ is the number of the word, $$i$$ the number of the pair and $$d$$ the length of the vector. The first pair moves a radian a word, the last hardly moves at all. Together they work like the hands of a clock. The second hand tells neighbours apart, the hour hand remembers how far the beginning is.

## Why only sine is not enough

The sine and the cosine of one frequency give a point on a circle. A shift by $$k$$ words turns it through the same angle wherever the word stands:

$$\begin{pmatrix} \sin\omega(p+k) \\ \cos\omega(p+k) \end{pmatrix} = \begin{pmatrix} \cos\omega k & \sin\omega k \\ -\sin\omega k & \cos\omega k \end{pmatrix} \begin{pmatrix} \sin\omega p \\ \cos\omega p \end{pmatrix}$$

There is no $$p$$ in the matrix, so “three words back” means the same at the beginning of a text and at its end. That is what the authors of the Transformer were counting on.

With only sines this breaks down. To shift $$\sin\omega p$$ by $$k$$ you need $$\cos\omega p$$, and it has been thrown away.

## A check in PyTorch

On the left the number of a position, in brackets its similarity to itself and to the positions 1, 2, 5 and 10 words ahead.

```python
import torch


def encoding(positions, d=256):
    p = torch.arange(positions)[:, None]
    speed = 10000 ** (-torch.arange(0, d, 2) / d)  # from one radian a step to almost none
    return torch.stack((torch.sin(p * speed), torch.cos(p * speed)), -1).flatten(1)


def compare(pe, steps=(0, 1, 2, 5, 10)):  # each position with those a few steps ahead
    for p in (0, 3, 30):
        print(p, [round((pe[p] @ pe[p + k]).item(), 1) for k in steps])


pe = encoding(100)
compare(pe)
compare(pe[:, 0::2])  # sines only
```

<pre class="gl-out" markdown="0"><code>0 [128.0, 124.4, 115.5, 94.6, 86.5]
3 [128.0, 124.4, 115.5, 94.6, 86.5]
30 [128.0, 124.4, 115.5, 94.6, 86.5]
0 [0.0, 0.0, 0.0, 0.0, 0.0]
3 [16.9, 15.3, 11.7, 4.8, 3.1]
30 [32.9, 30.9, 26.4, 16.9, 13.1]</code></pre>

With sine and cosine all the rows are the same. With only sine every position measures distance with a ruler of its own, and position 0 has no ruler at all.

## What is used now

| | What it does | Where |
|---|---|---|
| Sines and cosines | are added to the word’s vector | the Transformer of 2017, the encoder of Whisper |
| Learned vectors | are added to the word’s vector, one for each place | BERT, GPT-2 |
| Relative bias | is added to the attention scores | T5 |
| RoPE | rotates queries and keys | Llama |

The authors of the Transformer tried learned vectors too and found hardly any difference. They kept the sines in the hope that the model would cope with texts longer than those it had been trained on.
