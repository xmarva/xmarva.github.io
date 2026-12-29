---
layout: term
permalink: /glossary/flash-attention/
term: flash-attention
title: "FlashAttention"
aka: "flash_attention_2, memory-efficient attention"
seo_title: "FlashAttention, how it works and how to turn it on"
seo_description: "How FlashAttention computes attention in parts without storing the whole table, why that is faster, and how to turn it on in PyTorch and transformers."
answer: "FlashAttention is a way to compute ordinary attention faster and with less memory. It works through the table of attention scores in small parts and never stores the whole table. The result is the same as with the usual calculation."
draw:
  label: "The table of attention scores divided into parts. The ten parts on and below the diagonal are computed one after another, the six above it are left out."
  cells:
    - { cells: ["+1", "-", "-", "-"] }
    - { cells: ["+2", "+3", "-", "-"] }
    - { cells: ["+4", "+5", "+6", "-"] }
    - { cells: ["+7", "+8", "+9", "+10"] }
  note: "The table of attention scores, divided into parts. The numbers show the order in which the parts are computed, and only one of them is in memory at a time. The empty parts belong to words that come later in the text. When a model writes, these words don’t exist yet, so such parts are left out."
lessons:
  - url: /blog/2026/transformer-architectures-09-long/
    why: "Attention computed in parts, written in PyTorch and checked"
  - url: /blog/2025/inference-optimization/
    why: "What takes time and memory when a language model answers"
sources:
  - "Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). [FlashAttention: fast and memory-efficient exact attention with IO-awareness](https://arxiv.org/abs/2205.14135). NeurIPS."
  - "Dao, T. (2023). [FlashAttention-2: faster attention with better parallelism and work partitioning](https://arxiv.org/abs/2307.08691). arXiv."
  - "Shah, J., Bikshandi, G., Zhang, Y., Thakkar, V., Ramani, P., & Dao, T. (2024). [FlashAttention-3: fast and accurate attention with asynchrony and low-precision](https://arxiv.org/abs/2407.08608). NeurIPS."
  - "Zadouri, T., Hoehnerbach, M., Shah, J., Liu, T., Thakkar, V., & Dao, T. (2026). [FlashAttention-4: algorithm and kernel pipelining co-design for asymmetric hardware scaling](https://arxiv.org/abs/2603.05451). arXiv."
  - "Rabe, M. N., & Staats, C. (2021). [Self-attention does not need O(n²) memory](https://arxiv.org/abs/2112.05682). arXiv."
near: [scaled-dot-product, linear-attention, kv-cache, memory-wall]
og_image: https://modelsofmind.com/assets/img/glossary/card-flash-attention.png
og_image_alt: "FlashAttention, how it works and how to turn it on"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## A table that doesn’t fit in memory

For every token a model computes a [query, a key and a value](/glossary/query-key-value/). Attention compares the query of every token with the keys of all the others and gives each pair a score, which makes a large table. With twice as many tokens the table is four times larger.

Attention in one layer has several [heads](/glossary/multi-head-attention/), each with a table of its own. Let us work out the size of all the tables in a layer with 32 heads.

```python
for tokens in (2_048, 8_192, 32_768, 131_072):
    scores = tokens ** 2 * 2 * 32 / 1e9        # two bytes a number, 32 heads, one layer
    result = tokens * 4096 * 2 / 1e9           # what the layer hands on
    print(f"{tokens:,} tokens: {scores:,.1f} GB of scores, {result:.2f} GB of result")
```

<pre class="gl-out" markdown="0"><code>2,048 tokens: 0.3 GB of scores, 0.02 GB of result
8,192 tokens: 4.3 GB of scores, 0.07 GB of result
32,768 tokens: 68.7 GB of scores, 0.27 GB of result
131,072 tokens: 1,099.5 GB of scores, 1.07 GB of result</code></pre>

Each line gives the length of the text, the size of all the scores and the size of the result that the layer passes on. For 131,072 tokens the scores would take more than a thousand gigabytes, and the result takes about one. Yet each score is needed only for a moment. It is turned into a share, the value of the token is multiplied by it, and it is never used again.

## Why it is faster in parts

A graphics card has two kinds of memory. The large one holds tens of gigabytes, but it is slow, and the card often has to wait for it. The small one sits on the chip itself. It is about ten times faster, but there is very little room in it.

FlashAttention divides the table into parts small enough for the fast memory. It loads a few queries and keys, computes one part of the table, adds what comes out to the result and moves on to the next part. There is as much arithmetic as before, but far less data has to be carried from the slow memory and back.

## How to compute softmax in parts

The scores have to be turned into shares, and this is the job of [softmax](/glossary/softmax/). It raises the number *e* to the power of the score and divides the result by the sum of such powers over the whole row. To keep the powers from getting too large, the largest score is first subtracted from all of them. So both the largest score of the row and the sum over the whole row are needed.

When the table is computed in parts, only a piece of the row is there at any moment. FlashAttention therefore keeps the largest score and the sum of what it has seen so far. If the next part brings a larger score, it corrects the sum and goes on.

```python
import math

def one_pass(scores, values):
    top, total, answer = -math.inf, 0.0, 0.0
    for score, value in zip(scores, values):
        new = max(top, score)
        shrink, weight = math.exp(top - new), math.exp(score - new)   # a new maximum rescales the past
        total = total * shrink + weight
        answer = answer * shrink + weight * value
        top = new
    return round(answer / total, 4)

def three_passes(scores, values):
    top = max(scores)
    total = sum(math.exp(score - top) for score in scores)
    return round(sum(math.exp(score - top) * value for score, value in zip(scores, values)) / total, 4)

scores = [3.0, 1.0, 4.0, 1.0, 5.0]
values = [10.0, 20.0, 30.0, 40.0, 50.0]
print(one_pass(scores, values))
print(three_passes(scores, values))
```

<pre class="gl-out" markdown="0"><code>41.2305
41.2305</code></pre>

Both functions get the scores of five tokens and their values, and add up the values in the right shares. The function `one_pass` goes through the tokens once and corrects what it has gathered on the way. The function `three_passes` looks first for the largest score, then for the sum and then for the answer, so it goes through them three times. The answers are the same.

## How much time it saves

You can see the difference even on an ordinary laptop without a graphics card. There are 8,000 tokens and four heads in this example.

```python
import time
import torch
import torch.nn.functional as F

torch.manual_seed(0)
q, k, v = (torch.randn(1, 4, 8000, 64) for _ in range(3))        # four heads, 8,000 tokens

start = time.time()
scores = q @ k.transpose(-1, -2) / 64 ** 0.5
scores.masked_fill_(torch.ones(8000, 8000, dtype=torch.bool).triu(1), float("-inf"))
by_hand = scores.softmax(-1) @ v                                 # the whole matrix in memory
middle = time.time()
by_tiles = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print(f"{middle - start:.1f} s by the formula, {time.time() - middle:.1f} s by tiles")
print("same answer:", torch.allclose(by_hand, by_tiles, atol=1e-5))
```

<pre class="gl-out" markdown="0"><code>1.4 s by the formula, 0.1 s by tiles
same answer: True</code></pre>

The first number is how many seconds the calculation by the formula took, with the whole table in memory. The second is the time of the built-in function of PyTorch, which works in parts (tiles). The answers are the same, and the second way took about ten times less time.

## How to turn it on

Most likely it already works for you. In PyTorch it is chosen by the function `F.scaled_dot_product_attention`, if the graphics card and the format of the numbers allow it. The library `transformers` calls this function by default. The newest versions come out as a separate library called `flash-attn`. To use it, install it and load the model with `attn_implementation="flash_attention_2"`.

There is one inconvenience. Since the table is never stored, you can’t look at it. If you want to see which words the model attends to, load it with `attn_implementation="eager"` and pass `output_attentions=True` when you call it. It will work more slowly, but it will return the shares of attention.

## The versions

| Version | Year | What is new |
|---|---|---|
| 1 | 2022 | calculation in parts, on GPT-2 up to 7.6 times faster than attention in PyTorch at the time |
| 2 | 2023 | the work is divided better between the parts of the chip, about twice as fast as the first |
| 3 | 2024 | made for NVIDIA’s H100 graphics cards, 1.5 to 2 times faster than the second |
| 4 | 2026 | made for NVIDIA’s graphics cards of the Blackwell generation |

FlashAttention doesn’t reduce the amount of arithmetic. A text twice as long still needs four times as much of it. If that is the problem, [linear attention](/glossary/linear-attention/) or [a sliding window](/glossary/sliding-window-attention/) may help.
