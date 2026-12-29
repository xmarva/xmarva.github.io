---
layout: term
permalink: /glossary/scaled-dot-product/
term: scaled-dot-product
title: "Scaled dot product"
aka: "Scaled dot-product attention, division by √d"
seo_title: "Scaled dot-product attention and why it divides by √d"
seo_description: "Why attention divides its scores by the square root of d. What softmax does without the division, a measurement, the formula and the function in PyTorch."
answer: "The dot product says how well two vectors match. The more numbers the vectors have, the larger the result gets, and with large results softmax, the function that shares out the attention, gives almost all of it to a single word. This is why attention divides them by the square root of d, where d is how many numbers there are in a vector."
draw:
  label: "The share of the best matching key among sixteen random ones. 43% with vectors of 4 numbers, 84% with 64, 96% with 1,024, and 25% at any length after the division."
  rows:
    - { name: "4 numbers", width: 43, text: "43%" }
    - { name: "64 numbers", width: 84, text: "84%" }
    - { name: "1,024 numbers", width: 96, text: "96%" }
    - { name: "after division", width: 25, text: "25%", rest: true }
  note: "How much attention the best matching of sixteen random keys gets. The keys are random, so none of them deserves to stand out. Without the division one of them still gets almost everything, and the more numbers in a vector, the more it gets. After the division its share is a quarter, however many numbers a vector has."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Attention written from scratch, with the same check for five vector lengths"
  - url: /blog/2026/transformer-architectures-09-long/
    why: "How attention is computed for very long texts"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Henry, A., Dachapally, P. R., Pawar, S., & Chen, Y. (2020). [Query-key normalization for transformers](https://arxiv.org/abs/2010.04245). Findings of EMNLP."
  - "Dehghani, M., Djolonga, J., Mustafa, B., et al. (2023). [Scaling vision transformers to 22 billion parameters](https://arxiv.org/abs/2302.05442). ICML."
  - "PyTorch. [torch.nn.functional.scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html). Documentation."
near: [softmax, query-key-value, self-attention, flash-attention]
og_image: https://modelsofmind.com/assets/img/glossary/card-scaled-dot-product.png
og_image_alt: "Scaled dot-product attention and why it divides by √d"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Why the scores grow

Attention compares [the query of one word with the keys of the others](/glossary/query-key-value/). It does this with a dot product. The numbers of the two vectors are multiplied in pairs, and the products are added up. This sum is called a score. The larger it is, the more one word looks at the other.

The more numbers there are, the more products get added, and the further the sum can end up from zero. Imagine a drunk who takes a step to the left or to the right at every lamp post, at random. After 64 steps he will be about eight steps from where he started, after 1,024 steps about 32. The distance grows as the square root of the number of steps. A sum of random products behaves in the same way, and this is where the root in the formula comes from.

Let us check it on random queries and keys, which have no meaning in them at all.

```python
import torch

torch.manual_seed(0)
for d in (4, 64, 1024):
    query, keys = torch.randn(2000, 1, d), torch.randn(2000, 16, d)
    scores = (query @ keys.transpose(1, 2)).squeeze(1)      # 2,000 queries, 16 keys each
    top = lambda s: s.softmax(-1).max(-1).values.mean().item()
    print(f"d={d}: spread {scores.std():.1f}, top weight {top(scores):.2f}, "
          f"after division {top(scores / d ** 0.5):.2f}")
```

<pre class="gl-out" markdown="0"><code>d=4: spread 2.0, top weight 0.43, after division 0.24
d=64: spread 8.0, top weight 0.84, after division 0.25
d=1024: spread 32.0, top weight 0.96, after division 0.25</code></pre>

For every length `d` the program prints how far from zero the scores usually go (spread), what share the best of sixteen keys gets, and what share it gets after the division by √d. The spread is 2, 8 and 32, which is exactly √d. The keys are random, and we would expect them to share the attention more or less equally. With 1,024 numbers, however, softmax gives 96% to one of them.

After the division the best key gets about a quarter. Equal shares would be 6% each, but the program always takes the best of the sixteen keys, and its share is above average. What matters is that it no longer grows when the vectors get longer.

## Why this gets in the way of training

[Softmax](/glossary/softmax/) turns scores into shares. It raises the number *e* to the power of the score and divides the result by the sum of all such powers. A score that is larger by ten gives a share that is 22,000 times larger. So one share comes out close to one, and the others close to zero.

A model learns by changing its numbers a little, in the direction in which the error gets smaller. When one share is almost one, small changes in the scores hardly affect the result, and the model can’t tell which direction is better.

Let us take random scores as widely spread as those of vectors with 1,024 numbers and see how the share of one word responds when they change.

```python
import torch

torch.manual_seed(0)
for name, scale in (("raw", 1), ("divided", 1024 ** 0.5)):
    scores = torch.randn(1000, 16) * 1024 ** 0.5 / scale
    scores.requires_grad_()
    scores.softmax(-1)[:, 0].sum().backward()
    print(name, f"{scores.grad.abs().mean():.5f}")
```

<pre class="gl-out" markdown="0"><code>raw 0.00030
divided 0.00698</code></pre>

These two numbers are the average size of the gradient, that is, how strongly the result reacts to small changes in the scores. With the division it is 23 times larger, so the model has something to learn from.

## The formula

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

$$Q$$, $$K$$ and $$V$$ are the queries, keys and values of all the words, put together in tables. $$d_k$$ is how many numbers one query has. The product $$QK^\top$$ is a table of the scores of all the pairs of words. The sign ⊤ means that the rows of a table have been turned into columns.

In the first transformer every [head](/glossary/multi-head-attention/) worked with queries of 64 numbers, so the scores were divided by 8.

## In PyTorch

The function `F.scaled_dot_product_attention(q, k, v)` does the whole calculation, the division included. It also chooses a fast method, such as [FlashAttention](/glossary/flash-attention/). If you have already divided the queries yourself, pass `scale=1`, or PyTorch will divide them again.

## When the root is not enough

The calculation with the root assumes that the numbers in the vectors are spread around zero by about one. During training they can grow, and then the scores become too large again.

This happened at Google with models for images that had around 8 billion parameters. After a few thousand steps their error suddenly shot up. It helped to even out the queries and keys before multiplying them, so that their numbers were always of about the same size. After that even a model with 22 billion parameters could be trained. This is called QK-norm, and the language models Qwen3 and Gemma 3 use it too.
