---
layout: term
permalink: /glossary/latent-attention/
term: latent-attention
title: "Latent attention"
aka: "Multi-head latent attention, MLA"
seo_title: "Multi-head latent attention (MLA), DeepSeek’s small cache"
seo_description: "How DeepSeek stores 576 numbers per token where ordinary attention would need 32,768. Multi-head latent attention in plain words, with formulas and code."
answer: "Latent attention stores one short vector for every token (a word or a piece of a word) and works out the keys and values of all the heads from it. This is why DeepSeek-V3, a huge model with 128 heads, needs about half the memory per token of the small Llama 3.1 8B."
draw:
  label: "Cache per token. DeepSeek 67B keeps 380 KiB, Llama 3.1 8B 128, DeepSeek-V3 69, MiniCPM3 4B 35."
  rows:
    - { name: "DeepSeek 67B", width: 100, text: "380 KiB" }
    - { name: "Llama 3.1 8B", width: 33.7, text: "128 KiB" }
    - { name: "DeepSeek-V3", width: 18, text: "69 KiB" }
    - { name: "MiniCPM3 4B", width: 9.2, text: "35 KiB" }
  note: "How much memory the model has to add for every token it reads, counted from the models’ config files. DeepSeek-V3 and MiniCPM3 use latent attention. In the other two, groups of heads share keys and values. One KiB is 1,024 bytes."
lessons:
  - url: /blog/2026/transformer-architectures-08-kv/
    why: "Latent attention written in code, on the model MiniCPM3"
  - url: /blog/2026/hybrid-attention/
    why: "Models that use latent attention together with linear attention"
sources:
  - "DeepSeek-AI (2024). [DeepSeek-V2: a strong, economical, and efficient mixture-of-experts language model](https://arxiv.org/abs/2405.04434). arXiv."
  - "DeepSeek-AI (2024). [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437). arXiv."
  - "Meng, F., Tang, P., Tang, X., Yao, Z., Sun, X., & Zhang, M. (2025). [TransMLA: multi-head latent attention is all you need](https://arxiv.org/abs/2502.07864). arXiv."
near: [grouped-query-attention, kv-cache, rope, lora]
og_image: https://modelsofmind.com/assets/img/glossary/card-latent-attention.png
og_image_alt: "Multi-head latent attention (MLA), DeepSeek’s small cache"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## One summary for 128 readers

When a model writes, it needs the keys and values of all the earlier words at every step. So it keeps them in a memory called the [KV cache](/glossary/kv-cache/). Every head of attention has its own, and the more heads there are, the more has to be stored.

Imagine a lecture whose content 128 people need, and each of them is interested in something different. You can print a separate text for everyone. You can print one text for every eight people, and this is how [grouped-query attention](/glossary/grouped-query-attention/) works. Or you can write one short summary from which each person works out what they need.

Latent attention does the last of these. The people are the [heads](/glossary/multi-head-attention/) of the model. The summary is a vector $$c$$ of 512 numbers, which the layer stores for every token. When a head needs [the key or the value](/glossary/query-key-value/) of the token, it multiplies $$c$$ by a matrix of its own, $$W^{UK}$$ for the key and $$W^{UV}$$ for the value. The matrices are learned in training.

$$k = c\,W^{UK} \qquad v = c\,W^{UV}$$

One layer of DeepSeek-V3 has 128 heads, and each has a key and a value of 128 numbers. To store them all, the layer would need 128 × 128 × 2, that is 32,768 numbers per token. With latent attention it stores 576, the 512 numbers of the vector $$c$$ and another 64 described below.

## How to avoid extra work

It may seem that the saved memory has to be paid for with time, since for every new word the keys of all the earlier words have to be worked out again. There is a way around this. To compare a query $$q$$ with a key, attention multiplies them, and the brackets in a product can be moved.

$$q\,(c\,W^{UK})^\top = (q\,W^{UK\top})\,c^\top$$

On the left, the key of every earlier word is worked out first and then compared with the query. On the right, the matrix is applied to the query, only once, and the result is compared with the short vectors as they are. The sign ⊤ means that the rows of a table have been turned into columns.

```python
import torch

torch.manual_seed(0)
heads, size, small = 128, 128, 512              # the numbers of DeepSeek-V3
latent = torch.randn(10, small)                 # what the cache keeps for ten tokens
W_uk = torch.randn(small, size) / size          # unpacks the keys of one head
query = torch.randn(size)

unpacked = (latent @ W_uk) @ query              # rebuild every key, then compare
direct = latent @ (W_uk @ query)                # turn the query round, then compare
print(torch.allclose(unpacked, direct, atol=1e-4))
print("numbers per token and layer:", 2 * heads * size, "or", small + 64)
```

<pre class="gl-out" markdown="0"><code>True
numbers per token and layer: 32768 or 576</code></pre>

`True` means that both ways give the same answer. The second line says how many numbers per token one layer would have to keep with ordinary attention and with latent attention.

The values are treated in a similar way. The short vectors are first added up in the right shares, and then the sum is multiplied by $$W^{UV}$$, only once.

## Why 576 and what the other 64 are for

The short vector has 512 numbers, and the layer stores 576. The other 64 keep the order of the words.

Usually the place of a word is written into its key with [RoPE](/blog/2026/transformers-from-scratch-05-llama/#8-rotary-position-embeddings), which turns the key by an angle that depends on the place. In latent attention such a turn would stand between the query and the short vector, a different one for every place, and the brackets could no longer be moved. So DeepSeek keeps the position of the word separately, in a small key of 64 numbers shared by all the heads.

## How much memory it saves

| Model | Heads | Numbers per token in one layer | Layers |
|---|---|---|---|
| DeepSeek 67B | 64 in eight groups | 2,048 | 95 |
| Llama 3.1 8B | 32 in eight groups | 2,048 | 32 |
| DeepSeek-V3 | 128 | 576 | 61 |
| MiniCPM3 4B | 40 | 288 | 62 |

To get the memory for one token, multiply the number of numbers by the number of layers and by the two bytes that each number takes. For DeepSeek-V3 this is 576 × 61 × 2, about 69 KiB. The picture at the top of the page shows the same values.

With groups of heads in place of latent attention, DeepSeek-V3 would have to divide its 128 heads into just two groups to get by with so little memory. In the experiments of its authors, the quality with latent attention was even better than with ordinary attention, where every head has keys and values of its own.

## Which models use it

DeepSeek-V2, V3 and R1, Kimi K2 and MiniCPM3 have latent attention. Most other models share keys and values within groups of heads, because this is simpler and nearly every program for running models supports it. In 2025 Fanxu Meng and colleagues showed how to turn a finished model with groups into a model with latent attention.
