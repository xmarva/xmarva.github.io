---
layout: term
permalink: /glossary/grouped-query-attention/
term: grouped-query-attention
title: "Grouped-query attention"
aka: "GQA, and its extreme case, multi-query attention (MQA)"
seo_title: "Grouped-query attention (GQA) and what it saves"
seo_description: "How several heads of attention share one set of keys and values, how many gigabytes that saves in Llama 3.1, and why a trained model can’t just be converted."
answer: "The attention of a language model has several heads, and each head usually has keys and values of its own. In grouped-query attention several heads share one set. The model then needs several times less memory while it writes, and the quality hardly changes."
draw:
  label: "The KV cache of Llama 3.1 70B for 128,000 tokens. 336 GB with a set per head, 42 GB with eight sets as in the real model, 5 GB with a single set."
  rows:
    - { name: "64 sets", width: 100, text: "336 GB" }
    - { name: "8 sets", width: 12.5, text: "42 GB" }
    - { name: "1 set", width: 1.6, text: "5 GB" }
  note: "The model stores the keys and values of everything it has read in a memory called the KV cache. The bars show how much of it Llama 3.1 70B needs for one conversation of 128,000 tokens. The real model has 64 heads and eight sets of keys and values. The other two bars show what it would need with a set for every head and with one set for all."
lessons:
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "Grouped-query attention in code, and what ten modern models use"
  - url: /blog/2026/transformer-architectures-08-kv/
    why: "How much memory the KV cache takes and how it is made smaller"
sources:
  - "Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). [GQA: training generalized multi-query transformer models from multi-head checkpoints](https://arxiv.org/abs/2305.13245). EMNLP."
  - "Shazeer, N. (2019). [Fast transformer decoding: one write-head is all you need](https://arxiv.org/abs/1911.02150). arXiv."
  - "Grattafiori, A., Dubey, A., Jauhri, A., et al. (2024). [The Llama 3 herd of models](https://arxiv.org/abs/2407.21783). arXiv."
near: [kv-cache, latent-attention, multi-head-attention, sliding-window-attention]
og_image: https://modelsofmind.com/assets/img/glossary/card-grouped-query-attention.png
og_image_alt: "Grouped-query attention (GQA) and what it saves"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## An archive with too many catalogues

Imagine an archive with 64 researchers, each of whom has a personal catalogue of the same boxes. The catalogues take up more room than the boxes. If every eight people share one catalogue, eight times less room is needed, and everybody can still ask questions of their own.

The researchers here are the [heads of attention](/glossary/multi-head-attention/), the catalogue is the [keys and values](/glossary/query-key-value/), and the questions are the queries. Every head still has queries of its own. The queries of the heads that use one set of keys and values form a group, hence the name.

This is how much memory the sharing saves in real models.

```python
import json
from huggingface_hub import hf_hub_download

def gigabytes(model, tokens=128_000):
    c = json.load(open(hf_hub_download(model, "config.json")))
    heads, shared = c["num_attention_heads"], c.get("num_key_value_heads", c["num_attention_heads"])
    size = c.get("head_dim") or c["hidden_size"] // heads
    cache = lambda kv: 2 * c["num_hidden_layers"] * kv * size * 2 * tokens / 1e9   # 2 bytes a number
    return heads, shared, round(cache(shared), 1), round(cache(heads), 1)

for model in ("unsloth/Meta-Llama-3.1-8B", "unsloth/Meta-Llama-3.1-70B", "Qwen/Qwen3-0.6B"):
    print(model.split("/")[1], *gigabytes(model))
```

<pre class="gl-out" markdown="0"><code>Meta-Llama-3.1-8B 32 8 16.8 67.1
Meta-Llama-3.1-70B 64 8 41.9 335.5
Qwen3-0.6B 16 8 14.7 29.4</code></pre>

Each line gives the model, the number of heads, the number of sets of keys and values, the size of the cache for 128,000 tokens in gigabytes, and the size it would have with a set for every head. For the model with 70 billion parameters that is 42 GB in place of 336. And this is the memory for a single conversation.

## Why it also makes the model faster

For every new token the model reads the whole [KV cache](/glossary/kv-cache/) again. There is little to compute at that moment, so the graphics card spends most of its time waiting for data to arrive from memory. The smaller the cache, the shorter the wait, and the faster the model writes.

## In PyTorch

```python
import torch
import torch.nn.functional as F

q = torch.randn(1, 8, 5, 16)              # eight heads with questions
k = torch.randn(1, 2, 5, 16)              # two sets of keys for all of them
v = torch.randn(1, 2, 5, 16)

group = q.shape[1] // k.shape[1]          # four heads read one set
ours = F.scaled_dot_product_attention(q, k.repeat_interleave(group, dim=1),
                                      v.repeat_interleave(group, dim=1), is_causal=True)
theirs = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
print(ours.shape, torch.allclose(ours, theirs, atol=1e-6))
```

<pre class="gl-out" markdown="0"><code>torch.Size([1, 8, 5, 16]) True</code></pre>

There are eight heads here and two sets of keys and values. In the first calculation we copy each set for the four heads that share it. The second one, with `enable_gqa=True`, does without the copies. The output begins with the size of the result, one text, eight heads, five tokens and sixteen numbers for each. `True` at the end means that the results are the same.

## Why not one set for everybody

This is how it all began. In 2019 Noam Shazeer left a single set for all the heads and called it multi-query attention, or MQA. The cache became as small as it can be, but the quality dropped a little. In 2023 Joshua Ainslie and colleagues at Google compared three versions of the language model T5.

| Sets of keys and values | Average score | Seconds per example |
|---|---|---|
| one for every head | 47.2 | 1.51 |
| eight | 47.1 | 0.28 |
| one for all | 46.6 | 0.24 |

The score is an average over several tasks, such as summaries, translation and answers to questions, and higher is better. With eight sets the model is almost as fast as with one and almost as good as with a set for every head. Most open language models now have something in between.

## Can a finished model be converted

In the [lesson on modern language models](/blog/2026/transformer-architectures-06-modern/) we took the finished GPT-2, put its heads in pairs and replaced the keys and values of each pair with their average. The model almost stopped understanding text. Its [perplexity](/glossary/perplexity/), which shows how badly a model predicts a text, rose from 33 to 728. The heads of a pair look for different things, and an average of their keys suits neither of them.

Ainslie and colleagues also started from an average, but then they went on training the model for another 5% of the original amount of computation, and the quality came back. The makers of Llama 3, Mistral and Qwen do it in a simpler way and train their models with groups from the start.
