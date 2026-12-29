---
layout: term
permalink: /glossary/kv-cache/
term: kv-cache
title: KV cache
aka: Key–value cache
seo_title: KV cache explained, how it works and what it weighs
seo_description: "What a KV cache is and why a model writes four times slower without one. The memory formula, a measurement on GPT-2, ways to shrink it and a picture."
answer: A KV cache keeps the keys and values of the tokens, words and pieces of words, that a model has already read. The key and the value are two vectors that attention computes for every token, so that later tokens can take from it what they need. So at each step the model computes one new token and takes all the rest from memory. It pays for this with the memory of the graphics card.
play:
  words: [Once, upon, a, time, a, model, wrote, "…"]
  without: Without a cache
  with: With a cache
  step: Step
  counted: Tokens computed
  kept: Kept in memory
  long: For an answer of 1,000 tokens
  note: Each row is one step of writing. The model computes the violet cells and takes the grey ones from memory.
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Memory, speed and everything invented around the cache"
  - url: /blog/2026/transformer-architectures-08-kv/
    why: "How the cache is made four times smaller, and smaller still"
sources:
  - "Pope, R., Douglas, S., Chowdhery, A., Devlin, J., Bradbury, J., Levskaya, A., Heek, J., Xiao, K., Agrawal, S., & Dean, J. (2022). [Efficiently scaling transformer inference](https://arxiv.org/abs/2211.05102). MLSys 2023."
  - "Shazeer, N. (2019). [Fast transformer decoding: one write-head is all you need](https://arxiv.org/abs/1911.02150). arXiv."
  - "Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). [GQA: training generalized multi-query transformer models from multi-head checkpoints](https://arxiv.org/abs/2305.13245). EMNLP."
  - "DeepSeek-AI (2024). [DeepSeek-V2: a strong, economical, and efficient mixture-of-experts language model](https://arxiv.org/abs/2405.04434). arXiv."
near: [causal-mask, grouped-query-attention, latent-attention, prefill]
og_image: https://modelsofmind.com/assets/img/glossary/card-kv-cache.png
og_image_alt: KV cache explained, how it works and what it weighs
last_modified_at: 2026-12-29
---

{% include glossary/kv-cache.liquid %}

## How much time it saves

```python
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
prompt = tokenizer("Once upon a time", return_tensors="pt")

answers = []
for cache in (True, False):
    start = time.time()
    answers.append(model.generate(**prompt, max_new_tokens=400, min_new_tokens=400,
                                  do_sample=False, use_cache=cache, pad_token_id=50256))
    print(f"use_cache={cache}: {time.time() - start:.1f} s")
print("same text:", torch.equal(*answers))
```

<pre class="gl-out" markdown="0"><code>use_cache=True: 9.4 s
use_cache=False: 39.7 s
same text: True</code></pre>

The answer is the same to the last token, and it came four times sooner. On a T4 card, Qwen2.5 with a billion and a half parameters writes 1,024 tokens in 38 seconds with the cache and in 160 without it. The longer the answer, the wider the gap.

## How much it weighs

$$\text{bytes per token} = 2 \cdot L \cdot H_{kv} \cdot d_{\text{head}} \cdot b$$

The 2 stands for keys and values, $$L$$ is the number of layers, $$H_{kv}$$ the number of [heads of attention](/glossary/multi-head-attention/) with [keys and values](/glossary/query-key-value/) of their own, $$d_{\text{head}}$$ how many numbers one such key or value has and $$b$$ the bytes per number. For Llama 3.1 70B that is $$2 \cdot 80 \cdot 8 \cdot 128 \cdot 2 = 327{,}680$$ bytes, or 320 KiB for every token. A conversation of 128 thousand tokens takes 40 GiB, half the memory of an H100 graphics card. For other models there is the [KV cache calculator](/tools/kv-cache-calculator/).

## How it is made smaller

| Method | What it does |
|---|---|
| [Grouped-query attention](/glossary/grouped-query-attention/), GQA | several heads share the same keys and values |
| [Latent attention](/glossary/latent-attention/), MLA | one compressed vector is kept per token, and the keys and values are made from it |
| [Sliding window](/glossary/sliding-window-attention/) | distant tokens are forgotten |
| Quantization | each number takes fewer bytes |

## Why the past needn’t be computed again

It all rests on the [causal mask](/glossary/causal-mask/). An early token doesn’t see the later ones, so its key and value don’t depend on what is written next. In BERT, a model that reads a text in both directions at once, every token looks at all the others, and the trick wouldn’t work there. A new word would change everything before it.
