---
layout: term
permalink: /glossary/prefill/
term: prefill
title: "Prefill"
aka: "Prompt processing, prefill phase"
seo_title: "Prefill in LLMs, what happens before the first word"
seo_description: "Prefill is the stage when a language model reads the whole prompt before it writes. Why it is fast, why long prompts make you wait, measured on GPT-2 in Python."
answer: "Prefill is the first stage of a language model’s work on a request. The model reads the whole prompt, the text of the request, and stores the numbers it will need for the answer. Only after that does the first word appear. All the words of the prompt are processed at the same time, so reading goes much faster than writing. But the longer the prompt, the longer the wait for the first word."
draw:
  label: "Time to read 400 tokens. All together 0.20 seconds, one by one 7.23 seconds."
  rows:
    - { name: "all together", width: 3, text: "0.20 s" }
    - { name: "one by one", width: 100, text: "7.23 s", rest: true }
  note: "How long GPT-2, a small language model, took on an ordinary computer to read a text of 400 tokens, that is, words and pieces of words. First it read them all at the same time, then one after another."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Two stages of one request and why a server treats them differently"
sources:
  - "Pope, R., Douglas, S., Chowdhery, A., et al. (2022). [Efficiently scaling transformer inference](https://arxiv.org/abs/2211.05102). MLSys 2023."
  - "Zhong, Y., Liu, S., Chen, J., et al. (2024). [DistServe: disaggregating prefill and decoding for goodput-optimized large language model serving](https://arxiv.org/abs/2401.09670). OSDI."
near: [kv-cache, time-to-first-token, speculative-decoding, context-window]
og_image: https://modelsofmind.com/assets/img/glossary/card-prefill.png
og_image_alt: "Prefill in LLMs, what happens before the first word"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Two stages of one answer

You have sent a language model a long document and asked for a summary. At first nothing happens for a moment, and then words appear one after another. These are two different stages.

At the first one, prefill, the model reads the document. At the second one, which is called decoding, it writes the answer [token](/glossary/token/) by token. A token is a word or a piece of a word.

At the second stage the tokens can’t be processed together. Each new one depends on the one before it, and that one isn’t known until it is written. At the first stage the whole text is already there, so nothing has to wait.

## How much time this saves

Let us measure it. GPT-2, a small language model from 2019, reads a piece of Python’s manual, first all at once and then token by token, as it does when writing.

```python
import time
import torch
from pydoc_data.topics import topics  # the manual that comes with Python
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
text = tokenizer("\n".join(topics.values())[:20000], return_tensors="pt").input_ids

def seconds(work):  # the best of two tries
    times = []
    for _ in range(2):
        start = time.perf_counter()
        work()
        times.append(time.perf_counter() - start)
    return min(times)

@torch.no_grad()
def together(ids):
    gpt2(ids, use_cache=True)

@torch.no_grad()
def one_by_one(ids):
    cache = None
    for i in range(ids.shape[1]):
        cache = gpt2(ids[:, i:i + 1], past_key_values=cache, use_cache=True).past_key_values

together(text[:, :50])  # to warm up
for length in (50, 150, 400):
    ids = text[:, :length]
    a, b = seconds(lambda: together(ids)), seconds(lambda: one_by_one(ids))
    print(f"{length:3} tokens   all together {a:5.2f} s   one by one {b:5.2f} s")
```

<pre class="gl-out" markdown="0"><code> 50 tokens   all together  0.06 s   one by one  0.85 s
150 tokens   all together  0.09 s   one by one  2.62 s
400 tokens   all together  0.20 s   one by one  7.23 s</code></pre>

For 400 tokens the difference is 36 times. The model does the same calculations in both cases. But many small portions of work leave the processor idle more than a single large one, and a graphics processor is made for large ones, so there the difference is usually greater still.

One can also see that with 400 tokens reading takes longer than with 50. For a prompt of a whole book this grows to seconds.

## What is left after prefill

For each token of the prompt the model stores two lists of numbers in each of its [layers](/glossary/feed-forward/), that is, stages of processing. They are called keys and values, and the store is called the [KV cache](/glossary/kv-cache/). When the model writes the answer, it looks at the prompt through this store and doesn’t read the text again.

The store can be kept between requests too. If a thousand questions begin with the same instruction, it is enough to read the instruction once. This is called prompt caching, and with it repeated text costs less and the answer starts sooner.

## Why it matters

**To wait less.** The time to the first word consists mostly of prefill and of waiting in a queue. If your service answers slowly, look first at the length of the prompt.

**For the price.** One token of a prompt is usually cheaper than one token of an answer, because the processor is used more fully while reading.

**For the server.** While the model reads somebody’s long document, the answers of other people may freeze. So servers cut long prompts into parts and read them between the steps of writing, or give the two stages to different computers.

## Another meaning

The word *prefill* is also used for a different thing, when a developer writes the beginning of the answer for the model. For example, if the answer has been started with a curly bracket, the model will most likely continue in the JSON format, the usual way of recording data for programs.
