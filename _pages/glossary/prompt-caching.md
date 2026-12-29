---
layout: term
permalink: /glossary/prompt-caching/
term: prompt-caching
title: Prompt caching
aka: Prefix caching, context caching
seo_title: Prompt caching, why a repeated prompt costs a tenth
seo_description: "How prompt caching works, why one changed line at the top wipes everything, and in what order to build a prompt. A picture that counts the price, and code."
answer: Before it answers, a model processes the whole prompt. When two prompts begin alike, the common beginning has to be processed only once. The second time the finished result is read from memory, which is faster and cheaper. Change one letter, and everything after it is computed anew.
play:
  parts:
    - { name: Tools, about: "3,000 tokens", tokens: 3000 }
    - { name: Instructions, about: "2,000 tokens", tokens: 2000 }
    - { name: Documents, about: "40,000 tokens", tokens: 40000 }
    - { name: Conversation, about: "5,000 tokens", tokens: 5000 }
    - { name: New question, about: 200 tokens, tokens: 200 }
  kept: from the cache
  changed: changed
  after: computed anew
  read: From the cache
  anew: Computed anew
  price: Price of the request, without a cache it is 100%
  note: Click the part that has changed. The prices are those of the Claude API, where a read from the cache costs 0.1 of the usual price and a write 1.25.
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Where the KV cache comes from and how much memory it eats"
  - url: /blog/2026/transformer-architectures-08-kv/
    why: "The KV cache line by line, on real models"
sources:
  - "Anthropic. [Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching). Claude API documentation."
  - "vLLM. [Automatic prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching.html)."
  - "Kwon, W., Li, Z., Zhuang, S., et al. (2023). [Efficient memory management for large language model serving with PagedAttention](https://arxiv.org/abs/2309.06180). SOSP."
near: [kv-cache, prefill, time-to-first-token, paged-attention]
og_image: https://modelsofmind.com/assets/img/glossary/card-prompt-caching.png
og_image_alt: Prompt caching, why a repeated prompt costs a tenth
last_modified_at: 2026-12-29
---

{% include glossary/prompt-caching.liquid %}

## Why the beginning decides everything

A model reads from left to right. For every token it computes sets of numbers called the [key and the value](/glossary/query-key-value/), and they depend only on this token and on the text before it. So they can be stored and used again as long as the beginning matches to the last character.

The model keeps these numbers during a single answer anyway, and that is called the [KV cache](/glossary/kv-cache/). With prompt caching they are kept for the next requests too.

```python
PRICE = 5.00                      # dollars per million input tokens, put your model's price here
WRITE, READ = 1.25, 0.10          # multipliers for writing to the cache and reading from it

def bill(prefix, question, requests, cached):
    if not cached:
        return requests * (prefix + question) * PRICE / 1e6
    return ((prefix * (WRITE + READ * (requests - 1))) + requests * question) * PRICE / 1e6

for requests in (1, 2, 10, 100):
    print(requests, f"${bill(50_000, 200, requests, False):.2f}", f"${bill(50_000, 200, requests, True):.2f}")
```

<pre class="gl-out" markdown="0"><code>1 $0.25 $0.31
2 $0.50 $0.34
10 $2.51 $0.55
100 $25.10 $2.89</code></pre>

The common beginning here is 50,000 tokens, a question 200, and a million tokens costs 5 dollars. Every line gives the number of requests, the price without a cache and the price with one. Writing the beginning to the cache costs more than processing it once without a cache, so caching for a single request doesn’t pay. The second one already covers it, and a hundred come out almost nine times cheaper.

## How to build a prompt

1. First what never changes, the instructions and the descriptions of the [tools](/glossary/mcp/#tool-calling) the model can call.
2. Then the documents.
3. Then the conversation, which only grows.
4. The question at the very end.

What ruins a cache most often is a date in the first line. As soon as it changes, everything after it has to be processed anew. The same happens when the tools come in a different order each time.

## Where to find it

| Where | How to turn it on | How long it lives |
|---|---|---|
| Claude API | mark a place in the prompt or let it work automatically | 5 minutes or an hour |
| vLLM, a program for running models on your own server | it is on by default | as long as there is memory |
