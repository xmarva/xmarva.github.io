---
layout: term
permalink: /glossary/paged-attention/
term: paged-attention
title: "PagedAttention"
aka: "Paged attention, paged KV cache"
seo_title: "PagedAttention, how a server fits in more answers"
seo_description: "PagedAttention gives out the memory of a language model in small pages as an answer grows. Why it holds several times more people, with a simulation in Python."
answer: "PagedAttention is a way of storing what a language model remembers about the texts it is writing. For each text it keeps a cache, tables of numbers that grow with every word. Formerly room was set aside at once for the longest possible text, and most of it stood empty. PagedAttention cuts the memory into small pages and gives them out one by one as the text grows. So several times more answers fit into the same memory."
draw:
  label: "How many texts fit into the same memory at once. 19 if room is kept for the longest text, 88 with pages of 16 tokens."
  rows:
    - { name: "room for the longest", width: 22, text: "19", rest: true }
    - { name: "pages", width: 100, text: "88" }
  note: "How many texts of 50 to 800 tokens, that is, words and pieces of words, fit into a memory for 40,000. First 2,048 were set aside for each text, then pages of 16 were given out as needed."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "How the cache is cut into pages and what one can calculate from this"
sources:
  - "Kwon, W., Li, Z., Zhuang, S., et al. (2023). [Efficient memory management for large language model serving with PagedAttention](https://arxiv.org/abs/2309.06180). SOSP."
near: [kv-cache, vllm, continuous-batching, prompt-caching]
og_image: https://modelsofmind.com/assets/img/glossary/card-paged-attention.png
og_image_alt: "PagedAttention, how a server fits in more answers"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Where the memory goes

When a language model continues a text, it needs the numbers it calculated for all the previous words. It stores them in the [KV cache](/glossary/kv-cache/). For the language model Llama 3.1 with 8 billion weights, the numbers it learned, this is 128 kilobytes for each [token](/glossary/token/), a word or a piece of a word. An answer of a thousand tokens needs 128 megabytes.

The server doesn’t know beforehand how long an answer will be. It used to set aside room for the longest, say, 2,048 tokens. If the answer had 300, the rest of the room stood empty until the end, and nobody else could use it.

## How pages help

Operating systems solved the same problem with the memory of computers in the 1960s. A program sees one continuous piece of memory, and in fact it lies in small pages in different places, and a table says where each page is.

PagedAttention does the same with the cache. The memory is cut into pages of 16 tokens each. When a text has filled a page, it gets another free one, wherever it is. When the answer is finished, all its pages become free at once. The table of pages shows the model where to look for the numbers.

## How much more fits in

Let us count it. There is a memory for 40,000 tokens and many texts of 50 to 800 tokens. We put them in one after another while there is room.

```python
import math
import random

random.seed(0)
memory = 40_000                         # tokens for which the cache has room
limit, page = 2048, 16                  # the longest answer allowed and the size of a page
lengths = [random.randint(50, 800) for _ in range(1000)]    # how long the texts really are

def fits(place):                        # how many texts go into the memory
    used = count = tokens = 0
    for n in lengths:
        if used + place(n) > memory:
            break
        used, count, tokens = used + place(n), count + 1, tokens + n
    return count, tokens / memory

for name, place in (("room for the longest", lambda n: limit),
                    ("pages of 16 tokens", lambda n: math.ceil(n / page) * page)):
    count, share = fits(place)
    print(f"{name:21} {count:3} texts at once   {share:4.0%} of the memory holds something")
```

<pre class="gl-out" markdown="0"><code>room for the longest   19 texts at once    19% of the memory holds something
pages of 16 tokens     88 texts at once    98% of the memory holds something</code></pre>

If 2,048 tokens are kept for each, 19 texts fit in, and only 19% of the memory holds something. With pages there are 88 texts, and 98% is in use. Only the last page of each text may be partly empty, which is no more than 15 tokens.

In real systems it was much the same. In the paper about PagedAttention its authors measured earlier servers and found that only 20.4–38.2% of the cache memory held anything useful.

## One page for several texts

Pages have another advantage. If a hundred people talk to a bot with the same instruction at the beginning, the numbers for this instruction are the same. The pages can be stored once, and all the tables will point to them. When a text wants to change a shared page, a copy is made for it.

The same helps when a model writes several answers to one question. Everything before the first difference is stored once.

## Where it is used

Woosuk Kwon and colleagues from the University of California, Berkeley, described the method in 2023 and built the server [vLLM](/glossary/vllm/) on it. With the same waiting time it handled 2–4 times more requests than the best systems of that time. Together with [continuous batching](/glossary/continuous-batching/) it is now used in the most popular servers for language models.

If memory runs out all the same, the server puts off one of the answers and gives its pages to the others. The numbers it has lost can be calculated again later from the text itself.
