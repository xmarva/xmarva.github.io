---
layout: term
permalink: /glossary/linear-attention/
term: linear-attention
title: "Linear attention"
aka: "Linear transformers, fast weight programmers"
seo_title: "Linear attention, how it works and what it forgets"
seo_description: "How moving a pair of brackets makes attention hundreds of times cheaper, why the memory then has a fixed size and how many facts fit in it. Formulas and code."
answer: "Linear attention gathers everything it has read into one table of a fixed size. Every new word therefore takes the same time, and the time for the whole text grows in proportion to its length, that is linearly. The drawback is that the room in the table is limited, and when there is too much in it, the model starts to mix things up."
draw:
  label: "How many stored pairs a memory of 64 by 64 numbers returns correctly. All of them at 16 and at 64 pairs, 75% at 256, 9% at 1,024."
  rows:
    - { name: "16 pairs", width: 100, text: "100%" }
    - { name: "64 pairs", width: 100, text: "100%" }
    - { name: "256 pairs", width: 75, text: "75%" }
    - { name: "1,024 pairs", width: 9, text: "9%" }
  note: "A model stores every word as a pair. The key helps to find the word, and the value is what it passes on. We stored such pairs in a table of 64 × 64 numbers and then asked for every value by its key. The bars show how many values came back right. The more pairs in the table, the harder it is to tell them apart."
lessons:
  - url: /blog/2026/hybrid-attention/
    why: "From linear attention to Qwen3-Next and Kimi Linear, with experiments"
  - url: /blog/2026/transformer-architectures-10-mamba/
    why: "Mamba, another layer with a memory of constant size"
sources:
  - "Katharopoulos, A., Vyas, A., Pappas, N., & Fleuret, F. (2020). [Transformers are RNNs: fast autoregressive transformers with linear attention](https://arxiv.org/abs/2006.16236). ICML."
  - "Schlag, I., Irie, K., & Schmidhuber, J. (2021). [Linear transformers are secretly fast weight programmers](https://arxiv.org/abs/2102.11174). ICML."
  - "Yang, S., Kautz, J., & Hatamizadeh, A. (2025). [Gated delta networks: improving Mamba2 with delta rule](https://arxiv.org/abs/2412.06464). ICLR."
  - "Choromanski, K., Likhosherstov, V., Dohan, D., et al. (2021). [Rethinking attention with Performers](https://arxiv.org/abs/2009.14794). ICLR."
near: [hybrid-attention, mamba, softmax, flash-attention]
og_image: https://modelsofmind.com/assets/img/glossary/card-linear-attention.png
og_image_alt: "Linear attention, how it works and what it forgets"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Moving the brackets

The result of a multiplication doesn’t depend on where the brackets are. This is true of tables of numbers too, but the amount of work can differ hundreds of times.

$$(QK^\top)\,V = Q\,(K^\top V)$$

$$Q$$, $$K$$ and $$V$$ are tables with [the query, the key and the value](/glossary/query-key-value/) of every word. The sign ⊤ means that the rows of a table have been turned into columns. On the left, every word is first compared with every other. For 16,000 words this makes a table of 256 million cells. On the right, the first thing to be computed is a small table whose size depends only on how many numbers a key and a value have. If they have 64 each, that is 4,096 cells for a text of any length.

```python
import time
import torch

torch.manual_seed(0)
n, d = 16_000, 64
q, k, v = (torch.rand(n, d, dtype=torch.float64) for _ in range(3))    # features, all positive

start = time.time()
slow = (q @ k.T) @ v                           # a table of 16,000 × 16,000 first
middle = time.time()
fast = q @ (k.T @ v)                           # a table of 64 × 64 first
print(f"{middle - start:.2f} s and {time.time() - middle:.4f} s")
print("same answer:", torch.allclose(slow, fast))
```

<pre class="gl-out" markdown="0"><code>1.42 s and 0.0058 s
same answer: True</code></pre>

The first number is the time for the brackets on the left, the second for the brackets on the right. The answer is the same, and the work took about 250 times less time.

In ordinary [attention](/glossary/self-attention/), with which every word gathers information about the others, this can’t be done, because [softmax](/glossary/softmax/) stands between $$QK^\top$$ and $$V$$. In 2020 Angelos Katharopoulos and colleagues replaced it with a simple function $$\phi$$, which makes all the numbers positive. It is applied to the queries and to the keys separately. After that the brackets can be moved.

## A memory of constant size

The small table can be built up word by word. Let us call it $$S$$. For every new word the product of its key and its value is added to the table.

$$S_t = S_{t-1} + \phi(k_t)\,v_t^\top$$

Here $$k_t$$ and $$v_t$$ are the key and the value of word number $$t$$, and $$S_t$$ is the table after this word. To find something in this memory, the query is multiplied by $$S$$. The earlier words don’t have to be stored one by one, and a whole book takes as much room as a single sentence.

But the room in $$S$$ doesn’t grow either. It is like a notebook with one page, where new notes have to be written over the old ones. Let us check how many pairs can still be told apart.

```python
import torch
from torch.nn.functional import normalize

torch.manual_seed(0)
def recall(pairs, d=64, tries=20):
    right = 0
    for _ in range(tries):
        keys, values = (normalize(torch.randn(pairs, d), dim=1) for _ in range(2))
        memory = keys.T @ values                             # every pair in one 64 × 64 matrix
        answers = (keys @ memory) @ values.T                 # ask for each key again
        right += (answers.argmax(1) == torch.arange(pairs)).float().mean().item()
    return right / tries

for pairs in (16, 64, 256, 1024):
    print(pairs, f"{recall(pairs):.0%}")
```

<pre class="gl-out" markdown="0"><code>16 100%
64 100%
256 75%
1024 9%</code></pre>

Every line gives the number of pairs and the share of values that came back right. Up to 64 pairs there are no mistakes. With 256 every fourth answer is wrong, and with 1,024 only 9% are right. Ordinary attention would find them all, because it stores each pair separately. It pays for this with memory, which grows with the text.

## How the memory is improved

One way is to replace old notes. Before it writes a new value, the layer looks at what is already stored under this key and adds only the difference. The new value then takes the place of the old one. This is how DeltaNet, a kind of linear attention, works.

Another way is to weaken the old notes a little at every step, which makes room for the new ones. Gated DeltaNet does both, and it is used in the language model Qwen3-Next.

The third way is to leave a few layers of ordinary attention in the model. They remember everything exactly. This is called [hybrid attention](/glossary/hybrid-attention/).

## How it differs from similar methods

[FlashAttention](/glossary/flash-attention/) saves memory too, but it computes ordinary attention and compares every word with every other. [A sliding window](/glossary/sliding-window-attention/) remembers the last words exactly and doesn’t see the earlier ones at all. Linear attention keeps something of the whole text, but only approximately. [Mamba](/blog/2026/transformer-architectures-10-mamba/#3-selectivity) is close to it. It also has a memory of constant size, which is arranged in another way.
