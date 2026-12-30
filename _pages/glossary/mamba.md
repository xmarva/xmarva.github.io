---
layout: term
permalink: /glossary/mamba/
term: mamba
title: "Mamba"
aka: "Selective state space model"
seo_title: "Mamba, a language model with a memory of fixed size"
seo_description: "How Mamba reads a text without attention, why its memory doesn’t grow, how it chooses what to remember, and what it does worse than a transformer."
answer: "Mamba is a language model that works without attention, the mechanism with which GPT and similar models look back at all the earlier words. Mamba keeps a summary of what it has read, a list of numbers whose length never changes, and updates it after every word. So a long text takes no more memory than a short one. The price is that Mamba is worse at repeating exact details. Albert Gu and Tri Dao published it in December 2023."
draw:
  label: "Memory for a text that has been read. With attention 37 megabytes after 1,000 tokens and 369 after 10,000. Mamba needs 1.5 megabytes in both cases."
  rows:
    - { name: "attention, 1,000", width: 10, text: "37 MB", rest: true }
    - { name: "attention, 10,000", width: 100, text: "369 MB", rest: true }
    - { name: "Mamba, 1,000", width: 1, text: "1.5 MB" }
    - { name: "Mamba, 10,000", width: 1, text: "1.5 MB" }
  note: "How much memory a model needs for a text of 1,000 and of 10,000 tokens (words and pieces of words). <em>Attention</em> is a model of the size of GPT-2, <em>Mamba</em> is the smallest model of that family."
lessons:
  - url: /blog/2026/transformer-architectures-10-mamba/
    why: "Mamba written in PyTorch, step by step"
  - url: /blog/2026/hybrid-attention/
    why: "Models that combine Mamba-like layers with attention"
sources:
  - "Gu, A., & Dao, T. (2023). [Mamba: linear-time sequence modeling with selective state spaces](https://arxiv.org/abs/2312.00752). arXiv."
  - "Jelassi, S., Brandfonbrener, D., Kakade, S. M., & Malach, E. (2024). [Repeat after me: transformers are better than state space models at copying](https://arxiv.org/abs/2402.01032). ICML."
  - "Lieber, O., Lenz, B., Bata, H., et al. (2024). [Jamba: a hybrid Transformer-Mamba language model](https://arxiv.org/abs/2403.19887). arXiv."
  - "Mistral AI (2024). [Codestral Mamba](https://mistral.ai/news/codestral-mamba). Mistral blog."
near: [state-space-model, hybrid-attention, kv-cache, transformer]
og_image: https://modelsofmind.com/assets/img/glossary/card-mamba.png
og_image_alt: "Mamba, a language model with a memory of fixed size"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## A summary in place of looking back

A language model writes a text token by token, that is, by words and pieces of words. It processes the text in steps, called layers. A [transformer](/glossary/transformer/), the kind of neural network behind GPT, stores two lists of numbers in every layer for each token it has read, and goes through all of them for every new token. This store is called a [KV cache](/glossary/kv-cache/). The longer the text, the more memory and work it takes.

Mamba has a state in each layer, a list of numbers of fixed length. It reads a token, changes the state and moves on to the next one.

```python
from transformers import AutoConfig

mamba = AutoConfig.from_pretrained("state-spaces/mamba-130m-hf")
gpt2 = AutoConfig.from_pretrained("gpt2")

# in every layer 1,536 rows, each of 16 numbers of state and the last 4 inputs
state = mamba.num_hidden_layers * mamba.intermediate_size * (
    mamba.state_size + mamba.conv_kernel)
# for every layer and token: a key and a value of 768 numbers each
per_token = gpt2.n_layer * 2 * gpt2.n_embd

for tokens in (10, 100, 1000, 10_000, 100_000):
    print(f"{tokens:7,} tokens   attention {tokens * per_token * 2 / 1e6:7.1f} MB",
          f"  Mamba {state * 2 / 1e6:.1f} MB")  # 2 bytes for a number
```

<pre class="gl-out" markdown="0"><code>     10 tokens   attention     0.4 MB   Mamba 1.5 MB
    100 tokens   attention     3.7 MB   Mamba 1.5 MB
  1,000 tokens   attention    36.9 MB   Mamba 1.5 MB
 10,000 tokens   attention   368.6 MB   Mamba 1.5 MB
100,000 tokens   attention  3686.4 MB   Mamba 1.5 MB</code></pre>

The program takes the sizes of two models from their settings, GPT-2 with 124 million weights, that is, learned numbers, and the smallest Mamba with 130 million, and counts the memory. The state of Mamba has 1,536 rows of 20 numbers in each of the 24 layers, 737,280 numbers of 2 bytes, and this makes 1.5 MB. GPT-2 itself reads at most 1,024 tokens, so for longer texts the column *attention* shows what a model of its size would need.

## How it chooses what to remember

Mamba is a [state space model](/glossary/state-space-model/). In earlier models of this kind the state was updated in the same way after every token, so an important word faded as fast as an unimportant one. In Mamba every token has a step of its own, which says how much of the state will be replaced.

$$h_t = e^{-\Delta_t}\, h_{t-1} + (1 - e^{-\Delta_t})\, x_t$$

This is a simplified formula, in which the token and the state are one number each. Here $$h_t$$ is the state after token number $$t$$, $$x_t$$ is the new number, and $$\Delta_t$$ is the step. The factor $$e^{-\Delta_t}$$ lies between 0 and 1 and shows how much of the old state is kept. With a step close to zero the state stays as it was. With a large step the new number takes its place.

```python
import math

inputs = [0, 7, 0.4, -0.3, 0.5, 3, -0.2, 0.1, 0.4]
important = [abs(x) > 1 for x in inputs]

def read(steps):
    state = 0
    for x, step in zip(inputs, steps):
        keep = math.exp(-step)  # the part of the state that survives
        state = keep * state + (1 - keep) * x
        yield round(state, 1)

print("input    ", *(f"{x:5}" for x in inputs))
print("same step", *(f"{x:5}" for x in read([0.5] * len(inputs))))
print("selective", *(f"{x:5}" for x in read([5 if i else 0.01 for i in important])))
```

<pre class="gl-out" markdown="0"><code>input         0     7   0.4  -0.3   0.5     3  -0.2   0.1   0.4
same step   0.0   2.8   1.8   1.0   0.8   1.7   0.9   0.6   0.5
selective   0.0   7.0   6.9   6.8   6.8   3.0   3.0   3.0   2.9</code></pre>

In the input 7 and 3 are important and the rest is noise. In the line *same step* the step is the same for every number. The 7 gets into the state only in part, which becomes 2.8, and after three more numbers the state is down to 0.8. In the line *selective* the step is large for important numbers and tiny for noise. The state holds the 7 almost unchanged until the 3 arrives.

We marked the important numbers ourselves, with the rule “larger than 1”. Mamba learns from texts which step to give each token. This is why it is called selective.

## What it does worse

A summary of fixed size can’t hold everything. In 2024 Samy Jelassi and colleagues gave models a phone book in the prompt, the text a model receives, and asked for one of the numbers. When the book was long enough, a transformer with 410 million weights did better than a Mamba with 2.8 billion.

But it is good at continuing a long coherent text. In our [lesson](/blog/2026/transformer-architectures-10-mamba/) we gave the smallest Mamba passages from books, four times longer than the texts it was trained on. The error in guessing the next token is a number, and the smaller it is, the better. At the end of the passages Mamba had 3.16, and near the beginning 3.05, almost the same. For Pythia-160m, a transformer of a similar size, the error rose from 3.22 to 7.65.

## Where it is used

The authors report that Mamba generates five times more tokens per second than transformers of a similar size. Mistral has published Codestral Mamba, a model that writes code.

More often the two are combined. In Jamba by AI21 there is one layer with attention for every seven Mamba layers. The Mamba layers read long texts cheaply, and attention finds exact details in them. Such models are called [hybrid](/glossary/hybrid-attention/).
