---
layout: term
permalink: /glossary/self-attention/
term: self-attention
title: Self-attention
aka: Intra-attention, query, key and value
seo_title: Self-attention explained, with query, key and value
seo_description: "How self-attention works, what query, key and value are, and how a model finds out what “it” refers to. Attention weights of a real translator, formula and code."
answer: Self-attention is how every word of a text decides which of its neighbours to look at, and takes what it needs from them. This is how a pronoun finds its noun and a word with two meanings settles on one.
play:
  press: Press any word to see where it looks
  says:
    - "Animals get tired, so “it” looks at the animal and barely notices the street."
    - "Streets are wide. A single word has changed at the end, and “it” has turned to the street."
    - "Cats get sleepy, and the cat gets more of the look than the milk."
    - "Cold is more likely to be about the milk, and “it” now looks at it almost twice as hard as at the cat."
  other: "This is where “{word}” looks."
  note: Attention weights of a real English to Russian translator, opus-mt. It has 48 heads, and these are the ones where the pronoun is easiest to see. What is missing to 100% went to other words.
draw:
  label: "The word it compares its query with the keys of cat, milk and it. Milk gets the most, so its value makes up nearly all of the new vector."
  query: "query"
  keys: "keys"
  shares: "shares"
  values: "values"
  result: "new it"
  note: "The word <em lang=en>it</em> thinking of cold milk. The thickness of a line shows how much it took from each. The numbers come from the example below."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Attention from scratch, from a dot product to eight heads"
  - url: /blog/2026/cognitive-science-05-attention-binding/
    why: "What a machine’s attention and a person’s have in common"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Uszkoreit, J. (2017). [Transformer: a novel neural network architecture for language understanding](https://research.google/blog/transformer-a-novel-neural-network-architecture-for-language-understanding/). Google Research."
  - "Cheng, J., Dong, L., & Lapata, M. (2016). [Long short-term memory-networks for machine reading](https://arxiv.org/abs/1601.06733). EMNLP."
  - "Jain, S., & Wallace, B. C. (2019). [Attention is not explanation](https://arxiv.org/abs/1902.10186). NAACL."
near: [multi-head-attention, causal-mask, cross-attention, flash-attention, transformer]
og_image: https://modelsofmind.com/assets/img/glossary/card-self-attention.png
og_image_alt: Self-attention explained, with query, key and value
last_modified_at: 2026-12-28
---

{% include glossary/self-attention.liquid %}

## What a word asks its neighbours

Try to translate “The cat didn’t drink the milk because it was too cold” into a language where cats and milk have different genders. To choose the right pronoun you have to know who was cold. Grammar won’t help. You look at *cold*, then at *milk*, and put two and two together.

Self-attention arranges this kind of interview for every word. Three new vectors are made out of the vector of a word.

- **The query** says what the word is looking for. *It* is looking for something to be.
- **The key** says what the word can be useful for. *Milk* lets everyone know that it is a thing, a liquid, and capable of being cold.
- **The value** is what the word hands over if it gets chosen.

A query is tried on every key. The better the fit, the more is taken.

{% include glossary/self-attention-ask.liquid %}

## The formula and a tiny example

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

$$QK^\top$$ holds the scores, how well each query fits each key. [Softmax](/glossary/softmax/) turns them into shares. Dividing by $$\sqrt{d_k}$$, the root of the length of a key, keeps things calm: long vectors give large scores, and without it a single word would take all the attention.

Let’s shrink the vectors to two numbers. The first will mean “alive”, the second “drinkable”.

```python
import numpy as np

words = ["cat", "milk", "it"]
#                 animate  drinkable
key   = np.array([[3.0,    0.0],      # cat
                  [0.0,    3.0],      # milk
                  [0.5,    0.5]])     # it
value = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1.0]])

def look(query):
    scores = key @ query / np.sqrt(2)     # how well each word fits
    weights = np.exp(scores) / np.exp(scores).sum()       # softmax
    return weights, weights @ value

for ending, query in (("sleepy", [2.0, 0.0]), ("cold", [0.5, 1.5])):
    weights, _ = look(np.array(query))
    print(ending, dict(zip(words, weights.round(2).tolist())))
```

<pre class="gl-out" markdown="0"><code>sleepy {'cat': 0.96, 'milk': 0.01, 'it': 0.03}
cold {'cat': 0.1, 'milk': 0.83, 'it': 0.07}</code></pre>

The query changed, and everything else followed. A real model has 64 of these numbers in a head, and none of them comes with a label a person could read. The matrices that make queries, keys and values are found by the model itself as it learns.

## Does it really understand

Here is what the translator from the picture above made of the sleepy cat, put back into English: the cat didn’t drink the milk because the milk was too sleepy. The pronoun looked at the cat, and sleepy milk still ended up in the translation.

An attention head is one of 48 in this model, and above them sits a whole decoder with opinions of its own. So a map of attention shows where a word got its news from and doesn’t prove that anyone drew the right conclusion. Sarthak Jain and Byron Wallace put it in the title of their paper, “Attention is not explanation”.

## What it costs

Every word looks at every word, so the work grows as the square of the length.

| Length of the text, tokens | Pairs in one head |
|---|---|
| 100 | 10 thousand |
| 1,000 | 1 million |
| 128,000 | 16 billion |

A whole industry of thrift comes from this table. [FlashAttention](/blog/2026/transformer-architectures-09-long/#7-attention-that-doesnt-fit) computes the same thing and handles memory with more care, a [sliding window](/blog/2026/transformer-architectures-06-modern/#7-sliding-window-attention-and-local-layers) lets a word look only at those nearby, and the [KV cache](/glossary/kv-cache/) saves computing the same thing twice.

## Where it came from

Attention was invented for translation, and it looked [from the translation at the original](/glossary/cross-attention/). In 2016 Jianpeng Cheng and colleagues in Edinburgh made a network look at its own text. A year later the authors of the transformer threw out the recurrent network and trusted the whole text to attention. The animal and the street come from their own story about the new architecture.
