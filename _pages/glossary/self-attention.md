---
layout: term
permalink: /glossary/self-attention/
term: self-attention
title: Self-attention
aka: Intra-attention, query, key and value
seo_title: Self-attention explained, with query, key and value
seo_description: "How self-attention works, what query, key and value are, and how a model finds out what “it” refers to. Weights of a real translator, formula and code."
answer: Self-attention is how every word of a text decides which of its neighbours to look at, and takes what it needs from them. This is how a pronoun finds its noun and a word with two meanings settles on one.
play:
  press: Press any word to see where it looks
  says:
    - "Animals get tired, so “it” looks at the animal and barely notices the street."
    - "Streets are wide. A single word has changed at the end, and “it” has turned to the street."
    - "Cats get sleepy, and “it” looks at the cat more than at the milk."
    - "Cold is more likely to be about the milk, and “it” now looks at it almost twice as hard as at the cat."
  other: "This is where “{word}” looks."
  note: These are the attention weights of a real model, opus-mt, which translates from English to Russian. Attention in it is computed by 48 separate mechanisms called heads. The ones shown make it easiest to see where the pronoun looks. The rest of the 100% went to other words.
draw:
  label: "The word it compares its query with the keys of cat, milk and it. Milk gets the most, so its value makes up nearly all of the new vector."
  query: "query"
  keys: "keys"
  shares: "shares"
  values: "values"
  result: "new it"
  note: "The word <em lang=en>it</em> in the sentence about cold milk. The thickness of a line shows how much it took from each. The numbers come from the example below."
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
last_modified_at: 2026-12-29
---

{% include glossary/self-attention.liquid %}

## What a word asks its neighbours

Try to translate “The cat didn’t drink the milk because it was too cold” into a language where cats and milk have different genders. To choose the right pronoun you have to know who was cold. Grammar won’t help. You look at *cold*, then at *milk*, and put two and two together.

Self-attention makes this kind of comparison for every word. In a model a word is written as a vector, a [row of numbers](/glossary/embedding/). Three new vectors are made out of it.

- **The query** says what the word is looking for. *It* is looking for the noun it stands for.
- **The key** says what the word can be useful for. *Milk* lets everyone know that it is a thing, a liquid, and capable of being cold.
- **The value** is what the word hands over if it gets chosen.

The query of a word is compared with the keys of all the words. The better a key fits, the more is taken from the value of that word.

{% include glossary/self-attention-ask.liquid %}

## The formula and a tiny example

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

$$Q$$, $$K$$ and $$V$$ are the queries, keys and values of all the words, one row per word. $$QK^\top$$ holds the scores, how well each query fits each key. The sign ⊤ means that the rows of a table have been turned into columns. [Softmax](/glossary/softmax/) turns them into shares. The scores are divided by $$\sqrt{d_k}$$, where $$d_k$$ is how many numbers a key has. The more numbers, the larger the scores, and without the division a single word would take almost all the attention. There is [a page about this division](/glossary/scaled-dot-product/).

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

In the first line *it* asks for something alive and gives 96% of its attention to the cat. In the second it asks for something to drink, and 83% goes to the milk. In a real model every query and every key has 64 numbers, and nobody has labelled what they mean. The matrices that make queries, keys and values are found by the model itself as it learns.

## Does it really understand

Here is what the model from the picture above made of the sleepy cat, put back into English: the cat didn’t drink the milk because the milk was too sleepy. The pronoun looked at the cat, and sleepy milk still ended up in the translation.

Attention in this model is computed by 48 [heads](/glossary/multi-head-attention/), and the picture shows only some of them. The translation is written by another part of the model, the decoder, which relies on all the heads at once. So attention weights show where a word got its information from, but they don’t prove that the right conclusion was drawn from it. Sarthak Jain and Byron Wallace put it in the title of their paper, “Attention is not explanation”.

## What it costs

Every word looks at every word, so the work grows as the square of the length.

| Length of the text, tokens | Pairs of words that one head compares |
|---|---|
| 100 | 10 thousand |
| 1,000 | 1 million |
| 128,000 | 16 billion |

That is why there are many ways to make attention cheaper. [FlashAttention](/glossary/flash-attention/) computes the same thing in parts and with less memory, a [sliding window](/glossary/sliding-window-attention/) lets a word look only at those nearby, and the [KV cache](/glossary/kv-cache/) saves computing the same thing twice.

## Where it came from

Attention was invented for translation, and it looked [from the translation at the original](/glossary/cross-attention/). In 2016 Jianpeng Cheng and colleagues in Edinburgh made a network look at its own text. A year later the authors of the [transformer](/glossary/transformer/) gave up the recurrent network, which reads a text one word at a time, and trusted the whole text to attention. The sentence about the animal and the street in the picture at the top comes from their own story about the new architecture.
