---
layout: term
permalink: /glossary/embedding/
term: embedding
title: Embedding
aka: Word embedding, vector representation
seo_title: "Embeddings explained, a map of words inside GPT-2"
seo_description: "What an embedding is, how to measure how close two words are, and whether king minus man plus woman really gives queen. A map of GPT-2’s words to play with."
answer: An embedding is a word’s place on a map of meaning, written down as a row of numbers. Words that live in similar sentences end up close together. Nobody put them there. The model arranged them itself while it was learning to guess the next word.
play:
  near: Closest to the word
  note: 54 words from the vocabulary of GPT-2. Press one, and lines will lead to the five closest to it. The map is flat, and in the model a word has 768 coordinates, so a line sometimes passes a near neighbour and goes to a distant one. Closeness is computed from all 768 numbers, and one would be a perfect match.
draw:
  label: "Seven countries and their capitals on the map of GPT-2. The arrows from a country to its capital run almost parallel."
  note: "Seven countries and their capitals, vectors of GPT-2. From the 768 numbers we computed the two by which these words differ most. Nobody taught it geography, and the arrows still point the same way."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "The table of embeddings in its place, at the entrance of a transformer"
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Searching papers by embeddings, and what they do better than words"
sources:
  - "Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). [Efficient estimation of word representations in vector space](https://arxiv.org/abs/1301.3781). arXiv."
  - "Mikolov, T., Yih, W., & Zweig, G. (2013). [Linguistic regularities in continuous space word representations](https://aclanthology.org/N13-1090/). NAACL."
  - "Nissim, M., van Noord, R., & van der Goot, R. (2020). [Fair is better than sensational: man is to doctor as woman is to doctor](https://arxiv.org/abs/1905.09866). *Computational Linguistics*, 46(2), 487–497."
  - "Firth, J. R. (1957). A synopsis of linguistic theory, 1930–1955. *Studies in Linguistic Analysis*, 1–32."
near: [token, cosine-similarity, bi-encoder, hnsw, positional-encoding]
og_image: https://modelsofmind.com/assets/img/glossary/card-embedding.png
og_image_alt: "Embeddings explained, a map of words inside GPT-2"
last_modified_at: 2026-12-29
---

{% include glossary/embedding.liquid %}

## How a number gets a meaning

A model can’t do anything with the word “coffee”. It needs numbers, so every token, a word or a piece of a word, is given a row of them, 768 in GPT-2. Before training they are random, and coffee is as happy next to Monday as next to tea.

Then the model reads. Every time it gets the next word wrong, the rows shift a little. Coffee and tea stand in the same sentences. People drink them, brew them, spill them on keyboards. So both get pushed the same way, and after forty gigabytes of text they are neighbours.

The linguist John Firth said it in 1957, when there were no such networks in sight: you shall know a word by the company it keeps.

## How to measure closeness

$$\cos(a, b) = \frac{a \cdot b}{\lVert a \rVert \, \lVert b \rVert}$$

Here $$a$$ and $$b$$ are the vectors of two words. The cosine of the angle between them depends only on direction. The same direction gives one, a perpendicular one gives zero. The length of the vector is left out, since it often says little more than how common the word is.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
table = model.transformer.wte.weight.detach()
print(table.shape)
table = table - table.mean(0)           # take away what all words share
table = table / table.norm(dim=1, keepdim=True)
vector = lambda word: table[tokenizer.encode(" " + word)[0]]

def near(arrow, n=4):
    scores, ids = (table @ (arrow / arrow.norm())).topk(n)
    return [f"{tokenizer.decode(k).strip()} {s:.2f}"
            for s, k in zip(scores, ids)]

print(near(vector("coffee")))
print(near(vector("king") - vector("man") + vector("woman")))
print(near(vector("Berlin") - vector("Germany") + vector("Russia")))
```

<pre class="gl-out" markdown="0"><code>torch.Size([50257, 768])
['coffee 1.00', 'Coffee 0.70', 'espresso 0.53', 'tea 0.52']
['king 0.69', 'queen 0.62', 'Queen 0.49', 'princess 0.48']
['Moscow 0.71', 'Russia 0.65', 'Berlin 0.58', 'Russian 0.57']</code></pre>

## King, man, woman

The most famous trick with embeddings is to take the king, subtract the man, add the woman and get the queen. Look at the last line of the output. The closest word to the answer is still the king, and the queen comes second.

It is nearly always like that. Papers and software libraries have a custom of quietly dropping the words of the question from the answer, and then the queen takes first place. Berlin minus Germany plus Russia gives Moscow with no favours at all. There really is a “capital of” direction in these numbers. The trick is just usually shown from its best side.

{% include glossary/embedding-capitals.liquid %}

## One word, two meanings

The word *bank* has one row in the table and two meanings, the one with money and the one with a river. Its neighbours are all about money: *banks*, *banking*, *financial*. There is no river in sight, because the internet writes about loans more often.

Context comes to the rescue. The table stands only at the entrance. After it, [self-attention](/glossary/self-attention/) mixes in the neighbours from the sentence, and by the last layer a *bank* next to a *river* has a very different vector.

## What gets an embedding

| What is encoded | What for |
|---|---|
| A token | the input of any language model |
| A sentence or a paragraph | search by meaning, [RAG](/glossary/rag/), finding duplicates |
| A picture | finding pictures by a description, as in [CLIP](/blog/2026/transformer-architectures-12-clip/) |
| A person or a product | recommendations |

Only vectors of the same model can be compared. Another model has a map of its own, and north may be anywhere on it.
