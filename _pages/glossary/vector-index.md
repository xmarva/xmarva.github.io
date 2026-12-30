---
layout: term
permalink: /glossary/vector-index/
term: vector-index
title: "Vector index"
aka: "Approximate nearest neighbour search, IVF"
seo_title: "Vector index, a quick search among millions of vectors"
seo_description: "A vector index finds the nearest vectors without checking them all. How shelves (IVF), graphs (HNSW) and compression (PQ) work, with a measurement in Python."
answer: "A vector index is a structure that helps to find quickly the vectors nearest to a given one. Vectors are lists of numbers into which texts and pictures are turned so that similar things get similar lists. Without an index the question has to be compared with each of them. The index sorts them out in advance, and only a small part has to be checked. The price is that a near neighbour is sometimes missed."
draw:
  label: "Share of the true neighbours found when only a part of the vectors is checked. 1% checked, 37% found. 6% checked, 67% found. 23% checked, 89% found."
  rows:
    - { name: "1% checked", width: 37, text: "37%", rest: true }
    - { name: "6% checked", width: 67, text: "67%", rest: true }
    - { name: "23% checked", width: 89, text: "89%" }
    - { name: "all checked", width: 100, text: "100%" }
  note: "What share of the ten nearest words was found when only a part of the vectors was checked. The search went over 49,754 words from the vocabulary of GPT-2, sorted into 200 groups."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "When all the vectors can be checked without any index"
sources:
  - "Johnson, J., Douze, M., & Jégou, H. (2017). [Billion-scale similarity search with GPUs](https://arxiv.org/abs/1702.08734). IEEE Transactions on Big Data."
  - "Jégou, H., Douze, M., & Schmid, C. (2011). [Product quantization for nearest neighbor search](https://doi.org/10.1109/TPAMI.2010.57). IEEE TPAMI, 33(1), 117–128."
near: [hnsw, vector-database, cosine-similarity, recall]
og_image: https://modelsofmind.com/assets/img/glossary/card-vector-index.png
og_image_alt: "Vector index, a quick search among millions of vectors"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Shelves with similar vectors

The simplest index is like a library where similar books stand on one shelf. All the vectors are divided beforehand into groups, and in each its centre is calculated, the mean vector. When there is a question, it is first compared with the centres. Then only the groups with the nearest centres are opened and only the vectors in them are checked.

Such an index is called IVF, from *inverted file*, a list that says for each group which vectors are in it. Let us build it for words of GPT-2, a small language model in which every word has a vector of 768 numbers. Its vocabulary also holds parts of words and signs, but for simplicity we call them all words. We divide 49,754 words into 200 groups and look for the ten nearest neighbours of 503 other words.

```python
import numpy as np
from sklearn.cluster import KMeans
from transformers import AutoModelForCausalLM

V = AutoModelForCausalLM.from_pretrained("gpt2").transformer.wte.weight.detach().numpy()
V = V / np.linalg.norm(V, axis=1, keepdims=True)
Q, V = V[::100], np.delete(V, np.s_[::100], axis=0)        # 503 words ask, 49,754 are searched
true = np.argsort(-Q @ V.T, axis=1)[:, :10]                # the honest answer, every vector is checked

shelves = KMeans(200, n_init=1, max_iter=15, random_state=0).fit(V)
centres, shelf = shelves.cluster_centers_, shelves.labels_
order = np.argsort(((Q[:, None] - centres[None]) ** 2).sum(-1), axis=1)
print("shelves opened   vectors checked   true neighbours found")
for opened in (1, 5, 20, 50, 200):
    checked = found = 0
    for q, near, right in zip(Q, order, true):
        ids = np.flatnonzero(np.isin(shelf, near[:opened]))
        best = ids[np.argsort(-V[ids] @ q)[:10]]
        checked += len(ids) / len(V) / len(Q); found += len(set(best) & set(right)) / 10 / len(Q)
    print(f"{opened:8} of 200 {checked:14.0%} {found:20.0%}")
```

<pre class="gl-out" markdown="0"><code>shelves opened   vectors checked   true neighbours found
       1 of 200             1%                  37%
       5 of 200             6%                  67%
      20 of 200            23%                  89%
      50 of 200            46%                  96%
     200 of 200           100%                 100%</code></pre>

Each line shows how many groups were opened (*shelves opened*), what share of the vectors was checked and what share of the true neighbours was found. One group is only 1% of the work, but it finds 37%. Twenty groups are 23% of the work and 89% of the neighbours. The groups differ in size, and large ones are opened more often, so twenty of two hundred gave more than 10% of the vectors.

Neighbours get lost when they lie on the other side of a border between two groups. So several groups are usually opened.

## Three ways to speed up a search

**Groups (IVF).** This is what we have just done. It is built quickly and takes almost no extra memory.

**A graph ([HNSW](/glossary/hnsw/)).** Each vector remembers several of its neighbours, and the search walks from one to another, coming closer to the goal. It finds more in the same time, but it needs more memory for the links and takes longer to build.

**Compression (PQ).** The vector is cut into parts, and each part is replaced by the number of the most similar one in a ready list. A vector of 768 numbers in 32 bits takes 3,072 bytes, and if it is cut into 96 parts and each is stored as a number of one byte, 96 bytes are left. The distances become approximate, so the best results are checked again by the full vectors.

These ways are often combined. In 2017 Jeff Johnson and colleagues from Facebook used compression and groups to search among a billion vectors on graphics cards. The FAISS library grew out of this work.

## Which one to choose

| How many vectors | What to use |
|---|---|
| Up to a hundred thousand | no index, check them all |
| Up to tens of millions, they fit into memory | HNSW |
| More, or memory is short | IVF with compression |

An index almost always has a setting that trades speed for completeness, here it was the number of opened groups. To set it, take a few hundred real questions, find the true neighbours by checking everything and see what share the index finds. This share is called [recall](/glossary/recall/).

A [vector database](/glossary/vector-database/) usually builds an index itself, and all that remains is to choose its type and this setting.
