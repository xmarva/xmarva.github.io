---
layout: term
permalink: /glossary/hnsw/
term: hnsw
title: HNSW
aka: Hierarchical navigable small world, approximate nearest neighbour search
seo_title: HNSW explained, the graph behind fast vector search
seo_description: "How the HNSW graph works and what ef and M do. A picture where you choose a point and watch the search, and a test on 49,754 vectors of GPT-2."
answer: HNSW is a way to find quickly, among a great many vectors, the ones nearest to a given one. It links every vector to a few neighbours in advance and spreads them over floors. A search begins at the top, where points are few and steps are long, and ends at the bottom next to the nearest one. Most of the points are never looked at.
play:
  picture: A graph of 220 points and the path of a search through it
  compared: Points checked
  all: Points in all
  hit: Found the nearest
  found: "yes"
  missed: "no"
  ask: Ask somewhere else
  note: Click the picture, and the search will walk to that place. The large points live on the upper floors, where it begins. The slider ef sets how many of its best finds the search keeps in mind. If it gets stuck next to the goal, raise ef.
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "A search over papers where all 64,183 vectors are still checked one by one"
sources:
  - "Malkov, Y. A., & Yashunin, D. A. (2016). [Efficient and robust approximate nearest neighbor search using hierarchical navigable small world graphs](https://arxiv.org/abs/1603.09320). *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 42(4), 824–836."
  - "[hnswlib](https://github.com/nmslib/hnswlib)."
near: [vector-index, cosine-similarity, bi-encoder, rag]
og_image: https://modelsofmind.com/assets/img/glossary/card-hnsw.png
og_image_alt: HNSW explained, the graph behind fast vector search
last_modified_at: 2026-12-29
---

{% include glossary/hnsw.liquid %}

## How it works

For search, texts and pictures are turned into [vectors](/glossary/embedding/), and similar ones lie close together. For every new vector a top floor is chosen at random, and the vector is placed there and on all the floors below. So there are very few vectors at the top, and all of them are at the bottom. On each of its floors a vector remembers several of its nearest neighbours. A search always moves to the neighbour closest to the question, and when nobody is closer, it goes one floor down.

```python
import time
import hnswlib, numpy as np
from transformers import AutoModelForCausalLM

V = AutoModelForCausalLM.from_pretrained("gpt2").transformer.wte.weight.detach().numpy()
V = V / np.linalg.norm(V, axis=1, keepdims=True)              # 50,257 vectors of 768 numbers
V, Q = np.delete(V, np.s_[::100], axis=0), V[::100]             # 503 of them ask, the rest are searched

def ask(index):
    start = time.time(); found, _ = index.knn_query(Q, k=10, num_threads=1)
    return found, 1000 * (time.time() - start) / len(Q)

flat = hnswlib.BFIndex(space="cosine", dim=V.shape[1])
flat.init_index(max_elements=len(V)); flat.add_items(V)
true, spent = ask(flat)
print(f"every vector           {spent:.2f} ms a query")

index = hnswlib.Index(space="cosine", dim=V.shape[1])
index.init_index(max_elements=len(V), M=16, ef_construction=200)
index.add_items(V)
for ef in (10, 100, 400):
    index.set_ef(ef)
    found, spent = ask(index)
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, true)])
    print(f"ef {ef:3}  recall@10 {recall:.2f}  {spent:.2f} ms a query")
```

<pre class="gl-out" markdown="0"><code>every vector 30.49 ms a query
ef 10 recall@10 0.51 0.27 ms a query
ef 100 recall@10 0.93 1.53 ms a query
ef 400 recall@10 0.98 4.10 ms a query</code></pre>

Here 503 words from GPT-2’s vocabulary look for their ten nearest among the other 49,754. Checking them all takes 30 milliseconds a question. HNSW with ef at 100 finds 93% of the same neighbours (this is recall@10 in the output) in one and a half milliseconds.

## What ef and M do

| Parameter | What it means | If you raise it |
|---|---|---|
| ef | how many best finds the search keeps in mind | more exact and slower |
| ef_construction | the same while the graph is built | a better graph, a longer build |
| M | how many neighbours a point remembers | more exact, more memory |

HNSW checks only some of the points and can miss the nearest one, which is why such a search is called approximate. In return its time grows very slowly, roughly as the logarithm of the number of points.

## Vector database {#vector-database}

A database keeps the vectors together with their texts and labels, links them into a graph like this one (it is called an index), and can search under a condition, say, only among the emails from March. HNSW is found in pgvector, Qdrant, Milvus, Weaviate and the FAISS library. As long as there are only a few tens of thousands of documents, checking them all is enough.
