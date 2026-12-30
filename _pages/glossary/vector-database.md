---
layout: term
permalink: /glossary/vector-database/
term: vector-database
title: "Vector database"
aka: "Vector store, pgvector, Qdrant, Milvus"
seo_title: "Vector database, a store that searches by meaning"
seo_description: "A vector database stores texts and pictures as lists of numbers and finds similar ones. What else it can do, how filters work and when it isn’t needed."
answer: "A vector database is a store that can find what is similar in meaning. Texts, pictures or sounds are turned beforehand by a neural network into vectors, lists of several hundred numbers, and similar things get similar lists. The database stores them together with the originals and quickly finds the ones closest to a question. An ordinary database looks for exact matches, and this one for the nearest. It is most often used to find documents for a language model."
draw:
  label: "How many of ten results were left when only March emails were needed. Search first and then the filter, 0. Filter first and then the search, 10."
  rows:
    - { name: "search first", width: 0, text: "0 of 10", rest: true }
    - { name: "filter first", width: 100, text: "10 of 10" }
  note: "We needed the ten nearest emails, but only from March. If the ten nearest of all are found first and the others are then thrown out, not one is left in our example. If March is chosen first, all ten are found."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "A search over 57,986 papers without any database, by comparing all the vectors"
sources:
  - "Johnson, J., Douze, M., & Jégou, H. (2017). [Billion-scale similarity search with GPUs](https://arxiv.org/abs/1702.08734). IEEE Transactions on Big Data."
  - "[pgvector: open-source vector similarity search for Postgres](https://github.com/pgvector/pgvector)."
near: [hnsw, vector-index, embedding, chunking]
og_image: https://modelsofmind.com/assets/img/glossary/card-vector-database.png
og_image_alt: "Vector database, a store that searches by meaning"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What is stored in it

Each record has three parts.

| Part | Example |
|---|---|
| A vector | 384 numbers that a network made out of a text |
| The original | the text itself or a link to a file |
| Labels | the date, the author, the language, who may read it |

A network that turns texts into vectors is called an encoder, and the vectors are called [embeddings](/glossary/embedding/). The question goes through the same network, and the database finds the vectors nearest to it.

## How it searches quickly

The simplest way is to compare the question with every vector. For a hundred thousand records it takes hundredths of a second, and nothing cleverer is needed.

When there are millions, an [index](/glossary/vector-index/) is built, a structure thanks to which only a small part of the vectors has to be checked. The most popular one is [HNSW](/glossary/hnsw/). Such a search sometimes misses a near neighbour, but it is tens of times faster, and on large databases hundreds.

## What it can do besides search

A search is seldom needed over everything at once. Usually there is a condition, only March, only documents in English, only what this employee may see. It matters when the condition is checked.

Our program makes 10,000 emails with random vectors and random months and looks for the ten nearest among those from March. It does this in two ways.

```python
import sqlite3
import numpy as np

rng = np.random.default_rng(0)
vectors = rng.normal(size=(10_000, 64)).astype(np.float32)          # stand for the vectors of 10,000 emails
vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
months = rng.integers(1, 13, 10_000)

base = sqlite3.connect(":memory:")
base.execute("CREATE TABLE emails (id INTEGER PRIMARY KEY, month INTEGER, vector BLOB)")
base.executemany("INSERT INTO emails VALUES (?, ?, ?)",
                 [(i, int(m), v.tobytes()) for i, (m, v) in enumerate(zip(months, vectors))])

def nearest(question, rows, k=10):
    ids = [i for i, _ in rows]
    table = np.stack([np.frombuffer(v, np.float32) for _, v in rows])
    return [ids[j] for j in np.argsort(-table @ question)[:k]]

question = rng.normal(size=64).astype(np.float32)
march = {i for i, in base.execute("SELECT id FROM emails WHERE month = 3")}

found = nearest(question, base.execute("SELECT id, vector FROM emails").fetchall())
print("search, then keep March:", len([i for i in found if i in march]), "of 10")
found = nearest(question, base.execute("SELECT id, vector FROM emails WHERE month = 3").fetchall())
print("take March, then search:", len([i for i in found if i in march]), "of 10")
```

<pre class="gl-out" markdown="0"><code>search, then keep March: 0 of 10
take March, then search: 10 of 10</code></pre>

In the first case the ten nearest of all the emails were found, and not one of them was from March. About one email in twelve is from March, so another time one or two could be left. In the second the March emails were chosen first and the search went among them, so there were ten results.

After the filter our program compared the question with every March email. With millions of records this is slow, and the index is built over all of them. So good vector databases check the condition while they search the index. When you choose one, test precisely this, with a condition that few records meet.

A database also lets you add and delete records without building everything again, keeps the data after a restart and serves many programs at once.

## Do you need a separate database

| Situation | What suits |
|---|---|
| Up to about a hundred thousand records | an array in memory, checking them all |
| The data is already in PostgreSQL | the pgvector extension |
| Millions of records, a heavy load | Qdrant, Milvus, Weaviate |
| Research, no changes in the data | the FAISS library |

The quality of the search depends mostly on the encoder and on how the documents were [cut into pieces](/glossary/chunking/). If a search finds the wrong things, changing the database usually doesn’t help.

There is one more thing to remember. Vectors made by different encoders can’t be compared, so when the encoder is changed, all the records have to be calculated again.
