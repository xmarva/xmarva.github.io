---
layout: term
permalink: /glossary/eigenvectors/
term: eigenvectors
title: "Eigenvectors and eigenvalues"
aka: "Eigenvector, eigenvalue, characteristic direction"
seo_title: "Eigenvectors and eigenvalues, with the PageRank example"
seo_description: "An eigenvector keeps its direction when a matrix acts on it, and the eigenvalue says how much it stretches. With arrows and Google’s PageRank in Python."
answer: "An eigenvector of a matrix is a direction that the matrix doesn’t turn. All other arrows change their direction when they are multiplied by it, and this one only becomes longer or shorter. The number that says how many times longer it becomes is called the eigenvalue. Such directions show where a large table of numbers acts most strongly. Google’s first way of ranking pages was the search for one eigenvector."
lessons:
  - url: /blog/2026/math-for-ml-03-eigenvectors-pca/
    why: "How to find them, why a symmetric matrix has a full set, and what they show inside GPT-2"
  - url: /blog/2024/lora-algorithm-for-llms/
    why: "How a matrix turns and stretches a picture"
sources:
  - "Brin, S., & Page, L. (1998). [The anatomy of a large-scale hypertextual web search engine](https://doi.org/10.1016/S0169-7552%2898%2900110-X). Computer Networks and ISDN Systems, 30, 107–117."
  - "Pascanu, R., Mikolov, T., & Bengio, Y. (2012). [On the difficulty of training recurrent neural networks](https://arxiv.org/abs/1211.5063). ICML 2013."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [matrix, pca, svd, hessian]
og_image: https://modelsofmind.com/assets/img/glossary/card-eigenvectors.png
og_image_alt: "Eigenvectors and eigenvalues, with the PageRank example"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/eigenvectors.liquid %}

## Arrows that are not turned

Take a table with the rows [2, 1] and [1, 2] and multiply three arrows by it.

```python
import numpy as np

table = np.array([[2.0, 1.0],
                  [1.0, 2.0]])
for arrow in ([1, 0], [1, 1], [1, -1]):
    print(arrow, "->", (table @ arrow).tolist())

values, vectors = np.linalg.eigh(table)
print("eigenvalues ", values)
print("eigenvectors", vectors.T.round(2).tolist())
```

<pre class="gl-out" markdown="0"><code>[1, 0] -&gt; [2.0, 1.0]
[1, 1] -&gt; [3.0, 3.0]
[1, -1] -&gt; [1.0, -1.0]
eigenvalues  [1. 3.]
eigenvectors [[-0.71, 0.71], [0.71, 0.71]]</code></pre>

The arrow [1, 0] turned into [2, 1], so it now points another way. The arrow [1, 1] became [3, 3]. This is the same direction, and the arrow is three times longer. The arrow [1, −1] didn’t change at all.

So the last two are eigenvectors of this table, with the eigenvalues 3 and 1. Below, the program finds them by itself. It writes every direction as an arrow of length 1, so [1, 1] appears as [0.71, 0.71]. The arrow [−0.71, 0.71] lies on the same line as [1, −1].

In a formula it looks like this.

$$A v = \lambda v$$

Here $$A$$ is the table, $$v$$ is the eigenvector, and $$\lambda$$ (lambda) is the eigenvalue. Multiplying by a whole table does the same as multiplying by one number.

## The eigenvector that ranked the web

In 1998 Sergey Brin and Larry Page described the search engine Google. They had to decide which pages are the most important. Their idea was that a page is important if important pages link to it. It sounds circular, but it can be computed.

Imagine many readers who click on random links. Let us take a tiny site of four pages and send the readers from page to page 60 times.

```python
import numpy as np

pages = ["home", "news", "shop", "contacts"]
links = {"home": ["news", "shop", "contacts"], "news": ["home", "shop"],
         "shop": ["home"], "contacts": ["home"]}

table = np.zeros((4, 4))
for start, ends in links.items():
    for end in ends:
        table[pages.index(end), pages.index(start)] = 1 / len(ends)

readers = np.array([0.25, 0.25, 0.25, 0.25])
for step in range(60):
    readers = table @ readers
print(dict(zip(pages, readers.round(3).tolist())))
print("one more step", (table @ readers).round(3).tolist())
```

<pre class="gl-out" markdown="0"><code>{'home': 0.462, 'news': 0.154, 'shop': 0.231, 'contacts': 0.154}
one more step [0.462, 0.154, 0.231, 0.154]</code></pre>

Every column of the table says where the readers of one page go. At the start there is a quarter of the readers on every page. After 60 steps 46% of them are on the home page, 23% in the shop and 15% on each of the other two.

One more step changes nothing. So the table multiplied by this vector gives the same vector. It is an eigenvector with the eigenvalue 1, and its numbers are the ranks of the pages. The real PageRank also has readers who sometimes jump to a random page, so that nobody gets stuck in a dead end.

## Where they turn up in machine learning

**In data analysis.** [Principal component analysis](/glossary/pca/) looks for the directions in which the data differ most. These are eigenvectors of a table that says how the features change together.

**In training.** If a signal is multiplied by the same table many times, the part along an eigenvector with an eigenvalue above 1 grows at every step, and with one below 1 it fades. After 50 steps 1.1 turns into 117, and 0.9 into 0.005. This was one of the reasons why early recurrent networks, which read a text word by word with the same table, were so hard to train.

**In the study of errors.** The error of a network can be pictured as a landscape that training walks down. How this landscape curves is described by a table called the [Hessian](/glossary/hessian/). Its eigenvalues show how sharply the valley curves, and from this one can tell how large a step is safe.
