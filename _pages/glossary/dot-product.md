---
layout: term
permalink: /glossary/dot-product/
term: dot-product
title: "Dot product"
aka: "Scalar product, inner product"
seo_title: "What the dot product is and why attention is built on it"
seo_description: "The dot product turns two lists of numbers into one that shows how well they agree. With films and tastes in Python, the shadow of an arrow and attention."
answer: "The dot product turns two lists of numbers into one number. The numbers are multiplied in pairs, the first by the first, the second by the second and so on, and then the products are added up. The result is large when two vectors point the same way, zero when they are at a right angle and negative when they point in opposite directions. So it works as a quick measure of agreement. Attention, the main part of today’s language models, is built on it."
lessons:
  - url: /blog/2026/math-for-ml-01-dot-products/
    why: "The dot product as a shadow, and how it behaves in 4,096 dimensions"
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "How a word compares itself with the others through dot products"
sources:
  - "Boyd, S., & Vandenberghe, L. (2018). [Introduction to applied linear algebra](https://web.stanford.edu/~boyd/vmls/). Cambridge University Press."
  - "Koren, Y., Bell, R., & Volinsky, C. (2009). [Matrix factorization techniques for recommender systems](https://doi.org/10.1109/MC.2009.263). Computer, 42(8), 30–37."
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
near: [cosine-similarity, vector, matrix-multiplication, query-key-value]
og_image: https://modelsofmind.com/assets/img/glossary/card-dot-product.png
og_image_alt: "What the dot product is and why attention is built on it"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/dot-product.liquid %}

## Which film to choose

Let us describe every film with three numbers from 0 to 5, for its jokes, its chases and its love story. A viewer is described by three numbers too. Ours loves jokes, that is 2, likes love stories, that is 1, and is tired of chases, that is −1.

```python
import numpy as np

# how much there is of: jokes, chases, love
films = {
    "Airplane!": np.array([5, 1, 1]),
    "Mad Max": np.array([0, 5, 1]),
    "Casablanca": np.array([1, 0, 5]),
}
# what a viewer likes, a minus means dislikes
viewer = np.array([2, -1, 1])

for name, film in films.items():
    print(name, viewer * film, "sum", viewer @ film)
```

<pre class="gl-out" markdown="0"><code>Airplane! [10 -1  1] sum 10
Mad Max [ 0 -5  1] sum -4
Casablanca [2 0 5] sum 7</code></pre>

For each film the program first prints the three products and then their sum, which is the dot product. In *Airplane!* there are a lot of jokes, and the viewer loves them, so 5 is multiplied by 2 and gives 10. The single chase takes away 1, the single love scene brings it back, and the sum is 10.

In *Mad Max* there is almost nothing but chases. A large number is multiplied by a minus, and the film gets −4. *Casablanca* gets 7 points, and 5 of them come from love.

The numbers here are made up, but the method is real. When Netflix announced a prize of a million dollars for the best prediction of ratings, the strongest teams used such lists. Their programs worked out the numbers for the films and for the viewers from millions of ratings, and the dot product predicted what a person would say about a film they had not seen.

## The same thing with arrows

A vector can be drawn as an arrow. Then the dot product has a second formula.

$$a \cdot b = \lvert a \rvert \, \lvert b \rvert \cos\theta$$

Here $$\lvert a \rvert$$ and $$\lvert b \rvert$$ are the lengths of the arrows, and $$\theta$$ (theta) is the angle between them. The cosine is 1 when the arrows point the same way, 0 at a right angle and −1 when they point in opposite directions.

It follows that a long arrow gets a large product even when it points a little to the side. If only the direction matters, the product is divided by both lengths, and what is left is the cosine. This is the [cosine similarity](/glossary/cosine-similarity/), the usual way to compare texts in search.

## Where it works in a language model

When a model reads a sentence, every word has to find out which of the other words matter to it. For this it makes two vectors for every word. The first is called a query and says what the word is looking for. The second is called a key and says what the word has to offer.

The model takes the dot product of the query of one word with the keys of the others. Where the product is large, that word gets more attention. The details are on the page about the [query, the key and the value](/glossary/query-key-value/).

There is a practical reason as well. A graphics card can do only simple things, but it does thousands of them at the same moment. Multiplying and adding suits it perfectly, and a whole table of dot products is one [matrix multiplication](/glossary/matrix-multiplication/).
