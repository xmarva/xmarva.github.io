---
layout: term
permalink: /glossary/curse-of-dimensionality/
term: curse-of-dimensionality
title: "Curse of dimensionality"
aka: "High-dimensional geometry"
seo_title: "Curse of dimensionality, why more columns can hurt"
seo_description: "In many dimensions data become sparse and all points are almost equally far apart. The curse of dimensionality in Python, and how embeddings escape it."
answer: "The curse of dimensionality is the name for the troubles that begin when data have a lot of dimensions, that is, when each object is described by hundreds of numbers. The space becomes so vast that any amount of data leaves it almost empty. All the points turn out to be about equally far from each other, and the search for similar ones loses its meaning. Real data are saved by the fact that they fill only a small part of the space."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Why vectors of a thousand numbers can still be searched"
sources:
  - "Beyer, K., Goldstein, J., Ramakrishnan, R., & Shaft, U. (1999). [When is “nearest neighbor” meaningful?](https://doi.org/10.1007/3-540-49257-7_15) ICDT."
  - "Bellman, R. (1961). [Adaptive control processes](https://doi.org/10.1515/9781400874668). Princeton University Press."
near: [pca, hnsw, embedding, vector-index]
og_image: https://modelsofmind.com/assets/img/glossary/card-curse-of-dimensionality.png
og_image_alt: "Curse of dimensionality, why more columns can hurt"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/curse-of-dimensionality.liquid %}

## Empty space

Let us describe a flat by a single number, its area, and divide the areas into ten groups. A hundred flats are enough for ten in each group.

Now add the floor, the distance to the metro, the age of the building and so on, each with ten groups. With two numbers there are 100 cells, with six there are a million. With a hundred numbers there would be more cells than atoms in the universe. A hundred flats are lost there, and for a new one there is almost surely no similar one nearby.

The mathematician Richard Bellman gave the curse its name in the 1950s, when he was looking for the best decisions by going through all the options.

## All are equally far

There is something still stranger. Let us scatter a thousand points at random, first in a flat square and then in spaces of 10, 100 and 1,000 dimensions. Each time we take one point and measure the distances to all the others.

```python
import numpy as np

rng = np.random.default_rng(0)
for size in (2, 10, 100, 1000):
    points = rng.uniform(size=(1000, size))
    away = np.linalg.norm(points[1:] - points[0], axis=1)
    print(f"numbers in a point {size:4}   nearest {away.min():6.2f}   farthest {away.max():6.2f}"
          f"   ratio {away.max() / away.min():6.1f}")

for size in (1, 2, 3, 100):
    print(f"size {size:3}   share of the volume near the edge {1 - 0.9 ** size:.3%}")
```

<pre class="gl-out" markdown="0"><code>numbers in a point    2   nearest   0.01   farthest   0.95   ratio  165.2
numbers in a point   10   nearest   0.57   farthest   1.97   ratio    3.5
numbers in a point  100   nearest   3.41   farthest   4.87   ratio    1.4
numbers in a point 1000   nearest  12.18   farthest  13.54   ratio    1.1
size   1   share of the volume near the edge 10.000%
size   2   share of the volume near the edge 19.000%
size   3   share of the volume near the edge 27.100%
size 100   share of the volume near the edge 99.997%</code></pre>

When a point consists of two numbers, the farthest is 165 times farther than the nearest. With a thousand numbers the ratio is only 1.1. All the neighbours stand at almost the same distance, and the question “who is the closest?” hardly makes sense.

The reason is simple. A distance adds up the differences over all the numbers. When there are a thousand of them, somewhere the difference is large and somewhere small, and the sums come out almost the same. This is the [law of large numbers](/glossary/law-of-large-numbers/).

## An orange made of peel

The last lines are about volume. Take a cube and call its outer layer the peel, so that inside there is a cube with sides 10% smaller. On a flat square the peel takes 19% of the area, in an ordinary cube 27% of the volume. With 100 dimensions it is 99.997%. Almost all the space is in the peel, and there is practically nothing in the middle.

So random points in such a space lie at the edge, and a new point almost always turns out to be outside the region the model has seen.

## Why machine learning works all the same

A colour photo of 224 by 224 pixels, with three numbers for each, consists of 150,000 numbers. By this logic nothing could be learned from it. But random pixels look like noise on a television, and photos of cats take up a negligible part of all the possible pictures. If every picture is imagined as a point in this huge space, the photos of cats lie in it on a thin curved surface. Only a few dozen numbers are needed to describe a place on it, the pose, the light, the colour of the fur.

A neural network finds such a surface. An [embedding](/glossary/embedding/) is hundreds of numbers into which a model turns a text. They are strongly connected with each other, so points that are close really are similar in meaning. The search in [vector databases](/glossary/vector-database/), where such lists of numbers are stored, relies on this.

## What to do with your own data

If there are more columns than rows, the model will easily find coincidences. It helps to remove what isn’t needed, to compress the data with [PCA](/glossary/pca/), to add [regularization](/glossary/regularization/) or to take ready embeddings from a large model.
