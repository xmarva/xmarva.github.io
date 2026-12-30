---
layout: term
permalink: /glossary/orthogonality/
term: orthogonality
title: "Orthogonality"
aka: "Orthogonal vectors, perpendicular directions"
seo_title: "Orthogonal vectors, or what a right angle means for AI"
seo_description: "Two vectors are orthogonal when they meet at a right angle. Why random directions in a large space are nearly orthogonal, tested in Python, and what for."
answer: "Two vectors are orthogonal when there is a right angle between them, and then their dot product is zero. This means that moving along one of them changes nothing along the other. On a sheet of paper only two directions can be at right angles to each other, in a room there are three, and in the space of a language model there are hundreds. Random directions in such a space also turn out to be almost orthogonal, and this lets a network keep many meanings side by side."
lessons:
  - url: /blog/2026/math-for-ml-01-dot-products/
    why: "Why random vectors in many dimensions stand at a right angle"
  - url: /blog/2024/lora-algorithm-for-llms/
    why: "How any table is taken apart into turns and stretches"
sources:
  - "Elhage, N., Hume, T., Olsson, C., et al. (2022). [Toy models of superposition](https://arxiv.org/abs/2209.10652)."
  - "Saxe, A. M., McClelland, J. L., & Ganguli, S. (2013). [Exact solutions to the nonlinear dynamics of learning in deep linear neural networks](https://arxiv.org/abs/1312.6120). ICLR 2014."
  - "Boyd, S., & Vandenberghe, L. (2018). [Introduction to applied linear algebra](https://web.stanford.edu/~boyd/vmls/). Cambridge University Press."
near: [dot-product, cosine-similarity, muon, curse-of-dimensionality]
og_image: https://modelsofmind.com/assets/img/glossary/card-orthogonality.png
og_image_alt: "Orthogonal vectors, or what a right angle means for AI"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/orthogonality.liquid %}

## What a right angle gives

Walk ten steps north, and you have not moved east at all. North and east are orthogonal, so each can be changed without touching the other.

It is easy to check. Multiply two vectors in pairs and add up the products, that is, take their [dot product](/glossary/dot-product/). If the result is zero, the vectors are orthogonal. For example, for [2, 1] and [−1, 2] we get 2 · (−1) + 1 · 2 = 0.

This is useful when several pieces of information have to be kept in one vector. If each of them has a direction of its own and the directions are orthogonal, they can all be added together and later read separately. The dot product with one of the directions gives back only its own piece, and the others give zero.

## Random directions in a large space

On paper it takes some care to draw a right angle. Let us see what happens if directions are chosen at random and the vectors have more and more numbers.

```python
import numpy as np

rng = np.random.default_rng(0)
for size in (2, 10, 100, 1000, 10000):
    a = rng.normal(size=(2000, size))
    b = rng.normal(size=(2000, size))
    lengths = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    angles = np.degrees(np.arccos((a * b).sum(axis=1) / lengths))
    low, high = np.percentile(angles, [5, 95])
    print(f"numbers in a vector {size:6}   angles from {low:5.1f} to {high:5.1f}")
```

<pre class="gl-out" markdown="0"><code>numbers in a vector      2   angles from   8.7 to 172.1
numbers in a vector     10   angles from  57.6 to 120.8
numbers in a vector    100   angles from  81.0 to  99.1
numbers in a vector   1000   angles from  87.1 to  93.1
numbers in a vector  10000   angles from  89.1 to  91.0</code></pre>

For every size the program makes 2,000 pairs of random vectors and measures the angles between them in degrees. In each row there are two limits, and nine pairs out of ten lie between them.

With 2 numbers the angle can be almost anything, from 9 to 172 degrees. With 1,000 numbers nine pairs out of ten are between 87 and 93 degrees, so it is nearly a right angle every time.

The reason is in the sum. The dot product of two random vectors is made of many small terms, some with a plus and some with a minus, and they cancel out. The more terms there are, the closer the result is to zero compared with the lengths of the vectors.

## What it gives to neural networks

In a space of 768 numbers there can be exactly 768 directions that are all at right angles to one another. But if a small deviation is allowed, say of a few degrees, there is room for far more. In 2022 researchers at Anthropic showed in experiments with small networks that the networks do use this room. A network keeps more features than it has numbers and puts up with a slight mixing between them. This is called superposition, and because of it one number inside a network seldom has one clear meaning.

It also explains why unrelated texts get a similarity close to zero in some search systems. Vectors that have nothing in common are nearly orthogonal.

## Tables that only turn

A matrix whose columns are orthogonal and have a length of 1 is called orthogonal too. It turns or mirrors a picture, and it changes neither lengths nor angles. When a signal passes through many layers, such a table neither blows it up nor lets it fade, so networks are sometimes started with weights of this kind. [Muon](/glossary/muon/), one of the ways to change the weights in training, makes every step close to such a table.
