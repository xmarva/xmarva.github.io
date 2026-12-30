---
layout: term
permalink: /glossary/norm/
term: norm
title: "Norm of a vector"
aka: "Length of a vector, L1 norm, L2 norm"
seo_title: "Norm of a vector, the difference between L1 and L2"
seo_description: "A norm says how long a vector is. How L1, L2 and the maximum measure the same vector, why L1 leads to zeros and where norms are used in training networks."
answer: "The norm of a vector is its length, one number that says how large the whole list is. There are several ways to measure it. L2 is the ordinary straight line between two points. L1 adds up all the numbers without their signs, like a walk along the streets of a city. In machine learning norms keep the weights of a network small and stop training from making too large a step."
lessons:
  - url: /blog/2026/math-for-ml-01-dot-products/
    why: "What happens to attention when queries and keys grow too long"
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "How the length of the gradient is limited while a model is being trained"
sources:
  - "Boyd, S., & Vandenberghe, L. (2018). [Introduction to applied linear algebra](https://web.stanford.edu/~boyd/vmls/). Cambridge University Press."
  - "Pascanu, R., Mikolov, T., & Bengio, Y. (2012). [On the difficulty of training recurrent neural networks](https://arxiv.org/abs/1211.5063). ICML 2013."
near: [vector, regularization, gradient-clipping, rmsnorm]
og_image: https://modelsofmind.com/assets/img/glossary/card-norm.png
og_image_alt: "Norm of a vector, the difference between L1 and L2"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/norm.liquid %}

## Three ways to measure one walk

You are in a city with straight streets. A friend lives 3 blocks to the east and 4 to the south. As a vector this is [3, −4]. The minus is there because south is down on a map.

How far is it? On foot you go along the streets, 3 + 4 = 7 blocks. This is the **L1** norm. A bird flies straight, and by Pythagoras’ theorem its path is $$\sqrt{3^2 + 4^2} = 5$$. This is the **L2** norm, and it is what people usually mean by the length of a vector. The third way takes only the largest of the numbers without its sign, here 4. It is called the maximum norm.

$$\|x\|_1 = \sum_i \lvert x_i \rvert \qquad \|x\|_2 = \sqrt{\sum_i x_i^2}$$

Here $$x_i$$ are the numbers of the vector, and $$\sum$$ means that we go through all of them and add up.

```python
import numpy as np

walk = np.array([3, -4])
print("L1 ", np.abs(walk).sum())
print("L2 ", np.sqrt((walk ** 2).sum()))
print("max", np.abs(walk).max())

even = np.array([1.0, 1, 1, 1])
single = np.array([2.0, 0, 0, 0])
for name, vector in (("even", even), ("single", single)):
    print(name, "L1", np.abs(vector).sum(), "L2", np.linalg.norm(vector))
```

<pre class="gl-out" markdown="0"><code>L1  7
L2  5.0
max 4
even L1 4.0 L2 2.0
single L1 2.0 L2 2.0</code></pre>

The first three lines are the walk. The last two compare two vectors of four numbers. *Even* is made of four ones, and *single* has one 2 and three zeros. For L2 they are the same length. For L1 the even one is twice as long.

## What this difference changes

When a network is trained, people often want its weights to stay small, because then it is less likely to learn accidental details by heart. For this the norm of the weights is added to the error that training makes smaller. This is called [regularization](/glossary/regularization/).

If the norm is L1, it is worth having a few large weights and many exact zeros, like the vector *single*. The numbers that are not needed disappear, and one can see what the model really uses. If the squares of the weights are added, as in L2, large weights cost a great deal and small ones cost almost nothing. Then the weights become small and even, but seldom exactly zero.

## Where else norms are used

**So that training doesn’t break down.** The [gradient](/glossary/gradient/) says how to change the weights at the next step. Sometimes it suddenly becomes huge, and one such step can spoil a network. So its L2 norm is measured, and if it is above a limit, the whole vector is made shorter with the same direction. This is [gradient clipping](/glossary/gradient-clipping/).

**To compare directions.** If a vector is divided by its norm, its length becomes 1 and only the direction is left. After that the [dot product](/glossary/dot-product/) of two such vectors shows only the angle between them. Vectors in search systems are often stored in this form.

**Inside language models.** The layer [RMSNorm](/glossary/rmsnorm/) takes the vector of each word, divides it by its L2 norm and multiplies it by the square root of how many numbers it has. So the numbers don’t grow from layer to layer.
