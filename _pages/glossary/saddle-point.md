---
layout: term
permalink: /glossary/saddle-point/
term: saddle-point
title: "Saddle point"
aka: "Saddle, minimax point"
seo_title: "Saddle points and why training slows down on flat ground"
seo_description: "At a saddle point the ground is flat, but one way still leads down. Random surfaces in Python show why large networks meet saddles so much more often."
answer: "A saddle point is a flat place where the ground rises in some directions and falls in others, as on a saddle for a horse. The slope is zero there, so training slows down as if it had reached the bottom. But there is a way further down, and one only has to find it. In networks with a large number of weights nearly all flat places are of this kind, and real bottoms are rare."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "What makes a descent slow down and what helps it"
sources:
  - "Dauphin, Y. N., Pascanu, R., Gulcehre, C., Cho, K., Ganguli, S., & Bengio, Y. (2014). [Identifying and attacking the saddle point problem in high-dimensional non-convex optimization](https://arxiv.org/abs/1406.2572). NeurIPS."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [local-minimum, hessian, eigenvectors, momentum]
og_image: https://modelsofmind.com/assets/img/glossary/card-saddle-point.png
og_image_alt: "Saddle points and why training slows down on flat ground"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/saddle-point.liquid %}

## A flat place with a way down

A saddle on a horse goes up towards the neck and the tail and down along the sides. Put a small ball exactly in the middle, and it will stay there. Push it a little to the side, and it will roll off.

A place where the slope is zero can be of three kinds. At the bottom of a valley every direction leads up. On the top of a hill every direction leads down. On a saddle some lead up and some down.

To tell them apart, one looks at the curvature along different directions. It is held in the [Hessian](/glossary/hessian/), a table of second derivatives. Its [eigenvalues](/glossary/eigenvectors/) are the curvatures along the main directions. If all of them are positive, it is a valley, if all are negative, it is a hill, and if there are both kinds, it is a saddle.

## Why there are so many of them

Imagine that the curvature along each direction is positive or negative by chance, like a coin that falls heads or tails. With one weight a flat place is a valley in half of the cases. With two weights both coins have to fall the right way, and with a thousand all thousand.

Let us check this on random tables. For every size the program makes 200,000 of them, each in the role of a Hessian, and counts valleys, peaks and saddles.

```python
import numpy as np

rng = np.random.default_rng(0)
for size in (1, 2, 3, 4, 6):
    tables = rng.normal(size=(200000, size, size))
    curvature = np.linalg.eigvalsh(tables + tables.transpose(0, 2, 1))
    valley = (curvature > 0).all(axis=1).mean()
    peak = (curvature < 0).all(axis=1).mean()
    saddle = ((curvature > 0).any(axis=1) & (curvature < 0).any(axis=1)).mean()
    print(f"weights {size}   valley {valley:6.2%}   peak {peak:6.2%}   saddle {saddle:6.2%}")
```

<pre class="gl-out" markdown="0"><code>weights 1   valley 49.99%   peak 50.01%   saddle  0.00%
weights 2   valley 14.67%   peak 14.56%   saddle 70.77%
weights 3   valley  2.50%   peak  2.47%   saddle 95.02%
weights 4   valley  0.26%   peak  0.23%   saddle 99.52%
weights 6   valley  0.00%   peak  0.00%   saddle 100.00%</code></pre>

With two weights 71% of the flat places are saddles, with three 95%, and with six less than one in ten thousand is anything else. This is even more than with coins, because the curvatures of one table aren’t independent of each other. A real network differs from a random table, so these numbers can’t be carried over to it directly. But the direction is the same. In 2014 Yann Dauphin and his colleagues found that in networks, too, flat places with a high error are mostly saddles, while real valleys have a low error.

## What a saddle does to training

Near a saddle the slope is very gentle, so the steps become tiny. The error hardly falls for a long time, and it seems that training is over. Then the ball reaches the edge, and the error suddenly starts falling again.

What helps is anything that pushes the ball. The random errors of [stochastic gradient descent](/glossary/stochastic-gradient-descent/) move it off the middle. [Momentum](/glossary/momentum/) carries it across the flat place. [Adam](/glossary/adam/) makes the steps longer in the directions where the slope is gentle.
