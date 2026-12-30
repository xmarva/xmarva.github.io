---
layout: term
permalink: /glossary/convexity/
term: convexity
title: "Convexity"
aka: "Convex function, convex optimization"
seo_title: "Convex functions and why a bowl is easy to descend"
seo_description: "A convex function is shaped like a bowl and has a single bottom, so any descent leads there. A test with a string in Python and why networks are different."
answer: "A convex function has the shape of a bowl. If any two points of it are joined with a straight string, the string never goes under the curve. Such a bowl has only one bottom, so a descent from any place ends in the best possible answer. Simple models, such as linear and logistic regression, have a convex error. The error of neural networks isn’t convex, and this makes their training harder to predict."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "How a model goes down when its error has many valleys"
sources:
  - "Boyd, S., & Vandenberghe, L. (2004). [Convex optimization](https://web.stanford.edu/~boyd/cvxbook/). Cambridge University Press."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [local-minimum, linear-regression, gradient-descent, saddle-point]
og_image: https://modelsofmind.com/assets/img/glossary/card-convexity.png
og_image_alt: "Convex functions and why a bowl is easy to descend"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/convexity.liquid %}

## The test with a string

Draw a curve, choose two points on it and stretch a string between them. In a bowl the string hangs in the air above the curve, wherever you put its ends. If there is a hill somewhere, one can choose the ends so that the hill comes up through the string.

This is the definition of convexity. It is enough to compare the middle of the string with the curve below it. The program does this for four functions with 10,000 random pairs of points each.

```python
import math
import random

functions = {
    "square": lambda x: x ** 2,
    "distance to zero": lambda x: abs(x),
    "exponent": lambda x: math.exp(x),
    "two valleys": lambda x: x ** 4 - 3 * x ** 2 + x,
}
random.seed(0)
for name, f in functions.items():
    broken = 0
    for _ in range(10000):
        a, b = random.uniform(-2, 2), random.uniform(-2, 2)
        if f((a + b) / 2) > (f(a) + f(b)) / 2 + 1e-9:
            broken += 1
    print(f"{name:17} the middle is above the string {broken / 10000:.0%}")
```

<pre class="gl-out" markdown="0"><code>square            the middle is above the string 0%
distance to zero  the middle is above the string 0%
exponent          the middle is above the string 0%
two valleys       the middle is above the string 48%</code></pre>

The square of a number, the distance to zero and the exponential function never broke the rule. The last function has two valleys with a hill between them, and in 48% of the cases the curve was above the string.

## Why a bowl is convenient

A bowl has no false bottoms. If you are standing at a place where every way leads up, it is the lowest place of all. So the answer doesn’t depend on where the search began, and two people with the same data will get the same model.

It is also possible to prove how many steps the search will take, and to stop when the answer is close enough. For this reason problems in finance, logistics and engineering are often written so that they become convex.

[Linear regression](/glossary/linear-regression/) and [logistic regression](/glossary/logistic-regression/) have an error of this kind. That is one of the reasons why they are still used widely, although there are stronger models.

## Why networks are not like that

Take a network with two cells between its input and its output and swap the cells together with all their connections. The network does exactly the same as before, but its weights stand in other places. So we have two equally good points far from each other. Halfway between them both cells have the same averaged weights, and such a network usually works much worse. There is a hill between two valleys, and this can’t be a bowl.

With thousands of cells there is an enormous number of such swaps, and so of equal valleys. Nobody can promise that training has found the best of them. In practice this turned out to be less terrible than people once feared. In large networks most of the valleys that training reaches are almost equally good. More about this is on the page about the [local minimum](/glossary/local-minimum/).
