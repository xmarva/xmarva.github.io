---
layout: term
permalink: /glossary/bias-variance-tradeoff/
term: bias-variance-tradeoff
title: "Bias–variance tradeoff"
aka: "Bias–variance decomposition"
seo_title: "Bias–variance tradeoff, seen on three hundred curves"
seo_description: "A simple model always errs the same way, a flexible one errs differently every time. The bias–variance tradeoff in Python, and why huge networks break it."
answer: "The bias–variance tradeoff describes two reasons why a model errs. A model that is too simple can’t express the truth, and it errs in the same way whatever data it is given. This is bias. A model that is too flexible also learns the accidents of its data, so on other data it comes out quite different. This is variance. As a model is made more complicated, the first error usually falls and the second one grows."
lessons:
  - url: /blog/2026/ai-crypto-trading/
    why: "How a trading bot learned the past by heart, and what came of it"
sources:
  - "Geman, S., Bienenstock, E., & Doursat, R. (1992). [Neural networks and the bias/variance dilemma](https://doi.org/10.1162/neco.1992.4.1.1). Neural Computation, 4(1), 1–58."
  - "Belkin, M., Hsu, D., Ma, S., & Mandal, S. (2019). [Reconciling modern machine-learning practice and the classical bias–variance trade-off](https://doi.org/10.1073/pnas.1903070116). PNAS, 116(32), 15849–15854."
near: [overfitting, regularization, variance, mean-squared-error]
og_image: https://modelsofmind.com/assets/img/glossary/card-bias-variance-tradeoff.png
og_image_alt: "Bias–variance tradeoff, seen on three hundred curves"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/bias-variance-tradeoff.liquid %}

## Three hundred models

To see both errors, we have to train the same kind of model many times on different data. In real life there is only one set of data. In a program we can draw as many as we like.

Let the truth be a smooth wave. We take 20 random points of it, add noise and fit a polynomial, that is, a curve given by several powers of $$x$$. Degree 1 is a straight line, degree 12 is a very flexible curve. Then we take 20 other points and repeat, 300 times for each degree.

```python
import numpy as np

rng = np.random.default_rng(0)
truth = lambda x: np.sin(2 * np.pi * x)
grid = np.linspace(0.05, 0.95, 50)

for degree in (1, 4, 12):
    curves = []
    for _ in range(300):                              # 300 different samples of 20 points
        x = rng.uniform(0, 1, 20)
        y = truth(x) + rng.normal(0, 0.3, 20)
        curves.append(np.polynomial.Polynomial.fit(x, y, degree)(grid))
    curves = np.array(curves)
    bias = ((np.median(curves, 0) - truth(grid)) ** 2).mean()
    spread = np.median((curves - np.median(curves, 0)) ** 2, 0).mean()
    print(f"degree {degree:2}   far from the truth {bias:.3f}   differ from each other {spread:.3f}")
```

<pre class="gl-out" markdown="0"><code>degree  1   far from the truth 0.149   differ from each other 0.014
degree  4   far from the truth 0.001   differ from each other 0.010
degree 12   far from the truth 0.001   differ from each other 0.129</code></pre>

The first column says how far the typical curve is from the truth, and this is the bias. The second says how much the curves differ from each other, and this is the variance.

The straight lines are all alike (0.014) and all wrong (0.149). A wave can’t be drawn with a ruler. The curves of degree 12 are right on average (0.001), but any one of them may be far off (0.129). Degree 4 is good in both respects.

## The formula

$$\text{error} = \text{bias}^2 + \text{variance} + \text{noise}$$

The mean squared error on new data splits into exactly these three parts. The noise is in the data themselves, and no model can remove it.

It resembles shooting at a target. Bias is a sight that has been knocked aside, and all the shots go to the left. Variance is a trembling hand, and the shots scatter around.

## What helps

**Against bias** a richer model is needed, or better features. More data won’t help here, a straight line will remain a straight line.

**Against variance** more data help, as well as [regularization](/glossary/regularization/), which holds back the weights, and averaging. A random forest trains hundreds of flexible trees on different parts of the data and takes the mean of their answers. Their accidental errors cancel out.

High variance is the same thing as [overfitting](/glossary/overfitting/) seen from another side. The sign is familiar, a small error on the training data and a large one on new data.

## Why huge networks don’t follow the rule

According to the old rule, a network with a billion weights trained on a million examples should be a disaster. In practice it works better than a small one. In 2019 Mikhail Belkin and his co-authors showed what happens. While a model grows, the error on new data first falls, then rises, and reaches its peak where the model can just remember all the examples. After that it falls again, often lower than before.

It is called double descent. A very large network has a lot of ways to pass through all the points, and training tends to choose a smooth one among them. So the tradeoff is right for small models, and for large ones it is only half of the picture.
