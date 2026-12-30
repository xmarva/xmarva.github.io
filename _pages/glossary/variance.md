---
layout: term
permalink: /glossary/variance/
term: variance
title: "Variance"
aka: "Standard deviation, spread"
seo_title: "Variance and standard deviation, shown with two buses"
seo_description: "Variance says how widely numbers scatter around their mean. Two bus lines in Python, the standard deviation, and why attention divides by a root."
answer: "Variance says how far numbers scatter around their mean. Each distance from the mean is squared, and the squares are averaged. If all the numbers are equal, the variance is zero. Its square root is called the standard deviation, and it is easier to read, because it is measured in the same units as the data. In neural networks variance is watched closely, so that signals neither fade nor blow up on their way."
lessons:
  - url: /blog/2026/transformers-from-scratch-01-tokenization/
    why: "Why attention scores are divided by a square root"
  - url: /blog/2026/math-for-ml-03-eigenvectors-pca/
    why: "How variance turns into a covariance matrix that answers for every direction at once"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [scaled-dot-product, normal-distribution, expected-value, confidence-interval]
og_image: https://modelsofmind.com/assets/img/glossary/card-variance.png
og_image_alt: "Variance and standard deviation, shown with two buses"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/variance.liquid %}

## Two buses with the same mean

There are two buses to the station. Both come after 10 minutes on average. For eight days in a row you wrote down the waiting time.

```python
import numpy as np

steady = np.array([9, 10, 11, 10, 9, 11, 10, 10])      # minutes until the bus comes
wild = np.array([1, 22, 4, 17, 2, 19, 5, 10])
for name, wait in (("steady", steady), ("wild", wild)):
    print(f"{name:6}   mean {wait.mean()}   variance {wait.var():5.1f}   deviation {wait.std():.1f}")

rng = np.random.default_rng(0)
for size in (4, 64, 1024):                             # dot products of random vectors
    dots = (rng.normal(size=(20_000, size)) * rng.normal(size=(20_000, size))).sum(1)
    print(f"size {size:4}   variance {dots.var():6.0f}   after dividing by the root {(dots / size ** 0.5).var():.2f}")
```

<pre class="gl-out" markdown="0"><code>steady   mean 10.0   variance   0.5   deviation 0.7
wild     mean 10.0   variance  60.0   deviation 7.7
size    4   variance      4   after dividing by the root 1.00
size   64   variance     64   after dividing by the root 1.01
size 1024   variance   1023   after dividing by the root 1.00</code></pre>

*Steady* is always between 9 and 11 minutes. *Wild* sometimes comes in a minute and sometimes in 22. If you have a train to catch, the mean of 10 minutes is of no help, you need to know the spread.

To measure it, take the distance of every number from the mean, square it and average the results.

$$\text{Var}(x) = \frac{1}{n} \sum_{i=1}^{n} (x_i - \bar{x})^2$$

Here $$x_i$$ are the numbers, $$n$$ is how many there are and $$\bar{x}$$ is the mean. For the first bus the variance is 0.5, for the second 60. The units are strange, “square minutes”, so the root is taken. This is the standard deviation, 0.7 and 7.7 minutes. Roughly speaking, this is how far a typical day is from the mean.

## Why the distances are squared

If the distances were simply added, those to the left and to the right would cancel out, and the result would always be zero. After squaring there is no sign. There is another convenience. When independent random numbers are added, their variances are simply added too, while standard deviations aren’t.

## Why attention divides by a root

This last property explains one line in the formula of [attention](/glossary/scaled-dot-product/). Attention is the part of a language model where every word looks for the others that matter to it. One word has a vector called a query, another has a vector called a key, and to compare them, their numbers are multiplied in pairs and the products are added up. If each product has a variance of about 1, then the sum of 64 products has a variance of 64, and the sum of 1,024 products has one of 1,024.

The second half of the output shows exactly this. The longer the vectors, the wilder the scores. The function softmax turns the scores into shares of attention, and with such a spread one score would take almost everything. Then the model would almost stop learning. So the scores are divided by the square root of the length, and the variance is 1 again for any size.

The same care is taken in other places. Starting weights are chosen so that the variance of the signal stays the same from layer to layer, and [normalization](/glossary/layernorm/) returns it to 1 along the way.

## Variance and trust in a result

If the same model is trained five times from different random starts, the results differ a little. If the spread between the runs is larger than the gain from a new idea, the gain may be an accident. That is why good articles write the deviation next to the mean, and a [confidence interval](/glossary/confidence-interval/) is computed from it.
