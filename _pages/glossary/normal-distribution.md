---
layout: term
permalink: /glossary/normal-distribution/
term: normal-distribution
title: "Normal distribution"
aka: "Gaussian distribution, bell curve"
seo_title: "Normal distribution, the bell curve and where it fails"
seo_description: "The normal distribution is a bell curve set by two numbers, the mean and the deviation. A million heights in Python, the 68–95–99.7 rule, and where it breaks."
answer: "The normal distribution is a bell-shaped curve. Most values gather near the middle, and the further from it, the rarer they are. Two numbers are enough to draw it, the mean and the standard deviation. It appears wherever many small independent causes add up, for example in the height of people or in the errors of measurement. The starting weights of models are drawn from it at random, and image generators begin with random noise of this kind."
lessons:
  - url: /blog/2026/cognitive-science-03-bayesian-brain/
    why: "How a brain may put together two uncertain signals"
sources:
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
  - "Ho, J., Jain, A., & Abbeel, P. (2020). [Denoising diffusion probabilistic models](https://arxiv.org/abs/2006.11239). NeurIPS."
near: [central-limit-theorem, variance, diffusion-model, mean-squared-error]
og_image: https://modelsofmind.com/assets/img/glossary/card-normal-distribution.png
og_image_alt: "Normal distribution, the bell curve and where it fails"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/normal-distribution.liquid %}

## A million people by height

Let us imagine a million people with a mean height of 171 centimetres and a standard deviation of 7, and count how many of them are close to the middle.

```python
import numpy as np

rng = np.random.default_rng(0)
heights = rng.normal(171, 7, 1_000_000)            # a million people, mean 171 cm, deviation 7
away = np.abs(heights - 171) / 7
for k in (1, 2, 3):
    print(f"within {k} deviations, from {171 - 7 * k} to {171 + 7 * k}   {(away < k).mean():.1%}")

for k in (4, 5, 6):
    from math import erfc, sqrt
    print(f"further than {k}: one person in {1 / erfc(k / sqrt(2)):,.0f}")
```

<pre class="gl-out" markdown="0"><code>within 1 deviations, from 164 to 178   68.2%
within 2 deviations, from 157 to 185   95.4%
within 3 deviations, from 150 to 192   99.7%
further than 4: one person in 15,787
further than 5: one person in 1,744,278
further than 6: one person in 506,797,346</code></pre>

Within one deviation, from 164 to 178 centimetres, there are 68% of the people. Within two there are 95%, within three 99.7%. These three shares are the same for every normal distribution, whether it is heights, noise in a photo or errors of measurement. It is worth remembering them. If someone says “the mean is 50, the deviation is 5”, you know at once that values above 65 are very rare.

The curve is described by this formula.

$$p(x) = \frac{1}{\sigma \sqrt{2\pi}}\; e^{-\frac{(x - \mu)^2}{2 \sigma^2}}$$

Here $$x$$ is a value, for example a height, $$p(x)$$ is how high the curve is above it, $$\mu$$ (mu) is the mean and $$\sigma$$ (sigma) is the standard deviation. The important part is the square of the distance in the exponent. Because of it the curve falls faster and faster towards the edges.

## Why it turns up so often

A person’s height depends on thousands of genes, on food, sleep and illnesses. Each of these adds or takes away a little. When many small independent effects are added up, a bell comes out, whatever the effects were like. This is the [central limit theorem](/glossary/central-limit-theorem/).

Francis Galton built a machine to show it. Beads fall through rows of pins, and at each pin they bounce to the left or to the right at random. Below they always pile up in the shape of a bell.

## Where it fails

The last lines of the output show how quickly the edges fall. Further than four deviations there is one person in 16,000, further than six one in 500 million. Now take Sultan Kösen, who is 251 centimetres tall. That is more than 11 deviations from the mean, and by the formula such a person should never have existed. His height has a cause of its own, a tumour that affected the pituitary gland, and the sum of small effects has nothing to do with it.

Incomes, the sizes of cities and falls on the stock exchange aren’t normal either. There, huge values are far more frequent than the bell promises. Those who calculated risks by the bell curve have more than once lost a great deal of money.

## Where it is used in machine learning

**Starting weights** are usually taken from a narrow normal distribution, so they are random numbers close to zero.

**[Diffusion models](/glossary/diffusion-model/)** start with pure normal noise and turn it into a picture step by step.

**[Normalization](/glossary/layernorm/)** brings the numbers in a layer to a mean of 0 and a deviation of 1, as in the simplest normal distribution, though the shape itself may be different.

**The [mean squared error](/glossary/mean-squared-error/)** is the right choice exactly when the errors are normal.
