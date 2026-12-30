---
layout: term
permalink: /glossary/correlation/
term: correlation
title: "Correlation"
aka: "Pearson correlation coefficient"
seo_title: "Correlation, and why storks do not bring babies"
seo_description: "Correlation says how well two quantities move together, from −1 to 1. Storks and births in 17 countries in Python, a hidden cause, and what the number misses."
answer: "Correlation is a number from −1 to 1 that says how closely two quantities change together. At 1 the points lie exactly on a rising line, at −1 on a falling one, and at 0 no straight line can be seen. It shows that there is a connection, but it doesn’t say what causes it. One quantity may influence the other, or a third one may move them both."
lessons:
  - url: /blog/2026/cognitive-science-01-fmri-encoding/
    why: "How a model of the brain is judged by correlation"
sources:
  - "Matthews, R. (2000). [Storks deliver babies (p = 0.008)](https://doi.org/10.1111/1467-9639.00013). Teaching Statistics, 22(2), 36–38."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [mutual-information, cosine-similarity, linear-regression, encoding-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-correlation.png
og_image_alt: "Correlation, and why storks do not bring babies"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/correlation.liquid %}

## Storks and babies

In 2000 Robert Matthews took 17 European countries and compared the number of pairs of storks with the number of births in a year. Let us repeat his calculation.

```python
import numpy as np

# pairs of storks and thousands of births a year in 17 countries (Matthews, 2000)
storks = [100, 300, 1, 5000, 9, 140, 3300, 2500, 4, 5000, 5, 30000, 1500, 5000, 8000, 150, 25000]
births = [83, 87, 118, 117, 59, 774, 901, 106, 188, 124, 551, 610, 120, 367, 439, 82, 1576]
area = [28750, 83860, 30520, 111000, 43100, 544000, 357000, 132000, 41900, 93000, 301280,
        312680, 92390, 237500, 504750, 41290, 779450]
r = lambda a, b: np.corrcoef(a, b)[0, 1]
print(f"storks and births  {r(storks, births):.2f}")
print(f"area and storks    {r(area, storks):.2f}")
print(f"area and births    {r(area, births):.2f}")

x = np.linspace(-1, 1, 201)
print(f"x and x squared    {abs(r(x, x ** 2)):.2f}")
```

<pre class="gl-out" markdown="0"><code>storks and births  0.62
area and storks    0.58
area and births    0.92
x and x squared    0.00</code></pre>

The correlation is 0.62. The probability of getting such a large number by pure chance is 0.008, about one in 125. By the usual rules this is a serious result, and one could write that storks bring babies.

The next two lines, the area with the storks and the area with the births, show what is going on. In a large country there is more room for storks, and there are more people too. The area moves both numbers, and because of it they seem to be linked with each other. Such a hidden third quantity is called a confounder.

## How it is computed

Take two columns of numbers. In each one, subtract the mean and divide by the standard deviation, so that the units disappear. Then multiply the numbers in pairs and average the products.

$$r = \frac{1}{n} \sum_{i=1}^{n} \frac{x_i - \bar{x}}{\sigma_x} \cdot \frac{y_i - \bar{y}}{\sigma_y}$$

Here $$x_i$$ and $$y_i$$ are the numbers of the two columns, $$n$$ is how many pairs there are, $$\bar{x}$$ and $$\bar{y}$$ are the means, and $$\sigma_x$$ and $$\sigma_y$$ are the standard deviations.

If both numbers are above their means or both are below, the product is positive. If they usually go apart, it is negative. If there is no order in this, the products cancel out.

It is the same as the [cosine similarity](/glossary/cosine-similarity/) of two columns from which their means have been subtracted.

## What it doesn’t see

The last line of the output is a number and its square. One is computed exactly from the other, there couldn’t be a closer connection, and yet the correlation is zero. For positive numbers the square grows, for negative ones it falls, and the two halves cancel out. Correlation notices only straight lines. So it is worth drawing the points before trusting the number. For a curved dependence there is the [mutual information](/glossary/mutual-information/).

It is also sensitive to a single strange point. One very large value can create a high correlation where there is none.

## How to find the cause

The best way is an experiment. The researcher changes one quantity and sees whether the other one moves. If people take part, they are divided into groups at random. If there is no way to do that, as with storks, the suspicious third quantity is taken into account in the calculation.

In machine learning this matters because models learn from correlations. If in all the photos cows stand on grass, a model may learn to recognize the grass. It will be wrong when it meets a cow on a beach.
