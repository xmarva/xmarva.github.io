---
layout: term
permalink: /glossary/central-limit-theorem/
term: central-limit-theorem
title: "Central limit theorem"
aka: "CLT"
seo_title: "The central limit theorem, or where the bell comes from"
seo_description: "The central limit theorem says that means of large samples form a bell curve, whatever the data look like. Phone calls in Python, and when 30 cases are too few."
answer: "The central limit theorem says that the sum or the mean of many independent quantities is distributed along a bell curve, even if the quantities themselves are distributed quite differently. The more of them there are, the closer to the bell. Thanks to this one can say how exact an estimate is without knowing much about the data. It also explains why the normal distribution turns up so often."
lessons:
  - url: /blog/2026/transformers-from-scratch-04-evaluation/
    why: "How the error of a test score is estimated"
sources:
  - "Fischer, H. (2011). [A history of the central limit theorem](https://doi.org/10.1007/978-0-387-87857-7). Springer."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [normal-distribution, confidence-interval, law-of-large-numbers, paired-bootstrap]
og_image: https://modelsofmind.com/assets/img/glossary/card-central-limit-theorem.png
og_image_alt: "The central limit theorem, or where the bell comes from"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/central-limit-theorem.liquid %}

## Phone calls

Take the length of phone calls. Most of them end within a few minutes, while some drag on for more than half an hour. There is no bell here, the curve falls from the left edge. The mean is 5 minutes. The standard deviation, that is, the usual spread around the mean, is also 5.

Now pick 30 calls at random and write down their mean. Then another 30 and another mean, and so on a hundred thousand times. What shape do these means take?

```python
import numpy as np

rng = np.random.default_rng(0)
# minutes of a phone call: most are short, a few are very long
for calls in (1, 5, 30, 100):
    means = rng.exponential(5, (100_000, calls)).mean(1)
    lean = ((means - means.mean()) ** 3).mean() / means.std() ** 3
    inside = (abs(means - means.mean()) < means.std()).mean()
    print(f"calls {calls:3}   deviation of the mean {means.std():.2f}   lean {lean:.2f}   within one deviation {inside:.0%}")
```

<pre class="gl-out gl-told" markdown="0"><code>calls   1   deviation of the mean 5.01   lean 2.01   within one deviation 86%
calls   5   deviation of the mean 2.24   lean 0.89   within one deviation 70%
calls  30   deviation of the mean 0.91   lean 0.36   within one deviation 69%
calls 100   deviation of the mean 0.50   lean 0.20   within one deviation 68%</code></pre>

*Lean* tells how lopsided the shape is, for a bell it is zero. For single calls it is 2. For means of 5 calls it is 0.89, of 30 calls 0.36, of 100 calls 0.20. The last column shows the share of means within one deviation. For a bell it has to be 68%, and with a hundred calls it is.

So a bell was made out of something that didn’t look like a bell at all.

## Why it happens

For the mean of 100 calls to be very large, almost all of them have to be long at once. This is a rare coincidence. An ordinary mixture of short and long calls can be put together in a huge number of ways, so the means gather in the middle. It is the same as with two dice, where seven is the most frequent, only here there are a hundred dice.

## The bell gets narrower

The other column, the deviation of the mean, is no less useful. With 100 calls it is 0.50, ten times less than for single calls. In general the deviation of a single case is divided by the square root of the number of cases.

$$\text{deviation of the mean} = \frac{\sigma}{\sqrt{n}}$$

Here $$\sigma$$ is the deviation of a single case and $$n$$ is how many we have taken. From this formula people compute a [confidence interval](/glossary/confidence-interval/). A test of a model on 1,000 questions, an opinion poll, a trial of a medicine, everywhere the error is estimated in this way.

## When it can’t be trusted

Textbooks often say that 30 cases are enough. For calls it is almost true, but with stronger lopsidedness it isn’t. If one client out of a thousand brings half of the income, even thousands of cases won’t give a bell.

The quantities also have to be independent. If all the calls were made on the day of a breakdown, they are long for one common reason, and their mean says little about ordinary days.

Abraham de Moivre noticed the first case of this theorem in 1733, when he was studying coin tosses. Pierre-Simon Laplace later extended it.
