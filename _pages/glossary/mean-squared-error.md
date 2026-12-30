---
layout: term
permalink: /glossary/mean-squared-error/
term: mean-squared-error
title: "Mean squared error"
aka: "MSE, least squares, L2 loss"
seo_title: "Mean squared error, and how one outlier takes it over"
seo_description: "Mean squared error squares every miss and takes the average. Five flats and a penthouse in Python show why it is loved and how one odd value takes it over."
answer: "The mean squared error is the mean of the squares of all the misses. A miss by 1 adds 1 to the sum, a miss by 10 adds 100. So the method cares most about large mistakes, and for their sake it puts up with many small ones. It is easy to compute and to differentiate. Its weakness is that a single strange value in the data can pull the whole answer towards itself."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Where squared errors are used in training a model"
sources:
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
  - "Stigler, S. M. (1981). [Gauss and the invention of least squares](https://doi.org/10.1214/aos/1176345451). The Annals of Statistics, 9(3), 465–474."
near: [loss-function, linear-regression, normal-distribution, variance]
og_image: https://modelsofmind.com/assets/img/glossary/card-mean-squared-error.png
og_image_alt: "Mean squared error, and how one outlier takes it over"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/mean-squared-error.liquid %}

## Guess the rent with one number

There are five flats in a building. Four of them are let for 700 to 850 a month, and the fifth is a penthouse for 4,000. You are asked to name one number that is as close as possible to all five rents. What will you say?

```python
import numpy as np

rents = np.array([700, 750, 800, 850, 4000])     # five flats, one of them a penthouse

guesses = np.arange(600, 4001)
squares = [((rents - guess) ** 2).mean() for guess in guesses]
absolute = [np.abs(rents - guess).mean() for guess in guesses]
print("one number with the smallest squared error ", guesses[np.argmin(squares)], "  mean  ", rents.mean())
print("one number with the smallest absolute error", guesses[np.argmin(absolute)], "  median", np.median(rents))

miss = rents - rents.mean()
print("share of the penthouse in the squared error", round((miss ** 2)[-1] / (miss ** 2).sum(), 2))
```

<pre class="gl-out" markdown="0"><code>one number with the smallest squared error  1420   mean   1420.0
one number with the smallest absolute error 800   median 800.0
share of the penthouse in the squared error 0.8</code></pre>

It depends on how closeness is measured. If we count squares, the best number is 1,420, and this is the mean. If we count the distances themselves, the best number is 800, and this is the median, the middle one of the five.

The last line shows why the answers are so far apart. The penthouse alone makes 80% of the whole squared error. To reduce this part, the answer moves towards it and leaves the four ordinary flats behind.

$$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

Here $$y_i$$ is the real value, $$\hat{y}_i$$ is the prediction, and $$n$$ is the number of examples.

## Why squares

First, the sign disappears. A miss of 5 to either side gives 25, and the misses can’t cancel each other out.

Second, the curve is smooth. The [derivative](/glossary/derivative/) of a square is twice the miss, so far from the goal training takes large steps, and near it small ones. For the absolute miss the step is the same everywhere, and at zero it suddenly changes direction.

Third, there is a reason from probability. If the errors in the data follow the [normal distribution](/glossary/normal-distribution/), the answer with the smallest squared error is also the one that makes the data most likely.

The method is more than two hundred years old. Adrien-Marie Legendre published it in 1805 for calculating the orbits of comets, and Carl Friedrich Gauss wrote that he had been using it since 1795. They argued about who was first.

## When to choose something else

If the data may contain strange values, such as a sensor that failed or a price typed with an extra zero, people take the absolute miss or the Huber loss. For small misses the Huber loss counts squares, and for large ones it counts the plain distance.

Squares also blur the pictures that a model draws. If it can’t decide between two positions of an edge, the smallest squared error is given by something in between, and that looks like a blur. [Diffusion models](/glossary/diffusion-model/) are trained with the squared error too, but there the model predicts the noise that was mixed into a picture, and removes it in many small steps.
