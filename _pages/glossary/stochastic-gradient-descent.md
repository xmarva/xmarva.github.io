---
layout: term
permalink: /glossary/stochastic-gradient-descent/
term: stochastic-gradient-descent
title: "Stochastic gradient descent"
aka: "SGD, mini-batch gradient descent"
seo_title: "Stochastic gradient descent, or learning from samples"
seo_description: "Stochastic gradient descent measures the slope on a few random examples and steps at once. In Python it reads a thousand times less data for the same answer."
answer: "Stochastic gradient descent is a way to train a model on small random portions of data. To know exactly which way to change the weights, one would have to look through all the examples before every step. Here a few examples are taken, the direction is found roughly, and the step is made at once. Each step is a little wrong, but there can be many thousands of them. This is how almost all modern networks are trained."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "How a model is fed with batches in training"
sources:
  - "Robbins, H., & Monro, S. (1951). [A stochastic approximation method](https://doi.org/10.1214/aoms/1177729586). The Annals of Mathematical Statistics, 22(3), 400–407."
  - "Keskar, N. S., Mudigere, D., Nocedal, J., Smelyanskiy, M., & Tang, P. T. P. (2016). [On large-batch training for deep learning: generalization gap and sharp minima](https://arxiv.org/abs/1609.04836). ICLR 2017."
near: [gradient-descent, momentum, adam, learning-rate]
og_image: https://modelsofmind.com/assets/img/glossary/card-stochastic-gradient-descent.png
og_image_alt: "Stochastic gradient descent, or learning from samples"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/stochastic-gradient-descent.liquid %}

## A poll in place of a census

To find out what a country thinks, nobody asks every citizen each time. A thousand people chosen at random are asked, and the answer is good enough. The [gradient](/glossary/gradient/) of the error can be measured in the same way. It is a mean over all the examples, and a mean can be estimated from a small random sample.

The word “stochastic” means “random” here. The sample is called a batch, and one pass through all the data is called an epoch.

## How much it saves

Take 100,000 examples and a model with one weight whose right value is 3. We start from zero and count how many examples have to be read before the weight is within 0.1 of the answer.

```python
import numpy as np

rng = np.random.default_rng(0)
x = rng.normal(size=100_000)
y = 3 * x + rng.normal(size=100_000)       # the right answer is 3

for batch in (100_000, 100, 1):
    rng = np.random.default_rng(1)
    weight, seen = 0.0, 0
    while abs(weight - 3) > 0.1:
        chosen = rng.integers(0, len(x), batch) if batch < len(x) else slice(None)
        slope = 2 * ((weight * x[chosen] - y[chosen]) * x[chosen]).mean()
        weight -= 0.02 * slope
        seen += batch
    print(f"examples in a step {batch:6}   examples read before the answer {seen:>9,}")
```

<pre class="gl-out" markdown="0"><code>examples in a step 100000   examples read before the answer 8,300,000
examples in a step    100   examples read before the answer     8,900
examples in a step      1   examples read before the answer        89</code></pre>

The number of steps is almost the same in all three cases, from 83 to 89. But when every step looks through all the data, 8.3 million examples are read. With portions of a hundred it is 8,900, and with single examples it is 89. A rough direction turned out to be enough, because it is corrected at the next step.

The task is very simple here, and in real ones the noise of single examples is more of a problem. So people choose something in between, from a few dozen to several thousand examples in a batch. A graphics card processes a whole batch almost as quickly as a single example.

## What the noise does

Near the bottom the steps don’t calm down. The direction is different each time, and the weights keep trembling around the best place. To make them settle, the [learning rate](/glossary/learning-rate/) is lowered towards the end of training.

The same noise is sometimes useful. It pushes the weights out of shallow hollows and off [saddles](/glossary/saddle-point/). There are also signs that small batches lead to solutions that work better on new data. In 2016 Nitish Keskar and his colleagues compared small and large batches and found this in several networks.

## Where it came from

In 1951 Herbert Robbins and Sutton Monro described how to look for an answer when every measurement contains random errors. They proved that the search comes to the right place if the steps get smaller in a suitable way. In machine learning the idea became indispensable when there was too much data to look through before every step.

Today the plain method is seldom used for large models. With [momentum](/glossary/momentum/), which is a memory of past steps, and a separate step size for each weight it becomes [Adam](/glossary/adam/).
