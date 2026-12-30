---
layout: term
permalink: /glossary/gradient/
term: gradient
title: "Gradient"
aka: "Vector of partial derivatives"
seo_title: "What a gradient is and how it shows a network the way"
seo_description: "A gradient is a list of derivatives, one for every weight. It points where the error grows fastest. A small model in Python whose error falls from 76.5 to 0.67."
answer: "A gradient is a list of derivatives, one for every number that can be changed. It says in which direction a quantity grows fastest and how steep the climb is. If you stand on a hillside in fog, the gradient points straight uphill, and by going the opposite way you descend as fast as possible. Training a neural network means computing the gradient of its error again and again and taking small steps against it."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "What a model does with the gradient at every step of training"
sources:
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
  - "Baydin, A. G., Pearlmutter, B. A., Radul, A. A., & Siskind, J. M. (2018). [Automatic differentiation in machine learning: a survey](https://arxiv.org/abs/1502.05767). Journal of Machine Learning Research, 18(153), 1–43."
near: [derivative, gradient-descent, backpropagation, gradient-clipping]
og_image: https://modelsofmind.com/assets/img/glossary/card-gradient.png
og_image_alt: "What a gradient is and how it shows a network the way"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/gradient.liquid %}

## A hillside in fog

You are standing on a slope and can’t see further than your own feet. You want to go down. You can try a small step east and notice how much higher or lower you are, then do the same to the north. Two numbers are enough to know the steepest way from this place.

These two numbers are the gradient. If one step east lifts you by 3 centimetres and one step north by 4, the gradient is [3, 4]. It is a [vector](/glossary/vector/), so it has a direction, the way up, and a length, the steepness. Here the length is 5.

In a formula it is a list of partial [derivatives](/glossary/derivative/).

$$\nabla f = \left[ \frac{\partial f}{\partial x_1}, \frac{\partial f}{\partial x_2}, \dots \right]$$

The sign $$\nabla$$ is called nabla and means “the gradient of”. Each fraction says how fast $$f$$ changes when one number moves and the others stand still.

## Two weights and four days

Let us teach a tiny model to predict how many tasks a person does in a day from the hours of sleep and the cups of coffee. The data are invented, and there are only four days. The model multiplies each of the two numbers by its weight and adds them up. The error is the mean of the squared mistakes.

```python
import numpy as np

# hours of sleep, cups of coffee -> how many tasks were done
days = np.array([[8, 1], [5, 3], [7, 2], [4, 1]])
tasks = np.array([10, 9, 10, 5])

def error(weights):
    return ((days @ weights - tasks) ** 2).mean()

weights = np.array([0.0, 0.0])
for step in range(4):
    gradient = 2 * days.T @ (days @ weights - tasks) / len(tasks)
    print(f"error {error(weights):6.2f}   weights {weights.round(2)}   gradient {gradient.round(1)}")
    weights = weights - 0.01 * gradient
```

<pre class="gl-out" markdown="0"><code>error  76.50   weights [0. 0.]   gradient [-107.5  -31. ]
error   3.01   weights [1.08 0.31]   gradient [-18.4  -6.6]
error   0.76   weights [1.26 0.38]   gradient [-2.9 -2.4]
error   0.67   weights [1.29 0.4 ]   gradient [-0.2 -1.6]</code></pre>

At the start both weights are zero, so the model always answers 0, and the error is 76.5. The gradient is [−107.5, −31]. Both numbers are negative, so the error falls when the weights grow. The first is further from zero, so at the moment the weight of sleep matters more.

Then the weights take a small step against the gradient. It is multiplied by 0.01, and this factor is called the [learning rate](/glossary/learning-rate/). After one step the error is 3.01, after three it is 0.67. The gradient gets shorter as well, because the ground becomes flatter near the bottom.

## The gradient of a large network

A model with 7 billion weights has a gradient of 7 billion numbers, and a new one is needed at every step. Finding each of them with a separate small shift would take 7 billion runs of the network. [Backpropagation](/glossary/backpropagation/) finds all of them in one pass from the end to the beginning, and it costs about as much as a few ordinary runs.

There is one more saving. The gradient is computed on a small portion of examples and is only roughly right. This is [stochastic gradient descent](/glossary/stochastic-gradient-descent/).

## What can go wrong

The gradient tells only about the place where you are standing. It doesn’t see whether there is a deeper valley behind the next hill. It also doesn’t say how long the step should be. If the step is too long, you jump over the valley.

In deep networks the gradient can fade to almost zero on its way through the layers, or suddenly become huge. [Residual connections](/glossary/residual-connection/) help in the first case, and [clipping](/glossary/gradient-clipping/) in the second.
