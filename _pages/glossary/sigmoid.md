---
layout: term
permalink: /glossary/sigmoid/
term: sigmoid
title: "Sigmoid"
aka: "Logistic function, S-curve"
seo_title: "The sigmoid function, and why hidden layers dropped it"
seo_description: "The sigmoid squeezes any number into the space between 0 and 1. See its curve and slope in Python, why hidden layers gave it up, and where it is still needed."
answer: "The sigmoid is a function that takes any number and returns one between 0 and 1. Large negative numbers become almost 0, large positive ones almost 1, and zero becomes 0.5. Its graph looks like a stretched letter S. It is used where a probability or a share is needed, for example what part of a signal to let through. Early networks had it in every layer, but signals faded in it, and hidden layers moved on to other functions."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "How a sigmoid teaches a model to match pictures with captions"
sources:
  - "Glorot, X., & Bengio, Y. (2010). [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html). AISTATS."
  - "Hochreiter, S., & Schmidhuber, J. (1997). [Long short-term memory](https://doi.org/10.1162/neco.1997.9.8.1735). Neural Computation, 9(8), 1735–1780."
near: [logistic-regression, relu, softmax, activation-functions]
og_image: https://modelsofmind.com/assets/img/glossary/card-sigmoid.png
og_image_alt: "The sigmoid function, and why hidden layers dropped it"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/sigmoid.liquid %}

## How to get a chance from any number

A model computes something and gets 7.3, or −40, or 0.2. We want to read this as an answer to the question “how likely is it”. A probability has to lie between 0 and 1, and it is good if a larger number gives a larger probability. The sigmoid does exactly this.

$$\sigma(x) = \frac{1}{1 + e^{-x}}$$

If $$x$$ is large, $$e^{-x}$$ is close to zero, and we get almost 1. If $$x$$ is a large negative number, the lower part of the fraction is huge, and we get almost 0.

```python
import math

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

for x in (-10, -2, 0, 2, 10):
    s = sigmoid(x)
    print(f"x {x:4}   sigmoid {s:.5f}   slope {s * (1 - s):.5f}")
```

<pre class="gl-out" markdown="0"><code>x  -10   sigmoid 0.00005   slope 0.00005
x   -2   sigmoid 0.11920   slope 0.10499
x    0   sigmoid 0.50000   slope 0.25000
x    2   sigmoid 0.88080   slope 0.10499
x   10   sigmoid 0.99995   slope 0.00005</code></pre>

The curve is symmetrical. The answers for −2 and 2 add up to 1. This is convenient, because if an email is spam with a probability of 0.88, it is an ordinary one with a probability of 0.12.

It isn’t new. In the 19th century Pierre François Verhulst used this curve to describe the growth of a population. At first there are few people and growth is slow, then it speeds up, and then there isn’t enough land and food, and it stops.

## Why hidden layers gave it up

Hidden layers are all the layers between the input and the output of a network. To see what went wrong in them, look at the last column of the output, the slope. This is the [derivative](/glossary/derivative/), and it says how much of a change passes through the function. In the middle it is 0.25, and that is the maximum. At 10 it is 0.00005.

When a network learns, news about the error passes back through every layer, and at each of them it is multiplied by the slope. In the best case it becomes four times smaller at every layer. After ten layers less than a millionth is left. If the numbers that come into the sigmoid are large, its slope there is almost zero, and the cell practically stops learning. People say that it is saturated.

In 2010 Xavier Glorot and Yoshua Bengio showed this in detail, and hidden layers began to move to [ReLU](/glossary/relu/) and its relatives, whose slope for positive numbers doesn’t get smaller.

## Where it is still at work

**At the output**, when there are two answers. This is [logistic regression](/glossary/logistic-regression/).

**When several labels can be right at once.** A photo can contain both a dog and a beach, so each label gets a sigmoid of its own. If only one answer is allowed, [softmax](/glossary/softmax/) is used.

**In gates.** A gate is a number between 0 and 1 by which a signal is multiplied. Zero means closed, one means open. Recurrent networks like the LSTM, which read a text word by word, decided in this way what to remember and what to forget. The function [SwiGLU](/glossary/swiglu/) in modern language models is a gate as well, and there a close relative of the sigmoid does the work.
