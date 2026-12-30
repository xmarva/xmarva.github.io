---
layout: term
permalink: /glossary/loss-function/
term: loss-function
title: "Loss function"
aka: "Cost function, objective, error function"
seo_title: "What a loss function is and why its choice matters"
seo_description: "A loss function turns all the mistakes of a model into one number that training makes smaller. Two pizza apps in Python show how the choice changes the winner."
answer: "A loss function turns the mistakes of a model into one number. The larger the number, the worse the model does its job. Training consists of changing the weights so that this number becomes smaller. So the loss function is where people tell the model what they want from it. If it is chosen badly, the model will honestly learn to do something else."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "The loss a language model is trained with"
sources:
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [cross-entropy, mean-squared-error, gradient-descent, regularization]
og_image: https://modelsofmind.com/assets/img/glossary/card-loss-function.png
og_image_alt: "What a loss function is and why its choice matters"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/loss-function.liquid %}

## One number for all the mistakes

A model makes thousands of predictions, and in each of them it is wrong by a different amount. To improve it, we have to know whether it has become better on the whole. For this all the mistakes are combined into one number.

There are many ways to do it, and they don’t agree with each other. Take two apps that promise when a pizza will arrive.

```python
import numpy as np

# minutes until the pizza arrives: what the app promised and what happened
real = np.array([30, 25, 40, 35, 95])
app_a = np.array([32, 27, 38, 33, 40])      # good four times, one terrible miss
app_b = np.array([45, 38, 27, 48, 75])      # misses a little every time

for name, promised in (("app A", app_a), ("app B", app_b)):
    miss = promised - real
    print(name, "misses", miss)
    print("   mean of the misses  ", np.abs(miss).mean())
    print("   mean of the squares ", (miss ** 2).mean())
```

<pre class="gl-out" markdown="0"><code>app A misses [  2   2  -2  -2 -55]
   mean of the misses   12.6
   mean of the squares  608.2
app B misses [ 15  13 -13  13 -20]
   mean of the misses   14.8
   mean of the squares  226.4</code></pre>

App A is almost exact four times out of five, but once it was wrong by 55 minutes. App B is wrong by about a quarter of an hour every time. If we take the mean of the misses, A is better, 12.6 against 14.8. If we take the mean of the squares, B is better, 226 against 608, because squaring makes a large miss count much more.

Neither of the answers is the correct one. If you are willing to forgive a rare failure, the first way suits you. If one ruined evening is worse than several small delays, take the second.

## The usual choices

When a number is predicted, the loss is most often the [mean squared error](/glossary/mean-squared-error/) or the mean of the absolute misses.

When the model chooses one of several answers, it is [cross-entropy](/glossary/cross-entropy/). It looks at the probability that the model gave to the right answer and punishes it severely when this probability is close to zero. Language models are trained with it, and for them the right answer is the next word of a real text.

There are special losses as well. In [contrastive learning](/glossary/contrastive-learning/) the loss is small when the model gives similar vectors to matching pairs, for example a photo and its caption, and different vectors to all the others.

## What a good loss has to be like

For training by [gradient descent](/glossary/gradient-descent/), the loss has to change smoothly when the weights change a little. The share of right answers isn’t suitable. If a weight is moved slightly, usually not a single answer changes, so the share stays the same and doesn’t show where to go. That is why a model is trained with cross-entropy, and the share of right answers is counted later, for people.

## When the loss is not what we wanted

A model has no idea of our intentions, it only sees the number. If the loss of a video service counts minutes of watching, the model will look for whatever keeps people at the screen, whether they are pleased or not. For models that learn from rewards this is called [reward hacking](/glossary/reward-hacking/).

One more thing is often added to the mistakes, a penalty for weights that are too large. This is [regularization](/glossary/regularization/), and it helps the model to work on new data.
