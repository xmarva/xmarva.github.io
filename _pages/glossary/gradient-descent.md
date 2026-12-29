---
layout: term
permalink: /glossary/gradient-descent/
term: gradient-descent
title: Gradient descent
aka: Learning rate, SGD
seo_title: Gradient descent, and what the learning rate does
seo_description: "How a neural network learns step by step, what happens when the learning rate is too high, and how to get stuck in a hole. Try it, with an example in Python."
answer: Gradient descent is a way to learn from mistakes in small steps. The model checks which way the error grows and takes a step in the opposite direction. It does this millions of times, until the error is small enough or the money runs out.
play:
  rate: Learning rate
  start: Where to start
  deep: "Reached the very bottom in {steps} steps."
  shallow: "Stuck in the shallow valley after {steps} steps. There is a deeper one, but from here it is uphill both ways, so why leave."
  top: "Sitting on the top of the hill. There is no slope either way, so it doesn’t move."
  walks: "Going the right way, but forty steps weren’t enough. The rate is too low."
  jumps: "Bouncing from wall to wall. The step is too long, and the bottom is left behind every time."
  away: "Flew off the picture at step {steps}. Every jump was longer than the one before."
  note: The height of the curve is the model’s error, the place along it is the model’s only weight. The dots mark forty steps. Start at 2.2 and raise the rate to 0.4, and you will see that a long step sometimes throws you out of a hole.
draw:
  label: "Thirty steps along a stretched valley. Plain descent rushes from wall to wall, descent with momentum goes in a smooth curve, Adam walks to the centre almost straight."
  plain: "plain descent"
  push: "with momentum"
  adam: "Adam"
  left: "left:"
  note: "The same stretched valley seen from above, thirty steps each. The bottom is in the middle of the rings, on the right. The percentage is how much of the first error is left."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "The learning rate, the warmup, and what happens without one"
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Gradient descent in a living network of neurons, and in formulas"
sources:
  - "Cauchy, A.-L. (1847). Méthode générale pour la résolution des systèmes d’équations simultanées. *Comptes rendus hebdomadaires des séances de l’Académie des sciences*, 25, 536–538."
  - "Robbins, H., & Monro, S. (1951). [A stochastic approximation method](https://doi.org/10.1214/aoms/1177729586). *The Annals of Mathematical Statistics*, 22(3), 400–407."
  - "Dauphin, Y., Pascanu, R., Gulcehre, C., Cho, K., Ganguli, S., & Bengio, Y. (2014). [Identifying and attacking the saddle point problem in high-dimensional non-convex optimization](https://arxiv.org/abs/1406.2572). NeurIPS."
  - "Ruder, S. (2016). [An overview of gradient descent optimization algorithms](https://arxiv.org/abs/1609.04747). arXiv."
near: [learning-rate, warmup, backpropagation, muon, overfitting]
og_image: https://modelsofmind.com/assets/img/glossary/card-gradient-descent.png
og_image_alt: Gradient descent, and what the learning rate does
last_modified_at: 2026-12-29
---

{% include glossary/gradient-descent.liquid %}

## How to come down a mountain in fog

Imagine standing on a slope in thick fog, wanting to get down to the valley. All you can see is the ground under your feet. The sensible thing is to feel which way it goes down, take a step, and feel again.

The slope is the model’s error, and the place on it is the model’s weights, the numbers that training changes. The tilt under your feet is called the gradient, and it is delivered by [backpropagation](/blog/2026/cognitive-science-02-biological-neuron/#9-learning-without-backpropagation).

$$w \leftarrow w - \eta \, \nabla L(w)$$

$$w$$ stands for the weights, $$L$$ for the error, $$\nabla L$$ for the direction in which it grows fastest, $$\eta$$ for the learning rate. The minus in the middle is the whole method: go where the error gets smaller.

## A test on marks

Let five students prepare for one to five hours and get from 52 to 74 points. We’ll ask gradient descent to find the line that turns hours into points and then check it against the exact solution.

```python
import numpy as np

hours = np.array([1, 2, 3, 4, 5.0])          # spent studying
score = np.array([52, 58, 61, 70, 74.0])     # marks

def learn(rate, steps=2000):
    a = b = 0.0                  # score = a * hours + b, knowing nothing
    for _ in range(steps):
        error = a * hours + b - score
        a -= rate * 2 * (error * hours).mean()    # against the slope
        b -= rate * 2 * error.mean()
    return a, b

for rate in (0.0001, 0.01, 0.05):
    a, b = learn(rate)
    print(f"rate {rate}: score = {a:.2f} * hours + {b:.2f}")
a, b = learn(0.1, steps=50)
print(f"rate 0.1: score = {a:.1e} * hours + {b:.1e}")
print("exact answer:", np.polyfit(hours, score, 1).round(2))
```

<pre class="gl-out" markdown="0"><code>rate 0.0001: score = 16.19 * hours + 7.40
rate 0.01: score = 5.61 * hours + 46.15
rate 0.05: score = 5.60 * hours + 46.20
rate 0.1: score = -1.0e+08 * hours + -2.8e+07
exact answer: [ 5.6 46.2]</code></pre>

At a rate of 0.05 the answer is right to the last digit shown. At 0.0001 two thousand steps weren’t enough to get even halfway. At 0.1 the steps are too long, and each one overshoots further than the last. After fifty of them every hour of study costs a hundred million points, which many students have suspected all along.

## The learning rate {#learning-rate}

There is hardly a number that matters more in training.

| Rate | What happens |
|---|---|
| Too low | it gets there, though not soon, and may settle in the first hole on the way |
| Just right | the error falls fast, then more and more slowly |
| A bit too high | the error twitches and never goes below a certain level |
| Far too high | the error grows, and soon the program prints NaN, “not a number”, in its place |

So the rate is changed along the way. First comes a warmup. The rate starts almost at zero and is raised little by little, to keep the random weights from being blown apart. Then training goes on at the full rate, and towards the end it is lowered.

## What if it is the wrong valley

In the picture it is easy to get stuck in a shallow hole. Real networks are better off than you’d think. They have billions of weights, and a trap has to go uphill in every direction at once. There is nearly always at least one that still leads down. Saddles are a bigger nuisance, and so are long plateaus where the slope can hardly be felt. A saddle is a level spot from which some ways lead up and others down.

## Who goes down and how

| Method | What it does |
|---|---|
| Plain descent | looks at all the data before every step |
| Stochastic, SGD | takes a handful of examples, so the step is inexact and cheap |
| With momentum | picks up speed when the slope keeps leading the same way |
| Adam and [AdamW](/glossary/muon/#adamw) | find a step of its own for every weight |
| [Muon](/glossary/muon/) | evens out the step between directions |

{% include glossary/gradient-descent-ways.liquid %}

## Older than the telephone

The method was invented by Augustin-Louis Cauchy in 1847. He wanted to compute the orbits of celestial bodies and was tired of solving huge systems of equations head on. The stochastic version came in 1951, from Herbert Robbins and Sutton Monro. Neural networks found it ready to use.
