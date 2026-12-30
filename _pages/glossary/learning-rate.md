---
layout: term
permalink: /glossary/learning-rate/
term: learning-rate
title: "Learning rate"
aka: "Step size"
seo_title: "Learning rate, how large the steps of training should be"
seo_description: "What the learning rate of a neural network is, what happens when it is too high or too low, how it is changed during training and how to choose it."
answer: "The learning rate is a number that says how strongly a neural network, a program that learns from examples, changes after each portion of them. The network makes a prediction, compares it with the right answer and corrects its weights, the numbers it works with. If the corrections are too large, it keeps jumping past a good solution, and if they are too small, training takes far too long. It is usually the first setting people choose when they train a network."
draw:
  label: "Right answers after the same training at different learning rates. 10% at 0.0001, 14% at 0.001, 66% at 0.01, 93% at 0.1, 97% at 1 and 10% at 10."
  rows:
    - { name: "0.0001", width: 10, text: "10%", rest: true }
    - { name: "0.001", width: 14, text: "14%", rest: true }
    - { name: "0.01", width: 66, text: "66%", rest: true }
    - { name: "0.1", width: 93, text: "93%" }
    - { name: "1", width: 97, text: "97%" }
    - { name: "10", width: 10, text: "10%", rest: true }
  note: "On the left are six learning rates, on the right the share of right answers of the same network after the same training. It learns to read handwritten digits, and there are ten of them, so 10% is what one gets by answering at random."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "The learning rate of a translator, and why it changes along the way"
  - url: /blog/2026/transformers-from-scratch-06-sweeps/
    why: "How the rate was chosen, with a chart of all the attempts"
sources:
  - "Bengio, Y. (2012). [Practical recommendations for gradient-based training of deep architectures](https://arxiv.org/abs/1206.5533). arXiv."
  - "Loshchilov, I., & Hutter, F. (2016). [SGDR: stochastic gradient descent with warm restarts](https://arxiv.org/abs/1608.03983). ICLR."
  - "Brown, T. B., Mann, B., Ryder, N., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). NeurIPS."
near: [warmup, adam, gradient-descent, gradient-clipping]
og_image: https://modelsofmind.com/assets/img/glossary/card-learning-rate.png
og_image_alt: "Learning rate, how large the steps of training should be"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## The formula

$$w \leftarrow w - \eta \, g$$

Here $$w$$ is one of the network’s weights, and the arrow means that it is replaced with what stands on the right. The error is a number that shows how far the network’s answers are from the right ones. The gradient $$g$$ shows how the error changes when this weight grows a little. It is found by a calculation called [backpropagation](/glossary/backpropagation/), which goes through the network from the end to the beginning.

The learning rate is the Greek letter $$\eta$$ (eta). The minus sign is there because we want the error to become smaller. This way of learning is called [gradient descent](/glossary/gradient-descent/).

For example, if the gradient is 2 and the rate is 0.1, the weight becomes smaller by 0.2.

## Six rates for one network

We take a small network and teach it to read handwritten digits six times. Everything is the same each time except the rate.

```python
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

digits = load_digits()
x = torch.tensor(digits.data / 16, dtype=torch.float32)
y = torch.tensor(digits.target)
x, x_new, y, y_new = train_test_split(x, y, train_size=1000, random_state=0)

for rate in (0.0001, 0.001, 0.01, 0.1, 1, 10):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    for epoch in range(20):
        for part in torch.randperm(1000).split(50):
            loss = nn.functional.cross_entropy(net(x[part]), y[part])
            net.zero_grad()
            loss.backward()
            with torch.no_grad():
                for w in net.parameters():
                    w -= rate * w.grad  # the step
    right = (net(x_new).argmax(dim=-1) == y_new).float().mean()
    print(f"learning rate {rate:6}   right answers {right:.0%}")
```

<pre class="gl-out" markdown="0"><code>learning rate 0.0001   right answers 10%
learning rate  0.001   right answers 14%
learning rate   0.01   right answers 66%
learning rate    0.1   right answers 93%
learning rate      1   right answers 97%
learning rate     10   right answers 10%</code></pre>

In each line there is the rate and the share of right answers on digits the network hasn’t seen. Every time it goes through the examples twenty times. At 0.0001 this isn’t enough, and it learns almost nothing. At 0.01 it is on the way, but hasn’t got there yet. At 1 it reads 97% of new digits. At 10 the steps are so large that the network breaks and does no better than answering at random.

A rate ten times larger or smaller gives a very different result. So people first try rates ten times apart, such as 0.01, 0.1 and 1, and then the numbers between the best of them.

The rate of 1 suits this network and this method. With [Adam](/glossary/adam/) and its variants, the methods most often used today, the usual rates are much smaller, about 0.001 for a small network and 0.0001 for a large language model.

## Why it changes during training

The very first steps are made small, because the numbers in a new network are random and a large correction can spoil it. After that the network is still far from a good solution, and large steps are useful. At the end they get in the way, because the network keeps jumping past the solution. So the rate is changed by a plan, which is called a schedule.

```python
import math

peak, warmup, total = 0.001, 1000, 10_000

def rate(step):
    if step < warmup:
        return peak * step / warmup               # the rate grows
    part = (step - warmup) / (total - warmup)     # how much is behind, from 0 to 1
    return peak * (1 + math.cos(math.pi * part)) / 2  # and slowly goes down

for step in (0, 100, 500, 1000, 3000, 5500, 8000, 10_000):
    print(f"step {step:6,}   rate {rate(step):.6f}")
```

<pre class="gl-out" markdown="0"><code>step      0   rate 0.000000
step    100   rate 0.000100
step    500   rate 0.000500
step  1,000   rate 0.001000
step  3,000   rate 0.000883
step  5,500   rate 0.000500
step  8,000   rate 0.000117
step 10,000   rate 0.000000</code></pre>

For the first thousand steps the rate grows from zero, which is called [warm-up](/glossary/warmup/). Then it goes down along a curve that looks like half of a wave, slowly at first, faster in the middle and slowly again near the end. This plan is called a cosine schedule, after the function `math.cos` in the program.

GPT-3, a large language model of 2020, was trained like this. Its rate grew during the first 375 million tokens, that is, pieces of text, and then went down along a cosine to a tenth of its largest value.

## How to choose it

| What you see | What to try |
|---|---|
| The error falls very slowly from the first step | a rate ten times higher |
| The error falls and then jumps up and down | a rate two or three times lower |
| The error grows, or the program prints `nan` (“not a number”) | a rate ten times lower, and warm-up |
| The error fell quickly and then stopped | lower the rate towards the end |

If you change how many examples the network sees before each correction, look for the rate again. With more examples the gradient is more exact, and the steps can usually be larger.
