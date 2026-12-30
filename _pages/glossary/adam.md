---
layout: term
permalink: /glossary/adam/
term: adam
title: "Adam"
aka: "Adaptive moment estimation, Adam optimizer"
seo_title: "Adam optimizer, a step size for every weight"
seo_description: "How the Adam optimizer works, in plain words. Why it remembers past gradients, what its settings mean, and how it compares with plain gradient descent."
answer: "Adam, together with its variants, is the most common way of training neural networks, programs that learn from examples. A network learns by correcting its weights, the numbers it works with, and Adam chooses how large each correction should be. It remembers for every weight in which direction it has been corrected lately and how strongly. A weight that is always corrected the same way moves at full speed, and one corrected back and forth moves much more slowly."
draw:
  label: "Right answers of one network trained by plain descent and by Adam at three rates each. Plain descent 22, 50 and 38%. Adam 58, 87 and 85%."
  rows:
    - { name: "descent, 0.03", width: 22, text: "22%", rest: true }
    - { name: "descent, 0.3", width: 50, text: "50%", rest: true }
    - { name: "descent, 3", width: 38, text: "38%", rest: true }
    - { name: "Adam, 0.001", width: 58, text: "58%" }
    - { name: "Adam, 0.01", width: 87, text: "87%" }
    - { name: "Adam, 0.1", width: 85, text: "85%" }
  note: "Shares of right answers of the same network after the same number of steps, trained by plain gradient descent and by Adam. The numbers on the left are learning rates, three were tried for each method."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Adam in the training of a translator"
  - url: /blog/2026/transformers-from-scratch-06-sweeps/
    why: "Which learning rate and which warm-up to choose, checked in a series of runs"
sources:
  - "Kingma, D. P., & Ba, J. (2014). [Adam: a method for stochastic optimization](https://arxiv.org/abs/1412.6980). ICLR 2015."
  - "Loshchilov, I., & Hutter, F. (2017). [Decoupled weight decay regularization](https://arxiv.org/abs/1711.05101). ICLR 2019."
near: [adamw, gradient-descent, learning-rate, muon]
og_image: https://modelsofmind.com/assets/img/glossary/card-adam.png
og_image_alt: "Adam optimizer, a step size for every weight"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How it works

A rule by which the weights are changed is called an optimizer. The simplest one is [gradient descent](/glossary/gradient-descent/). There the step is the gradient times the [learning rate](/glossary/learning-rate/), a number chosen in advance that sets the size of the steps. The gradient shows how the error of the network changes when a weight grows a little. So the weight is moved the opposite way, and the error becomes smaller. Different weights can have very different gradients, a thousand for one and a thousandth for another, and one rate can’t suit both.

Adam keeps two averages for each weight.

$$m \leftarrow \beta_1 m + (1 - \beta_1)\, g \qquad v \leftarrow \beta_2 v + (1 - \beta_2)\, g^2$$

Here $$g$$ is the new gradient. The number $$m$$ is the average of the recent gradients, and it shows the direction. The number $$v$$ is the average of their squares, and it shows how large they usually are. The settings $$\beta_1 = 0.9$$ and $$\beta_2 = 0.999$$ say how slowly the past is forgotten. The first average remembers roughly the last ten steps, the second the last thousand.

$$w \leftarrow w - \eta \, \frac{m}{\sqrt{v} + \epsilon}$$

Here $$w$$ is the weight, and the arrows mean that the number on the left is replaced with what stands on the right. The step is the first average divided by the root of the second, times the rate $$\eta$$. The tiny number $$\epsilon$$ is there so that nothing is divided by zero.

## Three weights

Let us give Adam three weights with different gradients and see how far each moves in ten steps.

```python
import math

def adam(gradients, rate=0.001, keep=0.9, keep_size=0.999, tiny=1e-8):
    mean = size = weight = 0
    for step, g in enumerate(gradients, start=1):
        # where the gradient usually points, and how large it usually is
        mean = keep * mean + (1 - keep) * g
        size = keep_size * size + (1 - keep_size) * g * g
        # both start from zero, and at first this makes them too small
        m, s = mean / (1 - keep ** step), size / (1 - keep_size ** step)
        weight -= rate * m / (math.sqrt(s) + tiny)
    return weight

for name, gradients in (("1000 each time", [1000] * 10),
                        ("0.001 each time", [0.001] * 10),
                        ("5 and -5 in turn", [5, -5] * 5)):
    plain = -0.001 * sum(gradients)
    print(f"{name:16}  plain descent {plain:9.5f}   Adam {adam(gradients):8.5f}")
```

<pre class="gl-out" markdown="0"><code>1000 each time    plain descent -10.00000   Adam -0.01000
0.001 each time   plain descent  -0.00001   Adam -0.01000
5 and -5 in turn  plain descent  -0.00000   Adam -0.00155</code></pre>

Each line shows how much one weight has changed. The minus means that it became smaller.

The first weight gets a gradient of 1,000 each time and the second 0.001. The learning rate is 0.001 for both methods. With plain descent the first weight moves by 10 and the second by 0.00001, a million times less. With Adam both move by 0.01, that is, ten steps of 0.001. In the division the size of the gradient cancels out like equal factors in a fraction, and only the direction is left.

The third weight gets 5 and −5 in turn. With plain descent it goes 0.005 one way and then 0.005 back, so after ten steps it is where it began, and −0.00000 is simply zero. Adam moves it by 0.00155, about six times less than the others, because its average is close to zero while the usual size is large. If the corrections contradict one another, Adam makes small steps.

One line of the program isn’t in the formulas above. Both averages start from zero and are too small at the first steps, so they are divided by a number that corrects this.

## Where it helps

Let us make a task on purpose in which the weights need different steps. A network reads handwritten digits, but the closer a dot is to the end of the picture, the weaker it is, and the last one is a thousand times weaker than the first.

```python
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

digits = load_digits()
scale = torch.logspace(0, -3, 64)  # the last inputs are a thousand times weaker
x = torch.tensor(digits.data / 16, dtype=torch.float32) * scale
y = torch.tensor(digits.target)
x, x_new, y, y_new = train_test_split(x, y, train_size=1000, random_state=0)

for name, rates in (("SGD", (0.03, 0.3, 3)), ("Adam", (0.001, 0.01, 0.1))):
    for rate in rates:
        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
        optimizer = getattr(torch.optim, name)(net.parameters(), lr=rate)
        for epoch in range(20):
            for part in torch.randperm(1000).split(50):
                optimizer.zero_grad()
                nn.functional.cross_entropy(net(x[part]), y[part]).backward()
                optimizer.step()
        right = (net(x_new).argmax(dim=-1) == y_new).float().mean()
        print(f"{name:4} rate {rate:5}   right answers {right:.0%}")
```

<pre class="gl-out" markdown="0"><code>SGD  rate  0.03   right answers 22%
SGD  rate   0.3   right answers 50%
SGD  rate     3   right answers 38%
Adam rate 0.001   right answers 58%
Adam rate  0.01   right answers 87%
Adam rate   0.1   right answers 85%</code></pre>

*SGD* is stochastic gradient descent, that is, plain descent on random portions of examples. Of the three rates we tried, its best result is 50% of right answers, and Adam reaches 87%. The weights that work with weak dots get small gradients, and plain descent hardly moves them.

In a language model something similar happens by itself. The weights that belong to a rare word get a gradient only when the word occurs, while the weights of a frequent word get it all the time.

## What it costs

Adam stores two more numbers for each weight. For a model with 8 billion weights that is another 64 GB when each number takes 4 bytes. This is one of the reasons why training needs much more memory than using a finished model.

The rate still has to be chosen. In PyTorch it is 0.001 unless you say otherwise, and for large models it is usually lower and at first grows gradually from zero, which is called [warm-up](/glossary/warmup/).

Diederik Kingma and Jimmy Ba proposed Adam in 2014. Today large models are mostly trained with its variant [AdamW](/glossary/adamw/). Among the newer methods is [Muon](/glossary/muon/), which works out the correction for a whole table of weights together.
