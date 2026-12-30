---
layout: term
permalink: /glossary/backpropagation/
term: backpropagation
title: "Backpropagation"
aka: "Backprop, backward pass"
seo_title: "Backpropagation, how a network finds its mistakes"
seo_description: "Backpropagation finds how much each weight of a neural network is to blame for a mistake. A tiny network worked out by hand, then checked in PyTorch."
answer: "Backpropagation is the way a neural network, a program that learns from examples, finds out how to correct itself. The network gives an answer, the answer is compared with the right one, and then the calculation goes from the end back to the beginning. On the way it finds for every weight, that is, for every number the network has learned, how the error would change if this weight grew a little. A network may have billions of weights, and this is found for all of them in one such pass."
draw:
  label: "Time to find the corrections for a million weights. 26 minutes when trying the weights one by one, 4.9 milliseconds with backpropagation."
  rows:
    - { name: "one by one", width: 100, text: "26 min", rest: true }
    - { name: "backpropagation", width: 1, text: "0.005 s" }
  note: "The time it takes to find the corrections for all the weights of a network with a million of them. In the first case each weight is changed a little in turn and the error is computed again. The time of the first case is calculated from the time of one such attempt."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "One training step of a translator, from the error to the new weights"
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Why normalization helps the gradients reach the first layers"
sources:
  - "Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0). Nature, 323, 533–536."
  - "Linnainmaa, S. (1976). [Taylor expansion of the accumulated rounding error](https://doi.org/10.1007/BF01931367). BIT, 16(2), 146–160."
near: [gradient-descent, gradient-clipping, residual-connection, adam]
og_image: https://modelsofmind.com/assets/img/glossary/card-backpropagation.png
og_image_alt: "Backpropagation, how a network finds its mistakes"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Two weights by hand

Let us take the smallest network that shows the idea. It multiplies the input by the weight $$a$$, replaces negative numbers with zero (this is the function [ReLU](/glossary/relu/)), and multiplies the result by the weight $$b$$. The input is 2, the right answer is 10, and at first $$a = 1.5$$ and $$b = 2$$.

First we go forward.

$$2 \xrightarrow{\times 1.5} 3 \xrightarrow{\text{ReLU}} 3 \xrightarrow{\times 2} 6$$

The network answered 6, though it should have been 10. The error is the square of the difference, 16.

Now we go back and ask at each step how the error depends on a certain number. The result says how many times larger the change of the error is than the change of this number. For example, −8 means that if the network’s answer grows by 0.01, the error falls by about 0.08.

| Step | How does the error depend on… | Result |
|---|---|---|
| 1 | the network’s answer, 6? The error is the square of the difference, and the derivative of a square is twice the number that was squared. | 2 · (6 − 10) = −8 |
| 2 | the weight $$b$$? The network’s answer is $$b$$ times 3. | −8 · 3 = −24 |
| 3 | the number 3 inside? The network’s answer is this number times $$b$$, that is, times 2. | −8 · 2 = −16 |
| 4 | the weight $$a$$? The number inside is $$a$$ times 2, and ReLU doesn’t change a positive number. | −16 · 2 = −32 |

Each step after the first uses the result of an earlier one and multiplies it by one more number. This is the chain rule from school or university calculus.

Both results are negative, so if the weights grow, the error gets smaller. Both should be increased, and $$a$$ matters more. These numbers together are called the gradient.

```python
import torch

# a network of two weights: multiply, cut the negatives off, multiply again
x, right = 2.0, 10.0
a, b = torch.tensor(1.5, requires_grad=True), torch.tensor(2.0, requires_grad=True)

inner = torch.relu(a * x)     # forward: 3
answer = b * inner            # forward: 6
error = (answer - right) ** 2  # forward: 16

# backward, by hand, from the end to the beginning
d_answer = 2 * (answer - right)     # how the error depends on the answer
d_b = d_answer * inner              # the share of the weight b
d_inner = d_answer * b              # what is passed further back
d_a = d_inner * (inner > 0) * x     # the share of the weight a
print("by hand", d_a.item(), d_b.item())

error.backward()                    # the same, done by PyTorch
print("PyTorch", a.grad.item(), b.grad.item())
```

<pre class="gl-out" markdown="0"><code>by hand -32.0 -24.0
PyTorch -32.0 -24.0</code></pre>

The first number in each line belongs to $$a$$, the second to $$b$$. PyTorch, a Python library for neural networks, computes the same with one command, `backward()`.

## Why go backwards

One could do without it. Change one weight a little, compute the error again, see what has happened, then take the next weight. For a million weights this is a million passes through the network.

```python
import time
import torch
from torch import nn

torch.manual_seed(0)
net = nn.Sequential(nn.Linear(64, 1000), nn.ReLU(), nn.Linear(1000, 1000), nn.ReLU(),
                    nn.Linear(1000, 10))
x, y = torch.randn(100, 64), torch.randint(0, 10, (100,))
weights = sum(w.numel() for w in net.parameters())

def seconds(work, times=50):
    start = time.perf_counter()
    for _ in range(times):
        work()
    return (time.perf_counter() - start) / times

def forward():
    with torch.no_grad():
        return nn.functional.cross_entropy(net(x), y)

def both():
    nn.functional.cross_entropy(net(x), y).backward()

forward(), both()
one, pair = seconds(forward), seconds(both)
print(f"{weights:,} weights")
print(f"nudging the weights one by one: {weights * one / 60:.0f} minutes")
print(f"backpropagation: {pair * 1000:.1f} milliseconds, {pair / one:.1f} forward passes")
```

<pre class="gl-out" markdown="0"><code>1,076,010 weights
nudging the weights one by one: 26 minutes
backpropagation: 4.9 milliseconds, 3.3 forward passes</code></pre>

It would take 26 minutes. With backpropagation the way forward and the way back together take 4.9 milliseconds, about as long as three passes forward. The first time is calculated. The program measures one pass and multiplies it by the number of weights.

So much is saved because of the order. The number −8 from the first step is needed by all the weights, but it is computed once. The same is true of every number found later, since it serves all the weights that stand closer to the beginning.

## What it costs

On the way back, the network needs the numbers it had on the way forward, such as the 3 in our example. So they have to be kept in memory until the end of the step. This is why training takes much more memory than using a finished network.

The numbers passed back are multiplied at each layer, that is, at each stage of processing. If they shrink every time, the first layers learn almost nothing. This is eased by [residual connections](/glossary/residual-connection/), which add the input of a layer to its result, and by [normalization](/glossary/layernorm/), which brings the numbers to a common scale.

If the numbers grow at each layer, the corrections become huge. Then [gradient clipping](/glossary/gradient-clipping/) helps, a limit on the size of a correction.

## What backpropagation doesn’t do

Backpropagation only finds in which direction to change each weight and how strongly the error depends on it. The step itself is made by another part of the program, the optimizer, for example [Adam](/glossary/adam/). These two are often confused.

The method was known to mathematicians before neural networks became popular. Seppo Linnainmaa described it for computer calculations in the 1970s. It became famous in 1986, when David Rumelhart, Geoffrey Hinton and Ronald Williams showed in the journal Nature that networks trained in this way find by themselves what matters in the data.
