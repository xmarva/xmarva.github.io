---
layout: term
permalink: /glossary/relu/
term: relu
title: "ReLU"
aka: "Rectified linear unit"
seo_title: "ReLU, the simplest activation function and dead neurons"
seo_description: "What ReLU does to numbers inside a neural network, why it replaced the sigmoid, and how a learning rate that is too high kills neurons. With code."
answer: "ReLU is a simple function inside a neural network. It turns negative numbers into zero and leaves positive ones as they are. A network is made of layers, and each layer multiplies numbers by its weights and adds them up. Two such layers in a row can do no more than one, and with ReLU between them they can do more. Functions that stand between layers are called activation functions. ReLU is the simplest of them, and networks with it learn fast."
draw:
  label: "Six numbers before and after ReLU. Minus 3, minus 2 and minus 1 became zeros, and 1, 2 and 3 stayed the same."
  cells:
    - { name: "before", cells: ["-−3", "-−2", "-−1", "+1", "+2", "+3"] }
    - { name: "after", cells: ["-0", "-0", "-0", "+1", "+2", "+3"] }
  note: "Six numbers before ReLU and after it. The positive numbers (filled cells) stayed the same, and the negative ones became zeros."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Where ReLU stands in the transformer of 2017"
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "What the translation model gains when ReLU is replaced with SwiGLU"
sources:
  - "Nair, V., & Hinton, G. E. (2010). [Rectified linear units improve restricted Boltzmann machines](https://www.cs.toronto.edu/~hinton/absps/reluICML.pdf). ICML."
  - "Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). [ImageNet classification with deep convolutional neural networks](https://proceedings.neurips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html). NeurIPS."
  - "Li, Z., You, C., Bhojanapalli, S., et al. (2023). [The lazy neuron phenomenon: on emergence of activation sparsity in transformers](https://arxiv.org/abs/2210.06313). ICLR."
  - "Mirzadeh, I., Alizadeh, K., Mehta, S., et al. (2024). [ReLU strikes back: exploiting activation sparsity in large language models](https://arxiv.org/abs/2310.04564). ICLR."
near: [gelu, activation-functions, learning-rate, feed-forward]
og_image: https://modelsofmind.com/assets/img/glossary/card-relu.png
og_image_alt: "ReLU, the simplest activation function and dead neurons"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## The formula

ReLU picks the larger of two numbers, zero and the one it was given.

$$\text{ReLU}(x) = \max(0, x)$$

```python
import torch

x = torch.tensor([-3., -1., -0.1, 0.1, 1., 3.], requires_grad=True)
y = torch.relu(x)
y.sum().backward()
print("ReLU ", [round(v, 1) for v in y.tolist()])
print("slope", x.grad.tolist())
```

<pre class="gl-out" markdown="0"><code>ReLU  [0.0, 0.0, 0.0, 0.1, 1.0, 3.0]
slope [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]</code></pre>

The second line of the output is the slope. It says how much the result changes when the input number changes a little.

The slope matters in training. A network learns by correcting its weights, the numbers it is made of. The correction is worked out from the end of the network back to its beginning, and at every layer it is multiplied by the slope. Where the slope is 1, the correction passes in full. Where it is 0, nothing passes.

## Why it became popular

Before ReLU, networks mostly used smooth curves. The sigmoid turns any number into one between 0 and 1, and the hyperbolic tangent into one between −1 and 1. Far from zero both are almost flat, so their slope is close to zero. The correction got smaller at every layer, and the first layers learned very slowly.

In 2012 Alex Krizhevsky, Ilya Sutskever and Geoffrey Hinton used ReLU in AlexNet, a network that recognised objects in photographs. In their test, a small network with ReLU reached an error rate of 25% six times faster than the same network with the hyperbolic tangent.

## Dead neurons

A neuron is one of the numbers inside a layer. If it is negative on every example, ReLU always gives zero, and the slope is zero too. No correction reaches the weights of this neuron any more. It is called dead.

This often happens when the [learning rate](/blog/2026/transformers-from-scratch-06-sweeps/#3-the-learning-rate-first) is too high, that is, when the weights are moved too far in one step of training. Let us check this on a small network with 128 neurons that learns to recognise handwritten digits.

```python
import torch
from sklearn.datasets import load_digits
from torch import nn

x, y = load_digits(return_X_y=True)  # 1,797 handwritten digits, 8 x 8
x, y = torch.tensor(x / 16).float(), torch.tensor(y)

def train(activation, rate, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(64, 128), activation, nn.Linear(128, 10))
    optimizer = torch.optim.SGD(net.parameters(), lr=rate)
    for _ in range(500):
        optimizer.zero_grad()
        nn.functional.cross_entropy(net(x), y).backward()
        optimizer.step()
    silent = (net[0](x) <= 0).all(dim=0).sum().item()  # never above zero
    right = (net(x).argmax(dim=1) == y).float().mean().item()
    return f"{silent:3} silent, {right:4.0%} right"

for activation in (nn.ReLU(), nn.GELU()):
    for rate in (1, 2):
        for seed in (0, 1, 2):
            print(type(activation).__name__, "rate", rate,
                  train(activation, rate, seed))
```

<pre class="gl-out" markdown="0"><code>ReLU rate 1   2 silent, 100% right
ReLU rate 1   7 silent, 100% right
ReLU rate 1   7 silent, 100% right
ReLU rate 2 128 silent,  10% right
ReLU rate 2 126 silent,  32% right
ReLU rate 2 127 silent,  10% right
GELU rate 1   0 silent, 100% right
GELU rate 1   2 silent, 100% right
GELU rate 1   4 silent, 100% right
GELU rate 2  98 silent,  98% right
GELU rate 2 101 silent,  98% right
GELU rate 2 101 silent,  98% right</code></pre>

*Rate* is the learning rate, 1 or 2. With each curve and each rate the network was trained three times, each time from other random weights. *Silent* is the number of neurons that are never above zero on any of the 1,797 digits. *Right* is the share of digits recognised correctly. These are the same digits the network learned from, so the number only shows whether it managed to learn.

With a rate of 1 everything works. With a rate of 2 almost all neurons with ReLU went silent. In two runs out of three the network recognised 10% of the digits, and with ten possible digits that is the same as guessing.

[GELU](/glossary/gelu/) is a similar curve, but small negative numbers partly get through it. With it, many neurons also ended up below zero, and the network still recognised 98% of the digits.

If neurons in your network die, lower the learning rate first. You can also take Leaky ReLU, which multiplies negative numbers by 0.01, so its slope is never zero. Or take GELU, whose slope disappears only far below zero.

## Zeros save work

A zero doesn’t have to be multiplied any further, so a network with many zeros can work faster. In T5-Base, a language model by Google, only 3% of the numbers after ReLU are above zero.

In 2023 Iman Mirzadeh and colleagues estimated that such zeros can cut the computation a language model needs for an answer to as little as a third.

## Where it is used

| Activation function | Models |
|---|---|
| ReLU | the transformer of 2017, T5, networks for images such as ResNet |
| GELU | BERT, GPT-2 |
| [SwiGLU](/glossary/swiglu/) | Llama, Qwen, Mistral |
