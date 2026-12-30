---
layout: term
permalink: /glossary/gradient-clipping/
term: gradient-clipping
title: "Gradient clipping"
aka: "Gradient norm clipping"
seo_title: "Gradient clipping, a limit on the steps of training"
seo_description: "Gradient clipping shortens a correction that has become too large, so that one bad batch doesn’t ruin a neural network. The formula, an experiment and Python."
answer: "Gradient clipping is a limit on the size of the correction that a neural network, a program that learns from examples, gets in one step of training. A correction larger than the limit is made shorter, but its direction stays the same. It is done because now and then the network meets a strange or spoiled portion of examples, gets a huge correction and can lose in one step what it learned over many."
draw:
  label: "Right answers after one spoiled portion of examples. 92% before it, 12% after it without a limit, 89% after it with a limit."
  rows:
    - { name: "before", width: 92, text: "92%", rest: true }
    - { name: "after, no limit", width: 12, text: "12%" }
    - { name: "after, with a limit", width: 89, text: "89%" }
  note: "One portion of examples was spoiled on purpose. The share of right answers of the network is shown before that portion and right after it, without a limit and with one."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Gradient clipping in the training loop of a translator"
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "The same limit in the training of a more modern translator"
sources:
  - "Pascanu, R., Mikolov, T., & Bengio, Y. (2012). [On the difficulty of training recurrent neural networks](https://arxiv.org/abs/1211.5063). ICML 2013."
  - "Brown, T. B., Mann, B., Ryder, N., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). NeurIPS."
near: [backpropagation, learning-rate, warmup, gradient-descent]
og_image: https://modelsofmind.com/assets/img/glossary/card-gradient-clipping.png
og_image_alt: "Gradient clipping, a limit on the steps of training"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## The formula

$$g \leftarrow g \cdot \min\!\left(1, \frac{c}{\lVert g \rVert}\right)$$

Here $$g$$ is the gradient, a list of numbers with one number for each weight of the network. The weights are the numbers the network learns, and the gradient shows how to correct them. $$\lVert g \rVert$$ is the size of the gradient. It is found like the length of a line in Pythagoras’ theorem, as the square root of the sum of the squares of all the numbers. $$c$$ is the limit. The arrow means that the gradient is replaced with what stands on the right.

If the size is below the limit, nothing changes. If it is above, all the numbers are divided by the same amount, so that the size becomes equal to $$c$$. The proportions between them stay the same, and this is what is meant by the direction.

```python
import torch

def clip(gradients, limit):
    length = torch.sqrt(sum((g ** 2).sum() for g in gradients))
    part = min(1, limit / length)
    return [g * part for g in gradients], length

gradients = [torch.tensor([3.0, 0.0]), torch.tensor([[0.0, -4.0]])]
clipped, length = clip(gradients, limit=1)
print("length before", length.item())
print("after", [[round(v, 2) for v in g.flatten().tolist()] for g in clipped])
print("length after ", round(clip(clipped, 1)[1].item(), 2))
print("short one    ", clip([torch.tensor([0.3, 0.4])], limit=1)[0])
```

<pre class="gl-out" markdown="0"><code>length before 5.0
after [[0.6, 0.0], [0.0, -0.8]]
length after  1.0
short one     [tensor([0.3000, 0.4000])]</code></pre>

The gradient consists of two parts here, as in a network with two tables of weights. The size of both together (*length before*) is √(3² + 4²) = 5. With a limit of 1 every number becomes five times smaller (*after*), and the new size (*length after*) is 1. The last gradient (*short one*) has a size of 0.5 and stays as it was. PyTorch, the library used here, calls its lists and tables of numbers `tensor`.

## One spoiled batch

A small network learns to read handwritten digits. It sees them in batches, that is, portions of 50 pictures. At step 300 we give it a batch in which all the numbers are a thousand times larger than they should be. In real life this may be a broken file or an error in the program that prepares the data.

```python
import torch
from sklearn.datasets import load_digits
from torch import nn

digits = load_digits()
x = torch.tensor(digits.data / 16, dtype=torch.float32)
y = torch.tensor(digits.target)

for limit in (None, 1.0):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    optimizer = torch.optim.SGD(net.parameters(), lr=0.5)
    print("limit", limit, end="  ")
    for step in range(1, 401):
        part = torch.randint(0, 1000, (50,))
        inputs = x[part] * (1000 if step == 300 else 1)  # one spoiled batch
        optimizer.zero_grad()
        nn.functional.cross_entropy(net(inputs), y[part]).backward()
        if limit:
            nn.utils.clip_grad_norm_(net.parameters(), limit)
        optimizer.step()
        if step in (299, 300, 400):
            right = (net(x[1000:]).argmax(dim=-1) == y[1000:]).float().mean()
            print(f"step {step}: {right:.0%}", end="  ")
    print()
```

<pre class="gl-out" markdown="0"><code>limit None  step 299: 92%  step 300: 12%  step 400: 86%  
limit 1.0  step 299: 92%  step 300: 89%  step 400: 93%  </code></pre>

The share of right answers on new digits is shown. Without a limit (*limit None*) the network falls from 92% to 12% in one step and is still only at 86% a hundred steps later. With a limit it loses three percentage points, and a hundred steps later it is at 93%.

## Where the huge corrections come from

Spoiled data is one reason. Another is the network itself. The gradient is computed from the end of the network to its beginning, and on the way it is multiplied by the weights of each layer, that is, of each stage of processing. If these products grow from layer to layer, the corrections for the first layers can become enormous. This is called exploding gradients.

It was a serious obstacle for recurrent networks, which read a text word by word and pass through the same weights at each word, so the gradient is multiplied by the same numbers many times. Razvan Pascanu, Tomas Mikolov and Yoshua Bengio proposed clipping for them in a paper of 2012.

Large language models are trained with it too. For GPT-3, a model of 2020, the limit was 1.0, the same as in our example, and this value is a common choice.

## How to use it

In PyTorch it takes one line between computing the gradient and changing the weights, `clip_grad_norm_(net.parameters(), 1.0)`. The function returns the size before clipping, and it is worth writing it down during training. If nearly every step is clipped, all the steps come out the same size, however large the gradient was. This means that the limit is too low or that the [learning rate](/glossary/learning-rate/), the number by which the gradient is multiplied, is too high. It is worth raising the first or lowering the second.

There is a simpler variant, in which every number is cut separately, for example to the range from −1 to 1. It changes the direction of the correction as well, since the large numbers get smaller and the small ones don’t. So for neural networks people usually limit the size of the whole gradient.
