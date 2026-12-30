---
layout: term
permalink: /glossary/adamw/
term: adamw
title: "AdamW"
aka: "Adam with decoupled weight decay"
seo_title: "AdamW, how it differs from Adam"
seo_description: "AdamW is Adam with weight decay done separately, so that every weight shrinks by the same share. Why ordinary Adam gets it wrong, with a short Python example."
answer: "AdamW is a way of training neural networks, a slightly changed version of Adam, which chooses its own step for every weight. The weights are the numbers the network learns. At every step AdamW also makes all of them a tiny bit smaller, so that those the network doesn’t need come close to zero. Adam could do this before as well, but the weights shrank very unevenly, some almost to zero and others hardly at all. In AdamW all of them shrink by the same share. Many large language models were trained this way."
draw:
  label: "Two weights that started from 1 after 5,000 steps. Adam 0.86 and 0.01. AdamW 0.53 and 0.63."
  rows:
    - { name: "Adam, first", width: 86, text: "0.86", rest: true }
    - { name: "Adam, second", width: 1, text: "0.01", rest: true }
    - { name: "AdamW, first", width: 53, text: "0.53" }
    - { name: "AdamW, second", width: 63, text: "0.63" }
  note: "Two weights started from 1, and the training task gave neither of them a reason to grow or shrink. The shrinking alone would have brought both to 0.61. With Adam they went in very different ways, and with AdamW both are near 0.61."
lessons:
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "A small GPT that plays chess, trained with AdamW"
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "The Adam step this method is built on"
sources:
  - "Loshchilov, I., & Hutter, F. (2017). [Decoupled weight decay regularization](https://arxiv.org/abs/1711.05101). ICLR 2019."
  - "Kingma, D. P., & Ba, J. (2014). [Adam: a method for stochastic optimization](https://arxiv.org/abs/1412.6980). ICLR 2015."
  - "Brown, T. B., Mann, B., Ryder, N., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). NeurIPS."
near: [adam, muon, overfitting, learning-rate]
og_image: https://modelsofmind.com/assets/img/glossary/card-adamw.png
og_image_alt: "AdamW, how it differs from Adam"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What weight decay is

A network can often reach the same answer with small weights and with large ones. Large weights are dangerous, because then a small change of the input changes the answer a lot. So during training all the weights are pulled a little towards zero. This is called weight decay. Weights that are useful for the task are pushed back by training, and useless ones slowly come close to zero. It is one of the ways to fight [overfitting](/glossary/overfitting/), when a network learns its examples by heart and makes mistakes on new ones.

## What was wrong with Adam

The usual way to do this was to add the pull to the gradient, the number that shows how to correct the weight for the sake of the task. In plain [gradient descent](/glossary/gradient-descent/) this works well.

[Adam](/glossary/adam/) divides every correction by its usual size, so that all the weights move at a similar speed. The pull towards zero gets divided too. If a weight usually receives large gradients, almost nothing is left of the pull. If its gradients are small, nearly the whole correction consists of the pull.

Ilya Loshchilov and Frank Hutter noticed this in 2017 and proposed to keep the pull apart from the gradient.

$$w \leftarrow w - \eta \, \frac{m}{\sqrt{v} + \epsilon} - \eta \lambda w$$

Here $$w$$ is the weight, $$m$$ is the average of its recent gradients, and $$v$$ is the average of their squares. The tiny number $$\epsilon$$ is there so that nothing is divided by zero. The [learning rate](/glossary/learning-rate/) $$\eta$$ sets the size of all the steps. So the middle part is the ordinary step of Adam.

The last part is new. In it $$\lambda$$ (lambda) is the strength of the decay. No division touches it, so every weight loses the same share.

The letter W in the name stands for *weight decay*.

## Two weights

Let us take two weights equal to 1. The first gets large random gradients and the second small ones. On average they pull neither up nor down, so only the decay should change the weights.

```python
import torch

for name, decay in (("Adam", 0), ("Adam", 0.1), ("AdamW", 0.1)):
    torch.manual_seed(0)
    weights = torch.tensor([1.0, 1.0], requires_grad=True)
    optimizer = getattr(torch.optim, name)([weights], lr=0.001, weight_decay=decay)
    for step in range(5000):
        # gradients that pull nowhere on average, large and small
        weights.grad = torch.randn(2) * torch.tensor([10.0, 0.01])
        optimizer.step()
    first, second = weights.tolist()
    print(f"{name:5} decay {decay:3}   first {first:.2f}   second {second:.2f}")
print(f"the decay alone   1 -> {(1 - 0.001 * 0.1) ** 5000:.2f}")
```

<pre class="gl-out" markdown="0"><code>Adam  decay   0   first 0.91   second 1.02
Adam  decay 0.1   first 0.86   second 0.01
AdamW decay 0.1   first 0.53   second 0.63
the decay alone   1 -&gt; 0.61</code></pre>

The first line is Adam without decay. The random gradients alone have brought the weights to 0.91 and 1.02. The last line, *the decay alone*, shows what the decay by itself would do in 5,000 steps. At each step a weight loses 0.001 · 0.1, one ten-thousandth of itself, so it should come to about 0.61.

In the second line the decay is added to Adam in the old way. The first weight came to 0.86, almost the same as without decay. Its gradients are about 10 and the pull is about 0.1, so after the division almost nothing is left of it. The second is almost at zero, 0.01, because its gradients are about 0.01, ten times smaller than the pull.

With AdamW the weights are at 0.53 and 0.63, near the expected value. The rest of the difference comes from the random gradients.

## How it is used

In PyTorch the name `AdamW` is written where `Adam` was, and the strength of the decay is set by `weight_decay`. It is 0.01 unless you say otherwise. GPT-3, a large language model of 2020, was trained with a decay of 0.1.

Usually the decay is applied only to the large tables of weights. Small lists of numbers are left alone, for example those used in [normalization](/glossary/layernorm/), the operation that brings the numbers inside a network to a common scale. There are few of them, and pulling them towards zero does no good.
