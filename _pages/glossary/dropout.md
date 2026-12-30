---
layout: term
permalink: /glossary/dropout/
term: dropout
title: "Dropout"
aka: "Dropout regularization"
seo_title: "Dropout, why a network trains with parts switched off"
seo_description: "Dropout sets randomly chosen numbers in a neural network to zero in training, so that it memorises less. How it works, a test with wrong labels, Python code."
answer: "Dropout is a way of training a neural network, a program that learns from examples. At every step some of the numbers it is computing with, chosen at random, are replaced with zeros. The network can’t rely on any single one of them and has to spread what it knows over many. This way it learns fewer examples by heart and usually makes fewer mistakes on new ones. When training is over, dropout is switched off and all the numbers take part."
draw:
  label: "Eight numbers inside a network at three training steps with dropout of one half, and at work. In training about half of them are zeros, at work all eight are used."
  cells:
    - { name: "step 1", cells: ["+4", "-0", "-0", "+6", "-0", "+4", "-0", "+3"] }
    - { name: "step 2", cells: ["+4", "-0", "+1", "+6", "+2", "-0", "-0", "-0"] }
    - { name: "step 3", cells: ["+4", "-0", "+1", "+6", "-0", "-0", "-0", "-0"] }
    - { name: "at work", cells: ["+2", "+1", "+0.5", "+3", "+1", "+2", "+4", "+1.5"] }
  note: "The same eight numbers at three steps of training and in the finished network. In training each of them becomes zero with a probability of one half, and those that remain are doubled so that the sum stays about the same."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "How dropout shows itself in the errors during training"
  - url: /blog/2026/transformers-from-scratch-06-sweeps/
    why: "How much dropout to choose, checked in a series of runs"
sources:
  - "Hinton, G. E., Srivastava, N., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. R. (2012). [Improving neural networks by preventing co-adaptation of feature detectors](https://arxiv.org/abs/1207.0580). arXiv."
  - "Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). [Dropout: a simple way to prevent neural networks from overfitting](https://jmlr.org/papers/v15/srivastava14a.html). JMLR, 15, 1929–1958."
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
near: [overfitting, fine-tuning, label-smoothing, adamw]
og_image: https://modelsofmind.com/assets/img/glossary/card-dropout.png
og_image_alt: "Dropout, why a network trains with parts switched off"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How it works

Inside a network every layer, that is, every stage of processing, produces a list of numbers. With dropout of 0.5 each of them is replaced with zero with a probability of one half. After the next portion of examples the choice is made anew.

```python
import torch

torch.manual_seed(1)
values = torch.tensor([2.0, 1.0, 0.5, 3.0, 1.0, 2.0, 4.0, 1.5])

def dropout(x, share, training):
    if not training:
        return x                         # all the numbers at work
    kept = torch.rand(x.shape) >= share  # each survives with the chance 1 - share
    return x * kept / (1 - share)        # the survivors grow, to keep the sum

for step in range(3):
    print("training", dropout(values, 0.5, training=True).tolist())
print("at work ", dropout(values, 0.5, training=False).tolist())
```

<pre class="gl-out" markdown="0"><code>training [4.0, 0.0, 0.0, 6.0, 0.0, 4.0, 0.0, 3.0]
training [4.0, 0.0, 1.0, 6.0, 2.0, 0.0, 0.0, 0.0]
training [4.0, 0.0, 1.0, 6.0, 0.0, 0.0, 0.0, 0.0]
at work  [2.0, 1.0, 0.5, 3.0, 1.0, 2.0, 4.0, 1.5]</code></pre>

The first number, 2, becomes 4 when it remains. Since about half of the numbers disappear, the rest are doubled so that the next layer receives about as much as usual. In the finished network (*at work*) nothing is dropped and nothing is doubled.

## A check with wrong labels

Let us make memorising harmful on purpose. We take 500 pictures of handwritten digits. Each has a label, that is, the right answer written down for it. We replace about 30% of the labels with random ones. About one of ten such labels happens to be right. If a network learns these labels by heart, it learns mistakes.

```python
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

digits = load_digits()
x = torch.tensor(digits.data / 16, dtype=torch.float32)
y = torch.tensor(digits.target)
x, x_new, y, y_new = train_test_split(x, y, train_size=500, random_state=0)
torch.manual_seed(0)
spoiled = torch.rand(500) < 0.3  # three labels in ten become random
y = torch.where(spoiled, torch.randint(0, 10, (500,)), y)

for share in (0, 0.2, 0.5, 0.8):
    seen, new = 0, 0
    for seed in range(3):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(64, 512), nn.ReLU(), nn.Dropout(share),
                            nn.Linear(512, 10))
        optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
        for step in range(1000):
            optimizer.zero_grad()
            nn.functional.cross_entropy(net(x), y).backward()
            optimizer.step()
        net.eval()  # dropout is switched off
        seen += (net(x).argmax(dim=-1) == y).float().mean() / 3
        new += (net(x_new).argmax(dim=-1) == y_new).float().mean() / 3
    print(f"dropout {share:3}   training labels {seen:4.0%}   new digits {new:.0%}")
```

<pre class="gl-out" markdown="0"><code>dropout   0   training labels 100%   new digits 72%
dropout 0.2   training labels 100%   new digits 75%
dropout 0.5   training labels 100%   new digits 80%
dropout 0.8   training labels  89%   new digits 88%</code></pre>

*Training labels* is the share of the labels, wrong ones included, that the network repeats after training. *New digits* is the share of right answers on 1,297 pictures it hasn’t seen, with correct labels.

Each number is the average of three runs.

Without dropout the network remembered everything, including the mistakes, and on new digits it is right in 72% of cases. With 0.2 and 0.5 it still repeats all the labels, but it reads new digits better. With 0.8, when four numbers of five are set to zero, it repeats only 89% of the labels, so it has left some of them unlearned, and on new digits it is right in 88% of cases.

Here a lot of dropout is useful because more than a quarter of the labels are wrong. In ordinary tasks 0.1 to 0.5 is enough. If there is too much of it, the network can’t learn even what it needs.

## Why it helps

Geoffrey Hinton and colleagues proposed the method in 2012. Without it, they wrote, the parts of a network adapt to one another too closely. One of them makes a mistake, another corrects just this mistake, and together they fit the training examples and nothing else. If a neighbour may disappear at any moment, each part has to be useful by itself.

The authors compared this with sexual reproduction. A child gets a random half of each parent’s genes, so a gene has to work well in different company, and close combinations of genes are broken up in every generation.

There is another explanation as well. At each step a slightly different network is trained, and the finished one works like an average of a huge number of them.

## Where it is used

The first [transformer](/glossary/transformer/), the kind of network behind today’s language models, was trained in 2017 with dropout of 0.1, and so were the language models BERT and the first GPT. In the published settings of the language models Llama it is zero. They read an enormous number of texts, most of them only once or a few times, and there is little danger that they will learn them by heart.

Dropout is still useful when there are few examples, for instance in [fine-tuning](/glossary/fine-tuning/), when a finished model is trained a little more for a new task.

In PyTorch one mustn’t forget to call `net.eval()` before using the network. Otherwise dropout goes on working, and the same question can get a different answer each time.
