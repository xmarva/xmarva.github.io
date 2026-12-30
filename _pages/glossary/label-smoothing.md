---
layout: term
permalink: /glossary/label-smoothing/
term: label-smoothing
title: "Label smoothing"
aka: "Label smoothing regularization, LSR"
seo_title: "Label smoothing, why a model shouldn’t be fully certain"
seo_description: "Label smoothing asks a model for 91% certainty in place of 100%. The formula, a small experiment with handwritten digits, and when it does harm."
answer: "Label smoothing is a small change in the training of a model that chooses one of several answers. Usually the model is taught to give the right answer 100% and all the others 0. With label smoothing it is taught to give the right one a little less, for example 91%, and to divide the rest among the others. The model becomes less sure of itself and often makes fewer mistakes on new examples."
draw:
  label: "What a model that recognises ten digits is asked for. Without smoothing 100% for the right digit and 0 for the others. With smoothing 91% for the right one and 1% for each of the others."
  rows:
    - { name: "right one", width: 100, text: "100%", rest: true }
    - { name: "every other", width: 0, text: "0%", rest: true }
    - { name: "right one, smoothed", width: 91, text: "91%" }
    - { name: "every other, smoothed", width: 1, text: "1%" }
  note: "What a model is asked for when it has to tell which of the ten digits is in the picture. The two upper lines are ordinary training, the two lower ones are training with smoothing of 0.1."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Label smoothing in the training of a translator"
  - url: /blog/2026/transformers-from-scratch-06-sweeps/
    why: "How much smoothing to choose, checked in a series of runs"
sources:
  - "Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z. (2015). [Rethinking the Inception architecture for computer vision](https://arxiv.org/abs/1512.00567). CVPR."
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Müller, R., Kornblith, S., & Hinton, G. (2019). [When does label smoothing help?](https://arxiv.org/abs/1906.02629). NeurIPS."
near: [cross-entropy, softmax, knowledge-distillation, overfitting]
og_image: https://modelsofmind.com/assets/img/glossary/card-label-smoothing.png
og_image_alt: "Label smoothing, why a model shouldn’t be fully certain"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## The formula

$$q = (1 - \varepsilon) \cdot \text{label} + \frac{\varepsilon}{K}$$

Here $$q$$ is the probability the model is asked to give to an answer. The *label* is 1 for the right answer and 0 for the others, and $$K$$ is the number of possible answers. The number $$\varepsilon$$ (epsilon) says what share of certainty to take away from the right answer, and this share is divided equally among all the answers, the right one included.

Most often $$\varepsilon$$ is 0.1. With ten digits the right answer then gets 0.9 + 0.01 = 0.91, and each of the others gets 0.01.

## What is wrong with 100%

A model first gives every answer a score, which can be any number, and the [softmax](/glossary/softmax/) function turns the scores into probabilities. To get exactly 100%, the score of the right answer would have to be infinitely larger than the others. So training goes on pushing the scores apart even when all the answers are already right, and the model becomes almost certain of everything it says, its mistakes included.

Let us compare the error in both cases. The error is [cross-entropy](/glossary/cross-entropy/), a number that training makes smaller. In ordinary training it depends only on the probability of the right answer. With smoothing all ten answers count, the right one with a weight of 0.91 and each of the others with 0.01. The program divides the rest of the probability equally among the nine wrong ones.

```python
import math

classes, smoothing = 10, 0.1
low = smoothing / classes            # 0.01 for each class
high = 1 - smoothing + low           # 0.91 for the right one

print("chance   plain  smoothed")
for p in (0.5, 0.8, 0.91, 0.99, 0.9999):
    rest = (1 - p) / (classes - 1)   # the other nine share what is left
    plain = -math.log(p)
    smoothed = -high * math.log(p) - 9 * low * math.log(rest)
    print(f"{p:6}   {plain:5.2f}  {smoothed:8.2f}")
```

<pre class="gl-out" markdown="0"><code>chance   plain  smoothed
   0.5    0.69      0.89
   0.8    0.22      0.55
  0.91    0.09      0.50
  0.99    0.01      0.62
0.9999    0.00      1.03</code></pre>

The column *chance* is the probability the model gives to the right answer. In ordinary training (*plain*) the error keeps falling as the probability approaches 1. With smoothing (*smoothed*) it is smallest at 0.91 and then grows again. A model that is 99.99% certain gets an error of 1.03, more than a model that is 50% certain. So there is no point in being too sure.

## A check on digits

We take 500 pictures of handwritten digits, train a small neural network on them five times without smoothing and five times with it, and test it on 1,297 other pictures.

```python
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

digits = load_digits()
x = torch.tensor(digits.data / 16, dtype=torch.float32)
y = torch.tensor(digits.target)
x, x_new, y, y_new = train_test_split(x, y, train_size=500, random_state=0)

for smoothing in (0, 0.1):
    right, sure, wrong = [], [], []
    for seed in range(5):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 10))
        optimizer = torch.optim.Adam(net.parameters(), lr=0.003)
        loss = nn.CrossEntropyLoss(label_smoothing=smoothing)
        for step in range(500):
            optimizer.zero_grad()
            loss(net(x), y).backward()
            optimizer.step()
        with torch.no_grad():
            chance, answer = net(x_new).softmax(dim=-1).max(dim=-1)
        right.append((answer == y_new).float().mean())
        sure.append(chance[answer == y_new].mean())
        wrong.append(chance[answer != y_new].mean())
    print(f"smoothing {smoothing:3}   right {sum(right) / 5:.1%}",
          f"  sure when right {sum(sure) / 5:.0%}, when wrong {sum(wrong) / 5:.0%}")
```

<pre class="gl-out" markdown="0"><code>smoothing   0   right 96.2%   sure when right 98%, when wrong 75%
smoothing 0.1   right 98.1%   sure when right 84%, when wrong 38%</code></pre>

On average over the five runs the network with smoothing was right in 98.1% of cases, and without it in 96.2%.

The other two numbers are the average probability the network gave to its answer when it was right and when it was wrong. The ordinary network gave 98% to right answers and 75% to wrong ones. With smoothing it was 84% and 38%. The gap is wider, so it is easier to see which answers should be checked.

## Where it is used

Christian Szegedy and colleagues proposed the method in 2015 for a network that recognises what is in a photo. The share of mistakes fell by about 0.2 percentage points.

The authors of the first [transformer](/glossary/transformer/), the kind of neural network behind today’s language models, used it in 2017 with $$\varepsilon = 0.1$$ in a model that translates texts. They noticed that the model was less certain of each next word, but the translations got better.

## When it does harm

In 2019 Rafael Müller, Simon Kornblith and Geoffrey Hinton found a case where it gets in the way. In [knowledge distillation](/glossary/knowledge-distillation/) a small model learns from the probabilities of a large one. It helps the small model to know that a certain 3 looks like an 8 and hardly like a 1. Smoothing teaches the large model to treat all the wrong answers as equally wrong, so these hints are lost.

Smoothing also changes the meaning of the probabilities. Even a model that is as sure as it can be now says about 91% when there are ten answers, and this should be remembered when its probabilities are used for decisions.
