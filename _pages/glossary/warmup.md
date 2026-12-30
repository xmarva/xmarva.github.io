---
layout: term
permalink: /glossary/warmup/
term: warmup
title: "Warm-up"
aka: "Learning rate warmup, linear warmup"
seo_title: "Learning rate warm-up, why training starts slowly"
seo_description: "Why the training of a neural network starts with tiny steps, how long the warm-up lasts, and what large steps do to a small transformer without it. With code."
answer: "Warm-up is the beginning of training, when a neural network, a program that learns from examples, is corrected by tiny steps that grow little by little to their full size. A new network is filled with random numbers, and a few large steps at the start can spoil it so badly that it never recovers. Transformers, the networks behind today’s language models, are especially sensitive to this, so they are nearly always trained with a warm-up."
draw:
  label: "Right answers of a small transformer trained from six random beginnings with large steps. Without warm-up 10, 10, 10, 83, 80 and 35%. With warm-up 93, 93, 90, 90, 92 and 91%."
  cells:
    - { name: "without", cells: ["-10%", "-10%", "-10%", "+83%", "+80%", "-35%"] }
    - { name: "with", cells: ["+93%", "+93%", "+90%", "+90%", "+92%", "+91%"] }
  note: "The same small transformer learned to read handwritten digits six times with large steps, each time from different random numbers. The shares of right answers are shown. Without warm-up three attempts of six gave 10%, the same as one gets by answering at random."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "A translator trained without warm-up, with a chart"
  - url: /blog/2026/transformers-from-scratch-06-sweeps/
    why: "How long the warm-up should be, checked in a series of runs"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Goyal, P., Dollár, P., Girshick, R., et al. (2017). [Accurate, large minibatch SGD: training ImageNet in 1 hour](https://arxiv.org/abs/1706.02677). arXiv."
  - "Liu, L., Jiang, H., He, P., et al. (2019). [On the variance of the adaptive learning rate and beyond](https://arxiv.org/abs/1908.03265). ICLR 2020."
  - "Xiong, R., Yang, Y., He, D., et al. (2020). [On layer normalization in the transformer architecture](https://arxiv.org/abs/2002.04745). ICML."
  - "Brown, T. B., Mann, B., Ryder, N., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). NeurIPS."
near: [learning-rate, adam, gradient-clipping, layernorm]
og_image: https://modelsofmind.com/assets/img/glossary/card-warmup.png
og_image_alt: "Learning rate warm-up, why training starts slowly"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## The formula

$$\eta_t = \eta_{\max} \cdot \min\!\left(1, \frac{t}{T}\right)$$

A step is one correction of the network after one portion of examples. The [learning rate](/glossary/learning-rate/) says how large the corrections are.

Here $$t$$ is the number of the step, $$T$$ is the length of the warm-up, $$\eta_{\max}$$ is the full rate, and $$\eta_t$$ is the rate at step $$t$$. The sign $$\min$$ takes the smaller of two numbers.

If the full rate is 0.001 and the warm-up lasts 1,000 steps, then the rate at step 100 is 0.0001, at step 500 it is 0.0005, and from step 1,000 on it stays at 0.001 or begins to go down.

## A test on a small transformer

We take a small [transformer](/glossary/transformer/) with six layers, that is, stages of processing. It receives a picture of a digit cut into eight rows and says which digit it is. We train it three times over, each time from the same six random beginnings.

The first time the full rate is 0.001, the usual one for [Adam](/glossary/adam/), the way of training used in the program. The second time it is four times higher, 0.004. The third time it is also 0.004, but with a warm-up of 200 steps. Large steps are worth having, because with them training may take less time.

```python
import torch
from sklearn.datasets import load_digits
from torch import nn

digits = load_digits()
x = torch.tensor(digits.data / 16, dtype=torch.float32).view(-1, 8, 8)
y = torch.tensor(digits.target)  # a picture is eight rows of eight dots

class Reader(nn.Module):  # a transformer of six layers
    def __init__(self):
        super().__init__()
        self.rows = nn.Linear(8, 64)
        self.places = nn.Parameter(torch.randn(8, 64) * 0.02)
        layer = nn.TransformerEncoderLayer(64, 4, 256, dropout=0, batch_first=True)
        self.layers = nn.TransformerEncoder(layer, 6)
        self.answer = nn.Linear(64, 10)

    def forward(self, x):
        return self.answer(self.layers(self.rows(x) + self.places).mean(dim=1))

for top, warmup in ((0.001, 1), (0.004, 1), (0.004, 200)):
    results = []
    for seed in range(6):
        torch.manual_seed(seed)
        net = Reader()
        optimizer = torch.optim.Adam(net.parameters())
        for step in range(1, 401):
            optimizer.param_groups[0]["lr"] = top * min(1, step / warmup)
            part = torch.randint(0, 1000, (64,))
            optimizer.zero_grad()
            nn.functional.cross_entropy(net(x[part]), y[part]).backward()
            optimizer.step()
        right = (net(x[1000:]).argmax(dim=-1) == y[1000:]).float().mean()
        results.append(f"{right:.0%}")
    print(f"rate {top}, warm-up {warmup:3} steps:", *results)
```

<pre class="gl-out" markdown="0"><code>rate 0.001, warm-up   1 steps: 94% 92% 94% 89% 93% 94%
rate 0.004, warm-up   1 steps: 10% 10% 10% 83% 80% 35%
rate 0.004, warm-up 200 steps: 93% 93% 90% 90% 92% 91%</code></pre>

The shares of right answers on new pictures are shown. A warm-up of one step means that there is none, because the rate is full from the start.

With small steps the network learns without a warm-up too, 89–94%. With large steps three networks of six learned nothing, one got 35%, and the other two about 80%. With a warm-up all six got 90% or more at the same large steps. On another computer the numbers may be a little different.

## Why the start is dangerous

Two explanations are usually given.

At first all the numbers in the network are random, so the corrections it is given are large and point in very different directions. A large step in such a direction can make some of the numbers huge. The usual corrections are tiny beside them, and it takes a great many to repair such a number.

The second explanation is about the way networks are trained today. [Adam](/glossary/adam/) and its variants, the most common methods, choose the step for each weight, that is, for each number the network learns, by looking at how it was corrected before. At the first steps there is almost nothing to look at, and the method can make a full step in a nearly random direction.

## How long it lasts

There is no exact rule, but the lengths used in well-known works show the scale.

| What was trained | Warm-up |
|---|---|
| The first transformer, 2017 | 4,000 steps |
| ResNet-50, a network that recognises photos, trained in one hour, 2017 | 5 passes through all the photos |
| GPT-3, a large language model, 2020 | the first 375 million tokens, that is, pieces of text |

The second row comes from Priya Goyal and colleagues. They divided the work among 256 graphics processors, so the portion of examples became 32 times larger, and they raised the learning rate by the same factor. Without a warm-up the network ended with 24.8% of mistakes, against 23.6% in ordinary training. With a gradual warm-up it was 23.7%.

If your own network answers at random after training, or its error suddenly becomes huge in the first hundreds of steps, try a longer warm-up or a lower rate. The place of [normalization](/glossary/layernorm/), the operation that brings the numbers inside a network to a common scale, matters too. When it stands before each stage of processing, the network needs a shorter warm-up and sometimes none.
