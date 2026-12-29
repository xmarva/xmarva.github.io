---
layout: term
permalink: /glossary/residual-connection/
term: residual-connection
title: "Residual connection"
aka: "Skip connection, shortcut connection"
seo_title: "Residual connection, how very deep networks learn"
seo_description: "What a residual connection is, why a network of 20 layers learns nothing without it, and what the residual stream in a language model is. With code."
answer: "A neural network is a chain of layers. Each takes a list of numbers and makes a new one from it. A residual connection adds to the result of a layer the same numbers that came to its input. The layer then only has to work out what to add, and everything that was there before is kept. This is what makes it possible to train networks with dozens and hundreds of layers. Without it such networks often learn nothing at all."
draw:
  label: "Share of handwritten digits recognised by a small network. 2 layers without the connection 87%, with it 88%. 20 layers without it 10%, with it 92%."
  rows:
    - { name: "2 layers without it", width: 87, text: "87%", rest: true }
    - { name: "2 layers with it", width: 88, text: "88%" }
    - { name: "20 layers without it", width: 10, text: "10%", rest: true }
    - { name: "20 layers with it", width: 92, text: "92%" }
  note: "How many handwritten digits a small network recognises, without the residual connection and with it. The network has 2 or 20 layers. There are ten possible digits, so 10% is the same as guessing."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Residual connections in a transformer written from scratch"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "How GPT-2 changes its guess from layer to layer"
sources:
  - "He, K., Zhang, X., Ren, S., & Sun, J. (2016). [Deep residual learning for image recognition](https://arxiv.org/abs/1512.03385). CVPR."
  - "Srivastava, R. K., Greff, K., & Schmidhuber, J. (2015). [Highway networks](https://arxiv.org/abs/1505.00387). arXiv."
  - "Elhage, N., Nanda, N., Olsson, C., et al. (2021). [A mathematical framework for transformer circuits](https://transformer-circuits.pub/2021/framework/index.html). Transformer Circuits Thread."
near: [layernorm, transformer, logit-lens, backpropagation]
og_image: https://modelsofmind.com/assets/img/glossary/card-residual-connection.png
og_image_alt: "Residual connection, how very deep networks learn"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## The formula

$$y = x + F(x)$$

Here $$x$$ is the list of numbers that came to the layer, $$F(x)$$ is what the layer worked out, and $$y$$ is what goes on to the next layer.

*Residual* means what is left over. The layer learns only the difference between what should come out and what is there already. If 5 came in and 5.2 should come out, the layer has to give 0.2. If nothing needs to be changed, it is enough for it to give zeros.

## A check on 20 layers

Let us train a small network to recognise handwritten digits, first with 2 layers and then with 20, without the residual connection and with it. The two versions differ in one line of code.

```python
import torch
from sklearn.datasets import load_digits
from torch import nn

x, y = load_digits(return_X_y=True)  # 1,797 handwritten digits, 8 x 8
x, y = torch.tensor(x / 16).float(), torch.tensor(y)
seen, unseen = slice(0, 1400), slice(1400, None)

class Net(nn.Module):
    def __init__(self, depth, residual):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(64, 64) for _ in range(depth))
        self.out = nn.Linear(64, 10)
        self.residual = residual

    def forward(self, x):
        for layer in self.layers:
            new = torch.relu(layer(x))
            x = x + new if self.residual else new  # the whole difference
        return self.out(x)

print("layers  residual   right  gradient")
for depth in (2, 20):
    for residual in (False, True):
        torch.manual_seed(0)
        net = Net(depth, residual)
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
        for step in range(300):
            rows = torch.randint(0, 1400, (64,))
            loss = nn.functional.cross_entropy(net(x[rows]), y[rows])
            optimizer.zero_grad()
            loss.backward()
            if step == 0:
                push = net.layers[0].weight.grad.norm().item()
            optimizer.step()
        right = (net(x[unseen]).argmax(dim=1) == y[unseen]).float().mean()
        print(f"{depth:6}  {'with' if residual else 'without':10}",
              f"{right:4.0%}  {push:.0e}")
```

<pre class="gl-out" markdown="0"><code>layers  residual   right  gradient
     2  without     87%  1e-01
     2  with        88%  3e-01
    20  without     10%  1e-08
    20  with        92%  3e+01</code></pre>

The column *right* is the share of correct answers on 397 digits that the network didn’t see in training. With two layers there is almost no difference. With twenty layers the network without the residual connection only guesses, and with it the network is right in 92% of cases.

The reason can be seen in the column *gradient*. A network learns by correcting its weights, the numbers it multiplies by. The gradient shows how strongly the weights of the first layer should be corrected. The entry 1e-08 means 0.00000001, and 3e+01 means 30.

The correction is worked out from the end of the network to its beginning and passes through every layer on the way. Without the connection it shrinks at each of them, and almost nothing reaches the first layer. With it, the correction has a second way back, through the addition, where nothing makes it smaller. It even arrives at the first layer larger than it was, because every layer adds a contribution of its own.

## Where it came from

In 2015 Kaiming He and colleagues at Microsoft noticed something strange. An ordinary network with 56 layers and no residual connections recognised pictures worse than one with 20. It did worse even on the pictures it was trained on, so the cause was that it couldn’t learn properly.

With residual connections they trained a network with 152 layers and called it ResNet. A group of such networks won the ImageNet picture recognition contest that year. For only 3.57% of the pictures was the right answer missing from their five guesses.

A few months earlier Rupesh Srivastava, Klaus Greff and Jürgen Schmidhuber had described a similar design, highway networks. There the network learns by itself how much of the input to let past the layer.

## The residual stream in a language model

Language models are built on the [transformer](/glossary/transformer/). Each of its layers does two calculations. Attention collects information from other words, and the [feed-forward network](/glossary/feed-forward/) processes it. The result of each is added to what came in. So the vector of a token, the list of numbers that describes it, goes through the whole model, and each layer only adds something to it. This path is called the residual stream.

At the end the model turns this vector into a guess of the next word. The vector has the same length after every layer, so this last step can also be made halfway, to see what the model would answer now. In the [lesson on GPT](/blog/2026/transformer-architectures-04-gpt/#6-the-logit-lens-gpt-2-changing-its-mind) we did this with GPT-2 and saw how its guess of the next word changes from layer to layer.

## Two things to remember

Only lists of the same length can be added. If a layer changes the length, the input is first passed through one more table of weights, which brings it to the right size.

With every addition the numbers in the vector tend to grow. So a residual connection is used together with normalization, which brings them back to a standard size, for example [LayerNorm](/glossary/layernorm/).
