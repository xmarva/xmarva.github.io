---
layout: term
permalink: /glossary/jacobian/
term: jacobian
title: "Jacobian"
aka: "Jacobian matrix, table of partial derivatives"
seo_title: "Jacobian matrix in plain words, with softmax in Python"
seo_description: "The Jacobian is a table of derivatives for a function with several inputs and outputs. With a radar map, softmax in Python and how training avoids huge tables."
answer: "The Jacobian is a table of derivatives for a step that takes several numbers and gives out several. Each cell says how much one of the outputs changes when one of the inputs is moved a little. With a single input and a single output it is an ordinary derivative. Every layer of a neural network has such a table, and training multiplies them, but almost never writes them down in full."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "How the error passes back through the layers of a network"
sources:
  - "Baydin, A. G., Pearlmutter, B. A., Radul, A. A., & Siskind, J. M. (2018). [Automatic differentiation in machine learning: a survey](https://arxiv.org/abs/1502.05767). Journal of Machine Learning Research, 18(153), 1–43."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [derivative, chain-rule, softmax, hessian]
og_image: https://modelsofmind.com/assets/img/glossary/card-jacobian.png
og_image_alt: "Jacobian matrix in plain words, with softmax in Python"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/jacobian.liquid %}

## When there are many inputs and outputs

A [derivative](/glossary/derivative/) is enough when one number depends on another. A radar measures two numbers, how far away a ship is and at what angle. From them a program finds two others, how far the ship is to the east and to the north. Now there are four questions. How does each of the two results change when the distance moves a little, and how does it change when the angle does?

The four answers are written as a table of two rows and two columns. A row belongs to a result, a column to an input. This table is the Jacobian, after the German mathematician Carl Jacobi.

At another distance and another angle the table is different. If the ship is close, one degree more hardly moves it on the map. If it is far away, the same degree is hundreds of metres.

## The Jacobian of softmax

[Softmax](/glossary/softmax/) turns scores into chances that add up to 1. It has as many outputs as inputs. Let us take three scores, 2, 1 and 0, and move each of them a little in turn.

```python
import numpy as np

def softmax(scores):
    powers = np.exp(scores)
    return powers / powers.sum()

scores = np.array([2.0, 1.0, 0.0])
step = 0.0001
table = np.zeros((3, 3))
for j in range(3):
    moved = scores.copy()
    moved[j] += step
    table[:, j] = (softmax(moved) - softmax(scores)) / step

print("chances", softmax(scores).round(2))
print(table.round(2))
print("sums of the columns", abs(table.sum(axis=0)).round(2))
```

<pre class="gl-out" markdown="0"><code>chances [0.67 0.24 0.09]
[[ 0.22 -0.16 -0.06]
 [-0.16  0.18 -0.02]
 [-0.06 -0.02  0.08]]
sums of the columns [0. 0. 0.]</code></pre>

The first column says what happens when the first score grows. Its own chance grows at the rate 0.22, and the chances of the other two fall at the rates 0.16 and 0.06. The last line shows that in each column the numbers add up to zero. This is as it should be, because the chances always add up to 1, and if one of them gains, the others lose the same amount.

A useful detail can be seen here. If softmax is almost sure of one answer, all the numbers in this table are close to zero. Then the news about the error hardly passes back through it, and training slows down. Softmax is also used inside attention, the main part of language models, so there the scores are [divided by a constant](/glossary/scaled-dot-product/) that keeps them from growing too large.

## Why nobody writes it down in full

Take a layer of a language model. It works on 1,024 tokens, which are words and pieces of words, with 768 numbers each. Such a layer has 786,432 inputs and as many outputs. Its Jacobian would hold 618 billion numbers, more than most large models have weights.

Training doesn’t need the table itself. It needs only the product of the table and one vector, the news about the error that comes from the next layer. For each operation there is a short rule that gives this product at once. [Backpropagation](/glossary/backpropagation/) is made of such rules, and libraries like PyTorch call them vector–Jacobian products.

The full table is computed when it is small. For example, in robotics it links the turns of the joints with the movement of the hand.
