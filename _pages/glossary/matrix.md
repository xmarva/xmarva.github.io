---
layout: term
permalink: /glossary/matrix/
term: matrix
title: "Matrix"
aka: "A table of numbers, a linear transformation"
seo_title: "What a matrix is and what it does in a neural network"
seo_description: "A matrix is a table of numbers that can stretch, turn and slant a picture. How to multiply a point by it, with Python, and why networks are made of tables."
answer: "A matrix is a table of numbers with rows and columns. It can hold data, for example a photo, where every number is the brightness of one dot. It can also be an instruction that turns one vector into another, and then it stretches, turns or slants a whole picture at once. Almost everything a neural network has learnt is kept in such tables."
lessons:
  - url: /blog/2026/math-for-ml-02-matrix-multiplication/
    why: "What a matrix does to the plane, and why the order of two matrices matters"
  - url: /blog/2024/lora-algorithm-for-llms/
    why: "What a matrix does, in pictures, and how LoRA corrects it"
sources:
  - "Boyd, S., & Vandenberghe, L. (2018). [Introduction to applied linear algebra](https://web.stanford.edu/~boyd/vmls/). Cambridge University Press."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [matrix-multiplication, vector, matrix-rank, eigenvectors]
og_image: https://modelsofmind.com/assets/img/glossary/card-matrix.png
og_image_alt: "What a matrix is and what it does in a neural network"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/matrix.liquid %}

## A table that moves points

Take a point on a sheet of squared paper, 2 squares to the right of the corner and 1 square up. It is written as [2, 1]. A matrix of two rows and two columns turns it into another point.

$$\begin{bmatrix} 1 & 0.5 \\ 0 & 1 \end{bmatrix} \begin{bmatrix} 2 \\ 1 \end{bmatrix} = \begin{bmatrix} 1 \cdot 2 + 0.5 \cdot 1 \\ 0 \cdot 2 + 1 \cdot 1 \end{bmatrix} = \begin{bmatrix} 2.5 \\ 1 \end{bmatrix}$$

Each row of the matrix gives one number of the answer. The first number of the row is multiplied by the first number of the point, the second by the second, and the products are added. So the point has moved half a square to the right and stayed at the same height.

Now let us move the four corners of a flag, 2 squares wide and 1 high, with three different tables.

```python
import numpy as np

corners = np.array([[0, 0], [2, 0], [2, 1], [0, 1]])   # a flag 2 by 1

tables = {
    "stretch": np.array([[1.5, 0], [0, 1]]),
    "turn": np.array([[0, -1], [1, 0]]),
    "slant": np.array([[1, 0.5], [0, 1]]),
}
for name, table in tables.items():
    moved = [table @ corner for corner in corners]
    print(name, [tuple(point.tolist()) for point in moved])
```

<pre class="gl-out" markdown="0"><code>stretch [(0.0, 0.0), (3.0, 0.0), (3.0, 1.0), (0.0, 1.0)]
turn [(0, 0), (0, 2), (-1, 2), (-1, 0)]
slant [(0.0, 0.0), (2.0, 0.0), (2.5, 1.0), (0.5, 1.0)]</code></pre>

The first table multiplies every distance to the right by 1.5, and the flag becomes 3 squares wide. The second turns it by a right angle, so it stands on its short side. The third moves each point to the right by half of its height, so the bottom stays where it was and the top slides away.

There is a quick way to read such a table. Its first column is the place where the point [1, 0] goes, one step to the right. Its second column is the place where [0, 1] goes, one step up. In the table for the turn the first column is 0 and 1, so a step to the right has become a step up.

## What a matrix can’t do

Straight lines stay straight, parallel lines stay parallel, and the point [0, 0] doesn’t move. A matrix can’t bend a sheet of paper. This is called a linear transformation.

Two such movements in a row are again one movement of the same kind. For a neural network this would be a serious limit, because a hundred tables one after another could be replaced by a single one. That is why, between the tables, networks put a simple operation that can bend, an [activation function](/glossary/activation-functions/).

## Matrices in a neural network

A layer of a network receives one vector and gives out another. In the small version of the language model GPT-2 one of the steps turns a vector of 768 numbers into one of 3,072. For this it needs a matrix of 768 × 3,072, which is 2,359,296 numbers. These numbers are called weights. At first they are random, and training changes them until the network gives good answers.

The whole of small GPT-2 is about 124 million weights, and nearly all of them stand in such tables. When people say that a model has 70 billion parameters, they mean the numbers in its matrices.

## Matrices as data

A black-and-white photo is a matrix too. The row and the column say where the dot is, and the number says how bright it is. A table of films and viewers with a rating in each cell is also a matrix. The same operations work on it, and this is how [SVD](/glossary/svd/) finds hidden similarities in data.
