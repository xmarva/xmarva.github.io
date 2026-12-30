---
layout: term
permalink: /glossary/matrix-multiplication/
term: matrix-multiplication
title: "Matrix multiplication"
aka: "Matmul, matrix product"
seo_title: "Matrix multiplication with an example, row by column"
seo_description: "Matrix multiplication makes a new table out of two. How a row meets a column, why the order matters and why graphics cards spend their time on it. With Python."
answer: "Matrix multiplication makes a new table out of two. Every number in it is the dot product of a row of the first table and a column of the second, that is, they are multiplied in pairs and added up. The first table must be as wide as the second is high. The order matters, so A times B and B times A usually give different answers. Neural networks spend most of their time on this one operation."
lessons:
  - url: /blog/2026/math-for-ml-02-matrix-multiplication/
    why: "Four ways to read a matrix product, and what one pair of brackets changes"
  - url: /blog/2024/lora-algorithm-for-llms/
    why: "What a matrix does to a vector, in pictures"
sources:
  - "Strassen, V. (1969). [Gaussian elimination is not optimal](https://doi.org/10.1007/BF02165411). Numerische Mathematik, 13, 354–356."
  - "Fawzi, A., Balog, M., Huang, A., et al. (2022). [Discovering faster matrix multiplication algorithms with reinforcement learning](https://doi.org/10.1038/s41586-022-05172-4). Nature, 610, 47–53."
  - "Boyd, S., & Vandenberghe, L. (2018). [Introduction to applied linear algebra](https://web.stanford.edu/~boyd/vmls/). Cambridge University Press."
near: [matrix, dot-product, flash-attention, memory-wall]
og_image: https://modelsofmind.com/assets/img/glossary/card-matrix-multiplication.png
og_image_alt: "Matrix multiplication with an example, row by column"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/matrix-multiplication.liquid %}

## Two people in a café

Two people order breakfast. Ann takes two coffees and a croissant, Ben takes a coffee and three glasses of juice. This is a table with two rows and three columns. There is a second table with the price and the calories of each thing.

How much does each of them pay, and how many calories do they get? For Ann’s bill, take her row [2, 1, 0] and the column of prices [3, 2, 4]. Two coffees at 3 each are 6, one croissant is 2, and no juice is 0. Together it is 8. The other three numbers are worked out in the same way.

```python
import numpy as np

# rows: two people, columns: coffee, croissant, juice
orders = np.array([[2, 1, 0],
                   [1, 0, 3]])
# rows: coffee, croissant, juice, columns: price, calories
goods = np.array([[3, 5],
                  [2, 270],
                  [4, 110]])

print(orders @ goods)
print("shapes", orders.shape, "@", goods.shape, "=", (orders @ goods).shape)

turn = np.array([[0, -1], [1, 0]])
stretch = np.array([[2, 0], [0, 1]])
print("stretch, then turn", (turn @ stretch).tolist())
print("turn, then stretch", (stretch @ turn).tolist())
```

<pre class="gl-out" markdown="0"><code>[[  8 280]
 [ 15 335]]
shapes (2, 3) @ (3, 2) = (2, 2)
stretch, then turn [[0, -1], [2, 0]]
turn, then stretch [[0, -2], [1, 0]]</code></pre>

The first two lines are the answer. Ann pays 8 and gets 280 calories, Ben pays 15 and gets 335.

## Which tables can be multiplied

The word *shapes* in the output means the size of the tables, first the rows and then the columns. A table of 2 × 3 was multiplied by one of 3 × 2, and the result is 2 × 2.

The two numbers in the middle have to be the same. Here it is three, because the first table lists orders for three things and the second gives prices for the same three. The outer numbers give the size of the answer, two people and two questions.

## Why the order matters

A matrix can also [move points](/glossary/matrix/), for example stretch a picture or turn it. The product of two such matrices does both things in one go.

The end of the output shows what happens when we change the order. *Stretch, then turn* and *turn, then stretch* are different tables. This is easy to check with a sheet of paper. If you stretch a photo to the right and then turn it by a right angle, it becomes tall. If you turn it first and then stretch it to the right, it becomes wide.

In the formula the action that comes first stands on the right. That is why in the code “stretch, then turn” is written as `turn @ stretch`.

## Why graphics cards do this work

In a neural network a whole page of text goes through a layer as one table. If there are 1,024 tokens on the page (a token is a word or a piece of a word) and each is described by 768 numbers, the table of 1,024 × 768 is multiplied by the weights of the layer, a table of 768 × 3,072. This takes more than two billion multiplications, and a large model has many such steps.

None of these billions depends on the others, because every cell of the answer can be computed on its own. A graphics card has thousands of small calculators that work at the same time, so it is much faster at this than an ordinary processor.

To multiply two tables of 2 × 2 one needs eight multiplications. In 1969 Volker Strassen found a way to do it with seven, and since then people have looked for even shorter ways. In 2022 the program AlphaTensor by DeepMind discovered several new ones for tables of other sizes.
