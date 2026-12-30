---
layout: term
permalink: /glossary/matrix-rank/
term: matrix-rank
title: "Rank of a matrix"
aka: "Matrix rank, low-rank matrix"
seo_title: "Rank of a matrix in plain words, with recipes and LoRA"
seo_description: "The rank says how many rows of a table are really different. Recipes in Python, what a table of rank one does to a picture and why LoRA uses low rank."
answer: "The rank of a matrix says how many of its rows are really different. A row that can be put together from the others adds nothing new and doesn’t count. If the rank is lower than the size of the table, the table holds repetitions, and it can be stored in a much shorter form. LoRA, a cheap way to teach large models something new, relies on exactly this."
lessons:
  - url: /blog/2026/math-for-ml-02-matrix-multiplication/
    why: "A product as a sum of sheets of rank one, and how LoRA saves on it"
  - url: /blog/2024/lora-algorithm-for-llms/
    why: "How a large table is replaced by two narrow ones"
sources:
  - "Hu, E. J., Shen, Y., Wallis, P., et al. (2021). [LoRA: low-rank adaptation of large language models](https://arxiv.org/abs/2106.09685). ICLR 2022."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [svd, lora, matrix, matrix-multiplication]
og_image: https://modelsofmind.com/assets/img/glossary/card-matrix-rank.png
og_image_alt: "Rank of a matrix in plain words, with recipes and LoRA"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/matrix-rank.liquid %}

## Three rows and one recipe

Imagine a table where every row says how much flour, milk and eggs a dish needs. The first row is pancakes for two, the second is the same pancakes for four, and the third is for six.

There are three rows, but only one recipe. The other two are the first row multiplied by 2 and by 3. The rank of this table is 1.

```python
import numpy as np

recipes = np.array([[100, 50, 2],     # flour, milk, eggs for pancakes
                    [200, 100, 4],    # the same for twice as many guests
                    [300, 150, 6]])   # for three times as many
print("three portions of one recipe:", np.linalg.matrix_rank(recipes))

recipes[2] = [250, 0, 3]              # noodles, there is no milk in them
print("with a second dish:", np.linalg.matrix_rank(recipes))

recipes[1] = [0, 30, 3]               # an omelette
print("with a third dish:", np.linalg.matrix_rank(recipes))
```

<pre class="gl-out" markdown="0"><code>three portions of one recipe: 1
with a second dish: 2
with a third dish: 3</code></pre>

Then we replace the third row with noodles, which have no milk. Now there are two different recipes, and the rank is 2. An omelette in place of the second row makes the rank 3. It can’t be higher, because there are only three rows.

Repetitions can be less obvious. If one row is the sum of two others, it adds nothing either. The rank counts how many rows are left if you cross out, one after another, those that can be put together from the rest. The same count for the columns always gives the same number.

## What a table of low rank does to a picture

A matrix can [move points](/glossary/matrix/). If its rank is equal to its size, every point goes to a place of its own, and the movement can be undone.

A table of two rows with rank 1 squeezes the whole sheet into one line. Many points land in the same place, and no other table can separate them again. A part of the information is gone for good.

## How low rank saves space

Take a table of 768 × 768. It has 589,824 numbers. If its rank is 8, it can be written as the product of two narrow tables, 768 × 8 and 8 × 768. Together they have 12,288 numbers, about 2% of the original.

$$W = A \, B$$

Here $$W$$ is the large table, and $$A$$ and $$B$$ are the two narrow ones. When they are [multiplied](/glossary/matrix-multiplication/), they give the large one back.

The authors of [LoRA](/glossary/lora/) used this in 2021. To teach a ready model something new, one has to correct its tables. They supposed that a correction of a low rank would be enough, and trained only the two narrow tables. For GPT-3 this meant training thousands of times fewer numbers than its 175 billion weights, and the quality stayed as good as with ordinary training or even better.

## Real tables are seldom exact

In a table of measured numbers there are always small deviations, so formally its rank is almost always full. For this reason people ask a different question. How close can one come to the table with a low rank? The answer is given by [SVD](/glossary/svd/), which takes a table apart into simple pieces of rank one, from the largest to the smallest.
