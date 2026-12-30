---
layout: term
permalink: /glossary/svd/
term: svd
title: "Singular value decomposition"
aka: "SVD"
seo_title: "SVD, taking a table of numbers apart into simple ones"
seo_description: "Singular value decomposition takes a table of numbers apart into simple tables, from the most important to the least. With a photo squeezed in Python."
answer: "Singular value decomposition, or SVD, takes a table of numbers apart into a sum of very simple tables and puts them in order of importance. If only the most important ones are kept, one gets a table that is almost the same but takes much less space. This is used to squeeze pictures and to find hidden similarities in data. In machine learning the same idea of a simple table is behind LoRA, a way of teaching large models cheaply."
draw:
  label: "How much of the space is needed and how well the photo is restored. 5 parts take 2% and give an error of 20.7, 20 parts take 8% and give 14.7, 50 take 20% and give 11.2, 100 take 39% and give 8.4."
  rows:
    - { name: "5 parts", width: 2, text: "2%" }
    - { name: "20 parts", width: 8, text: "8%" }
    - { name: "50 parts", width: 20, text: "20%" }
    - { name: "100 parts", width: 39, text: "39%", rest: true }
  note: "A black-and-white photo is a table of 427 × 640 numbers from 0 for black to 255 for white. The bars show what share of the original numbers has to be stored. The error is how much the brightness of a dot differs from the real one on average, 20.7 with 5 parts, 11.2 with 50 and 8.4 with 100."
lessons:
  - url: /blog/2024/lora-algorithm-for-llms/
    why: "What a matrix does, in pictures, and how LoRA replaces a large table with two narrow ones"
sources:
  - "Eckart, C., & Young, G. (1936). [The approximation of one matrix by another of lower rank](https://doi.org/10.1007/BF02288367). Psychometrika, 1(3), 211–218."
  - "Deerwester, S., Dumais, S. T., Furnas, G. W., Landauer, T. K., & Harshman, R. (1990). [Indexing by latent semantic analysis](https://doi.org/10.1002/%28SICI%291097-4571%28199009%2941:6%3C391::AID-ASI1%3E3.0.CO;2-9). Journal of the American Society for Information Science, 41(6), 391–407."
near: [lora, embedding, fine-tuning, quantization]
og_image: https://modelsofmind.com/assets/img/glossary/card-svd.png
og_image_alt: "SVD, taking a table of numbers apart into simple ones"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## A simple table

Let us take one column of numbers and one row and multiply every number of the column by every number of the row. We get a table. For example, the column 1, 2, 3 and the row 1, 10 give this.

| | 1 | 10 |
|---|---|---|
| **1** | 1 | 10 |
| **2** | 2 | 20 |
| **3** | 3 | 30 |

There are six numbers in it, but it is enough to store five, the column and the row. For a table of 1,000 × 1,000 it would be 2,000 in place of a million. Such a table is called a table of rank one.

An ordinary table can’t be written in this way. But any table is a sum of several such simple ones, and SVD finds them.

$$A = \sigma_1 u_1 v_1^\top + \sigma_2 u_2 v_2^\top + \dots$$

Here $$A$$ is the table. The column $$u_1$$ and the row $$v_1^\top$$ give the first simple table when every number of one is multiplied by every number of the other, as in the example above. SVD computes them, and they are different from the columns and rows of $$A$$ itself. The sign $$\top$$ means that the numbers are written as a row.

The number $$\sigma_1$$ (sigma) shows how much this part weighs. Such numbers are called singular values. They go from the largest to the smallest.

## A table of three rows

Let us take apart a table of three rows and two columns, with 3 and 1 in the first row, 1 and 3 in the second, 0 and 2 in the third.

```python
import numpy as np

matrix = np.array([[3.0, 1.0], [1.0, 3.0], [0.0, 2.0]])
turn, stretch, second_turn = np.linalg.svd(matrix, full_matrices=False)
print("stretches", stretch.round(2))
print("put together again")
print((turn @ np.diag(stretch) @ second_turn).round(2))
print("only the larger stretch is left")
print((stretch[0] * np.outer(turn[:, 0], second_turn[0])).round(2))
```

<pre class="gl-out" markdown="0"><code>stretches [4.28 2.38]
put together again
[[3. 1.]
 [1. 3.]
 [0. 2.]]
only the larger stretch is left
[[1.5  2.08]
 [1.76 2.45]
 [0.95 1.32]]</code></pre>

The table has been taken apart into two parts with the weights 4.28 and 2.38, they are in the line *stretches*. Put together, they give exactly the original table.

At the end of the output there is only the first part. The numbers are like the original ones, but the differences are easy to see. In place of 3 and 1 in the first row it has 1.5 and 2.08. Two numbers of six are off by one or more, so too much has been thrown away, and for this table both parts are needed.

The name *stretches* comes from geometry. A table can also move points. The coordinates of a point are multiplied by it, and one gets a new point. SVD shows that every such movement can be put together from a turn, a stretch along two directions and one more turn. The singular values say how many times each direction is stretched. There is a picture of this in our [post about LoRA](/blog/2024/lora-algorithm-for-llms/#what-a-matrix-does).

## A photo

Real data is seldom random. Neighbouring dots of a photo are alike, and the rows repeat one another in part. So the first parts of the decomposition hold most of the picture.

```python
import numpy as np
from sklearn.datasets import load_sample_image

photo = load_sample_image("china.jpg").mean(axis=2)  # a palace, in shades of grey
u, s, v = np.linalg.svd(photo, full_matrices=False)
print("numbers in the photo", photo.size)

for rank in (5, 20, 50, 100, len(s)):
    copy = u[:, :rank] * s[:rank] @ v[:rank]
    numbers = rank * (sum(photo.shape) + 1)
    error = np.abs(photo - copy).mean()
    print(f"parts {rank:3}   numbers {numbers / photo.size:4.0%}   mean error {error:4.1f}")
```

<pre class="gl-out" markdown="0"><code>numbers in the photo 273280
parts   5   numbers   2%   mean error 20.7
parts  20   numbers   8%   mean error 14.7
parts  50   numbers  20%   mean error 11.2
parts 100   numbers  39%   mean error  8.4
parts 427   numbers 167%   mean error  0.0</code></pre>

We take a photo of a Chinese palace. It has 273,280 dots, and each is a number from 0 to 255. *Parts* is how many simple tables have been kept, *numbers* is what share of the original count has to be stored, and *mean error* is by how much the brightness of a dot differs from the real one on average.

With 50 parts of 427 one fifth of the numbers is enough, and the brightness of a dot is off by 11 on average. All 427 parts restore the photo exactly, but take up more space than the photo itself, 167%. So SVD is worth using only when most of the parts can be thrown away.

In 1936 Carl Eckart and Gale Young proved that there is no better way. If you are allowed a certain number of simple tables, then the first parts of SVD give the smallest error (the sum of the squares of the differences).

## Where it is used

**In LoRA.** To teach a large model something new, one has to correct its large tables of numbers. The authors of [LoRA](/glossary/lora/) assumed that a simple correction is enough, a sum of a few tables of rank one. Such a correction is stored as two narrow tables, and training finds them without SVD.

**In search.** In 1990 Scott Deerwester and colleagues made a table with words in its rows and documents in its columns and applied SVD to it. Words that occur in similar documents got similar short lists of numbers, and one could find a document that had none of the words of the query. This is a forerunner of today’s [embeddings](/glossary/embedding/).

**In data analysis.** Principal component analysis, which finds in what the data differ most, is usually computed through SVD.
