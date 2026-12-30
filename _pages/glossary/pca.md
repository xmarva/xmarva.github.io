---
layout: term
permalink: /glossary/pca/
term: pca
title: "Principal component analysis"
aka: "PCA, principal components"
seo_title: "Principal component analysis (PCA) with a clear example"
seo_description: "PCA finds the directions in which data differ most and keeps only them. How it works, handwritten digits in Python and a map of Europe drawn by genes."
answer: "Principal component analysis, or PCA, looks for the directions in which the data differ most. Then it describes every object by its place along these few directions, and dozens of numbers become two or three. This makes it possible to draw complicated data on a flat sheet and to see groups in it. It is one of the oldest tools of data analysis, and it is still among the first that people try."
lessons:
  - url: /blog/2026/math-for-ml-03-eigenvectors-pca/
    why: "PCA from scratch, the ring of weekdays in GPT-2, and the curves it draws from random numbers"
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "How a nerve cell can find the main direction in its signals"
sources:
  - "Pearson, K. (1901). [On lines and planes of closest fit to systems of points in space](https://doi.org/10.1080/14786440109462720). Philosophical Magazine, 2(11), 559–572."
  - "Novembre, J., Johnson, T., Bryc, K., et al. (2008). [Genes mirror geography within Europe](https://doi.org/10.1038/nature07331). Nature, 456, 98–101."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [svd, eigenvectors, variance, hebbian-learning]
og_image: https://modelsofmind.com/assets/img/glossary/card-pca.png
og_image_alt: "Principal component analysis (PCA) with a clear example"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/pca.liquid %}

## The longest side of a cloud

Suppose the height and the weight of many people have been measured. Each person is a point on a sheet, further to the right if taller and higher up if heavier. Tall people usually weigh more, so the points form a long slanting cloud.

PCA draws a line where this cloud is longest. The place of a person along the line can be called overall size. This one number tells most of what the two did. The second direction goes across the first and shows whether a person is heavy or light for their height, and people differ less in this.

The first direction is called the first principal component, the next one the second, and so on. Each of them is at a right angle to all the previous ones and takes as much of the remaining differences as it can.

Before this the average of every feature, here of the height and of the weight, is subtracted from it, so that the cloud has its centre at zero. If the features are measured in different units, they are also brought to the same scale. Otherwise a height in millimetres would look a thousand times more important than one in metres.

## Handwritten digits

The scikit-learn library has 1,797 small pictures of handwritten digits. Each has 8 × 8 dots, which makes 64 numbers. How many of them are really needed?

```python
import numpy as np
from sklearn.datasets import load_digits

digits = load_digits().data                 # 1797 pictures, 64 dots in each
centred = digits - digits.mean(axis=0)
_, stretch, directions = np.linalg.svd(centred, full_matrices=False)
share = stretch ** 2 / (stretch ** 2).sum()

for count in (1, 2, 10, 21, 40):
    print(f"directions {count:2}   share of the differences {share[:count].sum():.0%}")
```

<pre class="gl-out" markdown="0"><code>directions  1   share of the differences 15%
directions  2   share of the differences 29%
directions 10   share of the differences 74%
directions 21   share of the differences 90%
directions 40   share of the differences 99%</code></pre>

The first direction holds 15% of all the differences between the pictures, and the first two hold 29%. With 21 directions it is 90%. So 64 numbers can be replaced with 21, and nine tenths of the differences are kept.

Why does it work? Neighbouring dots of a picture are usually dark or light together, and the corners are nearly always empty. Many of the 64 numbers repeat each other, and PCA collects such repetitions into one direction.

In the program the directions are found by [SVD](/glossary/svd/). They are also the [eigenvectors](/glossary/eigenvectors/) of a table that says how the features change together.

## A map drawn by genes

In 2008 John Novembre and his colleagues compared the DNA of 1,387 Europeans. For each person they took about 200,000 places where people differ, and with PCA they reduced them to two numbers. When the people were put on a sheet as points, the drawing looked like a map of Europe. Even the Iberian and the Italian peninsulas could be recognised in it. The program knew nothing about geography. People who live near each other simply have more relatives in common.

## What it can’t see

PCA looks only for straight directions. If the points lie along a spiral, no straight line will describe it well. For drawings of complicated data people often take other methods, such as t-SNE and UMAP, which try to keep close points close.

A large difference is also not always an important one. The main direction in a set of photos may turn out to be the brightness of the light, when the question was who is in the picture.
