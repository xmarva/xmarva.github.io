---
layout: term
permalink: /glossary/tensor/
term: tensor
title: "Tensor"
aka: "Multidimensional array, n-dimensional array"
seo_title: "What a tensor is in machine learning, with real photos"
seo_description: "A tensor is a table of numbers with any number of axes. A number, a vector and a matrix are its simplest cases. With photos in Python and language models."
answer: "A tensor is a set of numbers laid out along several axes. A single number, a row of numbers and an ordinary table are its simplest cases. A colour photo needs three axes, the height, the width and the colour, and a pack of such photos needs four. PyTorch, TensorFlow and other libraries keep everything in tensors, both the data and the weights of a network."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "How a text becomes a table of numbers and passes through a model"
sources:
  - "Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). [Array programming with NumPy](https://doi.org/10.1038/s41586-020-2649-2). Nature, 585, 357–362."
  - "Paszke, A., Gross, S., Massa, F., et al. (2019). [PyTorch: an imperative style, high-performance deep learning library](https://arxiv.org/abs/1912.01703). NeurIPS."
near: [matrix, vector, matrix-multiplication, number-formats]
og_image: https://modelsofmind.com/assets/img/glossary/card-tensor.png
og_image_alt: "What a tensor is in machine learning, with real photos"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/tensor.liquid %}

## Axis after axis

An axis is a direction in which one can count. A row of numbers has one axis, because to find a number in it you need to know only its place in the row. A table has two axes, and you need the row and the column.

A colour photo is three tables one behind another. They hold the strength of the red, the green and the blue light in every dot. To find one number, you have to name the row, the column and the colour, so there are three axes. If there are several photos, you also have to name the photo, and that makes four.

Let us check this on two real photos that come with the scikit-learn library, a Chinese palace and a flower.

```python
import numpy as np
from sklearn.datasets import load_sample_images

photos = np.stack(load_sample_images().images)   # a palace and a flower
print("both photos   ", photos.shape, "axes:", photos.ndim)
print("one photo     ", photos[0].shape)
print("one row       ", photos[0, 100].shape)
print("one dot       ", photos[0, 100, 200])
print("one number    ", photos[0, 100, 200, 2])
print("numbers in all", photos.size)
```

<pre class="gl-out" markdown="0"><code>both photos    (2, 427, 640, 3) axes: 4
one photo      (427, 640, 3)
one row        (640, 3)
one dot        [123  47  11]
one number     11
numbers in all 1639680</code></pre>

The numbers in brackets are called the shape of the tensor. They say how many places there are along each axis. Here there are 2 photos, each 427 dots high and 640 wide, and 3 colours. Multiplied together, these numbers give the total, 1,639,680.

Every line after the first fixes one more axis. When the photo is chosen, three axes are left. When the row is chosen, two are left. When the dot is chosen, there remain three numbers, a lot of red, a little green and almost no blue, so the dot is brown.

## Tensors in a language model

A language model usually works on several texts at once, because a graphics card is faster that way. Imagine 8 texts of 1,024 tokens. A token is a word or a piece of a word, and in the small version of GPT-2 it is described by 768 numbers. The whole pack is a tensor of the shape (8, 1024, 768), the text, the place in the text and the number within the description. It holds 6,291,456 numbers.

This tensor passes through the model from layer to layer and keeps its shape. So the shapes are the first thing people look at when they read somebody else’s network.

They are also the source of the most common error message. If one tensor has 768 numbers along an axis and another expects 512 there, they can’t be multiplied, and the program stops and names both shapes.

## Why it has a special name

The word came from physics. There a tensor is more than a table. It describes, for example, how a material is squeezed in different directions, and its numbers have to change by strict rules when the axes are turned. In machine learning these rules are not required, and the word simply means an array of numbers with any number of axes.

Google named its library TensorFlow after tensors, because in it they flow from one operation to the next.
