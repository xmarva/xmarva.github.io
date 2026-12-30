---
layout: term
permalink: /glossary/convolution/
term: convolution
title: "Convolution"
aka: "Convolutional layer, CNN"
seo_title: "Convolution, a small window that slides over a picture"
seo_description: "A convolution slides a small window of weights along the data and looks for one pattern everywhere. Edges and blur in Python, and its place in networks."
answer: "A convolution is an operation in which a small window of weights slides over the data and at each place gives one number. The number is large where the data look like the pattern in the window. The same weights are used all over the picture, so a cat is found in any corner of it, and very few weights are needed, for example nine for a window of 3 by 3. Convolutions are used in recognizing pictures, in sound processing and in ordinary photo filters, such as blur."
lessons:
  - url: /blog/2026/transformer-architectures-11-vit/
    why: "How the Vision Transformer sees pictures without convolutions"
  - url: /blog/2026/cognitive-science-04-ventral-stream/
    why: "What a convolutional network has in common with the visual brain"
sources:
  - "LeCun, Y., Boser, B., Denker, J. S., et al. (1989). [Backpropagation applied to handwritten zip code recognition](https://doi.org/10.1162/neco.1989.1.4.541). Neural Computation, 1(4), 541–551."
  - "Fukushima, K. (1980). [Neocognitron: a self-organizing neural network model for a mechanism of pattern recognition unaffected by shift in position](https://doi.org/10.1007/BF00344251). Biological Cybernetics, 36(4), 193–202."
  - "Hubel, D. H., & Wiesel, T. N. (1959). [Receptive fields of single neurones in the cat’s striate cortex](https://doi.org/10.1113/jphysiol.1959.sp006308). Journal of Physiology, 148(3), 574–591."
near: [receptive-field, vision-transformer, texture-bias, fourier-transform]
og_image: https://modelsofmind.com/assets/img/glossary/card-convolution.png
og_image_alt: "Convolution, a small window that slides over a picture"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/convolution.liquid %}

## Eight pixels

Take a row of eight pixels. The number is the brightness, 1 is dark and 9 is light. A light stripe lies in the middle.

A window of three weights moves along the row. At each place the three pixels under it are multiplied by the weights and added up.

```python
import numpy as np

row = np.array([1, 1, 1, 9, 9, 9, 1, 1])            # brightness of eight pixels

def slide(row, window):
    n = len(window)
    return [int(round((row[i:i + n] * window).sum())) for i in range(len(row) - n + 1)]

print("blur ", slide(row, np.array([1, 1, 1]) / 3))
print("edges", slide(row, np.array([-1, 0, 1])))

print("weights of a 3 by 3 window            ", 3 * 3)
print("weights of a full layer, 224 by 224   ", f"{(224 * 224) ** 2:,}")
```

<pre class="gl-out" markdown="0"><code>blur  [1, 4, 6, 9, 6, 4]
edges [0, 8, 8, 0, -8, -8]
weights of a 3 by 3 window             9
weights of a full layer, 224 by 224    2,517,630,976</code></pre>

The first window takes a third of each pixel, that is, it finds their mean. The sharp jump from 1 to 9 has turned into a smooth slope of 1, 4, 6, 9. This is how blur in photo editors works.

The second window subtracts the left pixel from the right one. Where the brightness doesn’t change, it gives zero. At the left edge of the stripe we get 8, at the right edge −8. So the window looks for edges.

The code is the same. Only the weights in the window have changed.

## In a picture

In a picture the window is a small square, for example 3 by 3, and it goes along the rows and columns.

$$y_{i,j} = \sum_{a} \sum_{b} w_{a,b}\; x_{i+a,\; j+b}$$

Here $$x$$ is the picture, $$i$$ and $$j$$ are the row and the column, $$a$$ and $$b$$ are the place inside the window, $$w$$ are its weights, and $$y$$ is the result, a new picture that shows where the pattern was found.

In the past people invented these windows themselves. In a neural network the weights are chosen by training. Usually there are dozens of windows in a layer, and each of them finds something of its own.

## Few weights

The last two lines of the output compare two ways of processing a picture of 224 by 224 pixels. If each output is connected with every pixel, 2.5 billion weights are needed. A window of 3 by 3 has nine.

This is possible thanks to two guesses about the world. Neighbouring pixels are more closely connected than distant ones. And an object remains itself wherever it stands in the picture. While the guesses are right, the network needs far fewer examples.

## How a cat comes out of edges

One window of 3 by 3 sees very little. But the second layer looks at the results of the first and covers 5 by 5 pixels, the third 7 by 7. The region that influences a cell is called its [receptive field](/glossary/receptive-field/). The first layers find edges, the next ones corners and textures, and the deep ones eyes, wheels and faces.

The idea was borrowed from the brain. In 1959 David Hubel and Torsten Wiesel described cells in the visual cortex of a cat that respond to edges of a certain slant in a small region. In 1980 Kunihiko Fukushima built a network on this principle, and in 1989 Yann LeCun trained one to read handwritten postal codes.

## And now

In 2012 a convolutional network, AlexNet, won the ImageNet contest by a wide margin, and the present boom began. Today [vision transformers](/glossary/vision-transformer/) compete with convolutions, because they connect distant parts of a picture at once. But the guesses about neighbours remain useful, and convolutions are still used in phones, in reading medical scans and in [diffusion models](/glossary/diffusion-model/).
