---
layout: term
permalink: /glossary/vector/
term: vector
title: "Vector"
aka: "A list of numbers, an arrow in space"
seo_title: "What a vector is in machine learning, with examples"
seo_description: "A vector is a list of numbers that can also be drawn as an arrow. How vectors are added and compared, with colours in Python and words inside a model."
answer: "A vector is a list of numbers written in a fixed order. A place on a map is two numbers, a colour on a screen is three, and a word inside a language model is several hundred. The same list can be drawn as an arrow, so a vector has a length and a direction. Vectors can be added, stretched and compared. This is how a model works with words, pictures and songs."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "How words become vectors inside a language model"
sources:
  - "Boyd, S., & Vandenberghe, L. (2018). [Introduction to applied linear algebra](https://web.stanford.edu/~boyd/vmls/). Cambridge University Press."
  - "Mikolov, T., Yih, W., & Zweig, G. (2013). [Linguistic regularities in continuous space word representations](https://aclanthology.org/N13-1090/). NAACL-HLT, 746–751."
near: [dot-product, matrix, norm, embedding]
og_image: https://modelsofmind.com/assets/img/glossary/card-vector.png
og_image_alt: "What a vector is in machine learning, with examples"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/vector.liquid %}

## A list that is also an arrow

Imagine a field of squares. You walk 3 squares to the right and 1 square up. The walk can be written as two numbers, [3, 1]. The first number always means right and the second always means up, so the order matters, and [1, 3] is a different walk.

If you join the start and the end with a straight line, you get an arrow. The list and the arrow are two ways to write the same vector.

Two vectors of the same size are added number by number. The walks [3, 1] and [1, 3] together give [4, 4]. This is the arrow from the start of the first walk to the end of the second.

A vector can also be multiplied by a number. The vector [3, 1] times 2 is [6, 2]. It has the same direction and is twice as long. A minus in front of the number turns the arrow round.

## Colours as vectors

A screen makes every colour out of red, green and blue light. The strength of each is a number from 0 to 255. So a colour is a vector of three numbers. Red is [255, 0, 0], and yellow is [255, 255, 0].

Let us do arithmetic with colours. Web pages have 148 colours with names of their own, and the program will look for the one that is nearest to each result.

```python
import numpy as np
from matplotlib.colors import CSS4_COLORS, to_rgb

names = list(CSS4_COLORS)
colors = np.array([to_rgb(name) for name in names]) * 255

def nearest(vector):
    distances = np.sqrt(((colors - vector) ** 2).sum(axis=1))
    return names[distances.argmin()]

red = np.array([255, 0, 0])
yellow = np.array([255, 255, 0])
navy = np.array([0, 0, 128])

print("red + yellow, halved ", (red + yellow) / 2, nearest((red + yellow) / 2))
print("half of yellow       ", yellow * 0.5, nearest(yellow * 0.5))
print("from navy to red     ", red - navy)
print("distance navy to red ", np.linalg.norm(red - navy).round(1))
```

<pre class="gl-out" markdown="0"><code>red + yellow, halved  [255.  127.5   0. ] darkorange
half of yellow        [127.5 127.5   0. ] olive
from navy to red      [ 255    0 -128]
distance navy to red  285.3</code></pre>

The sum of red and yellow, divided by two, lies halfway between them. The nearest colour with a name is dark orange. Yellow with every number halved is olive, because it is the same mixture with half as much light.

The third line is the difference of two vectors. It shows the way from one to the other. To get from navy blue to red, add 255 of red and take away 128 of blue.

The last line is the distance between the two colours, that is, the length of this difference. To find it, square the numbers, add them up and take the root, as in Pythagoras’ theorem. The program finds the nearest name in the same way.

## Words as vectors

A colour gets its three numbers from the strength of light. A word has no such numbers, so a model has to learn them. In the small version of GPT-2 every token, that is, a word or a piece of a word, is a vector of 768 numbers. Nobody chooses what each of them means. Training changes them little by little, until words that are used alike have similar vectors. Such a vector is called an [embedding](/glossary/embedding/).

In 2013 Tomas Mikolov, Wen-tau Yih and Geoffrey Zweig showed that directions between such vectors also carry meaning. The way from “man” to “woman” turned out to be almost the same as the way from “king” to “queen”.

## How vectors are compared

There are two usual ways. One is the distance between the ends of the arrows when both start from the same point, as with the colours above. The other is the [dot product](/glossary/dot-product/), a single number that is large when two arrows point the same way. If the length of the arrows should not matter, the dot product is divided by both lengths, and this gives the [cosine similarity](/glossary/cosine-similarity/).
