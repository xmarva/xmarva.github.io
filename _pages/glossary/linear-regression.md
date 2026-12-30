---
layout: term
permalink: /glossary/linear-regression/
term: linear-regression
title: "Linear regression"
aka: "Least squares line, ordinary least squares"
seo_title: "Linear regression, a straight line through a cloud"
seo_description: "Linear regression draws the straight line that passes closest to a cloud of points. Fathers and sons in Python, the origin of the name, and what it can’t say."
answer: "Linear regression looks for the straight line that passes closest to a cloud of points. With this line one number can be predicted from another, for example the height of a son from the height of his father. If there are several inputs, each of them gets its own weight and the results are added up. It is the simplest model that learns from data, and a neural network is built from the same parts."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Where a linear layer is inside a model"
sources:
  - "Galton, F. (1886). [Regression towards mediocrity in hereditary stature](https://doi.org/10.2307/2841583). The Journal of the Anthropological Institute of Great Britain and Ireland, 15, 246–263."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [mean-squared-error, logistic-regression, linear-probe, correlation]
og_image: https://modelsofmind.com/assets/img/glossary/card-linear-regression.png
og_image_alt: "Linear regression, a straight line through a cloud"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/linear-regression.liquid %}

## Fathers and sons

In the 1880s Francis Galton collected the heights of parents and their grown children in England. He saw that tall parents have tall children, but the children are usually a little closer to the average. He called this regression, which means going back, and the word has stayed as the name of the method.

Let us repeat this with invented data for a thousand families. The heights are chosen so that they behave like Galton’s.

```python
import numpy as np

# father's and son's heights in centimetres, in the spirit of Galton's data
rng = np.random.default_rng(0)
father = rng.normal(172, 7, 1000)
son = 175 + 0.5 * (father - 172) + rng.normal(0, 6, 1000)

table = np.column_stack([np.ones(1000), father])
start, slope = np.linalg.lstsq(table, son, rcond=None)[0]
print(f"son = {start:.1f} + {slope:.2f} * father")
for height in (160, 172, 190):
    print(f"father {height}   son on average {start + slope * height:.0f}")
```

<pre class="gl-out" markdown="0"><code>son = 79.9 + 0.55 * father
father 160   son on average 168
father 172   son on average 175
father 190   son on average 185</code></pre>

The program found two numbers. The second is the slope, 0.55. It says that if one father is taller than another by 10 centimetres, his son will on average be taller by 5.5. The first number only moves the line up or down.

A father of 190 centimetres can expect a son of about 185, and one of 160 a son of about 168. Both are closer to the middle than the fathers. We put the slope 0.5 into the data, and the program got 0.55 because there is chance in the sample.

## Which line is the closest

For every point one can measure how far the line is above or below it. These distances are squared and averaged, which gives the [mean squared error](/glossary/mean-squared-error/). The best line is the one where it is smallest.

There is no need to search for it step by step, because there is a formula that gives the answer at once. When there are very many inputs, the formula becomes slow, and then [gradient descent](/glossary/gradient-descent/) is used. The error is [convex](/glossary/convexity/), it has the shape of a bowl, so both ways lead to the same line.

## What a line can’t say

A line shows that two quantities change together. It doesn’t show that one is the cause of the other. More on this is on the page about [correlation](/glossary/correlation/).

A line is also sure of itself far beyond the data. For a father of 3 metres it would calmly name the height of his son, although there are no such people.

And the world is seldom straight. If the points lie on an arc, the best line is still bad.

## The same thing in a neural network

A cell of a neural network multiplies its inputs by weights and adds them up. This is linear regression. Many such cells side by side make a [matrix](/glossary/matrix/), and a simple bend is put between layers, for example [ReLU](/glossary/relu/). Thanks to the bends a network can describe arcs and far more complex shapes, while without them any number of layers would be equal to one straight line.

Researchers also use linear regression to look inside models. If a simple line can read the tense of a verb from the numbers of a layer, then this information is stored there. Such a test is called a [linear probe](/glossary/linear-probe/).
