---
layout: term
permalink: /glossary/derivative/
term: derivative
title: "Derivative"
aka: "Rate of change, slope of a curve"
seo_title: "What a derivative is, with a growing square and Python"
seo_description: "A derivative says how fast one quantity changes when another moves a little. Explained on the area of a square, tested in Python, and used to train networks."
answer: "A derivative says how fast one quantity changes when another one is moved a little. The speed of a car is the derivative of the distance, because it says how many kilometres are added in every hour. On a graph the derivative is the slope of the curve at one point. Neural networks learn with the help of derivatives. They show whether the error will grow or fall if a weight is made slightly larger."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "How a model finds out which way to change its weights"
sources:
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [gradient, chain-rule, gradient-descent, hessian]
og_image: https://modelsofmind.com/assets/img/glossary/card-derivative.png
og_image_alt: "What a derivative is, with a growing square and Python"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/derivative.liquid %}

## A square that grows

Take a square with a side of 3 centimetres. Its area is 9. Let us make the side a little longer and see how much the area grows for each added unit of the side.

```python
def area(side):
    return side ** 2

side = 3
for step in (1, 0.1, 0.01, 0.0001, 1e-16):
    speed = (area(side + step) - area(side)) / step
    print(f"step {step:<7}  growth of the area for each unit of the side {speed:.4f}")
```

<pre class="gl-out" markdown="0"><code>step 1        growth of the area for each unit of the side 7.0000
step 0.1      growth of the area for each unit of the side 6.1000
step 0.01     growth of the area for each unit of the side 6.0100
step 0.0001   growth of the area for each unit of the side 6.0001
step 1e-16    growth of the area for each unit of the side 0.0000</code></pre>

If the side grows by a whole centimetre, the area becomes 16. That is 7 more for one unit. With a step of 0.1 we get 6.1, with 0.01 it is 6.01. The numbers come closer and closer to 6, and 6 is the derivative of the area when the side is 3.

There is a rule for any side. If the area is $$x^2$$, its derivative is $$2x$$. It is easy to see if you draw a square. When it is made slightly larger, a thin strip is added along two of its sides, and each strip is $$x$$ long.

The definition writes the same thing in one line.

$$f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$

Here $$f$$ is the quantity we are watching, $$f'$$ is its derivative, $$x$$ is the number we move, $$h$$ is the step, and $$\lim$$ means the number that the fraction approaches as the step is made smaller and smaller.

## Why the last line is zero

The step in the last line of the output is written as `1e-16`, which is 0.0000000000000001. By the rule the answer should be even closer to 6, but the program printed 0. A computer keeps only about 16 digits of a number, so 3 plus such a tiny step is stored as exactly 3. The area hasn’t changed, and the difference is zero.

For this reason large networks don’t find derivatives with small steps. They use exact rules, one for every operation, and join them together. This is called [backpropagation](/glossary/backpropagation/).

## What the sign and the size tell

If the derivative is positive, the quantity grows when we move to the right. If it is negative, the quantity falls. If it is zero, the ground is flat at this point, which happens at the bottom of a valley, on top of a hill and also on a [saddle](/glossary/saddle-point/).

That is all a network needs for learning. Its error depends on every weight. If the derivative for some weight is positive, a larger weight gives a larger error, so the weight has to be made smaller. If it is negative, the weight has to be made larger. The further the derivative is from zero, the more this weight matters now.

## When there are many weights

A network has millions of weights, and there is a derivative for each of them. Each one is found as if all the others stood still, and it is called a partial derivative. All of them together make a list, the [gradient](/glossary/gradient/). When functions are applied one after another, their derivatives are multiplied by the [chain rule](/glossary/chain-rule/).
