---
layout: term
permalink: /glossary/taylor-series/
term: taylor-series
title: "Taylor series"
aka: "Taylor expansion, Taylor approximation"
seo_title: "Taylor series, how simple sums replace complicated curves"
seo_description: "A Taylor series replaces a complicated curve near a point with a sum of simple powers. The sine in Python, and why gradient descent is its first two terms."
answer: "A Taylor series replaces a complicated curve near one point with a sum of simple pieces, a number, a straight line, a parabola and so on. The more pieces there are, the further from the point the copy stays close to the original. In machine learning people usually take only the first two or three. Gradient descent is built on the straight line, and methods that take curvature into account add the parabola."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "What the slope of the error tells about the next step of training"
sources:
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
  - "Molchanov, P., Tyree, S., Karras, T., Aila, T., & Kautz, J. (2016). [Pruning convolutional neural networks for resource efficient inference](https://arxiv.org/abs/1611.06440). ICLR 2017."
near: [derivative, gradient-descent, hessian, activation-functions]
og_image: https://modelsofmind.com/assets/img/glossary/card-taylor-series.png
og_image_alt: "Taylor series, how simple sums replace complicated curves"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/taylor-series.liquid %}

## A copy made of simple pieces

Suppose you know everything about a curve at one point, its height, its slope, how fast the slope changes and so on. In 1715 Brook Taylor published a way to restore the curve around this point from this knowledge alone.

$$f(x + h) \approx f(x) + f'(x)\, h + \tfrac{1}{2} f''(x)\, h^2 + \dots$$

Here $$h$$ is how far we have moved from the point. The first piece is the height at the point itself. The second is a straight line with the same slope, that is, with the same [derivative](/glossary/derivative/) $$f'(x)$$. The third bends the line in the way the curve bends, and $$f''(x)$$ is the derivative of the derivative.

## The sine from multiplications

For the sine near zero the series is especially neat, $$x - \frac{x^3}{6} + \frac{x^5}{120} - \dots$$ It has only multiplications, divisions and additions. Let us see how many pieces are needed.

```python
from math import factorial, sin

def series(x, terms):
    total = 0
    for k in range(terms):
        power = 2 * k + 1
        total += (-1) ** k * x ** power / factorial(power)
    return total

for x in (0.5, 3):
    print(f"x = {x}, the sine is {sin(x):.4f}")
    for terms in (1, 2, 3, 5):
        print(f"   terms {terms}   {series(x, terms):8.4f}")
```

<pre class="gl-out" markdown="0"><code>x = 0.5, the sine is 0.4794
   terms 1     0.5000
   terms 2     0.4792
   terms 3     0.4794
   terms 5     0.4794
x = 3, the sine is 0.1411
   terms 1     3.0000
   terms 2    -1.5000
   terms 3     0.5250
   terms 5     0.1453</code></pre>

Near zero, at 0.5, two pieces already give the sine with an error below 0.0003. Further away, at 3, one piece is of no use, with 3 in place of 0.14. Three pieces are still far off, and with five the error is 0.004.

So a series is good near its point and gets worse with the distance. The programs that compute the sine inside a computer use this. The sine repeats at equal intervals, so they first move the number close to zero and then apply a short sum of the same kind, with coefficients that have been slightly adjusted.

## Two pieces make gradient descent

The error of a network is a curve that nobody can draw, because it has millions of directions. But at the present place we know its height and its [gradient](/glossary/gradient/). The first two pieces of the series say roughly what the error will be after a small step.

$$\text{error after the step} \approx \text{error now} + \text{gradient} \cdot \text{step}$$

To make this sum as small as possible, the step has to go against the gradient. That is the whole idea of [gradient descent](/glossary/gradient-descent/). It also shows why the step has to be small. The straight line is true only near the point.

If the third piece is added, the curvature comes in, and it is described by the [Hessian](/glossary/hessian/). Then one can work out how long the step should be. It is more exact, and for large networks it is too expensive.

## Another use

The same two pieces help to make networks smaller. If a weight is removed, how much will the error grow? One could try it with every weight, but there are millions of them. To remove a weight is to take a step from its value to zero. So for an estimate it is enough to multiply the weight by its gradient. In 2016 Pavlo Molchanov and his colleagues chose in this way which parts of an image network could be thrown out.
