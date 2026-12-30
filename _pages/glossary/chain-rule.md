---
layout: term
permalink: /glossary/chain-rule/
term: chain-rule
title: "Chain rule"
aka: "Derivative of a composite function"
seo_title: "The chain rule and why deep networks lose their signal"
seo_description: "The chain rule multiplies the rates of change along a row of steps. Explained with toothed wheels and Python, and why signals fade in very deep networks."
answer: "The chain rule says how to find the derivative when several steps follow one another. If the first step doubles every change and the second triples it, together they make it six times larger. So the rates are multiplied along the chain. A neural network is a long row of such steps, and training it rests on this rule. It also explains why the signal in very deep networks can fade or blow up."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "The chain rule at work inside backpropagation"
sources:
  - "Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0). Nature, 323, 533–536."
  - "Glorot, X., & Bengio, Y. (2010). [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html). AISTATS."
near: [backpropagation, derivative, jacobian, residual-connection]
og_image: https://modelsofmind.com/assets/img/glossary/card-chain-rule.png
og_image_alt: "The chain rule and why deep networks lose their signal"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/chain-rule.liquid %}

## Wheels that turn wheels

Three toothed wheels stand in a row. While the large one makes one turn, the middle one makes two. While the middle one makes one turn, the small one makes three. How many turns does the small one make for one turn of the large one? Six, because 2 · 3 = 6.

It is the same with functions. Suppose $$y$$ depends on $$x$$, and $$z$$ depends on $$y$$. Then the rate at which $$x$$ moves $$z$$ is the product of the two rates.

$$\frac{dz}{dx} = \frac{dz}{dy} \cdot \frac{dy}{dx}$$

Each fraction is a [derivative](/glossary/derivative/). It says how much the upper quantity changes when the lower one moves a little.

## A check in numbers

Take a number, multiply it by 3 and add 1, then square the result. For $$x = 2$$ this gives $$y = 7$$ and $$z = 49$$.

```python
def inner(x):
    return 3 * x + 1

def outer(y):
    return y ** 2

x = 2
y = inner(x)
rate_inner = 3          # y grows by 3 when x grows by 1
rate_outer = 2 * y      # the derivative of y squared
print("y", y, "  rates", rate_inner, rate_outer, "  product", rate_inner * rate_outer)

step = 0.0001
print("measured", round((outer(inner(x + step)) - outer(inner(x))) / step, 2))

for layers in (5, 10, 20):
    print(f"layers {layers:2}   rate 0.25 -> {0.25 ** layers:.0e}   rate 1.5 -> {1.5 ** layers:.0f}")
```

<pre class="gl-out" markdown="0"><code>y 7   rates 3 14   product 42
measured 42.0
layers  5   rate 0.25 -&gt; 1e-03   rate 1.5 -&gt; 8
layers 10   rate 0.25 -&gt; 1e-06   rate 1.5 -&gt; 58
layers 20   rate 0.25 -&gt; 9e-13   rate 1.5 -&gt; 3325</code></pre>

The first step changes $$y$$ by 3 when $$x$$ grows by 1. The second step, squaring, has the rate $$2y$$, which is 14 here. The product is 42. The next line of the output finds the same number by experiment, with a very small shift of $$x$$, and also gets 42.

The rest of the output is about what happens in a long chain. *Rate* is the rate of one layer, and after the arrow comes what is left of the signal. There `1e-06` means 0.000001.

## Why the signal fades in deep networks

The signal here is the information about the error, which in training travels from the end of a network to its beginning. Imagine that every layer makes it four times smaller, so its rate is 0.25. This is the largest rate that the [sigmoid](/glossary/sigmoid/) can have, a function that was used everywhere in early networks. After 5 layers a thousandth part of the signal is left, and after 20 layers less than a trillionth. The first layers get almost no news about the error and don’t learn. This is called the vanishing gradient.

If the rate of each layer is 1.5, the opposite happens. After 20 layers the signal is 3,325 times larger. The size of a training step depends on it, so the weights are thrown far away. This is the exploding gradient.

Much of what modern networks are made of appeared as an answer to this. The [ReLU](/glossary/relu/) function has the rate 1 for positive numbers. [Residual connections](/glossary/residual-connection/) add a path along which the signal passes unchanged. [Normalization](/glossary/layernorm/) keeps the numbers in a convenient range.

## The chain rule in training

To find out how a weight in the first layer influences the error, the rates of all the layers after it have to be multiplied. Counted anew for every weight, this would take forever. [Backpropagation](/glossary/backpropagation/) starts from the error and goes back, and at each layer it uses the product that has already been found. So all the derivatives are ready after a single pass.

In real layers there are many inputs and many outputs, and the rate is a whole table, the [Jacobian](/glossary/jacobian/). The rule stays the same, only tables are multiplied in place of numbers.
