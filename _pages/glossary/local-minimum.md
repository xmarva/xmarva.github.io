---
layout: term
permalink: /glossary/local-minimum/
term: local-minimum
title: "Local minimum"
aka: "Local and global minimum"
seo_title: "Local and global minimum, or where training gets stuck"
seo_description: "A local minimum is a place lower than everything around it, though a deeper one exists. Five descents in Python and why large networks seldom suffer from it."
answer: "A local minimum is a place that is lower than everything around it, although somewhere further away there is a deeper one. The deepest of all is called the global minimum. Training that always goes down stops in the first valley it reaches and can’t climb out. For a long time this was thought to be the main danger for neural networks. Later it turned out that in large networks the valleys are nearly equally good."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Where a descent ends and what helps it to go on"
sources:
  - "Choromanska, A., Henaff, M., Mathieu, M., Ben Arous, G., & LeCun, Y. (2014). [The loss surfaces of multilayer networks](https://arxiv.org/abs/1412.0233). AISTATS 2015."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [saddle-point, convexity, momentum, stochastic-gradient-descent]
og_image: https://modelsofmind.com/assets/img/glossary/card-local-minimum.png
og_image_alt: "Local and global minimum, or where training gets stuck"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/local-minimum.liquid %}

## A ball in the mountains

Let a ball roll down a mountain. It will stop in the nearest hollow. Perhaps there is a much deeper valley behind the next ridge, but the ball doesn’t know about it, and it would have to climb to get there.

[Gradient descent](/glossary/gradient-descent/) behaves in the same way. At each step it looks at the slope under its feet and goes down. At the bottom of a hollow the slope is zero, and the steps stop.

## Five starts and two answers

Take a curve with two valleys. The left one is deep, and the right one is shallow. We start the descent from five places.

```python
def error(x):
    return x ** 4 - 3 * x ** 2 + x + 4

def slope(x):
    return 4 * x ** 3 - 6 * x + 1

for start in (-2, -0.5, 0.1, 0.5, 2):
    x = start
    for _ in range(200):
        x -= 0.05 * slope(x)
    print(f"start {start:4}   stops at {x:5.2f}   error {error(x):5.2f}")
```

<pre class="gl-out" markdown="0"><code>start   -2   stops at -1.30   error  0.49
start -0.5   stops at -1.30   error  0.49
start  0.1   stops at -1.30   error  0.49
start  0.5   stops at  1.13   error  2.93
start    2   stops at  1.13   error  2.93</code></pre>

From the first three places the descent came to −1.30, where the error is 0.49. This is the global minimum. From 0.5 and from 2 it came to 1.13 with an error of 2.93 and stayed there. The rule of the descent is the same in all five cases, and only the starting place is different.

The two starts in the middle are the most interesting. The points 0.1 and 0.5 are close to each other, but the top of the hill lies between them, so from them the ball rolls in opposite directions.

## What is done about it

**Several starts.** One can train a small model a few times from different random weights and keep the best result.

**Noise.** If the slope is measured on a small random portion of the data, it is a little wrong each time. These errors push the ball, and it can jump out of a shallow hollow. This is an accidental advantage of [stochastic gradient descent](/glossary/stochastic-gradient-descent/).

**Speed.** With [momentum](/glossary/momentum/) the ball keeps a part of its speed and rolls over small bumps.

## Why large networks are lucky

In the 1990s many researchers left neural networks for other methods, and one of the reasons was that training may get stuck. For methods with a [convex](/glossary/convexity/) error there is a guarantee, and for networks there is none.

But large networks trained well all the same. In 2014 Anna Choromanska, Yann LeCun and their colleagues trained many networks of different sizes from different starts. Small networks ended up with very different errors. In large ones almost all the attempts ended at about the same good level.

There is a simple reason to expect this. In order to be stuck, the ball must have no way down in any direction. When there are two directions, this happens often. When there are millions, at least one of them nearly always leads down, and the place turns out to be a [saddle](/glossary/saddle-point/).
