---
layout: term
permalink: /glossary/momentum/
term: momentum
title: "Momentum"
aka: "Heavy ball method, Nesterov momentum"
seo_title: "Momentum in training, or a descent that keeps its speed"
seo_description: "With momentum every training step keeps a part of the previous one, like a heavy ball rolling downhill. Swings fade and the descent is quicker. With Python."
answer: "Momentum is an addition to gradient descent. Each step keeps a part of the previous one, as a heavy ball keeps rolling the way it was rolling. If the slope pushes now to one side and now to the other, the pushes cancel out. If it pushes in the same direction for a long time, the speed builds up. So the descent swings less and arrives sooner."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "How speed builds up when a model is trained"
sources:
  - "Polyak, B. T. (1964). [Some methods of speeding up the convergence of iteration methods](https://doi.org/10.1016/0041-5553(64)90137-5). USSR Computational Mathematics and Mathematical Physics, 4(5), 1–17."
  - "Sutskever, I., Martens, J., Dahl, G., & Hinton, G. (2013). [On the importance of initialization and momentum in deep learning](https://proceedings.mlr.press/v28/sutskever13.html). ICML."
near: [stochastic-gradient-descent, adam, exponential-moving-average, muon]
og_image: https://modelsofmind.com/assets/img/glossary/card-momentum.png
og_image_alt: "Momentum in training, or a descent that keeps its speed"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/momentum.liquid %}

## A ball on a slope

Imagine two travellers going down into a valley. The first is light and at every moment goes exactly where the slope under the feet leads. The second is a heavy ball. A small bump won’t turn it aside, and on a long gentle slope it goes faster and faster.

Ordinary [gradient descent](/glossary/gradient-descent/) is the first traveller, it forgets the previous step at once. Momentum adds memory.

$$v \leftarrow \beta\, v - \eta\, g, \qquad w \leftarrow w + v$$

The arrow means that the number on the left gets a new value. Here $$g$$ is the [gradient](/glossary/gradient/), that is, the slope at this place, $$\eta$$ is the size of the step, $$v$$ is the speed, and $$w$$ is the weight. The number $$\beta$$ says which part of the speed is kept, and it is usually 0.9.

## A long narrow valley

It helps most when the valley is steep across and almost flat along. A large step would throw us from wall to wall, and with a small one it takes ages to go along the bottom. Let the steepness in the two directions differ by a factor of 50.

```python
import numpy as np

slopes = np.array([1.0, 50.0])           # a valley: gentle along, steep across

for keep in (0.0, 0.5, 0.9):
    place, speed = np.array([10.0, 1.0]), np.zeros(2)
    steps = 0
    while np.abs(place).max() > 0.01 and steps < 5000:
        speed = keep * speed - 0.03 * slopes * place
        place = place + speed
        steps += 1
    print(f"keeps {keep:.0%} of the speed   steps to the bottom {steps}")
```

<pre class="gl-out" markdown="0"><code>keeps 0% of the speed   steps to the bottom 227
keeps 50% of the speed   steps to the bottom 105
keeps 90% of the speed   steps to the bottom 84</code></pre>

Without memory it takes 227 steps. If half of the speed is kept, 105 are enough, and with 90% it is 84. Across the valley the pushes come in turn from both sides and cancel each other out. Along the valley they all point the same way and add up.

With $$\beta = 0.9$$ a steady push finally gives a speed ten times larger than one step, because $$1 + 0.9 + 0.9^2 + \dots = 10$$.

## What can go wrong

A heavy ball can’t stop at once. It rolls past the bottom, goes up the other side and comes back. If too much speed is kept, these swings last a long time. In the example, 99% would be worse than 90%.

Yurii Nesterov suggested a correction in 1983. The slope is measured a little ahead, at the place where the ball is going to be, and it can brake in time.

## Momentum in modern training

The method was described by Boris Polyak in 1964. In 2013 Ilya Sutskever and his colleagues showed that with well-chosen momentum and starting weights deep networks can be trained without the more complicated methods that were thought necessary before.

[Adam](/glossary/adam/), one of the most widely used ways to train networks, keeps the idea too. In place of the last gradient it uses the [moving average](/glossary/exponential-moving-average/) of the recent ones. And a newer method, [Muon](/glossary/muon/), first accumulates momentum and then evens it out in all directions.
