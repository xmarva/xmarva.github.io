---
layout: term
permalink: /glossary/active-inference/
term: active-inference
title: "Active inference"
aka: "Active inference theory, expected free energy"
seo_title: "Active inference, act so that a forecast comes true"
seo_description: "Active inference says that we act so that our expectations come true. A lizard in Python, the role of curiosity and how it differs from rewards."
answer: "Active inference is Karl Friston’s idea of why we act. When the world doesn’t match an expectation, two things can be done, the expectation can be corrected or the world can be changed so that the expectation comes true. The second is active inference. A lizard “expects” to be warm and therefore crawls into the sun. There is no separate reward in this theory. A goal is described as a forecast that the creature tries to fulfil by its own actions."
draw:
  label: "What warmth two lizards feel in the end. The one that only looks stays at 23 degrees, the one that can move reaches 38."
  rows:
    - { name: "only looks", width: 61, text: "23°", rest: true }
    - { name: "can move", width: 100, text: "38°" }
  note: "Both lizards of the program expect 38 degrees and find themselves in the shade, where it is 23. One can only change its expectation. The other crawls towards the sun until the expectation comes true."
lessons:
  - url: /blog/2026/free-energy-principle/
    why: "How a creature chooses between looking for food and looking for information"
sources:
  - "Friston, K., FitzGerald, T., Rigoli, F., Schwartenbeck, P., & Pezzulo, G. (2017). [Active inference: a process theory](https://doi.org/10.1162/NECO_a_00912). Neural Computation, 29(1), 1–49."
  - "Smith, R., Friston, K. J., & Whyte, C. J. (2022). [A step-by-step tutorial on active inference and its application to empirical data](https://doi.org/10.1016/j.jmp.2021.102632). Journal of Mathematical Psychology, 107, 102632."
near: [free-energy-principle, predictive-coding, markov-blanket, reward-prediction-error]
og_image: https://modelsofmind.com/assets/img/glossary/card-active-inference.png
og_image_alt: "Active inference, act so that a forecast comes true"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Two lizards

Suppose a lizard expects to feel 38 degrees, and in the shade it is 23. The error is 15 degrees. The program below compares two ways of getting rid of it.

```python
import numpy as np

warmth = lambda place: 20 + 3 * place                        # places in a row, from the shade (0) to the sun (9)
expected = 38.0                                              # the lizard expects to feel this warmth

def live(can_move, place=1, belief=38.0, steps=8):
    path = []
    for _ in range(steps):
        felt = warmth(place)
        error = belief - felt
        path.append(f"{felt}")
        if can_move and abs(error) > 1.5:
            place += int(np.sign(error))                     # change the world so that it matches the expectation
        elif not can_move:
            belief -= 0.5 * error                            # change the expectation so that it matches the world
    return path, belief

for name, can_move in (("only looks", False), ("can move", True)):
    path, belief = live(can_move)
    print(f"{name:10}  feels {' '.join(path)}\n            expects in the end {belief:.0f}")
```

<pre class="gl-out" markdown="0"><code>only looks  feels 23 23 23 23 23 23 23 23
            expects in the end 23
can move    feels 23 26 29 32 35 38 38 38
            expects in the end 38</code></pre>

The first lizard only looks. The world stays as it was, and the expectation slides down from 38 to 23. The error has gone, but the lizard is cold. The second does the opposite. It holds on to its expectation and crawls from place to place, 23, 26, 29, until it gets to the one with 38 degrees. The error has gone here too, only this time the world has changed.

Inference here means a guess about the world made from what one senses, and it becomes active when actions are added to the guess. Of course, in life a creature does both. It corrects its beliefs about where the sun is and holds firmly to its need to be warm.

## How movement is explained

According to Friston, when you raise a hand, the brain first forecasts what the raised hand should feel like. The hand is still at rest, so there is an error between the forecast and the feeling. The simplest reflexes remove it by tightening the muscles, and the hand goes up. So there is no order to the muscles in the usual sense, there is a forecast that comes true.

## Why be curious

To plan, one has to judge actions by what will come of them. In this theory a good action is one that promises two things at once.

- **What was wanted.** Food, warmth, company.
- **Clarity.** After such an action the creature will know more about the world.

Hence curiosity. In one program built on this theory a mouse in a maze first looks at a sign that tells where the cheese is, although there is no cheese by the sign itself. A usual learning program has to be given a separate bonus for new places, and here the wish to find out is a part of the formula. But critics have shown that it doesn’t follow from the free energy principle by itself. The authors chose this formula themselves.

## How it differs from learning by rewards

In reinforcement learning there is a number, the reward, and the program tries to collect more of it. Here instead of the reward there is a list of what is usual for the creature, and it tries to stay within it. In simple tasks the two descriptions often lead to the same actions, since any reward can be rewritten as an expectation.

In practice active inference is so far used mostly on small tasks, mazes and simple games. It hasn’t overtaken the usual methods on large ones.

## What is argued about

- Calling a wish an expectation is unusual. I may want sunshine and expect rain, and these are two different states.
- With a suitable list of expectations any behaviour can be described, and so the theory says little until the list is measured independently.

It is a part of the [free energy principle](/glossary/free-energy-principle/), in which perception and learning reduce the same quantity.
