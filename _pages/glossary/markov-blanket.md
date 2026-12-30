---
layout: term
permalink: /glossary/markov-blanket/
term: markov-blanket
title: "Markov blanket"
aka: "Pearl’s blanket, Friston’s blanket"
seo_title: "Markov blanket, where a thing ends and the world starts"
seo_description: "A Markov blanket is the set of things you need to know so that everything else adds nothing. An example with skin and weather, Python code and Friston’s use."
answer: "A Markov blanket is a set of quantities that separates one part of a system from all the rest. If you know what is happening in the blanket, information about the rest will add nothing. For a living cell this role could be played by its outer layer, the membrane, because the outside affects the inside only through it. The term was introduced by Judea Pearl in 1988 for calculations with probabilities. Later Karl Friston suggested marking off living things in this way, and an argument about it is still going on."
draw:
  label: "The link between the weather and the inside of a body. 0.69 by itself and 0.00 when the state of the skin is known."
  rows:
    - { name: "as it is", width: 69, text: "0.69", rest: true }
    - { name: "skin is known", width: 1, text: "0.00" }
  note: "How strongly the state inside a made-up body is linked with the weather, from 0 to 1. When it is known what the skin and the inside were like a moment before, the weather adds nothing."
lessons:
  - url: /blog/2026/free-energy-principle/
    why: "What Friston needs the blanket for and why philosophers object"
sources:
  - "Friston, K. (2013). [Life as we know it](https://doi.org/10.1098/rsif.2013.0475). Journal of the Royal Society Interface, 10(86)."
  - "Bruineberg, J., Dołęga, K., Dewhurst, J., & Baltieri, M. (2022). [The emperor’s new Markov blankets](https://doi.org/10.1017/S0140525X21002351). Behavioral and Brain Sciences, 45."
near: [free-energy-principle, active-inference, surprisal, data-leakage]
og_image: https://modelsofmind.com/assets/img/glossary/card-markov-blanket.png
og_image_alt: "Markov blanket, where a thing ends and the world starts"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## An example with skin

It is cold outside, the skin cools, and then it gets colder inside the body. The weather affects the inside only through the skin. So to guess what will happen inside in a moment, it is enough to know the state of the skin and of the inside now. Knowing the weather adds nothing more.

Let us check this on a made-up body. The weather acts on the skin, the skin on the inside, and the inside back on the skin.

```python
import numpy as np

rng = np.random.default_rng(0)
outside, skin, inside = np.zeros(200_000), np.zeros(200_000), np.zeros(200_000)
for t in range(1, 200_000):                                  # the inside meets the weather only through the skin
    outside[t] = 0.95 * outside[t - 1] + rng.normal()
    skin[t] = 0.5 * skin[t - 1] + 0.3 * outside[t - 1] + 0.2 * inside[t - 1] + rng.normal()
    inside[t] = 0.8 * inside[t - 1] + 0.2 * skin[t - 1] + rng.normal(0, 0.3)

now, before = inside[1:], np.stack([inside[:-1], skin[:-1]], 1)
weather = outside[:-1]
print(f"weather and inside              {np.corrcoef(outside, inside)[0, 1]:.2f}")

def rest(values, known):                                     # what is left of the values when the known part is taken away
    known = np.column_stack([known, np.ones(len(known))])
    return values - known @ np.linalg.lstsq(known, values, rcond=None)[0]

link = np.corrcoef(rest(now, before), rest(weather, before))[0, 1]
print(f"the same when the skin is known {abs(link):.2f}")
```

<pre class="gl-out" markdown="0"><code>weather and inside              0.69
the same when the skin is known 0.00</code></pre>

The first number is the correlation, from 0 for no link to 1 for a complete one. The inside follows the weather noticeably, 0.69. For the second number the program took into account what the skin and the inside had been a moment before. Then nothing remained of the link, 0.00. The skin in this program is a Markov blanket.

## Pearl’s blanket

Pearl drew diagrams in which arrows lead from causes to effects. In such a diagram the blanket of any quantity consists of three groups.

- **Its causes.** For a wet lawn this is rain and a sprinkler.
- **Its effects.** Wet shoes.
- **The other causes of the same effects.** The shoes could also have got wet in a puddle.

If you know all of these, the rest of the diagram can be forgotten. This is useful in practice. Suppose a table has a thousand columns and we need to predict one. It is enough to find its blanket and leave out the other columns.

## Friston’s blanket

In 2013 Karl Friston suggested seeing the boundary of a living thing in it. The blanket has two parts, the senses and the actions. The senses are affected by the world, and the inside doesn’t change them directly. Actions are affected by the inside, and they change the world. Inside this boundary is everything that can be called “me”.

By his reasoning, anything that has such a boundary and doesn’t fall apart behaves as if it were making guesses about the world outside. This is a part of the [free energy principle](/glossary/free-energy-principle/).

## Objections

In 2022 the philosopher Jelle Bruineberg and his colleagues pointed out that two different things are called by one name. Pearl’s blanket is a tool, it belongs to our diagram of the world. Friston speaks of a real boundary in nature. That there is a line in a diagram doesn’t yet mean that there is one in the world.

There is a practical difficulty too. One and the same system can be divided by blankets in many ways. A cell has one, and so does an organ, a person and, if one likes, a couple in a dance. Which of these is a separate being isn’t said by the mathematics.
