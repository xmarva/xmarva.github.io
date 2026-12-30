---
layout: term
permalink: /glossary/neuroplasticity/
term: neuroplasticity
title: "Neuroplasticity"
aka: "Brain plasticity, cortical remapping"
seo_title: "Neuroplasticity, how practice changes the brain"
seo_description: "Neuroplasticity is the ability of the brain to change its connections. London taxi drivers, violinists, a lost finger, and a model in Python with 60 cells."
answer: "Neuroplasticity is the ability of the brain to change its connections because of what we do and what happens to us. Contacts between nerve cells get stronger or weaker, new ones appear, and areas of the cortex take on other work. This is how we learn and how people recover after a stroke. The brain changes all our life, only in childhood it does so faster."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "How one neuron changes its connections while it learns"
sources:
  - "Maguire, E. A., Gadian, D. G., Johnsrude, I. S., et al. (2000). [Navigation-related structural change in the hippocampi of taxi drivers](https://doi.org/10.1073/pnas.070039597). PNAS, 97(8), 4398–4403."
  - "Woollett, K., & Maguire, E. A. (2011). [Acquiring \"the Knowledge\" of London's layout drives structural brain changes](https://doi.org/10.1016/j.cub.2011.11.018). Current Biology, 21(24), 2109–2114."
  - "Merzenich, M. M., Nelson, R. J., Stryker, M. P., et al. (1984). [Somatosensory cortical map changes following digit amputation in adult monkeys](https://doi.org/10.1002/cne.902240408). Journal of Comparative Neurology, 224(4), 591–605."
  - "Elbert, T., Pantev, C., Wienbruch, C., et al. (1995). [Increased cortical representation of the fingers of the left hand in string players](https://doi.org/10.1126/science.270.5234.305). Science, 270(5234), 305–307."
near: [long-term-potentiation, critical-period, hippocampus, hebbian-learning]
og_image: https://modelsofmind.com/assets/img/glossary/card-neuroplasticity.png
og_image_alt: "Neuroplasticity, how practice changes the brain"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/neuroplasticity.liquid %}

## London in the head

To become a driver of a black cab in London, one has to learn about 25,000 streets by heart. It takes three or four years, and about half of the candidates drop out.

In 2000 Eleanor Maguire and her colleagues compared the brains of taxi drivers and of other people. In the drivers the back part of the [hippocampus](/glossary/hippocampus/), which helps us to find our way, was larger, and the longer they had been driving, the larger it was. But perhaps people with such a brain simply become drivers more often?

To check this, they examined 79 beginners before the training and a few years later. At first there was no difference. Later that part had grown in those who passed the exam. In those who failed it hadn’t changed.

## Whose place is it?

The surface of the body is laid out in the cortex like a map, and each finger has its own part. In 1984 Michael Merzenich and his colleagues looked at what happens in a monkey that has lost a finger. After a few months its part responded to touches on the neighbouring fingers.

A simple rule is enough for this. Every cell has a point on the hand to which it responds most strongly. At each touch this point shifts a little towards the place touched, both in the cell that responded best and in its neighbours.

```python
import numpy as np

rng = np.random.default_rng(0)
cells = np.linspace(0, 5, 60)                       # 60 cells in a row, each answers to one place on the hand

def live(cells, touches):
    """The cell that answers best, and its neighbours in the row, move a little towards every touch."""
    cells = cells.copy()
    for touch in touches:
        best = np.argmin(abs(cells - touch))
        near = np.exp(-((np.arange(len(cells)) - best) ** 2) / 8)
        cells += 0.05 * near * (touch - cells)
    return cells

def share(cells):
    return [int(((cells >= f) & (cells < f + 1)).sum()) for f in range(5)]

hand = live(cells, rng.uniform(0, 5, 20_000))
no_third = [t for t in rng.uniform(0, 5, 20_000) if not 2 <= t < 3]
print("fingers               1   2   3   4   5")
print("an ordinary hand  ", "".join(f"{n:4d}" for n in share(hand)))
print("the third is gone ", "".join(f"{n:4d}" for n in share(live(hand, no_third))))
second = np.where(rng.random(20_000) < 0.6, rng.uniform(1, 2, 20_000), rng.uniform(0, 5, 20_000))
print("much work for 2   ", "".join(f"{n:4d}" for n in share(live(hand, second))))
```

<pre class="gl-out" markdown="0"><code>fingers               1   2   3   4   5
an ordinary hand     11  13  12  13  11
the third is gone    14  14   3  15  14
much work for 2       6  29   8   9   8</code></pre>

An ordinary hand is divided almost equally. Without the third finger, 9 of its 12 cells have gone over to the others. And if most of the work is done by the second one, it gets 29 cells of 60. Something similar is seen in violinists. Their area for the left hand, whose fingers press the strings, is larger than in people who don’t play.

## What it can’t do

It is often said that the brain can be rebuilt in any way. This isn’t so.

After a stroke people do relearn how to walk and speak, but rarely in full. Dead cells hardly ever come back. Healthy areas take on part of the work, and for this a great deal of practice is needed.

Improvement is usually narrow. Someone who trains in memory games gets better at these games, but hardly at anything else. And not every change is useful. Chronic pain and addiction are also traces of learning.

## The same in AI

The weights of a neural network change as well, but usually only during training. Then they are frozen, and a chatbot doesn’t learn from a conversation with you. If training continues on new data, the network quickly loses the old skills. This is called catastrophic forgetting. How the brain manages to learn all its life without losing what it knew is one of the most interesting questions for both sciences.
