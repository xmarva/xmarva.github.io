---
layout: term
permalink: /glossary/population-coding/
term: population-coding
title: "Population coding"
aka: "Population vector"
seo_title: "Population coding, how cells agree on an answer"
seo_description: "In population coding many nerve cells together carry one value. Each is vague, but the sum of their votes is exact. A model of a moving hand in Python."
answer: "Population coding is a way of storing information in the brain in which a value is carried by many nerve cells at once. Each cell responds to a wide range and with noise, so by itself it says little. But if the answers of all of them are combined, the result is exact. In this way the brain codes the direction of a movement, the colour of an object and the place of a sound."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "What single cells tell us and why they are read together"
sources:
  - "Georgopoulos, A. P., Schwartz, A. B., & Kettner, R. E. (1986). [Neuronal population coding of movement direction](https://doi.org/10.1126/science.3749885). Science, 233(4771), 1416–1419."
  - "Pouget, A., Dayan, P., & Zemel, R. (2000). [Information processing with population codes](https://doi.org/10.1038/35039062). Nature Reviews Neuroscience, 1(2), 125–132."
near: [motor-cortex, sparse-coding, brain-computer-interface, embedding]
og_image: https://modelsofmind.com/assets/img/glossary/card-population-coding.png
og_image_alt: "Population coding, how cells agree on an answer"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/population-coding.liquid %}

## Every cell has a favourite direction

In the 1980s Apostolos Georgopoulos taught monkeys to move a hand towards lights that were around it. He recorded cells in the [motor cortex](/glossary/motor-cortex/) one after another.

Each cell had a favourite direction. For one it was up, for another down to the left. But they weren’t strict. The cell that liked “up” also responded to “up and to the left”, only a little weaker. From its pulses it was impossible to say where the hand would go.

Then he let each cell vote for its favourite direction, and the more active a cell was, the more weight its vote had. The sum of the votes showed the direction almost exactly, and it did this before the hand moved.

## How many cells are needed

Let us build a model. Every cell gets a random favourite direction, and its number of pulses is noisy, as in a living brain.

```python
import numpy as np

rng = np.random.default_rng(0)

def guess(direction, n):
    """n cells with a favourite direction each; their pulses are noisy; every cell votes for its own direction."""
    favourite = rng.uniform(0, 2 * np.pi, n)
    pulses = rng.poisson(20 + 15 * np.cos(direction - favourite))
    votes = pulses - 20
    return np.arctan2((votes * np.sin(favourite)).sum(), (votes * np.cos(favourite)).sum())

for n in (1, 10, 100, 1000):
    errors = []
    for _ in range(2000):
        truth = rng.uniform(0, 2 * np.pi)
        miss = guess(truth, n) - truth
        errors.append(abs(np.angle(np.exp(1j * miss))))
    print(f"{n:4d} cells: mistaken by {np.degrees(np.mean(errors)):5.1f} degrees on average")
```

<pre class="gl-out" markdown="0"><code>   1 cells: mistaken by  46.7 degrees on average
  10 cells: mistaken by  12.2 degrees on average
 100 cells: mistaken by   3.8 degrees on average
1000 cells: mistaken by   1.2 degrees on average</code></pre>

One cell is off by 47 degrees, half of a right angle. Ten bring it down to 12, a hundred to 4. If there are ten times as many cells, the error becomes about three times smaller. This is the same law by which opinion polls work, see the [law of large numbers](/glossary/law-of-large-numbers/).

## What is good about it

**It is reliable.** Thousands of nerve cells die or fall silent, and we don’t notice it.

**It is precise.** The eye tells apart lines that differ by less than the distance between its light-sensitive cells.

**It can say “I’m not sure”.** If the votes scatter, the brain sees that the answer is doubtful.

## People move a cursor with their thoughts

This is how [brain–computer interfaces](/glossary/brain-computer-interface/) work. About a hundred electrodes pick up a small part of the cells, a program adds up their votes and moves a cursor or a robotic arm.

Something similar happens in language models. The meaning of a word is spread over thousands of numbers, and not one of them alone means anything definite. There is more about it on the page about [embeddings](/glossary/embedding/).
