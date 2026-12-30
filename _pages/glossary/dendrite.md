---
layout: term
permalink: /glossary/dendrite/
term: dendrite
title: "Dendrite"
aka: "Dendrites, dendritic tree"
seo_title: "Dendrite, the branch of a neuron that also computes"
seo_description: "Dendrites are the branches on which a neuron receives signals. In 2020 human ones were found to solve XOR, which a single artificial neuron can’t do."
answer: "A dendrite is a branch of a nerve cell on which it receives signals from other cells. One neuron has many of them, and together they look like the crown of a tree. For a long time they were thought to be simple wires that lead to the body of the cell. Now it is known that the branches do calculations of their own. So one living neuron can do what takes a small network in AI."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "How the branches of one neuron make it stronger than an artificial one"
sources:
  - "Gidon, A., Zolnik, T. A., Fidzinski, P., et al. (2020). [Dendritic action potentials and computation in human layer 2/3 cortical neurons](https://doi.org/10.1126/science.aax6239). Science, 367(6473), 83–87."
  - "Poirazi, P., Brannon, T., & Mel, B. W. (2003). [Pyramidal neuron as two-layer neural network](https://doi.org/10.1016/S0896-6273(03)00149-1). Neuron, 37(6), 989–999."
  - "Xu, T., Yu, X., Perlik, A. J., et al. (2009). [Rapid formation and selective stabilization of synapses for enduring motor memories](https://doi.org/10.1038/nature08389). Nature, 462(7275), 915–919."
near: [neuron, synapse, action-potential, sparse-coding]
og_image: https://modelsofmind.com/assets/img/glossary/card-dendrite.png
og_image_alt: "Dendrite, the branch of a neuron that also computes"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/dendrite.liquid %}

## More than a wire

An artificial neuron adds up all of its inputs and compares the sum with a threshold. This copies a cell whose branches only pass signals on.

But there are gates in the membrane of a dendrite too, as in an [axon](/glossary/action-potential/). If several neighbouring contacts are active at once, the gates open, and the branch adds a strong signal of its own. The same contacts scattered over different branches don’t give this effect.

So the cell first decides on every branch and only then in its body. In 2003 Panayiota Poirazi and her colleagues showed on a detailed model that a pyramidal cell behaves like a small network with two layers.

## One or the other, but not both

There is an old problem on which the simplest artificial neuron fails. It has to respond to one signal or to the other, but stay silent when both arrive. It is called XOR.

In 2020 Albert Gidon, Matthew Larkum and their colleagues studied pieces of human cortex that had been removed during operations. In the dendrites they found signals of a kind that hadn’t been described before. They were strongest when the push was just above the threshold, and became weaker when it grew.

Let us compare two cells. For the first one we go through 15,625 combinations of weights and thresholds.

```python
from itertools import product

inputs = [(0, 0), (0, 1), (1, 0), (1, 1)]
wanted = [0, 1, 1, 0]                               # one signal or the other, but not both

def right(cell):
    return sum(cell(a, b) == w for (a, b), w in zip(inputs, wanted))

grid = [i / 4 for i in range(-12, 13)]              # weights and thresholds from -3 to 3
simple = max(right(lambda a, b: int(w1 * a + w2 * b > t)) for w1, w2, t in product(grid, repeat=3))
print("a cell that only adds up:   ", simple, "of 4")

def branch(total):                                  # strongest at 1, weaker when the push is stronger
    return max(0, 1 - abs(total - 1))
print("a cell with a human dendrite:", right(lambda a, b: int(branch(a + b) > 0.5)), "of 4")
```

<pre class="gl-out" markdown="0"><code>a cell that only adds up:    3 of 4
a cell with a human dendrite: 4 of 4</code></pre>

The cell that only adds up gets at best three cases of four right. If one signal is enough for an answer, then two are certainly enough. The one with the human dendrite solves all four, because its branch falls silent when the push is too strong.

In 1969 this very problem was one of the reasons why people lost interest in neural networks for a time. The answer at that time was to add a second layer. It turned out that in nature one branch may be enough.

## Spines and memory

Dendrites are covered with tiny outgrowths, spines. As a rule there is one [synapse](/glossary/synapse/) on each. When a contact gets stronger, its spine grows. In mice that are learning a new movement, new spines appear within hours, and some of them stay for months.

## Why artificial networks do without them

A sum is easy to calculate, and it is easy to make very many simple neurons. A network with several layers can do everything that a branch can. But it pays with the number of calculations, and this is one of the reasons why researchers look at dendrites again. The brain needs only about 20 watts for all its work.
