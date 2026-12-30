---
layout: term
permalink: /glossary/connectome/
term: connectome
title: "Connectome"
aka: "Wiring diagram of the brain"
seo_title: "Connectome, a map of every connection in a brain"
seo_description: "A connectome is a complete map of the connections between nerve cells. A worm with 302 cells, a fly with 139,255, and a grain of human cortex."
answer: "A connectome is a map of all the connections in a nervous system, a sort of wiring diagram. On it one can see which cell is connected with which and by how many contacts. Complete maps have been made for a tiny worm and for a fruit fly. For a human there is a map of a piece the size of a grain, and a rough map of the large bundles between regions."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "What nerve cells are connected by and what flows through these links"
sources:
  - "White, J. G., Southgate, E., Thomson, J. N., & Brenner, S. (1986). [The structure of the nervous system of the nematode Caenorhabditis elegans](https://doi.org/10.1098/rstb.1986.0056). Philosophical Transactions of the Royal Society B, 314(1165), 1–340."
  - "Dorkenwald, S., Matsliah, A., Sterling, A. R., et al. (2024). [Neuronal wiring diagram of an adult brain](https://doi.org/10.1038/s41586-024-07558-y). Nature, 634(8032), 124–138."
  - "Shapson-Coe, A., Januszewski, M., Berger, D. R., et al. (2024). [A petavoxel fragment of human cerebral cortex reconstructed at nanoscale resolution](https://doi.org/10.1126/science.adk4858). Science, 384(6696), eadk4858."
  - "Shiu, P. K., Sterne, G. R., Spiller, N., et al. (2024). [A Drosophila computational brain model reveals sensorimotor processing](https://doi.org/10.1038/s41586-024-07763-9). Nature, 634(8032), 210–219."
near: [neuron, synapse, cerebral-cortex, transformer]
og_image: https://modelsofmind.com/assets/img/glossary/card-connectome.png
og_image_alt: "Connectome, a map of every connection in a brain"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/connectome.liquid %}

## A map of a worm that took fifteen years

In 1986 John White, Sydney Brenner and their colleagues published a work of 340 pages. In it was the whole nervous system of a worm a millimetre long, all of its 302 neurons and about 7,000 contacts. They cut the worm into thousands of thin slices, photographed them and traced every fibre by hand, with coloured pens.

In 2024 a team of hundreds of people finished the map of the brain of a fruit fly. There are 139,255 neurons and 50 million contacts in it. Programs did the tracing, while scientists and volunteers corrected the mistakes. By hand it would have taken thousands of years.

## A grain of human cortex

In the same year a map was published of one cubic millimetre of human cortex, removed during an operation. There were 57,000 cells and 150 million contacts in it. The pictures took up 1.4 petabytes, that is, 1.4 million gigabytes.

How much would the whole brain take?

```python
piece = 1.4                                         # petabytes for one cubic millimetre of the human cortex
brain = 1_200_000                                   # cubic millimetres in a human brain
total = piece * brain
print(f"the whole brain: {total / 1e6:.1f} million petabytes")
print(f"that is {total * 1000 / 20 / 1e6:.0f} million hard drives of 20 terabytes")
print(f"the worm has {302:,} nerve cells, the fly {139_255:,}, a human {86_000_000_000:,}")
print(f"a human has {86e9 / 139_255:,.0f} times more than the fly")
```

<pre class="gl-out" markdown="0"><code>the whole brain: 1.7 million petabytes
that is 84 million hard drives of 20 terabytes
the worm has 302 nerve cells, the fly 139,255, a human 86,000,000,000
a human has 617,572 times more than the fly</code></pre>

So the data for one person would need 84 million large hard drives. For this reason, scientists plan to make a map of a whole mouse brain first.

People speak of a human connectome in another sense too. With the help of MRI one can see the thick bundles of fibres between regions in a living person. It is a map of motorways without streets and houses.

## What one can learn from a map

In the fly’s brain a ring of cells was found that works like a compass. In a program with the same connections activity really does move around the ring when the fly turns. Another group took the map of the entire fly brain, gave all its cells the same simple rule and switched on the ones that taste sugar. After them the cells that put out the proboscis became active, as in a real fly.

## Why this isn’t a copy of a mind

The map of the worm has existed for forty years, yet nobody can fully predict what the worm will do.

A map says who is connected with whom. It hardly says how strong a contact is at this moment, which substances are floating around and how a cell changes with experience. In the same way it isn’t enough to know the architecture of a neural network. Without its weights you can’t say what it will answer.
