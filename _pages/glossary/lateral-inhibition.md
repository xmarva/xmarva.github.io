---
layout: term
permalink: /glossary/lateral-inhibition/
term: lateral-inhibition
title: "Lateral inhibition"
aka: "Surround inhibition"
seo_title: "Lateral inhibition, how the eye makes edges sharper"
seo_description: "In lateral inhibition an active cell holds back its neighbours, so the eye sees edges more sharply than they are. Mach bands and a horseshoe crab."
answer: "Lateral inhibition is a way of connecting nerve cells in which each active cell holds back its neighbours. Because of this the difference between neighbours becomes larger. The eye uses it to pick out the edges of things, the skin to tell where exactly it was touched. It also creates optical illusions, for example light and dark stripes along the border between two shades of grey."
lessons:
  - url: /blog/2026/cognitive-science-04-ventral-stream/
    why: "How the first steps of vision pick out edges"
sources:
  - "Hartline, H. K., Wagner, H. G., & Ratliff, F. (1956). [Inhibition in the eye of Limulus](https://doi.org/10.1085/jgp.39.5.651). Journal of General Physiology, 39(5), 651–673."
  - "Hartline, H. K., & Ratliff, F. (1957). [Inhibitory interaction of receptor units in the eye of Limulus](https://doi.org/10.1085/jgp.40.3.357). Journal of General Physiology, 40(3), 357–376."
  - "Kingdom, F. A. (2014). [Mach bands explained by response normalization](https://doi.org/10.3389/fnhum.2014.00843). Frontiers in Human Neuroscience, 8, 843."
near: [receptive-field, convolution, visual-cortex, softmax]
og_image: https://modelsofmind.com/assets/img/glossary/card-lateral-inhibition.png
og_image_alt: "Lateral inhibition, how the eye makes edges sharper"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/lateral-inhibition.liquid %}

## Stripes that aren’t there

In 1865 the physicist Ernst Mach noticed something strange. If several evenly painted grey bands are placed side by side, each of them seems to be lighter near its darker neighbour and darker near its lighter one. Look at the picture above. If you cover the neighbours with two sheets of paper, the band becomes even.

Mach guessed that the cells of the eye act on one another. He couldn’t check it, because there was no way yet to record from a single cell.

## A horseshoe crab with big eyes

Ninety years later Haldan Keffer Hartline worked with the horseshoe crab, a sea animal with large and simple eyes. He recorded the pulses from a single fibre while light fell on one cell. When he lit the neighbouring cell as well, the pulses of the first became less frequent. The closer the neighbour and the brighter the light, the stronger the effect was. In 1967 Hartline received the Nobel Prize.

The rule is so simple that it can be written in one line. From its own light each cell subtracts 20% of what each of its two neighbours gets.

```python
light = [2] * 5 + [6] * 5                           # a dark half and a bright half

def seen(light, brake=0.2):
    """Every cell passes on its light minus a part of what its two neighbours get."""
    padded = [light[0]] + light + [light[-1]]
    return [round(padded[i] - brake * (padded[i - 1] + padded[i + 1]), 1) for i in range(1, len(light) + 1)]

print("light", light)
print("cells", seen(light))
```

<pre class="gl-out" markdown="0"><code>light [2, 2, 2, 2, 2, 6, 6, 6, 6, 6]
cells [1.2, 1.2, 1.2, 1.2, 0.4, 4.4, 3.6, 3.6, 3.6, 3.6]</code></pre>

In the middle of the dark half all the answers are the same, 1.2, and in the bright one they are 3.6. But next to the border the dark side drops to 0.4, and the bright one jumps to 4.4. These are the Mach bands.

The eye is only the first step, though. The cells of the brain take part in this illusion too, and its exact cause is still debated.

## What it is for

There is nothing to report about an even wall. The edge of a table, a step or a letter is far more important. The optic nerve has only about a million fibres for more than a hundred million light-sensitive cells, so it is wise to report differences.

The same trick works in the skin. If you press it with a pencil, a whole area bends, but we feel a point, since the strongest signal suppressed its neighbours.

## In neural networks

The answer of a cell in the eye is a small window in which the centre has a plus and the surroundings a minus. When engineers wanted to find edges in photographs, they came to the same window. In networks for pictures it is one of the filters of a [convolution](/glossary/convolution/), and trained networks find such filters by themselves.

There is a softer version of the same competition. [Softmax](/glossary/softmax/) turns numbers into shares that add up to one, so if one grows, the others get less.
