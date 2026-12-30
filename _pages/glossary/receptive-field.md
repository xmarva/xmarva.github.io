---
layout: term
permalink: /glossary/receptive-field/
term: receptive-field
title: "Receptive field"
aka: "Field of view of a neuron"
seo_title: "Receptive field, the part of a picture one cell sees"
seo_description: "A receptive field is the part of a picture that one nerve cell or one unit of a neural network responds to. How it was found in cats, how to calculate it, code."
answer: "A receptive field is the part of the picture to which one nerve cell responds. A cell in the eye or in the brain sees only a small patch of the view in front of us, and light outside this patch hardly affects it. Units of neural networks that work with pictures have such patches too. The further a cell or a unit is from the beginning of the path, the larger its patch and the more complicated the things it responds to."
draw:
  label: "Width of the patch seen by a unit at different depths of the network ResNet-50. 7 dots after the first layer, 35, 91, 267 and 427 dots after the four stages."
  rows:
    - { name: "first layer", width: 2, text: "7", rest: true }
    - { name: "stage 1", width: 8, text: "35", rest: true }
    - { name: "stage 2", width: 21, text: "91" }
    - { name: "stage 3", width: 63, text: "267" }
    - { name: "stage 4", width: 100, text: "427" }
  note: "How many dots wide the patch seen by one unit is in ResNet-50, a network for recognising photos whose layers are grouped into four stages. The photo itself is 224 dots wide, so the last units can take in all of it."
lessons:
  - url: /blog/2026/cognitive-science-04-ventral-stream/
    why: "Receptive fields of a trained network, measured as they were measured in animals"
sources:
  - "Hubel, D. H., & Wiesel, T. N. (1959). [Receptive fields of single neurones in the cat’s striate cortex](https://doi.org/10.1113/jphysiol.1959.sp006308). The Journal of Physiology, 148(3), 574–591."
  - "Hubel, D. H., & Wiesel, T. N. (1962). [Receptive fields, binocular interaction and functional architecture in the cat’s visual cortex](https://doi.org/10.1113/jphysiol.1962.sp006837). The Journal of Physiology, 160(1), 106–154."
near: [ventral-stream, face-cells, vision-transformer, hebbian-learning]
og_image: https://modelsofmind.com/assets/img/glossary/card-receptive-field.png
og_image_alt: "Receptive field, the part of a picture one cell sees"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## A spot of light and a cell

In the retina at the back of the eye there are cells that respond most strongly to small spots. Light in the middle of the patch excites them, and light around the middle calms them down. Stephen Kuffler described this in cats in 1953.

Let us make such a cell and show it spots of light of different sizes.

```python
import numpy as np

y, x = np.mgrid[-12:13, -12:13]                             # a piece of the picture that the eye sees
distance = np.sqrt(x ** 2 + y ** 2)
bell = lambda width: np.exp(-distance ** 2 / (2 * width ** 2)) / (2 * np.pi * width ** 2)
field = bell(2.0) - 0.9 * bell(4.5)                         # light in the middle excites the cell, light around calms it

print("radius of the spot of light   answer of the cell")
for radius in (0, 1, 2, 3, 4, 6, 8, 12):
    answer = max(0, (field * (distance <= radius)).sum())
    print(f"{radius:18}   {answer:18.2f}   {'#' * round(40 * answer)}")
```

<pre class="gl-out" markdown="0"><code>radius of the spot of light   answer of the cell
                 0                 0.03   #
                 1                 0.15   ######
                 2                 0.31   #############
                 3                 0.50   ####################
                 4                 0.57   #######################
                 6                 0.46   ##################
                 8                 0.29   ############
                12                 0.13   #####</code></pre>

While the spot grows to a radius of 4, the answer gets stronger, up to 0.57. Then the light falls on the edge that calms the cell, and the answer gets weaker. When everything around is lit evenly, almost nothing is left of it, 0.13.

This is useful. An evenly lit wall tells little, and the brain hears about it only weakly. The main news comes from the places where light changes to dark, the borders of things.

## Hubel and Wiesel’s experiment

In the late 1950s David Hubel and Torsten Wiesel showed pictures to cats and recorded cells in the visual cortex, the area of the brain that receives the signal from the eyes. Round spots had almost no effect on the cells. An answer came by accident, when the edge of a glass slide threw a line-shaped shadow on the screen.

It turned out that these cells want a line at a certain angle and at a certain place. One prefers vertical lines, another slanted ones. Next to them are cells for which the angle matters and the exact place no longer does. For this work they were given a Nobel Prize in 1981.

## The receptive field in a neural network

In a convolutional network every unit looks at a small window of the layer before it, for example 3 by 3. After two such layers a unit sees a window of 5 by 5, after three 7 by 7.

To make the window grow faster, the picture is made smaller between the layers. If a layer takes every second dot, each step of the next layer covers two dots of the original. This is why in ResNet-50 the field grows from 7 dots to 427.

$$R' = R + (k - 1) \cdot j$$

Here $$R$$ is the width of the field before the layer, $$k$$ is the width of its window, $$j$$ is the distance, in dots of the picture, between neighbouring units of the previous layer, and $$R'$$ is the width after the layer.

## Two things to remember

**The real field is smaller than the calculated one.** The dots in the middle reach the unit by many paths and those at the edge by few, so the edge has little influence. In practice a unit depends mostly on the central part.

**A transformer has no such limit.** In a [vision transformer](/glossary/vision-transformer/) each piece of the picture can look at any other already in the first layer. That is one reason why it needs more examples, since nobody has told it that neighbouring dots are usually related.
