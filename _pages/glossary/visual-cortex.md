---
layout: term
permalink: /glossary/visual-cortex/
term: visual-cortex
title: "Visual cortex"
aka: "V1, primary visual cortex"
seo_title: "Visual cortex, where the brain assembles a picture"
seo_description: "The visual cortex breaks an image into edges and builds it again. The discovery of Hubel and Wiesel, why we see sharply only in the centre, and a map in Python."
answer: "The visual cortex is the area at the back of the head that receives signals from the eyes. Its first part, V1, finds small edges and stripes in the picture. The areas after it assemble shapes, colours, movement and whole objects. Almost half of its space is given to the centre of the gaze, a small part of what we see."
lessons:
  - url: /blog/2026/cognitive-science-04-ventral-stream/
    why: "Which areas an image goes through until the brain recognises an object"
sources:
  - "HUBEL, D. H., & WIESEL, T. N. (1959). [Receptive fields of single neurones in the cat's striate cortex](https://doi.org/10.1113/jphysiol.1959.sp006308). Journal of Physiology, 148, 574–591."
  - "HUBEL, D. H., & WIESEL, T. N. (1962). [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex](https://doi.org/10.1113/jphysiol.1962.sp006837). Journal of Physiology, 160, 106–154."
  - "Horton, J. C., & Hoyt, W. F. (1991). [The representation of the visual field in human striate cortex. A revision of the classic Holmes map](https://doi.org/10.1001/archopht.1991.01080060080030). Archives of Ophthalmology, 109(6), 816–824."
  - "Zihl, J., von Cramon, D., & Mai, N. (1983). [Selective disturbance of movement vision after bilateral brain damage](https://doi.org/10.1093/brain/106.2.313). Brain, 106 (Pt 2), 313–340."
near: [receptive-field, ventral-stream, convolution, blindsight]
og_image: https://modelsofmind.com/assets/img/glossary/card-visual-cortex.png
og_image_alt: "Visual cortex, where the brain assembles a picture"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/visual-cortex.liquid %}

## The edge of a glass slide

In 1958 David Hubel and Torsten Wiesel were showing dots to a cat and listening to one cell of its visual cortex through a loudspeaker. The cell was silent for hours. All of a sudden, while they were changing a glass slide, it crackled like a machine gun. The dot had nothing to do with it. The cell had responded to the shadow of the edge of the glass, a thin line moving across the screen.

It turned out that each cell of V1 responds to a line of a certain slope in a certain place. One likes vertical lines, its neighbour slightly tilted ones. In 1981 the two scientists received a Nobel Prize for this work.

## A map in which the centre is enormous

Neighbouring points of what you see go to neighbouring points of V1. So there is a map of the field of view in the cortex. But it is heavily stretched. In 1991 Jonathan Horton and William Hoyt derived a formula for it from the injuries of patients.

```python
from math import log

def cortex(edge):
    """The area for the field of view from the centre to the edge, in degrees, by the formula of Horton and Hoyt."""
    return log((edge + 0.75) / 0.75) + 0.75 / (edge + 0.75) - 1

whole = cortex(90)
start = 0
for edge, what in ((2.5, "a word under the gaze"), (10, "a page around it"), (30, "a desk"), (90, "everything else")):
    print(f"{start:4.1f}–{edge:4.1f} degrees  {what:22s} {(cortex(edge) - cortex(start)) / whole:4.0%} of the cortex, {(edge**2 - start**2) / 90**2:6.2%} of the view")
    start = edge
```

<pre class="gl-out gl-told" markdown="0"><code> 0.0– 2.5 degrees  a word under the gaze   18% of the cortex,  0.08% of the view
 2.5–10.0 degrees  a page around it        27% of the cortex,  1.16% of the view
10.0–30.0 degrees  a desk                  26% of the cortex,  9.88% of the view
30.0–90.0 degrees  everything else         28% of the cortex, 88.89% of the view</code></pre>

A word under your gaze takes up less than a thousandth of the view, yet 18% of V1 works on it. The formula treats the field of view as a circle, so these are rough shares.

It is easy to check. Look at this word and try, without moving your eyes, to read the word that comes ten words later. It won’t work. We don’t notice it, because the eyes jump to a new place about three times a second.

## Areas after areas

From V1 the signal goes on to dozens of other areas. One path leads to the temples, and there the brain recognises faces and things. It has a page of its own, the [ventral stream](/glossary/ventral-stream/). The other leads upwards and helps to see where things are and to reach for them.

What happens when one link is lost was shown by a patient described in 1983. After a stroke she saw colours and faces well but didn’t see movement. When she poured tea, the liquid seemed frozen to her, and she couldn’t stop in time. A car that had been far away was suddenly close.

## What it has in common with a neural network

A [convolutional network](/glossary/convolution/) that was taught to recognise photographs develops almost the same thing by itself. Its first layer fills with detectors of edges with different slopes. Later layers find textures, parts and whole objects.

The resemblance isn’t complete. An ordinary network sees the whole picture equally sharply and passes the signal forwards only. The visual cortex receives as many signals from the areas above it as from below. They tell it what to expect.
