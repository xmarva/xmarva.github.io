---
layout: term
permalink: /glossary/place-cells/
term: place-cells
title: "Place cells"
aka: "Cognitive map of the hippocampus"
seo_title: "Place cells, how the brain knows where you are"
seo_description: "Place cells of the hippocampus answer only in a certain spot of a room. How they were found, how a program finds a rat by them, and why the map changes."
answer: "Place cells are nerve cells of the hippocampus, each of which is active only when an animal is in a certain spot. Together they make up a map of the surroundings. From their signals one can tell where the animal is without seeing it. In another room the same cells make up a different map."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "How an animal finds its way and what programs learn from it"
sources:
  - "O'Keefe, J., & Dostrovsky, J. (1971). [The hippocampus as a spatial map. Preliminary evidence from unit activity in the freely-moving rat](https://doi.org/10.1016/0006-8993(71)90358-1). Brain Research, 34(1), 171–175."
  - "Wilson, M. A., & McNaughton, B. L. (1993). [Dynamics of the hippocampal ensemble code for space](https://doi.org/10.1126/science.8351520). Science, 261(5124), 1055–1058."
  - "Ekstrom, A. D., Kahana, M. J., Caplan, J. B., et al. (2003). [Cellular networks underlying human spatial navigation](https://doi.org/10.1038/nature01964). Nature, 425(6954), 184–188."
near: [grid-cells, hippocampus, population-coding, memory-consolidation]
og_image: https://modelsofmind.com/assets/img/glossary/card-place-cells.png
og_image_alt: "Place cells, how the brain knows where you are"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/place-cells.liquid %}

## A cell that likes one corner

In 1971 John O’Keefe and Jonathan Dostrovsky were recording single cells in the [hippocampus](/glossary/hippocampus/) of a freely walking rat. One cell was silent in the whole room and answered only in a certain corner. Its neighbour answered by the wall. It didn’t matter much what the rat was doing there or, often, where it was looking.

O’Keefe understood that this was a map. In 2014 he received a Nobel Prize for it, together with May-Britt and Edvard Moser, who had found [grid cells](/glossary/grid-cells/).

## Reading a position from the signals

If each cell stands for its own place, then we can work backwards. Here there are 80 cells, whose places are scattered over a room. We look at the signals of half a second and take the average of the places. The more signals a cell gives, the more its place counts.

```python
import numpy as np

rng = np.random.default_rng(1)
places = rng.uniform(0, 100, size=(80, 2))              # 80 cells, each one has its place in a room of 100 by 100 cm

def activity(rat):
    """How many signals each cell gives in half a second: many near its place, almost none far away."""
    distance = np.linalg.norm(places - rat, axis=1)
    return rng.poisson(8 * np.exp(-(distance / 15) ** 2 / 2))

misses = []
for name, rat in (("by the door", (10, 20)), ("in the middle", (50, 55)), ("by the food", (85, 70))):
    a = activity(np.array(rat))
    guess = a @ places / a.sum()                        # the average of the places, busy cells count for more
    print(f"{name:14s} the rat is at {rat}, the cells say ({guess[0]:.0f}, {guess[1]:.0f}), {np.count_nonzero(a)} of 80 active")
```

<pre class="gl-out gl-told" markdown="0"><code>by the door    the rat is at (10, 20), the cells say (22, 24), 17 of 80 active
in the middle  the rat is at (50, 55), the cells say (50, 54), 28 of 80 active
by the food    the rat is at (85, 70), the cells say (83, 69), 20 of 80 active</code></pre>

In the middle of the room and by the food the error is a centimetre or two. By the door it is about twelve. Beyond the wall there are no places, so the average is pulled towards the middle of the room. In 1993 Matthew Wilson and Bruce McNaughton did this with real recordings of 73 to 148 cells and could follow a rat’s path.

## A new room, a new map

When a rat gets into another room, the map changes. A cell that liked the corner now answers in the centre or is silent altogether. The new map becomes steady within minutes. When the rat returns to the first room, the old one is back.

So the cells don’t belong to certain places for ever. They are more like letters from which different words can be put together. Maybe this is why the same part of the brain is needed for [memory of events](/glossary/episodic-memory/).

## People have them too

Some people with severe epilepsy have thin electrodes put into the brain before an operation. In 2003 such patients played a game in which they drove a taxi around a virtual town. In their hippocampus cells were found that answered in certain places of the town.

Similar cells appear in programs too. A network that is trained to predict where it will be after its next step often develops units that respond to places. Nobody asks it to do so. It seems that a map is simply a convenient way to solve this task.
