---
layout: term
permalink: /glossary/grid-cells/
term: grid-cells
title: "Grid cells"
aka: "Grid cell, entorhinal cortex, brain navigation"
seo_title: "Grid cells, the coordinates the brain draws in space"
seo_description: "Grid cells are nerve cells that become active at evenly spaced points of a room. How they help an animal know where it is, who found them, and an example."
answer: "Grid cells are nerve cells that help an animal understand where it is. Each of them becomes active when the animal passes certain points of a room. If all these points are marked on a plan, they form an even pattern of triangles over the whole floor. Different cells have patterns with different steps, and together they point to one place, like the digits of an address. They were found in rats in 2005, and in 2014 the discovery was given a Nobel Prize."
draw:
  label: "Which places suit an animal after the answer of each group of cells. After one group 20 places of 60, after two groups 5, after three groups 1."
  rows:
    - { name: "no answer", width: 100, text: "60", rest: true }
    - { name: "step 3", width: 33, text: "20", rest: true }
    - { name: "and step 4", width: 8, text: "5", rest: true }
    - { name: "and step 5", width: 2, text: "1" }
  note: "How many of 60 places in a corridor are still possible after the answer of each group of grid cells. Each group repeats its answer every 3, 4 or 5 places, and all three together leave only one."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "Whether such cells appear by themselves in neural networks"
sources:
  - "Hafting, T., Fyhn, M., Molden, S., Moser, M.-B., & Moser, E. I. (2005). [Microstructure of a spatial map in the entorhinal cortex](https://doi.org/10.1038/nature03721). Nature, 436, 801–806."
  - "Doeller, C. F., Barry, C., & Burgess, N. (2010). [Evidence for grid cells in a human memory network](https://doi.org/10.1038/nature08704). Nature, 463, 657–661."
  - "Banino, A., Barry, C., Uria, B., et al. (2018). [Vector-based navigation using grid-like representations in artificial agents](https://doi.org/10.1038/s41586-018-0102-6). Nature, 557, 429–433."
near: [ventral-stream, fmri, reward-prediction-error, receptive-field]
og_image: https://modelsofmind.com/assets/img/glossary/card-grid-cells.png
og_image_alt: "Grid cells, the coordinates the brain draws in space"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How they were found

A rat runs around a box and collects crumbs, and a thin wire in its brain records one nerve cell. On the plan of the box one marks the places where the cell was active.

In 1971 John O’Keefe and Jonathan Dostrovsky found cells that are active in one place only, say, in the left corner by the wall. They were called place cells, and they lie in the hippocampus, a part of the brain needed for memory.

In 2005 Torkel Hafting, May-Britt and Edvard Moser and colleagues looked at the area next to it, the entorhinal cortex. Each cell there was active at many points of the box, and these points lay in regular triangles, as if the floor were covered with a net. The net doesn’t exist in the room, the brain itself lays it over space.

## What the pattern looks like

Such a pattern can be obtained by adding three waves that go across the room at an angle of 60 degrees to one another. Below is a room from above. The sign *@* shows where the cell is most active.

```python
import numpy as np

y, x = np.mgrid[0:11, 0:40]                               # a room, seen from above
x = x / 2                                                 # letters are twice as high as they are wide
waves = sum(np.cos(2 * np.pi / 6 * (x * np.cos(a) + y * np.sin(a))) for a in np.radians([0, 60, 120]))
for row in waves:
    print("".join("@" if v > 1.8 else "o" if v > 0.9 else "." for v in row))

print("\nplace   groups with steps 3, 4, 5")
for place in (7, 19, 31, 43):
    print(f"{place:5}   {place % 3}  {place % 4}  {place % 5}")
codes = {(p % 3, p % 4, p % 5) for p in range(60)}
print("different codes for 60 places:", len(codes))
```

<pre class="gl-out" markdown="0"><code>@@@o.................o@@@@@o............
@@o...................o@@@o.............
..........ooooo...................ooooo.
.........o@@@@@o.................o@@@@@o
.........o@@@@@o.................o@@@@@o
...........ooo.....................ooo..
@@oo.................oo@@@oo............
@@@o.................o@@@@@o............
@@o...................o@@@o.............
..........ooooo...................ooooo.
.........o@@@@@o.................o@@@@@o

place   groups with steps 3, 4, 5
    7   1  3  2
   19   1  3  4
   31   1  3  1
   43   1  3  3
different codes for 60 places: 60</code></pre>

The upper part of the output is one cell. Neighbouring spots are at equal distances from each other and form triangles (a printed character is twice as high as it is wide).

One cell can’t say where the animal is, because it is active in all the spots alike. But cells come in groups with different steps, that is, different distances between neighbouring spots, and together they can say it. This is shown by the lower part, where the room is replaced by a corridor of 60 places. One group repeats every 3 places, another every 4, the third every 5. For place 7 the answers are 1, 3 and 2, the remainders when 7 is divided by 3, 4 and 5. For each of the 60 places the three answers are different, though in all there are only 3 + 4 + 5 = 12 kinds of cells.

A clock works in a similar way. The hour hand, the minute hand and the second hand each go round and repeat, and together they name one moment in twelve hours.

## What the brain needs them for

It is thought that grid cells help to work out the path without looking around. If you walk through a dark room, you still know roughly where you are, because the brain adds up the steps and turns. Small errors add up on the way, and the brain corrects them when you see something familiar.

In people such cells were first noticed indirectly, by [fMRI](/glossary/fmri/) in 2010, and later they were recorded directly in patients who had electrodes implanted before an operation on the brain.

The entorhinal cortex is one of the first places to suffer in Alzheimer’s disease. Perhaps this is why people with this disease begin to lose their way early on.

## Grids in neural networks

In 2018 a team from DeepMind trained a neural network to keep track of its position by its own movements, and units with a pattern like a grid appeared in it. This looked like an answer to the question of why the brain has them. But in 2022 Rylan Schaeffer and colleagues trained more than 11 thousand such networks, and a grid appeared in fewer than one in ten, and only with a certain setting chosen by people. So the task alone isn’t enough to explain the grid.
