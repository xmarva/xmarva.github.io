---
layout: term
permalink: /glossary/ventral-stream/
term: ventral-stream
title: "Ventral stream"
aka: "Ventral visual pathway, the “what” pathway"
seo_title: "Ventral stream, how the brain recognises things"
seo_description: "The ventral stream is the path in the brain along which we recognise what we see. Its stages from edges to faces, and what it shares with neural networks."
answer: "The ventral stream is the path in the brain along which we recognise what is in front of us, a cup, a word or a friend’s face. It begins at the back of the head and goes forward along the lower side of the brain. At its beginning cells answer to simple things, such as a line at a certain angle, and at its end to whole objects and faces, wherever they are. The whole way takes one or two tenths of a second. Another path, the dorsal stream, helps to reach for the object and pick it up."
draw:
  label: "Areas of the ventral stream in order. V1 edges and lines, V2 texture, V4 bends of an outline, IT whole objects and faces."
  cells:
    - { name: "V1", cells: ["+lines at an angle"] }
    - { name: "V2", cells: ["+texture"] }
    - { name: "V4", cells: ["+bends of an outline"] }
    - { name: "IT", cells: ["+objects, faces"] }
  note: "What the cells answer to in the areas of the ventral stream, from the first (V1, at the back of the head) to the last (IT, in the temple). Each next area looks at a larger part of the picture."
lessons:
  - url: /blog/2026/cognitive-science-04-ventral-stream/
    why: "Hubel and Wiesel’s experiment and recordings of monkey cells repeated on a neural network"
sources:
  - "Goodale, M. A., & Milner, A. D. (1992). [Separate visual pathways for perception and action](https://doi.org/10.1016/0166-2236%2892%2990344-8). Trends in Neurosciences, 15(1), 20–25."
  - "Goodale, M. A., Milner, A. D., Jakobson, L. S., & Carey, D. P. (1991). [A neurological dissociation between perceiving objects and grasping them](https://doi.org/10.1038/349154a0). Nature, 349, 154–156."
  - "Yamins, D. L. K., Hong, H., Cadieu, C. F., et al. (2014). [Performance-optimized hierarchical models predict neural responses in higher visual cortex](https://doi.org/10.1073/pnas.1403112111). PNAS, 111(23), 8619–8624."
near: [receptive-field, face-cells, texture-bias, vision-transformer]
og_image: https://modelsofmind.com/assets/img/glossary/card-ventral-stream.png
og_image_alt: "Ventral stream, how the brain recognises things"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## From lines to faces

From the eye the signal comes to the area V1 at the back of the head. Its cells see tiny pieces of the picture and answer to lines and edges. Then there are V2 and V4, where cells answer to textures and to bends of an outline. The last area is called the inferior temporal cortex, or IT. Here there are cells that answer to a hand or a [face](/glossary/face-cells/).

At each step two things happen. Cells look at a larger piece of the picture, and they care less about where exactly the thing is. This is how we recognise a cup on the left and on the right, near and far.

It all goes very fast. If people are shown a photo for a fiftieth of a second, they can say whether there is an animal in it, and recordings of electrical activity show that the brain knows the answer after about 0.15 seconds.

## Why so many stages are needed

Let us check this on a simple task. On a field of 9 × 9 dots there is one of three letters, T, L or X. The program has seen each only once, in the middle. Then the letters are shown in all the other places.

```python
import numpy as np

letters = {"T": ["###", ".#.", ".#."], "L": ["#..", "#..", "###"], "X": ["#.#", ".#.", "#.#"]}
def place(name, row, column):                             # a letter in some place of a field of 9 x 9 dots
    field = np.zeros((9, 9), int)
    field[row:row + 3, column:column + 3] = [[c == "#" for c in line] for line in letters[name]]
    return field

def early(field):                                         # the beginning: which dots are light, and where
    return field.flatten()

def late(field):                                          # the end: is there such a shape anywhere
    found = []
    for name in letters:
        shape = place(name, 0, 0)[:3, :3] * 2 - 1
        found.append(max((field[r:r + 3, c:c + 3] * shape).sum() for r in range(7) for c in range(7)))
    return np.array(found)

for title, look in (("early area", early), ("late area", late)):
    seen = {name: look(place(name, 3, 3)) for name in letters}            # each letter was seen once, in the middle
    right = [min(seen, key=lambda s: np.abs(look(place(name, r, c)) - seen[s]).sum()) == name
             for name in letters for r in range(7) for c in range(7) if (r, c) != (3, 3)]
    print(f"{title:12} recognised in other places {np.mean(right):4.0%}")
```

<pre class="gl-out" markdown="0"><code>early area   recognised in other places  33%
late area    recognised in other places 100%</code></pre>

The early area (*early area*) remembers which dots were light. When the letter is moved, the dots are different, and only 33% are recognised, as many as by guessing one letter of three. The late area (*late area*) asks another question, whether there is such a shape anywhere on the field. It recognises all the letters, but it can’t say where they are.

In the brain there are many steps between these two, and the change is gradual.

## The second stream

In 1982 Leslie Ungerleider and Mortimer Mishkin described two visual paths. The ventral one, along the bottom, works out *what* it is, and the dorsal one, along the top, *where* it is.

In 1991 Melvyn Goodale and David Milner studied a patient known as D. F., whose ventral stream had been damaged by carbon monoxide poisoning. She couldn’t say at what angle a slot like that of a letterbox was turned. But when she was asked to put a card into it, her hand turned the card correctly. So the dorsal stream guides movements, and this can happen when a person can’t describe what they see.

## The likeness to neural networks

Convolutional networks, which recognise photos, are built in a similar way, from layer to layer with a larger field of view. In 2014 Daniel Yamins, James DiCarlo and colleagues showed that the likeness isn’t only on the outside. The better a network recognised objects, the better its last layers predicted the responses of cells in a monkey’s IT. Nobody had taught the networks to resemble a brain.

Later this link broke. The newest networks recognise photos better than their predecessors, but they no longer predict the cells better. Many networks also rely more on [texture](/glossary/texture-bias/), while people rely on shape.
