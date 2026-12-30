---
layout: term
permalink: /glossary/binding-problem/
term: binding-problem
title: "Binding problem"
aka: "Feature binding, illusory conjunctions"
seo_title: "Binding problem, how the brain joins colour and shape"
seo_description: "The binding problem asks how the brain knows that red belongs to the square and green to the circle. An experiment with letters, theories and a Python example."
answer: "The binding problem is the question of how the brain puts the features of a thing back together. Colour, shape and movement are handled by different cells in different places, and yet we see a red square and a green circle, each with its own colour. Sometimes the brain does make a mistake, and a person who has seen something for a moment is sure that it was the circle that was red. How exactly the features are joined isn’t fully known."
draw:
  label: "Answers after a flash of 0.15 seconds. Right colour 51 percent, the colour of another letter 26, a colour that wasn’t there 23."
  rows:
    - { name: "right colour", width: 51, text: "51%" }
    - { name: "of another letter", width: 26, text: "26%" }
    - { name: "wasn’t shown", width: 23, text: "23%", rest: true }
  note: "Three coloured letters were shown for 0.15 seconds, and people were asked what colour one of them was. In 26% of the answers they gave it the colour of a letter next to it."
lessons:
  - url: /blog/2026/cognitive-science-05-attention-binding/
    why: "The experiment with coloured letters, with people and with a model that sees"
sources:
  - "Treisman, A. (1996). [The binding problem](https://doi.org/10.1016/S0959-4388%2896%2980070-5). Current Opinion in Neurobiology, 6(2), 171–178."
  - "Treisman, A., & Schmidt, H. (1982). [Illusory conjunctions in the perception of objects](https://doi.org/10.1016/0010-0285%2882%2990006-8). Cognitive Psychology, 14(1), 107–141."
near: [visual-search, working-memory, ventral-stream, vision-language-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-binding-problem.png
og_image_alt: "Binding problem, how the brain joins colour and shape"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What the difficulty is

Imagine a brain that has a cell for red, a cell for green, a cell for vertical lines and a cell for horizontal ones. On the screen there are two bars. Let us see which cells become active.

```python
first = [("red", "vertical"), ("green", "horizontal")]           # two bars on the screen
second = [("green", "vertical"), ("red", "horizontal")]          # the same colours, but the other way round

def cells(scene):                                                # which cells are active
    return sorted({feature for bar in scene for feature in bar})

print("first scene ", cells(first))
print("second scene", cells(second))
print("can they be told apart by single features?", cells(first) != cells(second))
print("and by pairs?                             ", set(first) != set(second))
print("cells for all pairs of 10 colours, 10 shapes and 100 places:", 10 * 10 * 100)
```

<pre class="gl-out" markdown="0"><code>first scene  ['green', 'horizontal', 'red', 'vertical']
second scene ['green', 'horizontal', 'red', 'vertical']
can they be told apart by single features? False
and by pairs?                              True
cells for all pairs of 10 colours, 10 shapes and 100 places: 10000</code></pre>

In the first scene the vertical bar is red and the horizontal one green. In the second it is the other way round. The active cells are the same, so such a brain can’t tell the scenes apart (*can they be told apart by single features?* gives *False*).

One could keep a separate cell for each pair, “red and vertical”, “green and vertical”. Then the scenes differ (*and by pairs?* gives *True*). But if the place counts too, for 10 colours, 10 shapes and 100 places one needs 10,000 cells, and in life there are far more colours, shapes and places. Every new thing would have to have its own cell ready beforehand.

## An experiment with letters

In 1982 Anne Treisman and Hilary Schmidt showed people coloured letters for a fraction of a second, and in addition asked them to remember two digits at the edges. Attention was busy with the digits. Then people were asked what letters they had seen, and they often reported a letter in the colour of its neighbour. These errors are called illusory conjunctions.

The experiment has been repeated on two hundred people. In half of the answers the colour was right. In 26% people gave the letter the colour of another one on the screen, and in 23% a colour that wasn’t there at all. If they had simply been guessing, the colour of a neighbour would come up two and a half times less often than an absent one, because of the eight colours two belonged to the neighbours and five weren’t on the screen.

## How it may be solved

**With the help of attention.** Treisman supposed that the features are noticed all at once, and to join them attention must stop at each place in turn. This explains why finding a red square among red circles and green squares takes longer than finding it among green ones only. More about this on the page about [visual search](/glossary/visual-search/).

**With the help of time.** Perhaps the cells that respond to one thing fire at the same moment, and the cells for another thing at a different one. This idea was developed by Christoph von der Malsburg and Wolf Singer. There is evidence for it and against it.

**With the help of place.** In many areas of the brain cells know both the feature and the place where it was seen. Then red here and a vertical line here belong together simply because they are in one spot.

## What about neural networks

Models that work with pictures have the same trouble. If you ask one to draw a red cube on a blue ball, the colours sometimes change places. A model that describes photos may be mistaken about who wears the green coat when there are many people. The more objects there are in a picture and the closer they stand, the more such errors, so in important cases it is better to ask about each thing separately or to cut the picture into parts.
