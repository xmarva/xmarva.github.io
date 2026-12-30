---
layout: term
permalink: /glossary/inverted-spectrum/
term: inverted-spectrum
title: "Inverted spectrum"
aka: "Inverted qualia, Locke’s inverted spectrum"
seo_title: "Inverted spectrum, is my red the same as yours"
seo_description: "What if my red looks to me the way green looks to you? Why nobody would notice, what this proves about the mind, and a small Python model of two people."
answer: "The inverted spectrum is a thought experiment about whether two people can see colours differently and never find out. Suppose red looks to me the way green looks to you. I still learned to call a tomato red, I stop at red lights and like the same pictures as you do. It seems that nothing in my behaviour would give away the difference. The idea was described by John Locke in 1690, and it is used to argue that experience can’t be reduced to behaviour."
draw:
  label: "Two people see red light. In Ann it switches on cell 1, in Bob cell 2, and both say red."
  cells:
    - { name: "Ann", cells: ["+red light → cell 1 → “red”"] }
    - { name: "Bob", cells: ["-red light → cell 2 → “red”"] }
  note: "Two made-up people from the program below. Inside, one and the same red light switches on different cells, but both say the same word."
lessons:
  - url: /blog/2026/theories-of-consciousness/
    why: "Which theories of the mind this experiment threatens and how scientists answer"
sources:
  - "Byrne, A. (2025). [Inverted qualia](https://plato.stanford.edu/entries/qualia-inverted/). Stanford Encyclopedia of Philosophy."
near: [qualia, functionalism, symbol-grounding, china-brain]
og_image: https://modelsofmind.com/assets/img/glossary/card-inverted-spectrum.png
og_image_alt: "Inverted spectrum, is my red the same as yours"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Why nobody would notice

You learned the word “red” when someone showed you a tomato, a fire engine and a strawberry. I was shown the same things. If my inner colours had been swapped from birth, I would still have linked the word “red” with tomatoes. We would agree about everything.

Here is a tiny model of two such people. Each has four cells inside, and light of each colour switches on one of them. In Bob the wires for red and green are crossed. Both are taught the names of colours by showing them light and telling them the word.

```python
import numpy as np

names = ["red", "green", "blue", "yellow"]
light = np.eye(4)                                            # four lights, each excites its own receptor
ann_wires = np.eye(4)                                        # inside Ann red light switches on cell 1, green cell 2
bob_wires = np.eye(4)[[1, 0, 2, 3]]                          # inside Bob the wires for red and green are crossed

def learn(wires, rounds=200):                                # both are taught the names of colours by pointing at things
    words = np.zeros((4, 4))
    for _ in range(rounds):
        inside = light @ wires
        words += 0.1 * inside.T @ (np.eye(4) - inside @ words)
    return words

ann, bob = learn(ann_wires), learn(bob_wires)
print("light    inside Ann  Ann says  inside Bob  Bob says")
for i, name in enumerate(names):
    a, b = light[i] @ ann_wires, light[i] @ bob_wires
    print(f"{name:8} cell {a.argmax() + 1}      {names[(a @ ann).argmax()]:8}  cell {b.argmax() + 1}      {names[(b @ bob).argmax()]}")
```

<pre class="gl-out" markdown="0"><code>light    inside Ann  Ann says  inside Bob  Bob says
red      cell 1      red       cell 2      red
green    cell 2      green     cell 1      green
blue     cell 3      blue      cell 3      blue
yellow   cell 4      yellow    cell 4      yellow</code></pre>

By their words Ann and Bob can’t be told apart. Inside, red light switches on cell 1 in Ann and cell 2 in Bob. The program shows only that the same words can go with a different arrangement inside. It feels nothing, of course.

## What it is meant to prove

If such a swap is possible, then words, actions and even all the links between states of mind don’t settle what red looks like. This is a blow to [functionalism](/glossary/functionalism/), the view that a feeling is entirely what it does in the mind, what causes it and what it leads to. In two people with swapped colours, red would do the same thing and yet feel different.

For the view that everything is physical the danger is smaller. Ann and Bob differ inside, their wires are different. One can say that the difference in feeling is a physical difference too.

## Real eyes aren’t so symmetrical

A simple swap would give itself away. Colours aren’t arranged evenly.

- Dark yellow becomes brown, which looks like a different colour. Dark blue stays blue.
- People tell more shades between red and blue than between green and yellow.
- Red seems warm and catches the eye, and babies look at it longer than at green.

If my red and green were swapped, I would sooner or later say something strange about shades. Those who defend the idea answer that one may imagine creatures whose colours are arranged evenly, and for them the argument works.

## Something like it in life

There really are people who see colours differently. In the most common form of colour blindness some shades of red and green merge, and this comes out in tests. In 2015 a photo of a dress went round the world, some saw it as blue and black, others as white and gold. The reason turned out to be the lighting. Each person’s brain made its own guess about the light the dress was in and corrected the colours for it. In both cases the difference came to light because it changed what people said.

The feelings that would be swapped are called [qualia](/glossary/qualia/).
