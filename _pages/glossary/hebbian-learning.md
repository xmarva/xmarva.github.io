---
layout: term
permalink: /glossary/hebbian-learning/
term: hebbian-learning
title: "Hebb’s rule"
aka: "Hebbian learning, synaptic plasticity"
seo_title: "Hebb’s rule, cells that fire together wire together"
seo_description: "Hebb’s rule says that a link between two nerve cells grows stronger when they are active together. What experiments confirmed, and an example with a bell."
answer: "Hebb’s rule says how nerve cells may learn. If one cell keeps helping to excite another, the link between them grows stronger, and next time the first one excites the second more easily. The psychologist Donald Hebb suggested this in 1949. Such learning needs no teacher and no right answer. It is enough that two things happen at the same time. In the brain links do change in this way, though the real rules are more complicated."
draw:
  label: "Strength of the link between a bell and a nerve cell after different numbers of trials. 0.05 after the first, 0.43 after 10, 0.61 after 20, 0.70 after 40."
  rows:
    - { name: "1 time", width: 5, text: "0.05", rest: true }
    - { name: "10 times", width: 43, text: "0.43", rest: true }
    - { name: "20 times", width: 61, text: "0.61" }
    - { name: "40 times", width: 70, text: "0.70" }
  note: "The bell always rings together with food. The bars show how strongly the nerve cell that answers to food answers to the bell alone after so many repeats."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "A neuron that learns from photographs by Hebb’s rule"
sources:
  - "Oja, E. (1982). [Simplified neuron model as a principal component analyzer](https://doi.org/10.1007/BF00275687). Journal of Mathematical Biology, 15, 267–273."
  - "Bliss, T. V. P., & Lømo, T. (1973). [Long-lasting potentiation of synaptic transmission in the dentate area of the anaesthetized rabbit](https://doi.org/10.1113/jphysiol.1973.sp010273). The Journal of Physiology, 232(2), 331–356."
near: [integrate-and-fire, backpropagation, reward-prediction-error, receptive-field]
og_image: https://modelsofmind.com/assets/img/glossary/card-hebbian-learning.png
og_image_alt: "Hebb’s rule, cells that fire together wire together"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What Hebb suggested

A nerve cell receives signals from thousands of others. When there are enough of them, it sends a signal of its own. The place where one cell passes a signal to another is called a synapse, and synapses can be strong or weak.

Hebb supposed that a synapse grows stronger if the first cell again and again takes part in exciting the second. Later a short phrase was made of this, *cells that fire together wire together*.

$$\Delta w = \eta \cdot x \cdot y$$

Here $$x$$ is how active the first cell is and $$y$$ the second, $$w$$ is the strength of the link, $$\Delta w$$ is how much it changes, and $$\eta$$ is a small number that sets the speed. If one of the cells is silent, there is a zero in the product, and the link stays as it was.

## A bell and food

A dog’s mouth waters at food. If a bell rings before each meal, after some time it waters at the bell alone. Ivan Pavlov described this more than a hundred years ago. Let us make a nerve cell that learns this way. It has three links, from food, from the bell and from a lamp that lights up by chance.

```python
import numpy as np

rng = np.random.default_rng(0)
weights = np.array([1.0, 0.0, 0.0])                      # links from food, bell and lamp to the neuron
print("trial   food  bell  lamp   answer to the bell alone")
for trial in range(1, 41):
    food = 1.0
    bell = 1.0                                           # the bell always rings together with food
    lamp = float(rng.random() < 0.2)                     # the lamp lights by chance
    inputs = np.array([food, bell, lamp])
    answer = weights @ inputs
    weights += 0.05 * answer * (inputs - answer * weights)     # Hebb's rule with Oja's correction
    if trial in (1, 5, 10, 20, 40):
        print(f"{trial:5}   " + "  ".join(f"{w:.2f}" for w in weights) + f"   {weights @ [0, 1, 0]:.2f}")
```

<pre class="gl-out" markdown="0"><code>trial   food  bell  lamp   answer to the bell alone
    1   1.00  0.05  0.00   0.05
    5   0.97  0.24  0.10   0.24
   10   0.91  0.43  0.07   0.43
   20   0.78  0.61  0.15   0.61
   40   0.72  0.70  0.08   0.70</code></pre>

At the start only food excites the cell. The bell always sounds together with food, so its link grows, and after 40 repeats the bell alone gives an answer of 0.70. The lamp lit up rarely and by accident, and its link has stayed weak, 0.08.

Nobody told the cell what the bell means. It only noticed what comes together.

## The weak point of the rule

In its pure form the rule only strengthens. A stronger link excites the cell more, so it is strengthened again, and so on without end.

In 1982 the Finnish scientist Erkki Oja added a little forgetting to it, and our program uses his version. The stronger the answer of the cell, the more all its links weaken at each trial. The total strength stays limited, and one link grows at the cost of others. You can see it in the output, where the link from food fell from 1.00 to 0.72.

## What has been found in the brain

In 1973 Timothy Bliss and Terje Lømo sent frequent electric pulses to nerve fibres of a rabbit, and after that the synapses passed signals more strongly for hours. This is called long-term potentiation.

Later it turned out that the order also matters. If the first cell fires a few thousandths of a second before the second, the link grows, and if after, it weakens. And in many cases a third signal is needed too, for example dopamine, which signals that something important has happened.

## How it differs from the training of neural networks

Modern networks are trained by [backpropagation](/glossary/backpropagation/). There the error at the output is calculated first, and then news of it is passed back through all the layers. By Hebb’s rule each link changes by itself, and it needs to know only the two cells it joins. This is closer to how a brain could work, but on hard tasks such networks are still much weaker.
