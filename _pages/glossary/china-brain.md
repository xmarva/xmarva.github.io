---
layout: term
permalink: /glossary/china-brain/
term: china-brain
title: "China brain"
aka: "Chinese nation, Ned Block’s China brain"
seo_title: "China brain, a billion people acting as one mind"
seo_description: "Ned Block asked in 1978 whether a mind would appear if a billion people with radios did the work of a brain. The argument, the replies and a crowd in Python."
answer: "The China brain is a thought experiment in which a billion people do the work of a brain. Each gets a radio and a simple rule, for example “if you hear such a signal, send this one”. Together they reproduce everything that happens in the head of one person. Will such a crowd feel pain or joy? The philosopher Ned Block came up with it in 1978. If you think that it won’t feel anything, you doubt that doing the work of a mind, whoever does it, is enough to have one."
draw:
  label: "Number of people in China, about 1.4 billion, against the number of nerve cells in a brain, about 86 billion."
  rows:
    - { name: "people in China", width: 1.6, text: "1.4 billion", rest: true }
    - { name: "cells in a brain", width: 100, text: "86 billion" }
  note: "In fact there wouldn’t be enough people, a brain has about sixty times more nerve cells. For the argument this doesn’t matter, one may imagine that each person plays the part of several cells."
lessons:
  - url: /blog/2026/theories-of-consciousness/
    why: "The experiment next to its neighbours and what it says about machines"
sources:
  - "Block, N. (1978). [Troubles with functionalism](https://doi.org/10.4159/harvard.9780674594623.c31). Reprinted in Readings in Philosophy of Psychology, 1, 268–305."
  - "Chalmers, D. J. (1995). [Absent qualia, fading qualia, dancing qualia](https://consc.net/papers/qualia.html). Conscious Experience."
near: [functionalism, chinese-room, inverted-spectrum, global-workspace]
og_image: https://modelsofmind.com/assets/img/glossary/card-china-brain.png
og_image_alt: "China brain, a billion people acting as one mind"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What it is aimed at

Many philosophers think that the mind is a matter of organisation. Pain is a state that is caused by damage, makes us draw the hand away and spoils the mood. It makes no difference whether nerve cells, a chip or something else does this work. This is called [functionalism](/glossary/functionalism/).

Block suggested taking this seriously. If the material isn’t important, let the work be done by the population of China. Block chose this country because a billion people live there, and that is where the name comes from. The people talk by radio, and satellites display letters in the sky that tell everyone what state the whole system is in. For an hour the crowd controls an artificial body, and the body behaves as you do.

According to functionalism, for this hour there will be one more mind in the world. Most people find this hard to believe.

## A crowd that recognises digits

A billion people can’t be put into a program, but a small “brain” can be. We took a neural network of 40 cells that recognises handwritten digits, and replaced each cell with a “person”. The person knows only a list of numbers, multiplies what comes over the radio by them and adds everything up. The first thirty people pass the result on, or pass on zero if it is below zero. The last ten stand for the digits from 0 to 9, though they don’t know it. The crowd’s answer is the digit whose person got the largest result.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier

x, y = load_digits(return_X_y=True)
x = x / 16
network = MLPClassifier((30,), max_iter=600, random_state=0).fit(x[:1200], y[:1200])

class Person:                                                # knows only a list of numbers and what is heard by radio
    def __init__(self, weights, add):
        self.weights, self.add = weights, add
    def reply(self, heard):
        total = self.add
        for number, weight in zip(heard, self.weights):
            total += number * weight
        return total

first = [Person(w, b) for w, b in zip(network.coefs_[0].T, network.intercepts_[0])]
last = [Person(w, b) for w, b in zip(network.coefs_[1].T, network.intercepts_[1])]

def crowd(picture):
    heard = [max(0, person.reply(picture)) for person in first]       # thirty people listen to the picture
    votes = [person.reply(heard) for person in last]                  # ten people listen to these thirty
    return int(np.argmax(votes))

answers = [crowd(p) for p in x[1200:]]
print(f"people in the crowd: {len(first) + len(last)}")
print(f"digits recognised by the crowd   {np.mean(answers == y[1200:]):.0%}")
print(f"digits recognised by the network {network.score(x[1200:], y[1200:]):.0%}")
print(f"same answers: {np.mean(answers == network.predict(x[1200:])):.0%}")
```

<pre class="gl-out" markdown="0"><code>people in the crowd: 40
digits recognised by the crowd   93%
digits recognised by the network 93%
same answers: 100%</code></pre>

The crowd recognises 93% of the digits and gives the same answers as the network in all cases. None of the forty knows what digit it was, or even that the subject was digits. So the ability to recognise belongs to the whole. Nobody argues with this. The question is whether a *feeling* can belong to the whole too.

## How people reply

**The feeling would belong to the crowd.** No cell in your brain feels pain either, and yet you do. That none of the people notices anything proves nothing.

**Our imagination lets us down.** The system is too large and too slow for our intuition. We find it hard to see a mind in it, just as a tiny creature walking among our nerve cells wouldn’t see one there.

**Something is missing.** Perhaps it matters what a mind is made of. Then neither a crowd nor a computer will do.

## Why people discuss it again

The work of a large language model also consists of many simple steps, multiplications and additions. In principle people with pencils could carry them out, only it would take them ages. If you are sure that a crowd of people with pencils feels nothing, you have to explain why the same sums on a chip would feel something. And if you think that a chip could, the crowd could too.

A close neighbour of this experiment is John Searle’s [Chinese room](/glossary/chinese-room/). There one person works by a rule book, and the question is about understanding. Here there are very many people, and the question is about feelings.
