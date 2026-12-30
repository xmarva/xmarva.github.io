---
layout: term
permalink: /glossary/global-workspace/
term: global-workspace
title: "Global workspace"
aka: "Global workspace theory, GWT, global neuronal workspace, GNWT"
seo_title: "Global workspace theory of consciousness"
seo_description: "Global workspace theory says we become conscious of what the whole brain gets to know at once. Ignition, a small simulation in Python, and what tests showed."
answer: "Global workspace theory says that we become conscious of whatever the whole brain gets to know at once. Many processes run in the brain side by side without our noticing. One recognises faces, another watches our balance, a third picks words. When one of the messages gets into a common “space” and is sent to all the others, we can talk about it, remember it and act on it. This, according to the theory, is consciousness. The idea was proposed by Bernard Baars in 1988 and applied to the brain by Stanislas Dehaene and Jean-Pierre Changeux."
draw:
  label: "How strongly the common workspace is active depending on how bright the word is. At 0.6 and 0.7 there is nothing, at 0.8 and 1.0 it is fully active."
  rows:
    - { name: "brightness 0.6", width: 0, text: "0", rest: true }
    - { name: "brightness 0.7", width: 0, text: "0", rest: true }
    - { name: "brightness 0.8", width: 100, text: "1" }
    - { name: "brightness 1.0", width: 100, text: "1" }
  note: "How active the common workspace is in the small program below when a word is flashed for a moment. A slightly brighter word switches it on completely. There is no “halfway”."
lessons:
  - url: /blog/2026/theories-of-consciousness/
    why: "The global workspace beside five other theories and a big test of 2025"
sources:
  - "Dehaene, S., & Naccache, L. (2001). [Towards a cognitive neuroscience of consciousness: basic evidence and a workspace framework](https://doi.org/10.1016/S0010-0277%2800%2900123-2). Cognition, 79(1–2), 1–37."
  - "Cogitate Consortium. (2025). [Adversarial testing of global neuronal workspace and integrated information theories of consciousness](https://doi.org/10.1038/s41586-025-08888-1). Nature, 642, 133–142."
  - "Cohen, M. A., Ortego, K., Kyroudis, A., & Pitts, M. (2020). [Distinguishing the neural correlates of perceptual awareness and postperceptual processing](https://doi.org/10.1523/JNEUROSCI.0120-20.2020). Journal of Neuroscience, 40(25), 4925–4935."
near: [integrated-information, covert-consciousness, working-memory, functionalism]
og_image: https://modelsofmind.com/assets/img/glossary/card-global-workspace.png
og_image_alt: "Global workspace theory of consciousness"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## A noticeboard for the whole office

Imagine an office with a hundred specialists, each at their own desk. Each does their own work, and usually the others know nothing about it. There is one noticeboard in the hall, with room for a single sheet. What hangs there is seen by everybody, and each specialist can use it for their own work.

Consciousness in this theory is what hangs on the board now. From this it is clear why we are conscious of so little at a time, although the brain does very much. There is little room on the board.

The comparison with a board isn’t accidental. Baars borrowed the idea from programs of the 1970s in which separate parts wrote their guesses in a common place. In the brain, according to Dehaene, the part of the board is played by a network of cells that links distant areas, above all in the front part of the brain and in its upper back part.

## Why a word is either seen or not

Flash a word on a screen for a few hundredths of a second. Sometimes people see it and sometimes they say there was nothing, although the picture is the same. Dehaene explains this by *ignition*. If the signal is strong enough, activity spreads suddenly over a large part of the brain, about 300 milliseconds after the word. If it isn’t, the signal dies out.

Here is a very small model of this. It has one area that receives signals from the eyes and one workspace, and they strengthen each other.

```python
import numpy as np

def brain(strength, moments=60):
    sense, stage, first = 0.0, 0.0, 0.0                      # activity of the sensory area and of the common workspace
    for t in range(moments):
        signal = strength if t < 5 else 0.0                  # the word is on the screen for five moments
        sense += 0.3 * (signal - sense) + 0.15 * stage       # the workspace supports what has already got into it
        excited = 1 / (1 + np.exp(-12 * (sense + 0.6 * stage - 0.62)))
        stage += 0.3 * (excited - stage)
        if t == 4:
            first = sense                                    # the first answer of the senses, before the word goes out
    return first, stage

print("brightness  senses  workspace")
for strength in (0.2, 0.4, 0.6, 0.7, 0.8, 1.0):
    first, stage = brain(strength)
    print(f"{strength:10.1f}  {first:6.2f}  {stage:9.2f}")
```

<pre class="gl-out" markdown="0"><code>brightness  senses  workspace
       0.2    0.17       0.00
       0.4    0.34       0.00
       0.6    0.51       0.00
       0.7    0.61       0.00
       0.8    0.72       1.00
       1.0    0.94       1.00</code></pre>

On the left is the brightness of the word (*brightness*). Next to it is how strongly the senses respond (*senses*) while the word is on the screen, and then how active the workspace is some time later (*workspace*).

The brighter the word, the more strongly the senses respond, step by step, 0.17, 0.34, 0.51. The workspace stays silent up to a brightness of 0.7 and switches on fully at 0.8. For the eyes the difference between 0.7 and 0.8 is small, but for the workspace it is very large. This is because the workspace, once it begins to switch on, strengthens the signal itself. This isn’t a model of a real brain, all the numbers in it are made up. It only shows how a small change can give an “all or nothing” answer.

## What the tests showed

In 2025 a large group of laboratories published a test of two theories, this one and [integrated information theory](/glossary/integrated-information/). The authors of both had agreed in advance on what each one predicts. 256 people looked at faces, objects and letters while their brains were being recorded.

- **What matched.** What kind of thing a person was looking at, a face or a letter, could be read from the front part of the brain too.
- **What didn’t match.** The theory predicted a second burst of activity when the picture disappears, since this is also news for the whole brain. No such burst was found.

There is another doubt. One of the brain’s signals, which was long considered a sign of consciousness, disappears if people aren’t asked to report what they saw. Perhaps it was a sign of preparing to answer.

## What the theory leaves open

It explains well which information we can talk about and use. Why this should *feel like* something is another question, the [hard problem](/glossary/hard-problem/). Some supporters of the theory think that nothing remains to be explained here.

The theory often comes up in discussions of AI, because a common space for messages can be built in a program. Whether a program with such a space would be conscious depends on whether you agree with [functionalism](/glossary/functionalism/), the view that what matters for a mind is the work done, whoever or whatever does it.
