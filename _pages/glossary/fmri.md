---
layout: term
permalink: /glossary/fmri/
term: fmri
title: "fMRI"
aka: "Functional magnetic resonance imaging, BOLD signal"
seo_title: "fMRI, how a scanner sees the brain at work"
seo_description: "fMRI shows which parts of the brain are at work by the flow of blood to them. What the scanner measures, why it is late by five seconds, and what it can’t say."
answer: "fMRI is a way to see which parts of a living person’s brain are busier than usual, without surgery and without injections. The person lies in a magnetic scanner and looks at pictures, listens or solves problems. Where nerve cells work harder, more fresh blood flows in, and the scanner notices this. It sees blood and has no direct access to thoughts or to single cells, so the picture is late by about five seconds and covers millions of cells at once."
draw:
  label: "Strength of the fMRI signal in the seconds after one short sound. At 0 seconds nothing, at 2 seconds 21 percent, at 5 seconds the maximum, at 8 seconds 51 percent, at 14 seconds almost nothing."
  rows:
    - { name: "0 seconds", width: 0, text: "0%", rest: true }
    - { name: "2 seconds", width: 21, text: "21%", rest: true }
    - { name: "5 seconds", width: 100, text: "100%" }
    - { name: "8 seconds", width: 51, text: "51%", rest: true }
  note: "How strong the signal is after one short sound, in per cent of its maximum. The sound is over at once, and the answer of the blood reaches its peak only in five seconds."
lessons:
  - url: /blog/2026/cognitive-science-01-fmri-encoding/
    why: "Recordings of a brain during sixteen hours of stories and what can be got out of them"
sources:
  - "Ogawa, S., Lee, T. M., Kay, A. R., & Tank, D. W. (1990). [Brain magnetic resonance imaging with contrast dependent on blood oxygenation](https://doi.org/10.1073/pnas.87.24.9868). PNAS, 87(24), 9868–9872."
  - "Logothetis, N. K. (2008). [What we can do and what we cannot do with fMRI](https://doi.org/10.1038/nature06976). Nature, 453, 869–878."
near: [encoding-model, noise-ceiling, language-network, face-cells]
og_image: https://modelsofmind.com/assets/img/glossary/card-fmri.png
og_image_alt: "fMRI, how a scanner sees the brain at work"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What the scanner measures

Nerve cells need oxygen, and blood brings it. When a part of the brain works harder, the vessels there widen, and more fresh blood comes in than is needed. Blood with oxygen and blood without it behave a little differently in a strong magnetic field. The scanner sees this difference. The signal is called BOLD, from *blood-oxygen-level dependent*.

It was first shown in rats in 1990 by Seiji Ogawa and colleagues, and in 1992 three groups used it to get their first pictures of a working human brain.

The brain in such a recording is divided into small cubes called voxels, usually 2–3 millimetres across. A cube holds hundreds of thousands or millions of nerve cells, and the scanner gives one number for all of them.

## Why the answer is late

Blood is slow. Let us see what the scanner would record after a short sound. The program uses the usual formula for the answer of the blood and takes a picture every two seconds, as a real scanner does. The denser the printed character, the stronger the signal.

```python
import numpy as np

time = np.arange(0, 30, 2.0)                                   # the scanner takes a picture every 2 seconds
def blood(t):                                                  # how the flow of blood answers one short event
    return np.where(t > 0, t ** 5 * np.exp(-t) / 120 - t ** 15 * np.exp(-t) / 1.3e12 / 6, 0)

def show(name, events):
    signal = sum(blood(time - e) for e in events)
    print(f"{name:26}" + "".join(" .:oO@"[int(np.clip(s / 0.18 * 3, 0, 5))] * 3 for s in signal))

print(f"{'seconds':26}" + "".join(f"{int(t):<3}" for t in time))
show("one sound at 0", [0])
show("sounds at 0 and at 14", [0, 14])
show("sounds at 0 and at 3", [0, 3])
signal = blood(np.arange(0, 30, 0.1))
print(f"the answer is strongest {signal.argmax() * 0.1:.0f} seconds after the sound")
```

<pre class="gl-out" markdown="0"><code>seconds                   0  2  4  6  8  10 12 14 16 18 20 22 24 26 28 
one sound at 0                  ::::::...                              
sounds at 0 and at 14           ::::::...            ::::::...         
sounds at 0 and at 3            :::OOOOOO:::                           
the answer is strongest 5 seconds after the sound</code></pre>

After one sound (*one sound at 0*) the signal is still too weak to be seen in the output at two seconds, is strongest at the fifth and then dies away. Two sounds that are 14 seconds apart can be told from each other. If there are only three seconds between them, they merge into one long answer.

This is why in experiments pauses are made between pictures or the moments of the events are chosen so that a computer can separate the answers afterwards.

## What can be learned from it

- Which places in the brain answer to faces, to speech or to movement.
- How the brain of one person differs from the average, for example before an operation, so that the surgeon doesn’t touch the speech areas.
- What a person is looking at or hearing, if a computer has first studied the recordings of this very person. This is done with an [encoding model](/glossary/encoding-model/).

## What it can’t say

**A coloured spot isn’t the place of a feeling.** On fMRI maps the places with a strong signal are coloured in. If an area lights up when a person is afraid, it may light up in ten other cases too. From the spot alone one can’t conclude that the person is afraid.

**A spot doesn’t show the cause.** The area may take part in the work or may only receive news of it. To check whether it is necessary, one looks at patients with damage to this place or switches it off for a short time.

**Chance also draws spots.** There are about a hundred thousand voxels in a brain, and in some of them the signal will coincide with the experiment by accident. In 2009 Craig Bennett and colleagues put a dead salmon in a scanner, showed it photographs of people and found “active” voxels in its brain. When the calculation took into account how many voxels had been checked, the activity was gone.
