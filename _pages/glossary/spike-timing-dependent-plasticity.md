---
layout: term
permalink: /glossary/spike-timing-dependent-plasticity/
term: spike-timing-dependent-plasticity
title: "Spike-timing-dependent plasticity"
aka: "STDP"
seo_title: "STDP, when milliseconds decide what a synapse learns"
seo_description: "In spike-timing-dependent plasticity a contact gets stronger if its signal came just before the cell’s answer. A cell in Python learns to predict."
answer: "Spike-timing-dependent plasticity is a rule by which a contact between nerve cells changes according to which cell was first. If the signal came a few milliseconds before the answer of the receiving cell, the contact gets stronger. If it came after, the contact gets weaker. In this way a cell learns to notice what comes before important events. The short name is STDP."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "How a single neuron learns from the order of signals"
sources:
  - "Bi, G. Q., & Poo, M. M. (1998). [Synaptic modifications in cultured hippocampal neurons: dependence on spike timing, synaptic strength, and postsynaptic cell type](https://doi.org/10.1523/JNEUROSCI.18-24-10464.1998). Journal of Neuroscience, 18(24), 10464–10472."
  - "Markram, H., Lübke, J., Frotscher, M., & Sakmann, B. (1997). [Regulation of synaptic efficacy by coincidence of postsynaptic APs and EPSPs](https://doi.org/10.1126/science.275.5297.213). Science, 275(5297), 213–215."
  - "Song, S., Miller, K. D., & Abbott, L. F. (2000). [Competitive Hebbian learning through spike-timing-dependent synaptic plasticity](https://doi.org/10.1038/78829). Nature Neuroscience, 3(9), 919–926."
near: [hebbian-learning, long-term-potentiation, integrate-and-fire, classical-conditioning]
og_image: https://modelsofmind.com/assets/img/glossary/card-spike-timing-dependent-plasticity.png
og_image_alt: "STDP, when milliseconds decide what a synapse learns"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/spike-timing-dependent-plasticity.liquid %}

## Cause and coincidence

You heard a click, and at once the light came on. Most likely the click was the switch. If the click is heard after the light, it can’t be the cause.

A synapse reasons in a similar way, only its “at once” is much shorter. In 1998 Guo-qiang Bi and Mu-ming Poo grew nerve cells of a rat in a dish and made two connected ones fire with an exact delay, sixty times in a row.

When the first cell fired up to 20 milliseconds before the second, the contact between them got stronger. When it fired up to 20 milliseconds after, it got weaker. With a longer gap nothing changed.

## A cell that learns to hurry

What comes of such a rule? Let a cell receive twenty signals, one every two milliseconds, always in the same order. It adds them up and answers when it has gathered enough. After each repeat all the contacts change by the rule.

```python
import math

arrive = [2 * i for i in range(20)]                 # 20 inputs, one every 2 ms
strength = [1.0] * 20
threshold = 10

def fires(strength):
    total = 0
    for t, s in zip(arrive, strength):
        total += s
        if total >= threshold:
            return t

for repeat in range(61):
    spike = fires(strength)
    if repeat in (0, 10, 20, 40, 60):
        print(f"repeat {repeat:2d}: the cell answers after {spike:2d} ms")
    for i, t in enumerate(arrive):
        gap = spike - t
        if gap >= 0:                                # came before the answer: stronger
            strength[i] += 0.05 * math.exp(-gap / 20)
        else:                                       # came too late: weaker
            strength[i] -= 0.05 * math.exp(gap / 20)
        strength[i] = min(max(strength[i], 0), 2)
```

<pre class="gl-out" markdown="0"><code>repeat  0: the cell answers after 18 ms
repeat 10: the cell answers after 14 ms
repeat 20: the cell answers after 12 ms
repeat 40: the cell answers after  8 ms
repeat 60: the cell answers after  8 ms</code></pre>

At first the cell answered after 18 milliseconds, when half of the signals had come. After forty repeats 8 were enough. The early signals had become strong, since each time they turned out to be before the answer, and the answer moved closer and closer to the beginning.

The cell has learned to recognise the event by its first signs. Nobody told it that this was useful.

## Where it is needed

**The order of events.** A rat that runs the same path every day begins to activate the cells for the next place a little before it gets there.

**Hearing.** A barn owl finds a mouse in the dark by differences of millionths of a second between its two ears. Its connections have to be set with great precision.

**Chips.** The rule doesn’t need a common error signal. Each contact looks only at the two cells it connects. This is convenient for chips that work with pulses, such as Loihi by Intel.

## What is still unclear

In a dish it all looks neat. In a living brain cells fire in dense and irregular series, and the simple rule often doesn’t work without additions. The outcome depends on the frequency of pulses, on the place on the [dendrite](/glossary/dendrite/) and on substances such as [dopamine](/glossary/dopamine/). So today STDP is considered one of the ingredients of learning.
