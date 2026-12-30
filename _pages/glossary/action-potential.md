---
layout: term
permalink: /glossary/action-potential/
term: action-potential
title: "Action potential"
aka: "Spike, nerve impulse"
seo_title: "Action potential, how a nerve cell fires a signal"
seo_description: "An action potential is a short electric pulse, always of the same height. The Hodgkin–Huxley equations in Python show the threshold and the all-or-nothing law."
answer: "An action potential is a short electric pulse with which a nerve cell sends a signal. The voltage on the cell’s membrane jumps by about 100 millivolts and returns in a thousandth of a second or two. A pulse either happens in full or doesn’t happen at all. So the strength of a sensation is coded by how often the pulses come and by how many cells take part."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Spikes recorded in a living human neuron and in its models"
sources:
  - "Hodgkin, A. L., & Huxley, A. F. (1952). [A quantitative description of membrane current and its application to conduction and excitation in nerve](https://doi.org/10.1113/jphysiol.1952.sp004764). Journal of Physiology, 117(4), 500–544."
  - "Attwell, D., & Laughlin, S. B. (2001). [An energy budget for signaling in the grey matter of the brain](https://doi.org/10.1097/00004647-200110000-00001). Journal of Cerebral Blood Flow and Metabolism, 21(10), 1133–1145."
near: [neuron, myelin, synapse, integrate-and-fire]
og_image: https://modelsofmind.com/assets/img/glossary/card-action-potential.png
og_image_alt: "Action potential, how a nerve cell fires a signal"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/action-potential.liquid %}

## The threshold

At rest a nerve cell is charged like a tiny battery. Inside it is about 65 millivolts more negative than outside. Pumps in the membrane, the outer film of the cell, keep pushing particles of sodium out and particles of potassium in, both with a positive charge. The brain spends a large part of its energy on this.

What happens if the cell is pushed with a current? In 1952 Alan Hodgkin and Andrew Huxley described it by equations, after they had measured the giant axon of a squid, which is half a millimetre thick. Let us solve these equations.

```python
from math import exp

def spike_height(push, ms=30, dt=0.01):
    """The equations of Hodgkin and Huxley: a push of current for 1 ms, then we only watch."""
    v, m, h, n = -65.0, 0.053, 0.596, 0.318          # voltage; sodium gate, its plug, potassium gate
    top = v
    for step in range(int(ms / dt)):
        am, bm = 0.1 * (v + 40.001) / (1 - exp(-(v + 40.001) / 10)), 4 * exp(-(v + 65) / 18)
        ah, bh = 0.07 * exp(-(v + 65) / 20), 1 / (1 + exp(-(v + 35) / 10))
        an, bn = 0.01 * (v + 55.001) / (1 - exp(-(v + 55.001) / 10)), 0.125 * exp(-(v + 65) / 80)
        m, h, n = m + dt * (am * (1 - m) - bm * m), h + dt * (ah * (1 - h) - bh * h), n + dt * (an * (1 - n) - bn * n)
        current = push if step * dt < 1 else 0
        v += dt * (current - 120 * m**3 * h * (v - 50) - 36 * n**4 * (v + 77) - 0.3 * (v + 54.4))
        top = max(top, v)
    return top

for push in (3, 6, 7, 10, 20, 40):
    print(f"push {push:2}   voltage rises from -65 to {spike_height(push):5.0f} mV")
```

<pre class="gl-out" markdown="0"><code>push  3   voltage rises from -65 to   -63 mV
push  6   voltage rises from -65 to   -60 mV
push  7   voltage rises from -65 to    36 mV
push 10   voltage rises from -65 to    40 mV
push 20   voltage rises from -65 to    41 mV
push 40   voltage rises from -65 to    42 mV</code></pre>

Look between 6 and 7. After a push of 6 the voltage rises by 5 millivolts and dies down. After 7 it shoots up by 100. From there on it hardly matters how strong the push is. At 40 the pulse is nearly the same as at 7. This is called the all-or-nothing law.

## What happens in the membrane

There are gates in the membrane that open when the voltage rises.

First the sodium gates open. Sodium rushes in, the voltage rises, and because of this still more gates open. It is an avalanche, and this is why the pulse is always complete.

In less than a millisecond the sodium gates are plugged and the slower potassium ones open. Potassium flows out and returns the voltage to rest. For a couple of milliseconds the cell can’t fire again, so it is limited to a few hundred pulses a second.

On its way the pulse opens gates in the next part of the axon, that one in the next, and so on to the end. It doesn’t fade even over a metre. This is faster in fibres with [myelin](/glossary/myelin/).

## How strength is coded

If all the pulses are the same, how do we tell a touch from a blow? A light touch gives a few pulses a second, a strong one gives dozens or hundreds, and more cells answer.

Neural networks made a simplification here. Their neurons give a number such as 3.7, which can be understood as the frequency of pulses. There are also networks with real pulses. Special chips for them need little energy, because a cell that is silent spends almost nothing. The simplest model of such a neuron is [integrate-and-fire](/glossary/integrate-and-fire/).

## Where you meet it in life

Dentists use this mechanism. Lidocaine plugs the sodium gates in the nerve of a tooth, pulses don’t arise, and the pain doesn’t reach the brain. The poison of the fugu fish, tetrodotoxin, plugs them too, but all over the body, and a person may stop breathing.
