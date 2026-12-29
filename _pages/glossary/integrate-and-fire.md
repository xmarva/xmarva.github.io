---
layout: term
permalink: /glossary/integrate-and-fire/
term: integrate-and-fire
title: Leaky integrate-and-fire neuron
aka: LIF, integrate-and-fire model
seo_title: Leaky integrate-and-fire, the simplest spiking neuron
seo_description: "The leaky integrate-and-fire model in plain words. The equation, a Python simulation and a comparison with a living human neuron from the Allen Institute."
answer: The simplest model of a living neuron is like a bucket with a hole. Current fills it, some of it leaks away, and if the water does reach the mark, the neuron fires and starts again. The level of the water stands for the voltage of the cell.
play:
  plain: The simple model
  tired: A model that tires
  current: Current
  threshold: threshold
  model: Spikes in a second, the model
  cell: The living neuron
  note: The current, the resistance and the threshold come from a real cell of the human cortex, recorded at the Allen Institute. The picture shows the first 400 milliseconds. With a current of 50 picoamperes (pA) the bucket leaks as fast as it fills, and the voltage never reaches the threshold.
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "A living neuron, this model and the deep network that replaces it"
sources:
  - "Lapicque, L. (1907). Recherches quantitatives sur l’excitation électrique des nerfs traitée comme une polarisation. *Journal de Physiologie et de Pathologie Générale*, 9, 620–635."
  - "Brunel, N., & van Rossum, M. C. W. (2007). [Lapicque’s 1907 paper: from frogs to integrate-and-fire](https://doi.org/10.1007/s00422-007-0190-0). *Biological Cybernetics*, 97, 337–339."
  - "Teeter, C., Iyer, R., Menon, V., et al. (2018). [Generalized leaky integrate-and-fire models classify multiple neuron types](https://doi.org/10.1038/s41467-017-02717-4). *Nature Communications*, 9, 709."
  - "Allen Institute for Brain Science. [Allen Cell Types Database, specimen 562381210](https://celltypes.brain-map.org/experiment/electrophysiology/562381210)."
near: [hebbian-learning, receptive-field, grid-cells, reward-prediction-error]
og_image: https://modelsofmind.com/assets/img/glossary/card-integrate-and-fire.png
og_image_alt: Leaky integrate-and-fire, the simplest spiking neuron
last_modified_at: 2026-12-29
---

{% include glossary/integrate-and-fire.liquid %}

## The equation

$$\tau \frac{du}{dt} = -(u - u_{\text{rest}}) + R\,I(t)$$

The current $$I$$ pushes the voltage $$u$$ up, and the leak keeps pulling it back to the voltage at rest, $$u_{\text{rest}}$$. $$R$$ is the resistance of the cell. The larger $$\tau$$, the slower the leak. For our cell $$\tau$$ is about 24 milliseconds. As soon as the voltage reaches the threshold, the model notes down a spike, the short electric pulse with which a neuron sends a signal, and resets the voltage.

```python
R, TAU = 0.25, 24.05                          # GΩ and ms, measured in a human neuron
REST, THRESHOLD, RESET = -60.4, -45.4, -51.5  # mV

def spikes(current, adaptation=0, ms=1000, dt=0.1):
    u, w, count, last = REST, 0.0, 0, -9.0
    for step in range(int(ms / dt)):
        if step * dt - last >= 2:             # silent for 2 ms after a spike
            u += dt / TAU * (REST - u + R * (current - w))
        w -= dt / 200 * w
        if u >= THRESHOLD:
            u, w, count, last = RESET, w + adaptation, count + 1, step * dt
    return count

for current in (50, 70, 130, 210):            # pA
    print(f"{current} pA: {spikes(current)} spikes, tired {spikes(current, 36)}")
```

<pre class="gl-out" markdown="0"><code>50 pA: 0 spikes, tired 0
70 pA: 31 spikes, tired 4
130 pA: 109 spikes, tired 13
210 pA: 178 spikes, tired 25</code></pre>

Every line gives the current, the number of spikes in a second and the same number for a model that tires. More about it below.

## What the simple model lacks

Fatigue. At 210 pA the living neuron fires 24 times in a second, and the model 178. With every spike calcium enters the cell and opens potassium channels, which go on pulling the voltage down for a while. The model forgets about a spike at once.

One correction is enough. Each spike adds a counter-current of 36 pA, which fades in 200 milliseconds. A model that tires in this way fires 25 times, almost like the living cell.

## How it differs from a neuron in a neural network

| | Leaky integrate-and-fire | A neural network’s neuron |
|---|---|---|
| Output | spikes, one after another | one number |
| Time | matters, down to when a signal came | none |
| Memory of the past | until it leaks away | none |

## Who came up with it

Louis Lapicque, in 1907, long before anyone recorded a single cell. He was stimulating a frog’s nerve with current and noticed that the membrane behaves like a capacitor with a leak. The spike and the reset were added to his equation by others, decades later.
