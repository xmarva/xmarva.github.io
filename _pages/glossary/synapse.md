---
layout: term
permalink: /glossary/synapse/
term: synapse
title: "Synapse"
aka: "Synaptic connection"
seo_title: "Synapse, the contact where one nerve cell calls another"
seo_description: "A synapse is a contact where one nerve cell passes a signal to another by chemicals. Why most signals get lost there, how contacts change, and weights in AI."
answer: "A synapse is a contact through which one nerve cell passes a signal to another. There is a narrow gap between the cells, and the signal crosses it with the help of chemicals. Synapses may be strong or weak, and their strength changes with experience. This is how the brain learns. The weights in neural networks play the same part."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "How much a single contact can change and what one neuron learns"
sources:
  - "Bartol, T. M., Bromer, C., Kinney, J., et al. (2015). [Nanoconnectomic upper bound on the variability of synaptic plasticity](https://doi.org/10.7554/eLife.10778). eLife, 4, e10778."
  - "Fatt, P., & Katz, B. (1952). [Spontaneous subthreshold activity at motor nerve endings](https://doi.org/10.1113/jphysiol.1952.sp004735). Journal of Physiology, 117(1), 109–128."
  - "Branco, T., & Staras, K. (2009). [The probability of neurotransmitter release: variability and feedback control at single synapses](https://doi.org/10.1038/nrn2634). Nature Reviews Neuroscience, 10(5), 373–383."
near: [neurotransmitter, long-term-potentiation, neuron, quantization]
og_image: https://modelsofmind.com/assets/img/glossary/card-synapse.png
og_image_alt: "Synapse, the contact where one nerve cell calls another"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/synapse.liquid %}

## Across the gap

An electric pulse runs along the axon and comes to its end. Further on there is a gap of about 20 millionths of a millimetre, and the pulse can’t jump over it.

At the end of the axon there are tiny bubbles filled with molecules of a [neurotransmitter](/glossary/neurotransmitter/). The pulse opens gates for calcium, the calcium makes some of the bubbles merge with the wall, and the molecules pour out. They drift across the gap and are caught by receptors on the other side. A receptor opens a channel, and the voltage in the second cell shifts a little up or a little down.

The entire journey takes about a millisecond. One contact shifts the voltage by a fraction of a millivolt, so dozens of them have to work together to make a cell answer.

## A contact that often stays silent

It would be natural to think that a signal passes every time. In reality the bubbles open by chance, and in many contacts of the brain this happens less than half of the time. Let us take 30% and see what a cell can do about it.

```python
import random

random.seed(0)

def answered(contacts, chance=0.3, signals=100_000):
    """How often at least one contact lets its chemical out when a signal comes."""
    return sum(any(random.random() < chance for _ in range(contacts)) for _ in range(signals)) / signals

for contacts in (1, 5, 10):
    print(f"contacts {contacts:2}   signals that got through {answered(contacts):.0%}")
```

<pre class="gl-out" markdown="0"><code>contacts  1   signals that got through 30%
contacts  5   signals that got through 83%
contacts 10   signals that got through 97%</code></pre>

Through a single contact seven signals out of ten are lost. But two cells are often connected by several contacts at once, and with ten of them almost nothing is lost. This is how reliable work comes out of unreliable parts.

In the early 1950s Bernard Katz guessed that such bubbles must exist, when he saw that the voltage in a resting muscle jumps from time to time by the same small step. Each step was one bubble that had opened by itself.

## How a contact changes

If a contact is used often and with success, more receptors appear in it and it grows. This is called [long-term potentiation](/glossary/long-term-potentiation/). Contacts that aren’t needed weaken and disappear.

How precisely can the strength be set? In 2015 Thomas Bartol and his colleagues measured synapses under an electron microscope. They were lucky to find pairs, two contacts between the same two cells, which had lived through the same history. The sizes in a pair were almost identical, so the brain sets them precisely. The authors worked out how many such small differences fit between the weakest and the strongest contact. It came to 26 distinguishable steps of strength, which is about 4.7 bits for a contact.

This is close to how models are compressed today. Weights that were trained with 16 bits are stored with 4 bits, and the model hardly gets worse. More on the page about [quantization](/glossary/quantization/).

## Synapses and weights

A weight in a neural network is a copy of the strength of a synapse. There are important differences. A weight can be positive today and negative tomorrow, while a synapse either excites or restrains. A weight works every time, a synapse works by chance. And a weight is changed by a common algorithm that knows the error of the entire network, while a synapse knows only what happens near it.
