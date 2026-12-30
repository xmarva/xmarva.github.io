---
layout: term
permalink: /glossary/long-term-potentiation/
term: long-term-potentiation
title: "Long-term potentiation"
aka: "LTP"
seo_title: "Long-term potentiation, how a synapse remembers"
seo_description: "In long-term potentiation a contact between nerve cells gets stronger for hours and days. The gate that notices coincidences, and a memory switched off and on."
answer: "Long-term potentiation is a lasting strengthening of a contact between two nerve cells after they were active together. It appears within minutes and may last for hours, days and longer. Most neuroscientists believe that memories are written in this way. There is also the opposite process, long-term depression, which makes a contact weaker."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "How one neuron learns by changing the strength of its contacts"
sources:
  - "Bliss, T. V., & Lomo, T. (1973). [Long-lasting potentiation of synaptic transmission in the dentate area of the anaesthetized rabbit following stimulation of the perforant path](https://doi.org/10.1113/jphysiol.1973.sp010273). Journal of Physiology, 232(2), 331–356."
  - "Morris, R. G., Anderson, E., Lynch, G. S., & Baudry, M. (1986). [Selective impairment of learning and blockade of long-term potentiation by an N-methyl-D-aspartate receptor antagonist, AP5](https://doi.org/10.1038/319774a0). Nature, 319(6056), 774–776."
  - "Nabavi, S., Fox, R., Proulx, C. D., et al. (2014). [Engineering a memory with LTD and LTP](https://doi.org/10.1038/nature13294). Nature, 511(7509), 348–352."
  - "Malenka, R. C., & Bear, M. F. (2004). [LTP and LTD: an embarrassment of riches](https://doi.org/10.1016/j.neuron.2004.09.012). Neuron, 44(1), 5–21."
near: [synapse, hebbian-learning, spike-timing-dependent-plasticity, engram]
og_image: https://modelsofmind.com/assets/img/glossary/card-long-term-potentiation.png
og_image_alt: "Long-term potentiation, how a synapse remembers"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/long-term-potentiation.liquid %}

## A rabbit in Oslo

In the late 1960s Terje Lømo and Tim Bliss worked in Oslo with rabbits under anaesthetic. They sent a weak electric signal into the [hippocampus](/glossary/hippocampus/) and measured how strongly the cells answered. Then they gave a short burst of frequent pulses and returned to the weak ones.

The answer to the same weak signal had become stronger. It remained so for hours, up to ten in some rabbits. The contact remembered the burst.

Back in 1949 Donald Hebb had suggested that something of the kind must exist. If one cell helps to excite another again and again, the link between them must grow. This is told on the page about [Hebbian learning](/glossary/hebbian-learning/).

## A gate with two conditions

How does a contact know that both cells were active? There is a special molecule in it, the NMDA receptor. It opens only when two things happen at once.

First, the neighbouring cell has released glutamate, the substance that carries its signal. So a signal has come.

Second, the voltage in this cell is already raised. So it is active itself.

While there is no second condition, a magnesium ion sits in the channel like a plug. When both are met, the plug flies out and calcium flows into the cell. This is an order to put more receptors into the contact. Within hours new proteins are made, and the contact itself becomes larger.

## Is this really memory?

In 1986 Richard Morris and his colleagues blocked these receptors in rats and let them swim in a pool with a hidden platform. The animals swam well, but they remembered poorly where the platform was.

The boldest test was made in 2014 by Roberto Malinow’s group. Rats were taught to be afraid of a signal that went along known fibres into the [amygdala](/glossary/amygdala/). Then these contacts were weakened by slow pulses, and the fear was gone. They were strengthened by frequent ones, and it returned. One and the same memory was switched off and on again.

## Compare it with a network

In AI training there is also a rule that changes the strength of links, but it looks at the error at the output of the whole network. A synapse knows only what happens on its two sides. How the brain gets such good results from such local rules isn’t known yet.
