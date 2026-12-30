---
layout: term
permalink: /glossary/neuron/
term: neuron
title: "Neuron"
aka: "Nerve cell"
seo_title: "Neuron, how a nerve cell differs from a neuron in AI"
seo_description: "A neuron collects signals from thousands of cells, adds them up and passes on its own. Its parts, the number of neurons in the brain, and its copy in AI."
answer: "A neuron is a cell that receives signals from other cells, combines them and, if there are enough of them, sends a signal of its own. Everything we see, remember and do goes through such cells. There are about 86 billion of them in the human brain. The neurons in artificial networks were invented as their copy, but a very simplified one."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "What a living neuron does and what the network neuron took from it"
sources:
  - "Azevedo, F. A., Carvalho, L. R., Grinberg, L. T., et al. (2009). [Equal numbers of neuronal and nonneuronal cells make the human brain an isometrically scaled-up primate brain](https://doi.org/10.1002/cne.21974). Journal of Comparative Neurology, 513(5), 532–541."
  - "Beniaguev, D., Segev, I., & London, M. (2021). [Single cortical neurons as deep artificial neural networks](https://doi.org/10.1016/j.neuron.2021.07.002). Neuron, 109(17), 2727–2739.e3."
  - "Boldog, E., Bakken, T. E., Hodge, R. D., et al. (2018). [Transcriptomic and morphophysiological evidence for a specialized human cortical GABAergic cell type](https://doi.org/10.1038/s41593-018-0205-2). Nature Neuroscience, 21(9), 1185–1195."
near: [action-potential, synapse, dendrite, integrate-and-fire]
og_image: https://modelsofmind.com/assets/img/glossary/card-neuron.png
og_image_alt: "Neuron, how a nerve cell differs from a neuron in AI"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/neuron.liquid %}

## Three parts

**Dendrites** are branches on which other cells leave their signals. There may be thousands of such contacts.

**The cell body** gathers everything that has come from the branches. Some signals push the cell towards an answer, others hold it back.

**The axon** is a single long fibre along which the answer goes. In the cortex it may be shorter than a millimetre, and the one that runs from the spinal cord to the toes is about a metre long.

The answer is always the same, a short electric pulse of about a thousandth of a second. It is called an [action potential](/glossary/action-potential/) or a spike. A neuron can’t say “a little louder”, it can only send pulses more often. Between cells the signal is carried by chemicals, and this place is called a [synapse](/glossary/synapse/).

## How many there are

For a long time textbooks wrote of 100 billion neurons. In 2009 a group from Brazil counted them in a new way. They turned brain tissue into an even suspension, counted the nuclei in small samples and multiplied. It came to 86 billion.

There was a surprise too. Only 19% of the neurons are in the cortex, the part we think with, although it makes up most of the mass of the brain. The greater part is in the [cerebellum](/glossary/cerebellum/), where the cells are tiny and packed tightly.

## The neuron and its copy in AI

| | Living neuron | Neuron in a network |
|---|---|---|
| Receives | pulses at different moments | a list of numbers |
| Does | adds up, with a threshold and time | multiplies by weights and adds up |
| Gives | pulses | one number |
| Learns | by changing its contacts | by changing its weights |
| Works at | up to a few hundred pulses a second | as fast as the chip allows |

The artificial neuron was invented in 1943, when little was known about real cells. Since then they have turned out to be far more complicated. In 2021 David Beniaguev and his colleagues tried to teach a deep network to repeat the behaviour of a single cell from the cortex, more exactly of a detailed model of it. One layer wasn’t enough. Between five and eight were needed. The reason was mostly in the [dendrites](/glossary/dendrite/), which do calculations of their own.

## They are not all alike

There are hundreds of types of neurons. Pyramidal cells pass signals over long distances. Interneurons work nearby and mostly hold their neighbours back. Without them activity would spread like a fire. In 2018 a type was described in the human cortex that had never been seen in mice. It was named the rosehip, since its endings resemble the fruit.
