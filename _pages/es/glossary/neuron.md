---
layout: term
permalink: /es/glossary/neuron/
term: neuron
title: "Neurona"
aka: "Neuron, célula nerviosa"
seo_title: "Neurona, la célula nerviosa y su diferencia con la IA"
seo_description: "Una neurona reúne señales de miles de células, las suma y transmite la suya. Sus partes, cuántas hay en el cerebro y en qué se diferencian las de la IA."
answer: "Una neurona es una célula que recibe señales de otras células, las suma y, si hay suficientes, envía una señal propia. Por estas células pasa todo lo que vemos, recordamos y hacemos. En el cerebro humano hay unos 86 000 millones. Las neuronas de las redes artificiales se inventaron como una copia suya, aunque muy simplificada."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Qué hace una neurona viva y qué tomó de ella la neurona de una red"
sources:
  - "Azevedo, F. A., Carvalho, L. R., Grinberg, L. T., et al. (2009). [Equal numbers of neuronal and nonneuronal cells make the human brain an isometrically scaled-up primate brain](https://doi.org/10.1002/cne.21974). Journal of Comparative Neurology, 513(5), 532–541."
  - "Beniaguev, D., Segev, I., & London, M. (2021). [Single cortical neurons as deep artificial neural networks](https://doi.org/10.1016/j.neuron.2021.07.002). Neuron, 109(17), 2727–2739.e3."
  - "Boldog, E., Bakken, T. E., Hodge, R. D., et al. (2018). [Transcriptomic and morphophysiological evidence for a specialized human cortical GABAergic cell type](https://doi.org/10.1038/s41593-018-0205-2). Nature Neuroscience, 21(9), 1185–1195."
near: [action-potential, synapse, dendrite, integrate-and-fire]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-neuron.png
og_image_alt: "Neurona, la célula nerviosa y su diferencia con la IA"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/neuron.liquid %}

## Tres partes

**Las dendritas** son ramas en las que otras células dejan sus señales. Puede haber miles de estos contactos.

**El cuerpo celular** reúne todo lo que llega de las ramas. Unas señales empujan a la célula hacia una respuesta y otras la frenan.

**El axón** es una única fibra larga por la que sale la respuesta. En la corteza puede medir menos de un milímetro, y el que va de la médula espinal a los dedos del pie mide cerca de un metro.

La respuesta es siempre la misma, un breve pulso eléctrico de una milésima de segundo. Se llama [potencial de acción](/glossary/action-potential/) o espiga. Una neurona no puede decir «un poco más fuerte», solo puede enviar pulsos con más frecuencia. Entre las células la señal la llevan sustancias químicas, y ese lugar se llama [sinapsis](/glossary/synapse/).

## Cuántas hay

Durante mucho tiempo los manuales hablaron de 100 000 millones de neuronas. En 2009 un grupo de Brasil las contó de otra manera. Convirtieron el tejido del cerebro en una suspensión uniforme, contaron los núcleos en pequeñas muestras y multiplicaron. Salieron 86 000 millones.

También hubo una sorpresa. Solo el 19% de las neuronas está en la corteza, con la que pensamos, aunque esta forma la mayor parte de la masa del cerebro. La mayoría vive en el [cerebelo](/glossary/cerebellum/), donde las células son diminutas y están muy apretadas.

## La neurona y su copia en la IA

| | Neurona viva | Neurona de una red |
|---|---|---|
| Recibe | pulsos en momentos distintos | una lista de números |
| Hace | suma, con un umbral y con tiempo | multiplica por pesos y suma |
| Da | pulsos | un número |
| Aprende | cambiando sus contactos | cambiando sus pesos |
| Velocidad | hasta unos cientos de pulsos por segundo | lo que permita el procesador |

La copia se propuso en 1943, cuando se sabía poco de las células reales. Desde entonces han resultado ser mucho más complicadas. En 2021 David Beniaguev y sus colegas intentaron enseñar a una red profunda, hecha de varias capas de neuronas artificiales, a repetir el comportamiento de una sola célula de la corteza, o más bien de un modelo detallado de ella. Con una capa no bastó. Hicieron falta entre cinco y ocho. La razón estaba sobre todo en las [dendritas](/glossary/dendrite/), que hacen cálculos propios.

## No son todas iguales

Hay cientos de tipos de neuronas. Las células piramidales llevan señales a gran distancia. Las interneuronas trabajan cerca y sobre todo frenan a sus vecinas; sin ellas la actividad se extendería como un incendio. En 2018 se describió en la corteza humana un tipo que nunca se había visto en ratones. Lo llamaron «escaramujo», porque sus terminaciones se parecen a ese fruto de la rosa silvestre.
