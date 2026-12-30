---
layout: term
permalink: /es/glossary/connectome/
term: connectome
title: "Conectoma"
aka: "Connectome, mapa de conexiones del cerebro"
seo_title: "Conectoma, el mapa de todas las conexiones del cerebro"
seo_description: "Un conectoma es un mapa completo de las conexiones entre células nerviosas. Un gusano con 302 células, una mosca con 139 255 y un grano de corteza humana."
answer: "Un conectoma es un mapa de todas las conexiones de un sistema nervioso, una especie de esquema eléctrico. En él se ve qué célula está unida con cuál y con cuántos contactos. Hay mapas completos de un gusano diminuto y de la mosca de la fruta. Del ser humano hay un mapa de un trozo del tamaño de un grano y un mapa aproximado de los grandes haces que unen las regiones."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Con qué se conectan las células nerviosas y qué circula por esos vínculos"
sources:
  - "White, J. G., Southgate, E., Thomson, J. N., & Brenner, S. (1986). [The structure of the nervous system of the nematode Caenorhabditis elegans](https://doi.org/10.1098/rstb.1986.0056). Philosophical Transactions of the Royal Society B, 314(1165), 1–340."
  - "Dorkenwald, S., Matsliah, A., Sterling, A. R., et al. (2024). [Neuronal wiring diagram of an adult brain](https://doi.org/10.1038/s41586-024-07558-y). Nature, 634(8032), 124–138."
  - "Shapson-Coe, A., Januszewski, M., Berger, D. R., et al. (2024). [A petavoxel fragment of human cerebral cortex reconstructed at nanoscale resolution](https://doi.org/10.1126/science.adk4858). Science, 384(6696), eadk4858."
  - "Shiu, P. K., Sterne, G. R., Spiller, N., et al. (2024). [A Drosophila computational brain model reveals sensorimotor processing](https://doi.org/10.1038/s41586-024-07763-9). Nature, 634(8032), 210–219."
near: [neuron, synapse, cerebral-cortex, transformer]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-connectome.png
og_image_alt: "Conectoma, el mapa de todas las conexiones del cerebro"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/connectome.liquid %}

## El mapa de un gusano que llevó quince años

En 1986 John White, Sydney Brenner y sus colegas publicaron un trabajo de 340 páginas. En él estaba todo el sistema nervioso de un gusano de un milímetro, sus 302 neuronas y unos 7000 contactos. Cortaron el gusano en miles de capas finas, las fotografiaron y siguieron cada fibra a mano, con lapiceras de colores. Tardaron unos quince años.

En 2024 un equipo de cientos de personas terminó el mapa del cerebro de la mosca de la fruta. Tiene 139 255 neuronas y 50 millones de contactos. El trazado lo hicieron programas, y científicos y voluntarios corrigieron los errores. A mano habría llevado miles de años.

## Un grano de corteza humana

Ese mismo año se publicó el mapa de un milímetro cúbico de corteza humana, extraído en una operación. Contenía 57 000 células y 150 millones de contactos. Las imágenes ocuparon 1,4 petabytes, es decir, 1400 terabytes.

¿Cuánto ocuparía el cerebro entero?

```python
piece = 1.4                                         # petabytes for one cubic millimetre of the human cortex
brain = 1_200_000                                   # cubic millimetres in a human brain
total = piece * brain
print(f"the whole brain: {total / 1e6:.1f} million petabytes")
print(f"that is {total * 1000 / 20 / 1e6:.0f} million hard drives of 20 terabytes")
print(f"the worm has {302:,} nerve cells, the fly {139_255:,}, a human {86_000_000_000:,}")
print(f"a human has {86e9 / 139_255:,.0f} times more than the fly")
```

<pre class="gl-out" markdown="0"><code>the whole brain: 1.7 million petabytes
that is 84 million hard drives of 20 terabytes
the worm has 302 nerve cells, the fly 139,255, a human 86,000,000,000
a human has 617,572 times more than the fly</code></pre>

*The whole brain* es el cerebro entero en millones de petabytes; *hard drives*, los discos duros; *worm, fly, human*, la cantidad de células nerviosas del gusano, la mosca y el ser humano. Es decir, los datos de una sola persona necesitarían 84 millones de discos de 20 terabytes. Por eso los científicos piensan hacer primero el mapa de un cerebro entero de ratón.

También se habla de conectoma humano en otro sentido. Con la resonancia magnética se pueden ver en una persona viva los haces gruesos de fibras entre regiones. Es un mapa de autopistas sin calles ni casas.

## Qué se puede aprender de un mapa

En el cerebro de la mosca se halló un anillo de células que funciona como una brújula. En un programa con las mismas conexiones la actividad se mueve de verdad por el anillo cuando se le indica que la mosca gira. Otro grupo tomó el mapa del cerebro entero de la mosca, dio a todas las células la misma regla sencilla y encendió en el programa las que notan el azúcar. Entonces se activaron las células que sacan la trompa, como en una mosca real que prueba algo dulce.

## Por qué no es una copia de la mente

El mapa del gusano existe desde hace cuarenta años, y aun así nadie puede predecir del todo qué hará el gusano.

Un mapa dice quién está unido con quién. Apenas dice cuán fuerte es un contacto en este momento, qué sustancias flotan alrededor y cómo cambia una célula con la experiencia. De igual modo no basta con conocer la arquitectura de una red neuronal. Sin sus pesos no se puede decir qué responderá.
