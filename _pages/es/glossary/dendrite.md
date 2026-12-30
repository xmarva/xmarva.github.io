---
layout: term
permalink: /es/glossary/dendrite/
term: dendrite
title: "Dendrita"
aka: "Dendrite, árbol dendrítico"
seo_title: "Dendrita, la rama de la neurona que también calcula"
seo_description: "Las dendritas son las ramas por las que una neurona recibe señales. En 2020 se vio que resuelven XOR, algo que una neurona artificial sola no puede."
answer: "Una dendrita es una rama de una célula nerviosa por la que esta recibe señales de otras. Una neurona tiene muchas, y juntas se parecen a la copa de un árbol. Durante mucho tiempo se creyó que eran simples cables que llevan al cuerpo de la célula. Hoy se sabe que las ramas hacen cálculos propios. Por eso una sola neurona viva puede hacer lo que en la IA requiere una pequeña red."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Cómo las ramas hacen a una neurona más potente que una artificial"
sources:
  - "Gidon, A., Zolnik, T. A., Fidzinski, P., et al. (2020). [Dendritic action potentials and computation in human layer 2/3 cortical neurons](https://doi.org/10.1126/science.aax6239). Science, 367(6473), 83–87."
  - "Poirazi, P., Brannon, T., & Mel, B. W. (2003). [Pyramidal neuron as two-layer neural network](https://doi.org/10.1016/S0896-6273(03)00149-1). Neuron, 37(6), 989–999."
  - "Xu, T., Yu, X., Perlik, A. J., et al. (2009). [Rapid formation and selective stabilization of synapses for enduring motor memories](https://doi.org/10.1038/nature08389). Nature, 462(7275), 915–919."
near: [neuron, synapse, action-potential, sparse-coding]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-dendrite.png
og_image_alt: "Dendrita, la rama de la neurona que también calcula"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/dendrite.liquid %}

## Más que un cable

Una neurona artificial suma todas sus entradas y compara el total con un umbral. Es la copia de una célula cuyas ramas solo transmiten señales.

Pero en la membrana de una dendrita también hay compuertas que dejan pasar partículas con carga eléctrica, como en un [axón](/glossary/action-potential/). Si varios contactos vecinos se activan a la vez, las compuertas se abren y la rama añade una señal fuerte propia. Los mismos contactos repartidos por ramas distintas no producen ese efecto.

Así que la célula decide primero en cada rama y solo después en su cuerpo. En 2003 Panayiota Poirazi y sus colegas mostraron en un modelo detallado que una célula piramidal, uno de los tipos de neurona más comunes, se comporta como una pequeña red de dos capas.

## Una de las dos, pero no ambas

Hay un problema antiguo en el que fracasa la neurona artificial más simple. Tiene que responder a una señal o a otra, pero callar cuando llegan las dos. Se llama XOR, «o exclusivo».

En 2020 Albert Gidon, Matthew Larkum y sus colegas estudiaron trozos de corteza humana extraídos en operaciones. En las dendritas encontraron señales de un tipo que no se había descrito antes. Eran más fuertes cuando el empuje apenas superaba el umbral, y se debilitaban cuando crecía.

Comparemos dos células. Para la primera probamos 15 625 combinaciones de umbral y pesos, los números que dicen cuánto cuenta cada señal.

```python
from itertools import product

inputs = [(0, 0), (0, 1), (1, 0), (1, 1)]
wanted = [0, 1, 1, 0]                               # one signal or the other, but not both

def right(cell):
    return sum(cell(a, b) == w for (a, b), w in zip(inputs, wanted))

grid = [i / 4 for i in range(-12, 13)]              # weights and thresholds from -3 to 3
simple = max(right(lambda a, b: int(w1 * a + w2 * b > t)) for w1, w2, t in product(grid, repeat=3))
print("a cell that only adds up:   ", simple, "of 4")

def branch(total):                                  # strongest at 1, weaker when the push is stronger
    return max(0, 1 - abs(total - 1))
print("a cell with a human dendrite:", right(lambda a, b: int(branch(a + b) > 0.5)), "of 4")
```

<pre class="gl-out" markdown="0"><code>a cell that only adds up:    3 of 4
a cell with a human dendrite: 4 of 4</code></pre>

*A cell that only adds up* es la célula que solo suma; *a cell with a human dendrite*, la que tiene una dendrita humana; *of 4*, de cuatro casos. La primera acierta como mucho tres casos de cuatro. Si una señal basta para responder, dos bastan con más razón. La segunda resuelve los cuatro, porque su rama calla cuando el empuje es demasiado fuerte.

En 1969 este mismo problema fue una de las razones por las que se perdió por un tiempo el interés en las redes neuronales. La solución de entonces fue añadir una segunda capa. Resultó que en la naturaleza puede bastar una rama.

## Espinas y memoria

Las dendritas están cubiertas de diminutos salientes, las espinas. Por lo general hay una [sinapsis](/glossary/synapse/) en cada una. Cuando un contacto se fortalece, su espina crece. En ratones que aprenden un movimiento nuevo aparecen espinas nuevas en pocas horas, y algunas permanecen meses.

## Por qué las redes artificiales prescinden de ellas

Una suma es fácil de calcular, y es fácil hacer muchísimas neuronas simples. Una red de varias capas puede hacer todo lo que hace una rama. Pero lo paga con más cálculos, y esta es una de las razones por las que los investigadores vuelven a mirar las dendritas. El cerebro entero gasta unos 20 vatios, y uno solo de los chips con que se entrena la IA, varios cientos.
