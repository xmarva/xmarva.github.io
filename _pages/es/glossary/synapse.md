---
layout: term
permalink: /es/glossary/synapse/
term: synapse
title: "Sinapsis"
aka: "Synapse, contacto sináptico"
seo_title: "Sinapsis, el contacto por el que hablan las neuronas"
seo_description: "Una sinapsis es un contacto donde una célula nerviosa pasa una señal a otra. Por qué se pierden señales ahí y qué comparte con los pesos de la IA."
answer: "Una sinapsis es un contacto por el que una célula nerviosa pasa una señal a otra. Entre las células hay un hueco estrecho, y la señal lo cruza con ayuda de sustancias químicas. Las sinapsis pueden ser fuertes o débiles, y su fuerza cambia con la experiencia. Así aprende el cerebro. En las redes neuronales ese mismo papel lo tienen los pesos."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Cuánto puede cambiar un solo contacto y qué aprende una neurona"
sources:
  - "Bartol, T. M., Bromer, C., Kinney, J., et al. (2015). [Nanoconnectomic upper bound on the variability of synaptic plasticity](https://doi.org/10.7554/eLife.10778). eLife, 4, e10778."
  - "Fatt, P., & Katz, B. (1952). [Spontaneous subthreshold activity at motor nerve endings](https://doi.org/10.1113/jphysiol.1952.sp004735). Journal of Physiology, 117(1), 109–128."
  - "Branco, T., & Staras, K. (2009). [The probability of neurotransmitter release: variability and feedback control at single synapses](https://doi.org/10.1038/nrn2634). Nature Reviews Neuroscience, 10(5), 373–383."
near: [neurotransmitter, long-term-potentiation, neuron, quantization]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-synapse.png
og_image_alt: "Sinapsis, el contacto por el que hablan las neuronas"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/synapse.liquid %}

## Al otro lado del hueco

Un pulso eléctrico corre por el axón y llega al final. Más allá hay un hueco de unas 20 millonésimas de milímetro, y el pulso no puede saltarlo.

En el extremo del axón hay vesículas diminutas llenas de moléculas de un [neurotransmisor](/glossary/neurotransmitter/). El pulso abre compuertas para el calcio, el calcio hace que algunas vesículas se fundan con la pared, y las moléculas salen. Cruzan el hueco y las atrapan los receptores del otro lado. Un receptor abre un canal, y el voltaje de la segunda célula se mueve un poco hacia arriba o hacia abajo.

Todo el viaje dura alrededor de un milisegundo. Un contacto mueve el voltaje una fracción de milivoltio, así que tienen que trabajar juntos varias decenas para que una célula responda.

## Un contacto que calla a menudo

Sería natural pensar que la señal pasa siempre. En realidad las vesículas se abren al azar, y en muchos contactos del cerebro eso ocurre menos de la mitad de las veces. Tomemos un 30% y veamos qué puede hacer una célula.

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

*Contacts* es la cantidad de contactos, y *signals that got through*, la proporción de señales que pasaron. Por un solo contacto se pierden siete señales de cada diez. Pero dos células suelen estar unidas por varios contactos a la vez, y con diez casi no se pierde nada. Así sale un trabajo fiable de piezas poco fiables.

Bernard Katz dio con las vesículas a principios de los años cincuenta, cuando vio que el voltaje de un músculo en reposo saltaba de vez en cuando siempre el mismo pequeño escalón. Cada escalón era una vesícula que se había abierto sola.

## Cómo cambia un contacto

Si un contacto se usa a menudo y con éxito, aparecen en él más receptores y crece. Se llama [potenciación a largo plazo](/glossary/long-term-potentiation/). Los contactos que no hacen falta se debilitan y desaparecen.

¿Con cuánta exactitud se puede ajustar la fuerza? En 2015 Thomas Bartol y sus colegas midieron sinapsis con un microscopio electrónico. Tuvieron la suerte de encontrar parejas, dos contactos entre las mismas dos células, que habían vivido la misma historia. Los tamaños de cada pareja eran casi iguales. De ahí salieron 26 niveles de fuerza distinguibles, unos 4,7 bits por contacto.

Se parece a cómo se comprimen hoy los modelos de IA. Sus pesos, los números que hacen de sinapsis, se entrenan con 16 bits y se guardan con 4, y el modelo apenas empeora. Más en la página sobre la [cuantización](/glossary/quantization/).

## Sinapsis y pesos

Un peso es el número por el que una red neuronal multiplica una señal, una copia de la fuerza de una sinapsis. Pero hay diferencias importantes. Un peso puede ser hoy positivo y mañana negativo, mientras que una sinapsis o excita o frena. Un peso actúa siempre; una sinapsis, según el azar. Y un peso lo cambia un algoritmo común que conoce el error de toda la red, mientras que una sinapsis solo sabe lo que ocurre cerca de ella.
