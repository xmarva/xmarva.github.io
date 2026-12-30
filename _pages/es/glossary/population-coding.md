---
layout: term
permalink: /es/glossary/population-coding/
term: population-coding
title: "Codificación poblacional"
aka: "Population coding, código poblacional"
seo_title: "Codificación poblacional, cómo votan juntas las células"
seo_description: "En la codificación poblacional muchas células nerviosas llevan juntas un valor. Cada una es imprecisa, pero la suma de sus votos es exacta. Un modelo en Python."
answer: "La codificación poblacional es una forma de guardar información en el cerebro en la que muchas células nerviosas llevan a la vez un mismo valor. Cada célula responde a un rango amplio y con ruido, así que por sí sola dice poco. Pero si se combinan las respuestas de todas, el resultado es exacto. Así codifica el cerebro la dirección de un movimiento, el color de un objeto y el lugar de un sonido."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Qué dicen las células sueltas y por qué se leen juntas"
sources:
  - "Georgopoulos, A. P., Schwartz, A. B., & Kettner, R. E. (1986). [Neuronal population coding of movement direction](https://doi.org/10.1126/science.3749885). Science, 233(4771), 1416–1419."
  - "Pouget, A., Dayan, P., & Zemel, R. (2000). [Information processing with population codes](https://doi.org/10.1038/35039062). Nature Reviews Neuroscience, 1(2), 125–132."
near: [motor-cortex, sparse-coding, brain-computer-interface, embedding]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-population-coding.png
og_image_alt: "Codificación poblacional, cómo votan juntas las células"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/population-coding.liquid %}

## Cada célula tiene una dirección favorita

En los años ochenta Apostolos Georgopoulos enseñó a unos monos a mover la mano hacia luces situadas alrededor. Registraba células de la [corteza motora](/glossary/motor-cortex/) una tras otra.

Cada una tenía una dirección favorita. Para una era hacia arriba; para otra, abajo a la izquierda. Pero no eran estrictas. La célula que prefería «arriba» respondía también a «arriba a la izquierda», solo que un poco menos. Por los pulsos de una sola célula no se podía saber adónde iría la mano.

Entonces dejó que cada célula votara por su dirección favorita, y cuanto más activa estaba, más pesaba su voto. La suma de los votos indicaba la dirección casi con exactitud, y lo hacía antes de que la mano se moviera.

## Cuántas células hacen falta

Construyamos un modelo. Cada célula recibe al azar una dirección favorita, y su cantidad de pulsos tiene ruido, como en un cerebro vivo.

```python
import numpy as np

rng = np.random.default_rng(0)

def guess(direction, n):
    """n cells with a favourite direction each; their pulses are noisy; every cell votes for its own direction."""
    favourite = rng.uniform(0, 2 * np.pi, n)
    pulses = rng.poisson(20 + 15 * np.cos(direction - favourite))
    votes = pulses - 20
    return np.arctan2((votes * np.sin(favourite)).sum(), (votes * np.cos(favourite)).sum())

for n in (1, 10, 100, 1000):
    errors = []
    for _ in range(2000):
        truth = rng.uniform(0, 2 * np.pi)
        miss = guess(truth, n) - truth
        errors.append(abs(np.angle(np.exp(1j * miss))))
    print(f"{n:4d} cells: mistaken by {np.degrees(np.mean(errors)):5.1f} degrees on average")
```

<pre class="gl-out" markdown="0"><code>   1 cells: mistaken by  46.7 degrees on average
  10 cells: mistaken by  12.2 degrees on average
 100 cells: mistaken by   3.8 degrees on average
1000 cells: mistaken by   1.2 degrees on average</code></pre>

*Mistaken by … degrees on average* indica los grados de error en promedio. Una célula se equivoca en 47 grados, la mitad de un ángulo recto. Diez lo bajan a 12, y cien, a 4. Con diez veces más células el error se hace unas tres veces menor. Es la misma ley por la que funcionan las encuestas; se explica en la página sobre la [ley de los grandes números](/glossary/law-of-large-numbers/).

## Qué tiene de bueno

**Es fiable.** Miles de células nerviosas mueren o callan, y no lo notamos.

**Es preciso.** El ojo distingue líneas desplazadas menos que la distancia entre sus células sensibles a la luz.

**Puede decir «no estoy seguro».** Si los votos se dispersan, el cerebro ve que la respuesta es dudosa.

## Personas que mueven un cursor con el pensamiento

Así funcionan las [interfaces cerebro-computadora](/glossary/brain-computer-interface/). Unos cien electrodos escuchan una pequeña parte de las células, un programa suma sus votos y mueve un cursor o un brazo robótico.

Algo parecido ocurre en los modelos de lenguaje. El significado de una palabra está repartido entre miles de números, y ninguno de ellos por separado significa nada definido. Se cuenta en la página sobre los [embeddings](/glossary/embedding/).
