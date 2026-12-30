---
layout: term
permalink: /es/glossary/place-cells/
term: place-cells
title: "Células de lugar"
aka: "Place cells"
seo_title: "Células de lugar, cómo sabe el cerebro dónde está"
seo_description: "Las células de lugar del hipocampo solo responden en cierto punto de una habitación. Cómo se hallaron, cómo un programa lee en ellas la posición de una rata."
answer: "Las células de lugar son células nerviosas del hipocampo, y cada una se activa solo cuando el animal está en cierto punto. Juntas forman un mapa del entorno. Por sus señales se puede saber dónde está el animal sin verlo. En otra habitación las mismas células forman otro mapa."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "Cómo encuentra un animal el camino y qué aprenden de ello los programas"
sources:
  - "O'Keefe, J., & Dostrovsky, J. (1971). [The hippocampus as a spatial map. Preliminary evidence from unit activity in the freely-moving rat](https://doi.org/10.1016/0006-8993(71)90358-1). Brain Research, 34(1), 171–175."
  - "Wilson, M. A., & McNaughton, B. L. (1993). [Dynamics of the hippocampal ensemble code for space](https://doi.org/10.1126/science.8351520). Science, 261(5124), 1055–1058."
  - "Ekstrom, A. D., Kahana, M. J., Caplan, J. B., et al. (2003). [Cellular networks underlying human spatial navigation](https://doi.org/10.1038/nature01964). Nature, 425(6954), 184–188."
near: [grid-cells, hippocampus, population-coding, memory-consolidation]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-place-cells.png
og_image_alt: "Células de lugar, cómo sabe el cerebro dónde está"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/place-cells.liquid %}

## Una célula a la que le gusta un rincón

En 1971 John O’Keefe y Jonathan Dostrovsky registraban células sueltas en el [hipocampo](/glossary/hippocampus/) de una rata que caminaba libremente. Una célula callaba en toda la habitación y solo respondía en cierto rincón. Su vecina respondía junto a la pared. Casi no importaba qué hacía allí la rata ni, a menudo, hacia dónde miraba.

O’Keefe comprendió que esas células forman un mapa. En 2014 recibió por ello el Premio Nobel, junto con May-Britt y Edvard Moser, que habían hallado las [células de rejilla](/glossary/grid-cells/).

## Leer una posición en las señales

Si cada célula representa su lugar, se puede ir en sentido contrario. Aquí hay 80 células cuyos lugares están repartidos por una habitación. Miramos las señales de medio segundo y tomamos el promedio de los lugares. Cuantas más señales da una célula, más pesa su lugar.

```python
import numpy as np

rng = np.random.default_rng(1)
places = rng.uniform(0, 100, size=(80, 2))              # 80 cells, each one has its place in a room of 100 by 100 cm

def activity(rat):
    """How many signals each cell gives in half a second: many near its place, almost none far away."""
    distance = np.linalg.norm(places - rat, axis=1)
    return rng.poisson(8 * np.exp(-(distance / 15) ** 2 / 2))

misses = []
for name, rat in (("by the door", (10, 20)), ("in the middle", (50, 55)), ("by the food", (85, 70))):
    a = activity(np.array(rat))
    guess = a @ places / a.sum()                        # the average of the places, busy cells count for more
    print(f"{name:14s} the rat is at {rat}, the cells say ({guess[0]:.0f}, {guess[1]:.0f}), {np.count_nonzero(a)} of 80 active")
```

<pre class="gl-out gl-told" markdown="0"><code>by the door    the rat is at (10, 20), the cells say (22, 24), 17 of 80 active
in the middle  the rat is at (50, 55), the cells say (50, 54), 28 of 80 active
by the food    the rat is at (85, 70), the cells say (83, 69), 20 of 80 active</code></pre>

*By the door* es junto a la puerta; *in the middle*, en el medio; *by the food*, junto a la comida; *the rat is at*, dónde está la rata; *the cells say*, qué dicen las células; *active*, cuántas están activas. En el medio de la habitación y junto a la comida el error es de uno o dos centímetros. Junto a la puerta, de unos doce. Más allá de la pared no hay lugares, así que el promedio se corre hacia el centro de la habitación. En 1993 Matthew Wilson y Bruce McNaughton lo hicieron con registros reales de 73 a 148 células y pudieron seguir el recorrido de una rata.

## Otra habitación, otro mapa

Cuando la rata entra en otra habitación, el mapa cambia. Una célula a la que le gustaba el rincón ahora responde en el centro o calla del todo. El mapa nuevo se estabiliza en minutos. Cuando la rata vuelve a la primera habitación, vuelve también el anterior.

Así que las células no pertenecen para siempre a ciertos lugares. Se parecen más a letras con las que se arman palabras distintas. Quizá por eso la misma parte del cerebro hace falta para la [memoria de los sucesos](/glossary/episodic-memory/).

## Las personas también las tienen

A algunas personas con epilepsia grave les colocan electrodos finos en el cerebro antes de una operación. En 2003 unos pacientes así jugaron a conducir un taxi por una ciudad virtual. En su hipocampo se hallaron células que respondían en ciertos lugares de la ciudad.

En los programas también aparecen células parecidas. En una red que se entrena para predecir dónde estará tras el próximo paso suelen surgir unidades que responden a lugares. Nadie se lo pide. Parece que un mapa es simplemente una forma cómoda de resolver esa tarea.
