---
layout: term
permalink: /es/glossary/ventral-stream/
term: ventral-stream
title: "Vía ventral"
aka: "Ventral stream, vía visual ventral, la vía del «qué»"
seo_title: "Vía ventral, cómo reconoce las cosas el cerebro"
seo_description: "La vía ventral es el camino del cerebro por el que reconocemos lo que vemos. Sus etapas, de las líneas a los rostros, y qué comparte con las redes neuronales."
answer: "La vía ventral es el camino del cerebro por el que reconocemos lo que tenemos delante, una taza, una palabra o el rostro de un amigo. Empieza en la parte posterior de la cabeza y va hacia delante por la cara inferior del cerebro. En el comienzo de ese camino las células responden a cosas sencillas, como una línea con cierto ángulo, y en su final, a objetos enteros y rostros, estén donde estén. Todo el recorrido dura una o dos décimas de segundo. Otro camino, la vía dorsal, ayuda a alargar la mano y tomar el objeto."
draw:
  label: "Áreas de la vía ventral por orden. V1 líneas, V2 textura, V4 curvas de un contorno, IT objetos enteros y rostros."
  cells:
    - { name: "V1", cells: ["+líneas con ángulo"] }
    - { name: "V2", cells: ["+textura"] }
    - { name: "V4", cells: ["+curvas del contorno"] }
    - { name: "IT", cells: ["+objetos, rostros"] }
  note: "A qué responden las células en las áreas de la vía ventral, de la primera (V1, en la parte posterior de la cabeza) a la última (IT, en la sien). Cada área siguiente mira un trozo mayor de la imagen."
lessons:
  - url: /blog/2026/cognitive-science-04-ventral-stream/
    why: "Experimentos clásicos con la visión de gatos y monos, repetidos en una red neuronal"
sources:
  - "Goodale, M. A., & Milner, A. D. (1992). [Separate visual pathways for perception and action](https://doi.org/10.1016/0166-2236%2892%2990344-8). Trends in Neurosciences, 15(1), 20–25."
  - "Goodale, M. A., Milner, A. D., Jakobson, L. S., & Carey, D. P. (1991). [A neurological dissociation between perceiving objects and grasping them](https://doi.org/10.1038/349154a0). Nature, 349, 154–156."
  - "Yamins, D. L. K., Hong, H., Cadieu, C. F., et al. (2014). [Performance-optimized hierarchical models predict neural responses in higher visual cortex](https://doi.org/10.1073/pnas.1403112111). PNAS, 111(23), 8619–8624."
near: [receptive-field, face-cells, texture-bias, vision-transformer]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-ventral-stream.png
og_image_alt: "Vía ventral, cómo reconoce las cosas el cerebro"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## De las líneas a los rostros

Del ojo la señal llega al área V1, en la parte posterior de la cabeza. Sus células ven trozos diminutos de la imagen y responden a líneas y bordes. Después vienen V2 y V4, donde las células responden a texturas y a las curvas de un contorno. La última área se llama corteza temporal inferior, o IT. Aquí hay células que responden a una mano o a un [rostro](/glossary/face-cells/).

En cada paso ocurren dos cosas. Las células miran un trozo mayor de la imagen, y cada vez les importa menos dónde está exactamente el objeto. Así reconocemos una taza a la izquierda y a la derecha, de cerca y de lejos.

Todo es muy rápido. Si a unas personas se les muestra una foto durante 0,02 segundos, pueden decir si hay en ella un animal, y según las mediciones de la actividad eléctrica el cerebro sabe la respuesta a los 0,15 segundos más o menos.

## Qué se gana al no depender del lugar

Veámoslo con un programa y una tarea sencilla. En un campo de 9 × 9 puntos hay una de tres letras, T, L o X. El programa vio cada letra una sola vez, en el centro. Después tiene que reconocerla en cualquier otro lugar del campo.

```python
import numpy as np

letters = {"T": ["###", ".#.", ".#."], "L": ["#..", "#..", "###"], "X": ["#.#", ".#.", "#.#"]}
def place(name, row, column):                             # a letter in some place of a field of 9 x 9 dots
    field = np.zeros((9, 9), int)
    field[row:row + 3, column:column + 3] = [[c == "#" for c in line] for line in letters[name]]
    return field

def early(field):                                         # the beginning: which dots are light, and where
    return field.flatten()

def late(field):                                          # the end: is there such a shape anywhere
    found = []
    for name in letters:
        shape = place(name, 0, 0)[:3, :3] * 2 - 1
        found.append(max((field[r:r + 3, c:c + 3] * shape).sum() for r in range(7) for c in range(7)))
    return np.array(found)

for title, look in (("early area", early), ("late area", late)):
    seen = {name: look(place(name, 3, 3)) for name in letters}            # each letter was seen once, in the middle
    right = [min(seen, key=lambda s: np.abs(look(place(name, r, c)) - seen[s]).sum()) == name
             for name in letters for r in range(7) for c in range(7) if (r, c) != (3, 3)]
    print(f"{title:12} recognised in other places {np.mean(right):4.0%}")
```

<pre class="gl-out" markdown="0"><code>early area   recognised in other places  33%
late area    recognised in other places 100%</code></pre>

El área temprana (*early area*) recordó qué puntos ocupaba la letra. Cuando la letra se mueve, los puntos son otros, y solo se reconoce el 33% (*recognised in other places*, «reconocidas en otros lugares»), lo mismo que al azar entre tres letras. El área tardía (*late area*) hace otra pregunta, si hay una figura así en algún lugar del campo. Reconoce todas las letras, pero no puede decir dónde están.

En el cerebro hay muchos pasos entre estas dos formas, y el cambio es gradual.

## La segunda vía

En 1982 Leslie Ungerleider y Mortimer Mishkin describieron dos caminos de la visión. El ventral, por abajo, averigua *qué* es algo, y el dorsal, por arriba, *dónde* está.

En 1991 Melvyn Goodale y David Milner estudiaron a una paciente conocida como D. F., cuya vía ventral había sido dañada por una intoxicación con monóxido de carbono. No podía decir con qué ángulo estaba girada una ranura parecida a la de un buzón. Pero cuando le pedían que metiera en ella una tarjeta, su mano la giraba bien. Así que la vía dorsal guía los movimientos, y puede hacerlo aunque la persona no sea capaz de describir lo que ve.

## El parecido con las redes neuronales

Las redes convolucionales, programas que reconocen fotos, están construidas de forma parecida. Tienen capas que trabajan una tras otra, y cada una abarca un trozo mayor de la imagen. En 2014 Daniel Yamins, James DiCarlo y sus colegas mostraron que el parecido no es solo exterior. Cuanto mejor reconocía objetos una red, mejor predecían sus últimas capas las respuestas de las células del área IT de un mono. Nadie había enseñado a las redes a parecerse a un cerebro.

Más tarde ese vínculo se rompió. Las redes más nuevas reconocen fotos mejor que las anteriores, pero ya no predicen mejor las células. Además, muchas redes se apoyan más en la [textura](/glossary/texture-bias/), y las personas, en la forma.
