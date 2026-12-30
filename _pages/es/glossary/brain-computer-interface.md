---
layout: term
permalink: /es/glossary/brain-computer-interface/
term: brain-computer-interface
title: "Interfaz cerebro-computadora"
aka: "Brain-computer interface, BCI, interfaz neuronal"
seo_title: "Interfaz cerebro-computadora, mover un cursor con la mente"
seo_description: "Una interfaz cerebro-computadora convierte señales de células nerviosas en movimientos de un cursor o en palabras. Cómo aprende y qué logran ya los pacientes."
answer: "Una interfaz cerebro-computadora es un aparato que registra las señales del cerebro y las convierte en órdenes para una computadora, un brazo robótico o una voz. Se hace ante todo para personas cuyo cerebro funciona pero cuyo cuerpo no obedece. La traducción la hace un programa que aprendió con las señales de esa persona."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "Qué tienen en común las áreas del lenguaje del cerebro y un modelo de lenguaje"
sources:
  - "Hochberg, L. R., Serruya, M. D., Friehs, G. M., et al. (2006). [Neuronal ensemble control of prosthetic devices by a human with tetraplegia](https://doi.org/10.1038/nature04970). Nature, 442(7099), 164–171."
  - "Hochberg, L. R., Bacher, D., Jarosiewicz, B., et al. (2012). [Reach and grasp by people with tetraplegia using a neurally controlled robotic arm](https://doi.org/10.1038/nature11076). Nature, 485(7398), 372–375."
  - "Willett, F. R., Kunz, E. M., Fan, C., et al. (2023). [A high-performance speech neuroprosthesis](https://doi.org/10.1038/s41586-023-06377-x). Nature, 620(7976), 1031–1036."
  - "Card, N. S., Wairagkar, M., Iacobacci, C., et al. (2024). [An Accurate and Rapidly Calibrating Speech Neuroprosthesis](https://doi.org/10.1056/NEJMoa2314132). New England Journal of Medicine, 391(7), 609–618."
  - "Kunz, E. M., Abramovich Krasa, B., Kamdar, F., et al. (2025). [Inner speech in motor cortex and implications for speech neuroprostheses](https://doi.org/10.1016/j.cell.2025.06.015). Cell, 188(17), 4658–4673."
  - "MIT Technology Review (2026). [Brain-computer interface trials are taking off](https://www.technologyreview.com/2026/06/19/1139270/)."
near: [motor-cortex, eeg, population-coding, linear-regression]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-brain-computer-interface.png
og_image_alt: "Interfaz cerebro-computadora, mover un cursor con la mente"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/brain-computer-interface.liquid %}

## El camino del deseo al movimiento

Cuando usted quiere mover una mano, las células de la [corteza motora](/glossary/motor-cortex/) dan señales, que bajan por la médula espinal hasta los músculos. Si la médula está dañada, las señales no tienen adónde ir. Pero siguen ahí. Una persona paralizada desde hace años imagina un movimiento, y las células responden casi como antes.

Por eso se ponen electrodos sobre la corteza o dentro de ella. La rejilla más conocida es un cuadrado de cuatro por cuatro milímetros con 96 agujas. Cada una oye una o varias células. Las señales van a una computadora, que deduce qué movimiento quiere la persona.

## Cómo aprende un programa a entender las células

Primero hay una lección. Un cursor se mueve por la pantalla, y la persona imagina que lo lleva. El programa mira qué células se activan más con cada movimiento. Una prefiere ir a la derecha, otra hacia arriba, y cada una se equivoca. Juntas dan una buena respuesta, y a esto se le llama [código poblacional](/glossary/population-coding/).

En el caso más sencillo basta una [regresión lineal](/glossary/linear-regression/) común, que calcula cuánto debe pesar el voto de cada célula.

```python
import numpy as np

rng = np.random.default_rng(0)
cells = rng.normal(size=(96, 2))                                # how each of 96 cells reacts to a wish to go right and up

def activity(wish):
    return cells @ wish + rng.normal(size=96)                   # every cell is noisy

# lesson: the person imagines movements that are shown on the screen, and the program looks at the cells
wishes = rng.normal(size=(300, 2))
seen = np.array([activity(w) for w in wishes])
decoder = np.linalg.lstsq(seen, wishes, rcond=None)[0]          # ordinary linear regression

for name, wish in (("right", (1, 0)), ("up", (0, 1)), ("left and down", (-1, -1))):
    x, y = activity(np.array(wish)) @ decoder
    print(f"wants to go {name:14s} {wish}   the cursor goes ({x:.1f}, {y:.1f})")
```

<pre class="gl-out" markdown="0"><code>wants to go right          (1, 0)   the cursor goes (1.0, -0.2)
wants to go up             (0, 1)   the cursor goes (0.0, 0.8)
wants to go left and down  (-1, -1)   the cursor goes (-1.0, -0.8)</code></pre>

*Wants to go* es adónde quiere ir la persona, y *the cursor goes*, adónde va el cursor. *Right, up, left and down* son derecha, arriba, izquierda y abajo. Nadie le dijo al programa qué significa cada una de las 96 células. Lo dedujo de trescientos ejemplos, y ahora lleva el cursor casi adonde la persona quiere.

## Qué logran ya los pacientes

En 2006 un hombre paralizado movió así un cursor, abrió correos en una pantalla de práctica y encendió un televisor. En 2012 una mujer paralizada desde hacía muchos años tomó una botella con un brazo robótico y bebió café sola.

Después llegó el habla. Una persona con ELA, una enfermedad en la que los músculos dejan poco a poco de obedecer, intenta decir una frase. Los labios apenas se mueven, pero la corteza les envía órdenes. En 2023 esas órdenes se convirtieron en texto a 62 palabras por minuto, con un error en casi una de cada cuatro. En 2024, con otro paciente, ya eran correctas el 97,5% de las palabras de un vocabulario de 125 000. Una computadora las decía con una voz parecida a la suya de antes de la enfermedad.

Aquí participa también un modelo de lenguaje. Las células indican más o menos qué sonidos se querían decir, y el modelo elige las palabras que forman una frase probable.

## ¿Lee los pensamientos?

Estos aparatos escuchan las áreas que controlan la mano o la boca. Captan sobre todo un intento de moverse o de decir algo. Pero en 2025 se halló en esas mismas áreas también un rastro del habla interior, es decir, de las palabras que uno dice para sí. Por eso los investigadores proponen protecciones, por ejemplo una frase clave sin la cual el programa no descifra esa habla.

También hay gorros con electrodos que se ponen sin operación. Usan un [EEG](/glossary/eeg/), que es mucho menos exacto. Con ellos se puede elegir una letra o una dirección, pero despacio.

Los implantes tienen sus propias dificultades. Hace falta una operación del cerebro, el tejido alrededor de las agujas cambia con el tiempo, y hay que volver a enseñar al programa. Según una estimación de mediados de 2026, en todo el mundo hay solo unas 150 personas con estos electrodos.
