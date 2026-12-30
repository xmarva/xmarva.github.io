---
layout: term
permalink: /es/glossary/receptive-field/
term: receptive-field
title: "Campo receptivo"
aka: "Receptive field, campo de visión de una neurona"
seo_title: "Campo receptivo, lo que ve una sola célula nerviosa"
seo_description: "Un campo receptivo es la parte de una imagen a la que responde una célula nerviosa o una unidad de una red. Cómo se halló en gatos y cómo se calcula."
answer: "Un campo receptivo es la parte de la imagen a la que responde una célula nerviosa. Una célula del ojo o del cerebro ve solo una pequeña zona de lo que tenemos delante, y la luz fuera de esa zona casi no le afecta. También tienen zonas así las unidades, es decir, los pequeños elementos de cálculo de las redes neuronales que trabajan con imágenes. Cuanto más lejos está una célula o una unidad del principio del camino que recorre la imagen, mayor es su zona y más complejo aquello a lo que responde."
draw:
  label: "Ancho de la zona que ve una unidad a distinta profundidad de la red ResNet-50. 7 puntos tras la primera capa, y 35, 91, 267 y 427 puntos tras las cuatro etapas."
  rows:
    - { name: "primera capa", width: 2, text: "7", rest: true }
    - { name: "etapa 1", width: 8, text: "35", rest: true }
    - { name: "etapa 2", width: 21, text: "91" }
    - { name: "etapa 3", width: 63, text: "267" }
    - { name: "etapa 4", width: 100, text: "427" }
  note: "Cuántos puntos de ancho tiene la zona que puede ver una unidad de ResNet-50, una red que reconoce fotos y las procesa en cuatro etapas, una tras otra. La foto mide 224 puntos de ancho, así que las últimas unidades pueden abarcarla entera."
lessons:
  - url: /blog/2026/cognitive-science-04-ventral-stream/
    why: "Campos receptivos de una red entrenada, medidos como se midieron en animales"
sources:
  - "Hubel, D. H., & Wiesel, T. N. (1959). [Receptive fields of single neurones in the cat’s striate cortex](https://doi.org/10.1113/jphysiol.1959.sp006308). The Journal of Physiology, 148(3), 574–591."
  - "Hubel, D. H., & Wiesel, T. N. (1962). [Receptive fields, binocular interaction and functional architecture in the cat’s visual cortex](https://doi.org/10.1113/jphysiol.1962.sp006837). The Journal of Physiology, 160(1), 106–154."
near: [ventral-stream, face-cells, vision-transformer, hebbian-learning]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-receptive-field.png
og_image_alt: "Campo receptivo, lo que ve una sola célula nerviosa"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Una mancha de luz y una célula

En la retina, en el fondo del ojo, hay células que responden mejor a manchas de luz pequeñas. La luz en el centro de la zona las excita, y la luz alrededor del centro las calma. En los gatos lo describió Stephen Kuffler en 1953.

Hagamos una célula así y mostrémosle manchas de luz de distinto tamaño.

```python
import numpy as np

y, x = np.mgrid[-12:13, -12:13]                             # a piece of the picture that the eye sees
distance = np.sqrt(x ** 2 + y ** 2)
bell = lambda width: np.exp(-distance ** 2 / (2 * width ** 2)) / (2 * np.pi * width ** 2)
field = bell(2.0) - 0.9 * bell(4.5)                         # light in the middle excites the cell, light around calms it

print("radius of the spot of light   answer of the cell")
for radius in (0, 1, 2, 3, 4, 6, 8, 12):
    answer = max(0, (field * (distance <= radius)).sum())
    print(f"{radius:18}   {answer:18.2f}   {'#' * round(40 * answer)}")
```

<pre class="gl-out" markdown="0"><code>radius of the spot of light   answer of the cell
                 0                 0.03   #
                 1                 0.15   ######
                 2                 0.31   #############
                 3                 0.50   ####################
                 4                 0.57   #######################
                 6                 0.46   ##################
                 8                 0.29   ############
                12                 0.13   #####</code></pre>

En la primera columna está el radio de la mancha (*radius of the spot of light*), y en la segunda, la respuesta de la célula (*answer of the cell*), que los signos # muestran como una barra. Mientras la mancha crece hasta un radio de 4, la respuesta aumenta hasta 0,57. Después la luz cae en el borde que calma a la célula, y la respuesta se debilita. Cuando todo alrededor está iluminado por igual, no queda casi nada de ella, 0,13.

Esto es útil. Una pared iluminada por igual dice poco, y al cerebro le llega de ella solo una señal débil. La información más importante viene de los lugares donde la luz pasa a oscuridad, es decir, de los bordes de las cosas.

## El experimento de Hubel y Wiesel

A finales de los años cincuenta David Hubel y Torsten Wiesel mostraban imágenes a gatos y medían la actividad de células de la corteza visual, la parte del cerebro que recibe las señales de los ojos. A las manchas redondas las células casi no respondían. La respuesta llegó por casualidad, cuando el borde de una placa de vidrio proyectó en la pantalla una sombra en forma de línea.

Resultó que esas células responden a una línea con cierto ángulo y en cierto lugar. Una prefiere las líneas verticales, otra las inclinadas. Junto a ellas hay células para las que el ángulo importa y el lugar exacto ya no. Por este trabajo recibieron en 1981 el Premio Nobel.

## El campo receptivo en una red neuronal

Una red convolucional es una red neuronal para imágenes hecha de capas que trabajan una tras otra. Cada unidad mira una ventana pequeña de la capa anterior, por ejemplo de 3 por 3 puntos. Tras dos capas así una unidad ve una ventana de 5 por 5, y tras tres, de 7 por 7.

Para que la ventana crezca más deprisa, la imagen se reduce entre las capas. Si una capa toma un punto de cada dos, un paso de la capa siguiente cubre dos puntos de la imagen original. Por eso en ResNet-50 el campo crece de 7 puntos a 427.

$$R' = R + (k - 1) \cdot j$$

Aquí $$R$$ es el ancho del campo antes de la capa y $$R'$$ es el ancho después de ella. El ancho de la ventana de la capa es $$k$$, y $$j$$ es la distancia, en puntos de la imagen, entre unidades vecinas de la capa anterior.

## Dos cosas que conviene recordar

**El campo real es menor que el calculado.** Los puntos del centro llegan a la unidad por muchos caminos, y los del borde por pocos, así que el borde influye poco. En la práctica una unidad depende sobre todo de la parte central.

**Un transformer no tiene ese límite.** En un [transformer de visión](/glossary/vision-transformer/) cada trozo de la imagen puede mirar a cualquier otro ya en la primera capa. Es una de las razones por las que necesita más ejemplos, porque nadie le ha dicho que los puntos vecinos suelen estar relacionados.
