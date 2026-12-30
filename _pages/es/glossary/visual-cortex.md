---
layout: term
permalink: /es/glossary/visual-cortex/
term: visual-cortex
title: "Corteza visual"
aka: "Visual cortex, V1"
seo_title: "Corteza visual, donde el cerebro arma la imagen"
seo_description: "La corteza visual descompone la imagen en bordes y la vuelve a armar. El hallazgo de Hubel y Wiesel, por qué solo es nítido el centro de la mirada, con Python."
answer: "La corteza visual es el área de la parte posterior del cerebro que recibe las señales de los ojos. Su primera parte, V1, encuentra en la imagen pequeños bordes y rayas. Las áreas siguientes arman formas, colores, movimiento y objetos enteros. Casi la mitad de su espacio está dedicada al centro de la mirada, una pequeña parte de lo que vemos."
lessons:
  - url: /blog/2026/cognitive-science-04-ventral-stream/
    why: "Por qué áreas pasa una imagen hasta que el cerebro reconoce un objeto"
sources:
  - "HUBEL, D. H., & WIESEL, T. N. (1959). [Receptive fields of single neurones in the cat's striate cortex](https://doi.org/10.1113/jphysiol.1959.sp006308). Journal of Physiology, 148, 574–591."
  - "HUBEL, D. H., & WIESEL, T. N. (1962). [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex](https://doi.org/10.1113/jphysiol.1962.sp006837). Journal of Physiology, 160, 106–154."
  - "Horton, J. C., & Hoyt, W. F. (1991). [The representation of the visual field in human striate cortex. A revision of the classic Holmes map](https://doi.org/10.1001/archopht.1991.01080060080030). Archives of Ophthalmology, 109(6), 816–824."
  - "Zihl, J., von Cramon, D., & Mai, N. (1983). [Selective disturbance of movement vision after bilateral brain damage](https://doi.org/10.1093/brain/106.2.313). Brain, 106 (Pt 2), 313–340."
near: [receptive-field, ventral-stream, convolution, blindsight]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-visual-cortex.png
og_image_alt: "Corteza visual, donde el cerebro arma la imagen"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/visual-cortex.liquid %}

## El borde de un vidrio

En 1958 David Hubel y Torsten Wiesel le mostraban puntos a un gato y escuchaban por un altavoz una célula de su corteza visual. La célula calló durante horas. De pronto, mientras cambiaban una placa de vidrio, crepitó como una ametralladora. El punto no tenía nada que ver. La célula había respondido a la sombra del borde del vidrio, una línea fina que se movía por la pantalla.

Resultó que cada célula de V1 responde a una línea de cierta inclinación en cierto lugar. A una le gustan las verticales, a su vecina las un poco inclinadas. En 1981 los dos científicos recibieron el Premio Nobel por este trabajo.

## Un mapa en el que el centro es enorme

Los puntos vecinos de lo que usted ve llegan a puntos vecinos de V1. Es decir, en la corteza hay un mapa del campo visual. Pero está muy estirado. En 1991 Jonathan Horton y William Hoyt obtuvieron una fórmula para él a partir de las lesiones de sus pacientes.

```python
from math import log

def cortex(edge):
    """The area for the field of view from the centre to the edge, in degrees, by the formula of Horton and Hoyt."""
    return log((edge + 0.75) / 0.75) + 0.75 / (edge + 0.75) - 1

whole = cortex(90)
start = 0
for edge, what in ((2.5, "a word under the gaze"), (10, "a page around it"), (30, "a desk"), (90, "everything else")):
    print(f"{start:4.1f}–{edge:4.1f} degrees  {what:22s} {(cortex(edge) - cortex(start)) / whole:4.0%} of the cortex, {(edge**2 - start**2) / 90**2:6.2%} of the view")
    start = edge
```

<pre class="gl-out gl-told" markdown="0"><code> 0.0– 2.5 degrees  a word under the gaze   18% of the cortex,  0.08% of the view
 2.5–10.0 degrees  a page around it        27% of the cortex,  1.16% of the view
10.0–30.0 degrees  a desk                  26% of the cortex,  9.88% of the view
30.0–90.0 degrees  everything else         28% of the cortex, 88.89% of the view</code></pre>

*Degrees* son los grados desde el centro de la mirada; *a word under the gaze*, una palabra bajo la mirada; *a page around it*, la página que la rodea; *a desk*, un escritorio; *everything else*, todo lo demás; *of the cortex*, la parte de V1; *of the view*, la parte del campo visual. Una palabra bajo la mirada ocupa menos de una milésima de la imagen, y sin embargo trabaja en ella el 18% de V1. La fórmula toma el campo visual como un círculo, así que son proporciones aproximadas.

Es fácil comprobarlo. Mire esta palabra e intente leer, sin mover los ojos, lo que está diez palabras más adelante. No lo logrará. No lo notamos porque los ojos saltan a un lugar nuevo unas tres veces por segundo.

## Áreas y más áreas

De V1 la señal sigue hacia decenas de otras áreas. Un camino lleva a las sienes, y allí el cerebro reconoce rostros y cosas. Tiene su propia página, la [vía ventral](/glossary/ventral-stream/). El otro lleva hacia arriba y ayuda a ver dónde están las cosas y a alcanzarlas.

Qué pasa cuando se pierde un eslabón lo mostró una paciente descrita en 1983. Tras un derrame cerebral veía bien los colores y los rostros, pero no veía el movimiento. Cuando servía té, el líquido le parecía congelado y no lograba detenerse a tiempo. Un auto que estaba lejos aparecía de pronto al lado.

## Qué tiene en común con una red neuronal

Una [red convolucional](/glossary/convolution/) entrenada para reconocer fotografías llega por sí sola a casi lo mismo. Su primera capa se llena de detectores de bordes con distintas inclinaciones. Las capas siguientes hallan texturas, partes y objetos enteros.

El parecido no es completo. Una red habitual ve toda la imagen con la misma nitidez y transmite la señal solo hacia adelante. La corteza visual recibe de las áreas superiores tantas señales como de las inferiores. Le indican qué puede esperar.
