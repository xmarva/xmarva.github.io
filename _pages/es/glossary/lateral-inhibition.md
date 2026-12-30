---
layout: term
permalink: /es/glossary/lateral-inhibition/
term: lateral-inhibition
title: "Inhibición lateral"
aka: "Lateral inhibition"
seo_title: "Inhibición lateral, cómo el ojo hace nítidos los bordes"
seo_description: "En la inhibición lateral una célula activa frena a sus vecinas. Por eso el ojo ve los bordes más nítidos de lo que son. Las bandas de Mach y código en Python."
answer: "La inhibición lateral es una forma de conectar células nerviosas en la que cada célula activa frena a sus vecinas. Así la diferencia entre vecinas se hace mayor. El ojo la usa para destacar los bordes de las cosas, y la piel, para saber dónde exactamente la han tocado. También crea ilusiones ópticas, como las rayas claras y oscuras a lo largo de la frontera entre dos tonos de gris."
lessons:
  - url: /blog/2026/cognitive-science-04-ventral-stream/
    why: "Cómo los primeros pasos de la visión destacan los bordes"
sources:
  - "Hartline, H. K., Wagner, H. G., & Ratliff, F. (1956). [Inhibition in the eye of Limulus](https://doi.org/10.1085/jgp.39.5.651). Journal of General Physiology, 39(5), 651–673."
  - "Hartline, H. K., & Ratliff, F. (1957). [Inhibitory interaction of receptor units in the eye of Limulus](https://doi.org/10.1085/jgp.40.3.357). Journal of General Physiology, 40(3), 357–376."
  - "Kingdom, F. A. (2014). [Mach bands explained by response normalization](https://doi.org/10.3389/fnhum.2014.00843). Frontiers in Human Neuroscience, 8, 843."
near: [receptive-field, convolution, visual-cortex, softmax]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-lateral-inhibition.png
og_image_alt: "Inhibición lateral, cómo el ojo hace nítidos los bordes"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/lateral-inhibition.liquid %}

## Rayas que no existen

En 1865 el físico Ernst Mach notó algo extraño. Si se ponen juntas varias franjas grises pintadas de manera uniforme, cada una parece más clara cerca de su vecina oscura y más oscura cerca de la clara. Mire el dibujo de arriba. Si tapa las franjas vecinas con dos hojas de papel, la franja se vuelve uniforme.

Mach supuso que las células del ojo actúan unas sobre otras. No pudo comprobarlo, porque todavía no se sabía registrar una sola célula.

## Un cangrejo de ojos grandes

Noventa años después Haldan Keffer Hartline trabajaba con el cangrejo herradura, un animal marino de ojos grandes y simples. Registraba los pulsos de una sola fibra mientras la luz caía sobre una célula. Cuando iluminaba también la vecina, los pulsos de la primera se espaciaban. Cuanto más cerca estaba la vecina y más intensa era la luz, más fuerte era el efecto. En 1967 Hartline recibió el Premio Nobel.

La regla es tan simple que cabe en una línea. Cada célula resta de su propia luz un 20% de lo que recibe cada una de sus dos vecinas.

```python
light = [2] * 5 + [6] * 5                           # a dark half and a bright half

def seen(light, brake=0.2):
    """Every cell passes on its light minus a part of what its two neighbours get."""
    padded = [light[0]] + light + [light[-1]]
    return [round(padded[i] - brake * (padded[i - 1] + padded[i + 1]), 1) for i in range(1, len(light) + 1)]

print("light", light)
print("cells", seen(light))
```

<pre class="gl-out" markdown="0"><code>light [2, 2, 2, 2, 2, 6, 6, 6, 6, 6]
cells [1.2, 1.2, 1.2, 1.2, 0.4, 4.4, 3.6, 3.6, 3.6, 3.6]</code></pre>

*Light* es la luz, y *cells*, las respuestas de las células. En medio de la mitad oscura todas las respuestas son iguales, 1,2, y en la clara son 3,6. Pero junto a la frontera el lado oscuro baja a 0,4 y el claro salta a 4,4. Son las rayas de Mach.

Con todo, el ojo es solo el primer paso. En esta ilusión participan también las células del cerebro, y su causa exacta aún se discute.

## Para qué sirve

De una pared uniforme no hay nada que informar. El borde de una mesa, un escalón o una letra son mucho más importantes. El nervio óptico tiene solo alrededor de un millón de fibras para más de cien millones de células sensibles a la luz, así que conviene transmitir las diferencias.

El mismo recurso funciona en la piel. Si se la presiona con un lápiz, se hunde toda una zona, pero sentimos un punto, porque la señal más fuerte ha frenado a sus vecinas.

## En las redes neuronales

Una célula del ojo suma la luz del centro de una pequeña zona y resta la de alrededor. Cuando los ingenieros quisieron encontrar bordes en las fotografías, llegaron a la misma cuenta. En las redes que reconocen imágenes es uno de los filtros de una [convolución](/glossary/convolution/), y las redes entrenadas encuentran esos filtros por sí solas.

Hay una versión más suave de la misma competencia. [Softmax](/glossary/softmax/) convierte números en proporciones que suman uno, así que si una crece, a las demás les toca menos.
