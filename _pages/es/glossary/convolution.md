---
layout: term
permalink: /es/glossary/convolution/
term: convolution
title: "Convolución"
aka: "Convolution, capa convolucional, CNN"
seo_title: "Convolución, una ventana que recorre la imagen"
seo_description: "Una convolución desliza una pequeña ventana de pesos por los datos y busca un mismo patrón en todas partes. Bordes y desenfoque en Python, y su lugar hoy."
answer: "Una convolución es una operación en la que una pequeña ventana de números, llamados pesos, se desliza por los datos y en cada lugar da un resultado. El resultado es grande donde los datos se parecen al patrón de la ventana. En toda la imagen se usan los mismos pesos, a menudo solo nueve, así que un gato se encuentra en cualquier rincón. Con convoluciones se reconocen imágenes, se procesa el sonido y funcionan filtros de fotos como el desenfoque."
lessons:
  - url: /blog/2026/transformer-architectures-11-vit/
    why: "Cómo ve las imágenes el Vision Transformer sin convoluciones"
  - url: /blog/2026/cognitive-science-04-ventral-stream/
    why: "Qué tiene en común una red convolucional con el sistema visual del cerebro"
sources:
  - "LeCun, Y., Boser, B., Denker, J. S., et al. (1989). [Backpropagation applied to handwritten zip code recognition](https://doi.org/10.1162/neco.1989.1.4.541). Neural Computation, 1(4), 541–551."
  - "Fukushima, K. (1980). [Neocognitron: a self-organizing neural network model for a mechanism of pattern recognition unaffected by shift in position](https://doi.org/10.1007/BF00344251). Biological Cybernetics, 36(4), 193–202."
  - "Hubel, D. H., & Wiesel, T. N. (1959). [Receptive fields of single neurones in the cat’s striate cortex](https://doi.org/10.1113/jphysiol.1959.sp006308). Journal of Physiology, 148(3), 574–591."
near: [receptive-field, vision-transformer, texture-bias, fourier-transform]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-convolution.png
og_image_alt: "Convolución, una ventana que recorre la imagen"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/convolution.liquid %}

## Ocho píxeles

Tomemos una fila de ocho píxeles. El número es el brillo, 1 es oscuro y 9, claro. En el centro hay una franja clara.

Una ventana de tres pesos recorre la fila. En cada lugar los tres píxeles que tiene debajo se multiplican por los pesos y se suman.

```python
import numpy as np

row = np.array([1, 1, 1, 9, 9, 9, 1, 1])            # brightness of eight pixels

def slide(row, window):
    n = len(window)
    return [int(round((row[i:i + n] * window).sum())) for i in range(len(row) - n + 1)]

print("blur ", slide(row, np.array([1, 1, 1]) / 3))
print("edges", slide(row, np.array([-1, 0, 1])))

print("weights of a 3 by 3 window            ", 3 * 3)
print("weights of a full layer, 224 by 224   ", f"{(224 * 224) ** 2:,}")
```

<pre class="gl-out" markdown="0"><code>blur  [1, 4, 6, 9, 6, 4]
edges [0, 8, 8, 0, -8, -8]
weights of a 3 by 3 window             9
weights of a full layer, 224 by 224    2,517,630,976</code></pre>

*Blur* es desenfoque, *edges*, bordes, y las dos últimas líneas son la cantidad de pesos de una ventana y de una capa completa. La primera ventana toma un tercio de cada píxel, es decir, halla su media. El salto brusco de 1 a 9 se ha convertido en una pendiente suave de 1, 4, 6, 9. Así funciona el desenfoque en los editores de fotos.

La segunda ventana le resta el píxel izquierdo al derecho. Donde el brillo no cambia da cero. En el borde izquierdo de la franja sale 8, y en el derecho, −8. Es decir, esta ventana busca bordes.

El código es el mismo. Solo han cambiado los pesos de la ventana.

## En una imagen

En una imagen la ventana es un pequeño cuadrado, por ejemplo de 3 por 3, y recorre las filas y las columnas.

$$y_{i,j} = \sum_{a} \sum_{b} w_{a,b}\; x_{i+a,\; j+b}$$

Aquí $$x$$ es la imagen, $$i$$ y $$j$$, la fila y la columna, $$a$$ y $$b$$, el lugar dentro de la ventana, $$w$$, sus pesos, e $$y$$, el resultado, una nueva imagen que muestra dónde se halló el patrón.

Antes las personas inventaban estas ventanas. En una red neuronal los pesos los elige el entrenamiento. En una capa suele haber decenas de ventanas, y cada una encuentra algo propio.

## Pocos pesos

Las dos últimas líneas de la salida comparan dos maneras de procesar una imagen de 224 por 224 píxeles. Si cada salida se conecta con todos los píxeles, hacen falta 2500 millones de pesos. Una ventana de 3 por 3 tiene nueve.

Es posible gracias a dos suposiciones sobre el mundo. Los píxeles vecinos están más relacionados que los lejanos. Y un objeto sigue siendo el mismo en cualquier lugar de la imagen. Mientras las suposiciones se cumplen, la red necesita muchos menos ejemplos.

## Cómo sale un gato de los bordes

Una ventana de 3 por 3 ve muy poco. Pero la segunda capa mira los resultados de la primera y abarca 5 por 5 píxeles, y la tercera, 7 por 7. La región de la imagen que influye en una neurona se llama su [campo receptivo](/glossary/receptive-field/). Las primeras capas encuentran bordes; las siguientes, esquinas y texturas, y las profundas, ojos, ruedas y caras.

La idea se tomó del cerebro. En 1959 David Hubel y Torsten Wiesel describieron células de la corteza visual del gato que responden a bordes con cierta inclinación en una zona pequeña. En 1980 Kunihiko Fukushima construyó una red con este principio, y en 1989 Yann LeCun entrenó una para leer códigos postales escritos a mano.

## Y ahora

En 2012 una red convolucional, AlexNet, ganó con gran ventaja el concurso ImageNet, y empezó el auge actual. Hoy el [Vision Transformer](/glossary/vision-transformer/) compite con las convoluciones, porque conecta enseguida partes lejanas de una imagen. Pero las suposiciones sobre los vecinos siguen siendo útiles, y las convoluciones trabajan en los teléfonos, en las imágenes médicas y en los [modelos de difusión](/glossary/diffusion-model/).
