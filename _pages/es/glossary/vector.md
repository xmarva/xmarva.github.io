---
layout: term
permalink: /es/glossary/vector/
term: vector
title: "Vector"
aka: "Una lista de números, una flecha en el espacio"
seo_title: "Qué es un vector en machine learning, con ejemplos"
seo_description: "Un vector es una lista de números que también se dibuja como una flecha. Cómo se suman y se comparan, con colores en Python y palabras de un modelo."
answer: "Un vector es una lista de números escritos en un orden fijo. Un lugar en un mapa son dos números, un color en una pantalla son tres, y una palabra dentro de un modelo de lenguaje son varios cientos. La misma lista se puede dibujar como una flecha, así que un vector tiene longitud y dirección. Los vectores se pueden sumar, estirar y comparar. Así trabaja un modelo con palabras, imágenes y canciones."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Cómo las palabras se vuelven vectores dentro de un modelo de lenguaje"
sources:
  - "Boyd, S., & Vandenberghe, L. (2018). [Introduction to applied linear algebra](https://web.stanford.edu/~boyd/vmls/). Cambridge University Press."
  - "Mikolov, T., Yih, W., & Zweig, G. (2013). [Linguistic regularities in continuous space word representations](https://aclanthology.org/N13-1090/). NAACL-HLT, 746–751."
near: [dot-product, matrix, norm, embedding]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-vector.png
og_image_alt: "Qué es un vector en machine learning, con ejemplos"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/vector.liquid %}

## Una lista que también es una flecha

Imagine un campo de casillas. Usted camina 3 casillas a la derecha y 1 hacia arriba. Ese camino se puede escribir con dos números, [3, 1]. El primero siempre significa «a la derecha» y el segundo siempre «hacia arriba», así que el orden importa, y [1, 3] es otro camino.

Si une el inicio y el final con una línea recta, obtiene una flecha. La lista y la flecha son dos maneras de escribir el mismo vector.

Dos vectores del mismo tamaño se suman número a número. Los caminos [3, 1] y [1, 3] juntos dan [4, 4]. Es la flecha que va del inicio del primer camino al final del segundo.

Un vector también se puede multiplicar por un número. El vector [3, 1] por 2 es [6, 2]. Tiene la misma dirección y el doble de longitud. Un signo menos delante del número da la vuelta a la flecha.

## Los colores como vectores

Una pantalla forma cada color con luz roja, verde y azul. La intensidad de cada una es un número de 0 a 255. Por eso un color es un vector de tres números. El rojo es [255, 0, 0], y el amarillo, [255, 255, 0].

Hagamos cuentas con colores. En las páginas web hay 148 colores con nombre propio, y para cada resultado el programa buscará el más cercano.

```python
import numpy as np
from matplotlib.colors import CSS4_COLORS, to_rgb

names = list(CSS4_COLORS)
colors = np.array([to_rgb(name) for name in names]) * 255

def nearest(vector):
    distances = np.sqrt(((colors - vector) ** 2).sum(axis=1))
    return names[distances.argmin()]

red = np.array([255, 0, 0])
yellow = np.array([255, 255, 0])
navy = np.array([0, 0, 128])

print("red + yellow, halved ", (red + yellow) / 2, nearest((red + yellow) / 2))
print("half of yellow       ", yellow * 0.5, nearest(yellow * 0.5))
print("from navy to red     ", red - navy)
print("distance navy to red ", np.linalg.norm(red - navy).round(1))
```

<pre class="gl-out" markdown="0"><code>red + yellow, halved  [255.  127.5   0. ] darkorange
half of yellow        [127.5 127.5   0. ] olive
from navy to red      [ 255    0 -128]
distance navy to red  285.3</code></pre>

La primera línea (*red + yellow, halved*) es la suma del rojo y el amarillo dividida entre dos. Queda justo a mitad de camino entre ellos, y el color con nombre más cercano es el naranja oscuro, *darkorange*. En la segunda (*half of yellow*) todos los números del amarillo se reducen a la mitad. Sale el verde oliva, *olive*, porque es la misma mezcla con la mitad de luz.

La tercera línea es la diferencia de dos vectores. Muestra cómo llegar de uno a otro. Para pasar del azul marino (*navy*) al rojo (*red*) hay que añadir 255 de rojo y quitar 128 de azul.

La última línea es la distancia (*distance*) entre esos dos colores, es decir, la longitud de la diferencia. Para hallarla se elevan los números al cuadrado, se suman y se saca la raíz, como en el teorema de Pitágoras. Del mismo modo encuentra el programa el nombre más cercano.

## Las palabras como vectores

Un color recibe sus tres números de la intensidad de la luz. Una palabra no tiene números así, de modo que el modelo debe aprenderlos. En la versión pequeña de GPT-2 cada token, es decir, una palabra o un trozo de palabra, es un vector de 768 números. Nadie decide qué significa cada uno. El entrenamiento los cambia poco a poco, hasta que las palabras que se usan de forma parecida tienen vectores parecidos. Un vector así se llama [embedding](/glossary/embedding/).

En 2013 Tomas Mikolov, Wen-tau Yih y Geoffrey Zweig mostraron que las direcciones entre esos vectores también tienen significado. El camino de «hombre» a «mujer» resultó casi igual que el de «rey» a «reina».

## Cómo se comparan los vectores

Hay dos maneras habituales. Una es la distancia entre las puntas de las flechas, como con los colores de arriba. La otra es el [producto escalar](/glossary/dot-product/), un solo número que es grande cuando dos flechas miran al mismo lado. Si la longitud de las flechas no debe influir, el producto escalar se divide entre las dos longitudes, y así se obtiene la [similitud del coseno](/glossary/cosine-similarity/).
