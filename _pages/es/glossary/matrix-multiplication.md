---
layout: term
permalink: /es/glossary/matrix-multiplication/
term: matrix-multiplication
title: "Multiplicación de matrices"
aka: "Matrix multiplication, matmul, producto matricial"
seo_title: "Multiplicación de matrices con ejemplo, fila por columna"
seo_description: "La multiplicación de matrices forma una tabla nueva a partir de dos. Cómo se cruzan fila y columna, por qué importa el orden y qué hacen las tarjetas gráficas."
answer: "La multiplicación de matrices forma una tabla nueva a partir de dos. Cada número de ella es el producto escalar de una fila de la primera tabla y una columna de la segunda, es decir, se multiplican por parejas y se suman. La primera tabla debe ser tan ancha como alta es la segunda. El orden importa, así que A por B y B por A suelen dar respuestas distintas. Las redes neuronales pasan la mayor parte del tiempo en esta única operación."
lessons:
  - url: /blog/2026/math-for-ml-02-matrix-multiplication/
    why: "Cuatro maneras de leer un producto de matrices y lo que cambia un par de paréntesis"
  - url: /blog/2024/lora-algorithm-for-llms/
    why: "Qué le hace una matriz a un vector, con imágenes"
sources:
  - "Strassen, V. (1969). [Gaussian elimination is not optimal](https://doi.org/10.1007/BF02165411). Numerische Mathematik, 13, 354–356."
  - "Fawzi, A., Balog, M., Huang, A., et al. (2022). [Discovering faster matrix multiplication algorithms with reinforcement learning](https://doi.org/10.1038/s41586-022-05172-4). Nature, 610, 47–53."
  - "Boyd, S., & Vandenberghe, L. (2018). [Introduction to applied linear algebra](https://web.stanford.edu/~boyd/vmls/). Cambridge University Press."
near: [matrix, dot-product, flash-attention, memory-wall]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-matrix-multiplication.png
og_image_alt: "Multiplicación de matrices con ejemplo, fila por columna"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/matrix-multiplication.liquid %}

## Dos personas en un café

Dos personas piden el desayuno. Ana toma dos cafés y un cruasán, Blas toma un café y tres vasos de jugo. Es una tabla de dos filas y tres columnas. Hay una segunda tabla con el precio y las calorías de cada cosa.

¿Cuánto paga cada uno y cuántas calorías recibe? Para la cuenta de Ana se toma su fila, 2, 1, 0, y la columna de precios, 3, 2, 4. Dos cafés a 3 son 6, un cruasán es 2 y ningún jugo es 0. En total son 8. Los otros tres números se calculan igual.

```python
import numpy as np

# rows: two people, columns: coffee, croissant, juice
orders = np.array([[2, 1, 0],
                   [1, 0, 3]])
# rows: coffee, croissant, juice, columns: price, calories
goods = np.array([[3, 5],
                  [2, 270],
                  [4, 110]])

print(orders @ goods)
print("shapes", orders.shape, "@", goods.shape, "=", (orders @ goods).shape)

turn = np.array([[0, -1], [1, 0]])
stretch = np.array([[2, 0], [0, 1]])
print("stretch, then turn", (turn @ stretch).tolist())
print("turn, then stretch", (stretch @ turn).tolist())
```

<pre class="gl-out" markdown="0"><code>[[  8 280]
 [ 15 335]]
shapes (2, 3) @ (3, 2) = (2, 2)
stretch, then turn [[0, -1], [2, 0]]
turn, then stretch [[0, -2], [1, 0]]</code></pre>

En el código, *orders* son los pedidos y *goods*, los precios y las calorías. Las dos primeras líneas de la salida son la respuesta. Ana paga 8 y recibe 280 calorías, Blas paga 15 y recibe 335.

## Qué tablas se pueden multiplicar

La palabra *shapes* de la salida indica el tamaño de las tablas, primero las filas y luego las columnas. Una tabla de 2 × 3 se multiplicó por una de 3 × 2, y el resultado es de 2 × 2.

Los dos números del medio tienen que coincidir. Aquí son tres, porque la primera tabla contiene pedidos de tres cosas y la segunda da los precios de esas mismas tres. Los números de los extremos dan el tamaño de la respuesta, dos personas y dos preguntas.

## Por qué importa el orden

Una matriz también puede [mover puntos](/glossary/matrix/), por ejemplo estirar una imagen o girarla. El producto de dos matrices así hace las dos cosas de una vez.

El final de la salida muestra qué pasa si se cambia el orden. *Stretch, then turn* («estirar y luego girar») y *turn, then stretch* («girar y luego estirar») son tablas distintas. Es fácil comprobarlo con una hoja de papel. Si se estira una foto hacia la derecha y luego se gira en ángulo recto, queda alta. Si primero se gira y luego se estira hacia la derecha, queda ancha.

En la fórmula, la acción que va primero se escribe a la derecha. Por eso en el código «estirar y luego girar» es `turn @ stretch`.

## Por qué las computadoras se construyen para esto

En una red neuronal una página entera de texto pasa por una capa como una sola tabla. Si la página tiene 1024 tokens, es decir, palabras o trozos de palabras, y cada uno se describe con 768 números, la tabla de 1024 × 768 se multiplica por los pesos de la capa, una tabla de 768 × 3072 con los números que la red ha aprendido. Son más de dos mil millones de multiplicaciones, y un modelo grande tiene muchos pasos así.

Ninguna de esas cuentas espera a las demás, porque cada celda de la respuesta se puede calcular por separado. Una tarjeta gráfica tiene miles de pequeñas unidades de cálculo que trabajan al mismo tiempo, y por eso es mucho más rápida en esto que un procesador común.

Para multiplicar dos tablas de 2 × 2 hacen falta ocho multiplicaciones. En 1969 Volker Strassen encontró una manera de hacerlo con siete, y desde entonces se buscan caminos aún más cortos. En 2022 el programa AlphaTensor, de DeepMind, descubrió varios nuevos para tablas de otros tamaños.
