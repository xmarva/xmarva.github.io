---
layout: term
permalink: /es/glossary/matrix/
term: matrix
title: "Matriz"
aka: "Matrix, una tabla de números, transformación lineal"
seo_title: "Qué es una matriz y qué hace en una red neuronal"
seo_description: "Una matriz es una tabla de números que puede estirar, girar e inclinar una imagen. Cómo multiplicar un punto por ella, con Python, y los pesos de una red."
answer: "Una matriz es una tabla de números con filas y columnas. Puede guardar datos, por ejemplo una foto, donde cada número es el brillo de un punto. También puede ser una instrucción que convierte un vector en otro, y entonces estira, gira o inclina una imagen entera de una vez. Casi todo lo que ha aprendido una red neuronal se guarda en tablas así."
lessons:
  - url: /blog/2026/math-for-ml-02-matrix-multiplication/
    why: "Qué hace una matriz con el plano y por qué importa el orden de dos matrices"
  - url: /blog/2024/lora-algorithm-for-llms/
    why: "Qué hace una matriz, con imágenes, y cómo la corrige LoRA"
sources:
  - "Boyd, S., & Vandenberghe, L. (2018). [Introduction to applied linear algebra](https://web.stanford.edu/~boyd/vmls/). Cambridge University Press."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [matrix-multiplication, vector, matrix-rank, eigenvectors]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-matrix.png
og_image_alt: "Qué es una matriz y qué hace en una red neuronal"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/matrix.liquid %}

## Una tabla que mueve puntos

Tomemos un punto en una hoja cuadriculada, 2 casillas a la derecha de la esquina y 1 hacia arriba. Se escribe [2, 1]. Una matriz de dos filas y dos columnas lo convierte en otro punto.

$$\begin{bmatrix} 1 & 0{,}5 \\ 0 & 1 \end{bmatrix} \begin{bmatrix} 2 \\ 1 \end{bmatrix} = \begin{bmatrix} 1 \cdot 2 + 0{,}5 \cdot 1 \\ 0 \cdot 2 + 1 \cdot 1 \end{bmatrix} = \begin{bmatrix} 2{,}5 \\ 1 \end{bmatrix}$$

Cada fila de la matriz da un número de la respuesta. El primer número de la fila se multiplica por el primero del punto, el segundo por el segundo, y los productos se suman. El punto se ha movido media casilla a la derecha y sigue a la misma altura.

Ahora movamos las cuatro esquinas de una bandera, de 2 casillas de ancho y 1 de alto, con tres tablas distintas.

```python
import numpy as np

corners = np.array([[0, 0], [2, 0], [2, 1], [0, 1]])   # a flag 2 by 1

tables = {
    "stretch": np.array([[1.5, 0], [0, 1]]),
    "turn": np.array([[0, -1], [1, 0]]),
    "slant": np.array([[1, 0.5], [0, 1]]),
}
for name, table in tables.items():
    moved = [table @ corner for corner in corners]
    print(name, [tuple(point.tolist()) for point in moved])
```

<pre class="gl-out" markdown="0"><code>stretch [(0.0, 0.0), (3.0, 0.0), (3.0, 1.0), (0.0, 1.0)]
turn [(0, 0), (0, 2), (-1, 2), (-1, 0)]
slant [(0.0, 0.0), (2.0, 0.0), (2.5, 1.0), (0.5, 1.0)]</code></pre>

En cada línea de la salida están los nuevos lugares de las cuatro esquinas. La primera tabla, *stretch* («estirar»), multiplica por 1,5 todas las distancias hacia la derecha, y la bandera pasa a medir 3 casillas de ancho. La segunda, *turn* («girar»), la gira en ángulo recto, y queda de pie sobre el lado corto. La tercera, *slant* («inclinar»), mueve cada punto a la derecha la mitad de su altura, así que la parte de abajo se queda en su sitio y la de arriba se desplaza.

Hay una forma rápida de leer una tabla así. Su primera columna es el lugar adonde va el punto [1, 0], un paso a la derecha. La segunda es el lugar adonde va [0, 1], un paso hacia arriba. En la tabla del giro la primera columna es 0 y 1, es decir, un paso a la derecha se ha convertido en un paso hacia arriba.

## Lo que una matriz no puede hacer

Las líneas rectas siguen siendo rectas, las paralelas siguen siendo paralelas y el punto [0, 0] no se mueve. Una matriz no puede doblar una hoja de papel. A esto se le llama transformación lineal.

Dos movimientos así seguidos son otra vez un solo movimiento del mismo tipo. Para una red neuronal sería un límite serio, porque cien tablas seguidas se podrían sustituir por una sola. Por eso las redes ponen entre las tablas un doblez sencillo, una [función de activación](/glossary/activation-functions/).

## Las matrices en una red neuronal

Una capa de la red recibe un vector y entrega otro. En la versión pequeña de GPT-2 uno de los pasos convierte un vector de 768 números en uno de 3072. Para eso necesita una matriz de 768 × 3072, que son 2 359 296 números. Esos números se llaman pesos. Al principio son aleatorios, y el entrenamiento los cambia hasta que la red da buenas respuestas.

Toda la GPT-2 pequeña tiene unos 124 millones de pesos, y casi todos están en tablas así. Cuando se dice que un modelo tiene 70 000 millones de parámetros, se habla de los números de sus matrices.

## Las matrices como datos

Una foto en blanco y negro también es una matriz. La fila y la columna dicen dónde está el punto, y el número dice cuánto brilla. Una tabla de películas y espectadores con una nota en cada celda también lo es. Con ella se pueden hacer las mismas operaciones, y así encuentra la [SVD](/glossary/svd/) parecidos ocultos en los datos.
