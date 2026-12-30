---
layout: term
permalink: /es/glossary/jacobian/
term: jacobian
title: "Jacobiano"
aka: "Jacobian, matriz jacobiana, tabla de derivadas parciales"
seo_title: "Matriz jacobiana explicada con softmax en Python"
seo_description: "El jacobiano es una tabla de derivadas para una función con varias entradas y salidas. Con un radar, softmax en Python y cómo se evitan tablas enormes."
answer: "El jacobiano es una tabla de derivadas para un paso que recibe varios números y entrega varios. Cada celda dice cuánto cambia una de las salidas cuando se mueve un poco una de las entradas. Con una sola entrada y una sola salida es una derivada común. Cada capa de una red neuronal tiene una tabla así, y el entrenamiento las multiplica, pero casi nunca las escribe enteras."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Cómo vuelve el error a través de las capas de una red"
sources:
  - "Baydin, A. G., Pearlmutter, B. A., Radul, A. A., & Siskind, J. M. (2018). [Automatic differentiation in machine learning: a survey](https://arxiv.org/abs/1502.05767). Journal of Machine Learning Research, 18(153), 1–43."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [derivative, chain-rule, softmax, hessian]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-jacobian.png
og_image_alt: "Matriz jacobiana explicada con softmax en Python"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/jacobian.liquid %}

## Cuando hay muchas entradas y salidas

Una [derivada](/glossary/derivative/) basta cuando un número depende de otro. Un radar mide dos números, a qué distancia está un barco y con qué ángulo. Con ellos un programa halla otros dos, cuánto está el barco al este y cuánto al norte. Ahora hay cuatro preguntas. ¿Cómo cambia cada uno de los dos resultados si se mueve un poco la distancia, y cómo si se mueve el ángulo?

Las cuatro respuestas se escriben en una tabla de dos filas y dos columnas. Una fila corresponde a un resultado, y una columna, a una entrada. Esa tabla es el jacobiano, por el matemático alemán Carl Jacobi.

A otra distancia y con otro ángulo la tabla es distinta. Si el barco está cerca, un giro de un grado apenas lo mueve en el mapa. Si está lejos, ese mismo grado son cientos de metros.

## El jacobiano de softmax

[Softmax](/glossary/softmax/) convierte puntuaciones en probabilidades que suman 1. Tiene tantas salidas como entradas. Tomemos tres puntuaciones, 2, 1 y 0, y movamos un poco cada una por turno.

```python
import numpy as np

def softmax(scores):
    powers = np.exp(scores)
    return powers / powers.sum()

scores = np.array([2.0, 1.0, 0.0])
step = 0.0001
table = np.zeros((3, 3))
for j in range(3):
    moved = scores.copy()
    moved[j] += step
    table[:, j] = (softmax(moved) - softmax(scores)) / step

print("chances", softmax(scores).round(2))
print(table.round(2))
print("sums of the columns", abs(table.sum(axis=0)).round(2))
```

<pre class="gl-out" markdown="0"><code>chances [0.67 0.24 0.09]
[[ 0.22 -0.16 -0.06]
 [-0.16  0.18 -0.02]
 [-0.06 -0.02  0.08]]
sums of the columns [0. 0. 0.]</code></pre>

*Chances* son las probabilidades, y debajo está la tabla. La primera columna dice qué pasa si crece la primera puntuación. Su propia probabilidad crece a un ritmo de 0,22, y las otras dos bajan a un ritmo de 0,16 y 0,06. La última línea (*sums of the columns*, sumas de las columnas) muestra que los números de cada columna suman cero. Así debe ser, porque las probabilidades siempre suman 1, y si una gana, las demás pierden lo mismo.

Aquí se ve un detalle útil. Si softmax está casi seguro de una respuesta, todos los números de esta tabla son cercanos a cero. Entonces la señal apenas pasa hacia atrás, y el entrenamiento se frena. Por eso en la atención, la parte de un modelo de lenguaje que compara unas palabras con otras, las puntuaciones [se dividen entre una constante](/glossary/scaled-dot-product/) que impide que crezcan demasiado.

## Por qué nadie lo escribe entero

Tomemos una capa que trabaja con 1024 tokens, es decir, palabras o trozos de palabras, de 768 números cada uno. Tiene 786 432 entradas y otras tantas salidas. Su jacobiano tendría 618 000 millones de números, más que los pesos de la mayoría de los modelos grandes.

El entrenamiento no necesita la tabla en sí. Solo necesita su producto por un vector, la noticia del error que llega desde la capa siguiente. Para cada operación hay una regla corta que da ese producto directamente. La [retropropagación](/glossary/backpropagation/) está hecha de esas reglas, y bibliotecas como PyTorch las llaman *vector–Jacobian products*, «productos de vector por jacobiano».

La tabla completa se calcula cuando es pequeña. Por ejemplo, en robótica relaciona los giros de las articulaciones con el movimiento de la mano.
