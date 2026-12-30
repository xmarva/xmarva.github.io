---
layout: term
permalink: /es/glossary/gradient/
term: gradient
title: "Gradiente"
aka: "Gradient, vector de derivadas parciales"
seo_title: "Qué es el gradiente y cómo guía a una red neuronal"
seo_description: "El gradiente es una lista de derivadas, una por cada peso. Apunta hacia donde el error crece más rápido. Con un modelo pequeño en Python, paso a paso."
answer: "El gradiente es una lista de derivadas, una por cada número que se puede cambiar. Dice en qué dirección crece más rápido una cantidad y cuán empinada es la subida. Si usted está en una ladera con niebla, el gradiente apunta directo cuesta arriba, y yendo al revés se baja lo más rápido posible. Entrenar una red neuronal es calcular una y otra vez el gradiente de su error y dar pequeños pasos en contra."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Qué hace un modelo con el gradiente en cada paso del entrenamiento"
sources:
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
  - "Baydin, A. G., Pearlmutter, B. A., Radul, A. A., & Siskind, J. M. (2018). [Automatic differentiation in machine learning: a survey](https://arxiv.org/abs/1502.05767). Journal of Machine Learning Research, 18(153), 1–43."
near: [derivative, gradient-descent, backpropagation, gradient-clipping]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-gradient.png
og_image_alt: "Qué es el gradiente y cómo guía a una red neuronal"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/gradient.liquid %}

## Una ladera con niebla

Usted está en una pendiente y no ve más allá de sus pies. Quiere bajar. Puede dar un pequeño paso al este y notar cuánto ha subido o bajado, y luego hacer lo mismo hacia el norte. Dos números bastan para saber cuál es el camino más empinado desde ese lugar.

Esos dos números son el gradiente. Si un paso al este lo sube 3 centímetros y un paso al norte, 4, el gradiente es [3, 4]. Es un [vector](/glossary/vector/), así que tiene dirección, el camino hacia arriba, y longitud, lo empinado que es. Aquí la longitud es 5.

En una fórmula es una lista de [derivadas](/glossary/derivative/) parciales.

$$\nabla f = \left[ \frac{\partial f}{\partial x_1}, \frac{\partial f}{\partial x_2}, \dots \right]$$

El signo $$\nabla$$ se llama nabla y se lee «el gradiente de». Cada fracción dice con qué rapidez cambia $$f$$ cuando se mueve un número y los demás se quedan quietos.

## Dos pesos y cuatro días

Enseñemos a un modelo diminuto a predecir cuántas tareas hace una persona en un día según las horas de sueño y las tazas de café. Los datos son inventados y solo hay cuatro días. El modelo multiplica cada uno de los dos números por su peso y los suma. El error es la media de los cuadrados de los fallos.

```python
import numpy as np

# hours of sleep, cups of coffee -> how many tasks were done
days = np.array([[8, 1], [5, 3], [7, 2], [4, 1]])
tasks = np.array([10, 9, 10, 5])

def error(weights):
    return ((days @ weights - tasks) ** 2).mean()

weights = np.array([0.0, 0.0])
for step in range(4):
    gradient = 2 * days.T @ (days @ weights - tasks) / len(tasks)
    print(f"error {error(weights):6.2f}   weights {weights.round(2)}   gradient {gradient.round(1)}")
    weights = weights - 0.01 * gradient
```

<pre class="gl-out" markdown="0"><code>error  76.50   weights [0. 0.]   gradient [-107.5  -31. ]
error   3.01   weights [1.08 0.31]   gradient [-18.4  -6.6]
error   0.76   weights [1.26 0.38]   gradient [-2.9 -2.4]
error   0.67   weights [1.29 0.4 ]   gradient [-0.2 -1.6]</code></pre>

En cada línea están el error (*error*), los dos pesos (*weights*) y el gradiente. Al principio los dos pesos son cero, el modelo siempre responde 0 y el error es 76,5. El gradiente es [−107,5; −31]. Los dos números son negativos, así que el error baja cuando los pesos crecen. Sin contar el signo, el primero es mayor, de modo que ahora importa más el peso del sueño.

Después los pesos dan un pequeño paso en contra del gradiente. El gradiente se multiplica por 0,01, y ese factor se llama [tasa de aprendizaje](/glossary/learning-rate/). Tras un paso el error es 3,01, y tras tres, 0,67. El gradiente también se acorta, porque cerca del fondo el terreno es más plano.

## El gradiente de una red grande

Un modelo con 7000 millones de pesos tiene un gradiente de 7000 millones de números, y en cada paso hace falta uno nuevo. Hallar cada uno con un pequeño movimiento aparte obligaría a ejecutar la red 7000 millones de veces. La [retropropagación](/glossary/backpropagation/) los encuentra todos en una sola pasada del final al principio, y cuesta más o menos lo mismo que unas pocas ejecuciones normales.

Hay otro ahorro. El gradiente se calcula con una pequeña porción de ejemplos y solo es aproximado. Es el [descenso de gradiente estocástico](/glossary/stochastic-gradient-descent/).

## Qué puede salir mal

El gradiente solo habla del lugar donde usted está. No ve si detrás de la próxima colina hay un valle más profundo. Tampoco dice qué longitud debe tener el paso. Si el paso es demasiado largo, se salta el valle.

En las redes profundas el gradiente puede apagarse casi hasta cero en su camino por las capas, o volverse enorme de repente. En el primer caso ayudan las [conexiones residuales](/glossary/residual-connection/), y en el segundo, el [recorte](/glossary/gradient-clipping/).
