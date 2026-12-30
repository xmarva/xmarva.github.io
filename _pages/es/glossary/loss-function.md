---
layout: term
permalink: /es/glossary/loss-function/
term: loss-function
title: "Función de pérdida"
aka: "Loss function, función de costo, función objetivo"
seo_title: "Qué es una función de pérdida y por qué importa elegirla"
seo_description: "Una función de pérdida reúne todos los errores de un modelo en un número que el entrenamiento reduce. Un ejemplo en Python con dos aplicaciones de pizza."
answer: "Una función de pérdida reúne los errores de un modelo en un solo número. Cuanto mayor es, peor hace el modelo su trabajo. Entrenar consiste en cambiar los pesos, los números internos del modelo, para que la pérdida baje. Por eso es aquí donde las personas le dicen al modelo qué quieren de él. Si se elige mal, el modelo aprenderá con toda honestidad a hacer otra cosa."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "La función de pérdida con la que se entrena un modelo de lenguaje"
sources:
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [cross-entropy, mean-squared-error, gradient-descent, regularization]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-loss-function.png
og_image_alt: "Qué es una función de pérdida y por qué importa elegirla"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/loss-function.liquid %}

## Un número para todos los errores

Un modelo hace miles de predicciones y en cada una se equivoca de distinta manera. Para mejorarlo hay que saber si en conjunto es mejor que antes. Por eso todos los errores se reúnen en un número.

Hay muchas maneras de hacerlo, y no coinciden entre sí. Tomemos dos aplicaciones que prometen cuándo llegará una pizza.

```python
import numpy as np

# minutes until the pizza arrives: what the app promised and what happened
real = np.array([30, 25, 40, 35, 95])
app_a = np.array([32, 27, 38, 33, 40])      # good four times, one terrible miss
app_b = np.array([45, 38, 27, 48, 75])      # misses a little every time

for name, promised in (("app A", app_a), ("app B", app_b)):
    miss = promised - real
    print(name, "misses", miss)
    print("   mean of the misses  ", np.abs(miss).mean())
    print("   mean of the squares ", (miss ** 2).mean())
```

<pre class="gl-out" markdown="0"><code>app A misses [  2   2  -2  -2 -55]
   mean of the misses   12.6
   mean of the squares  608.2
app B misses [ 15  13 -13  13 -20]
   mean of the misses   14.8
   mean of the squares  226.4</code></pre>

*Misses* son los fallos en minutos, con signo menos si la pizza llegó más tarde de lo prometido. Al hacer la media no se mira el signo. Debajo están la media de los fallos (*mean of the misses*) y la media de sus cuadrados (*mean of the squares*).

La aplicación A es casi exacta en cuatro de cinco casos, pero una vez falló por 55 minutos. La B falla siempre por un cuarto de hora más o menos. Con la media de los fallos gana A, 12,6 frente a 14,8. Con la media de los cuadrados gana B, 226 frente a 608, porque al elevar al cuadrado un fallo grande pesa mucho más.

Ninguna de las dos respuestas es la única correcta. Si usted está dispuesto a perdonar un desastre raro, le conviene la primera manera. Si una noche arruinada es peor que varios retrasos pequeños, tome la segunda.

## Lo que se elige normalmente

Cuando se predice un número, la pérdida suele ser el [error cuadrático medio](/glossary/mean-squared-error/) o la media de los fallos sin signo.

Cuando el modelo elige una entre varias respuestas se usa la [entropía cruzada](/glossary/cross-entropy/). Mira qué probabilidad le dio el modelo a la respuesta correcta y lo penaliza con dureza si es cercana a cero. Con ella se entrenan los modelos de lenguaje, y para ellos la respuesta correcta es la palabra siguiente de un texto real.

También hay pérdidas especiales. En el [aprendizaje contrastivo](/glossary/contrastive-learning/) la pérdida es pequeña cuando el modelo da vectores parecidos a las parejas que se corresponden, por ejemplo una foto y su descripción, y distintos a todas las demás.

## Cómo debe ser una buena pérdida

Para entrenar con [descenso de gradiente](/glossary/gradient-descent/), la pérdida debe cambiar con suavidad cuando los pesos cambian un poco. La proporción de aciertos no sirve. Si se mueve ligeramente un peso, por lo general no cambia ni una respuesta, la proporción sigue igual y no indica hacia dónde ir. Por eso se entrena con la entropía cruzada, y la proporción de aciertos se cuenta después, para las personas.

## Cuando sale algo distinto de lo que queríamos

El modelo no sabe nada de nuestras intenciones, solo ve el número. Si la pérdida de un servicio de video cuenta minutos vistos, el modelo buscará lo que retenga a la gente frente a la pantalla, le agrade o no. En los modelos que aprenden con recompensas esto se llama [trampa a la recompensa](/glossary/reward-hacking/).

A los errores se les suele sumar algo más, una penalización por los pesos demasiado grandes. Es la [regularización](/glossary/regularization/), y ayuda al modelo a funcionar con datos nuevos.
