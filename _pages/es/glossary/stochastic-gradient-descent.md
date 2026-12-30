---
layout: term
permalink: /es/glossary/stochastic-gradient-descent/
term: stochastic-gradient-descent
title: "Descenso de gradiente estocástico"
aka: "SGD, stochastic gradient descent, descenso por minilotes"
seo_title: "Descenso de gradiente estocástico, aprender por muestras"
seo_description: "El descenso de gradiente estocástico mide la pendiente con unos pocos ejemplos al azar y da el paso enseguida. En Python se ve cuántos datos ahorra."
answer: "El descenso de gradiente estocástico es una manera de entrenar un modelo con pequeñas porciones de datos al azar. Para hallar la dirección exacta habría que recorrer todos los ejemplos antes de cada paso. Aquí se toman unos pocos, se halla la dirección aproximada y se da el paso enseguida. Cada paso es un poco inexacto, pero se pueden dar muchos miles. Así se entrenan casi todas las redes modernas."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Cómo recibe un modelo los datos por porciones al entrenar"
sources:
  - "Robbins, H., & Monro, S. (1951). [A stochastic approximation method](https://doi.org/10.1214/aoms/1177729586). The Annals of Mathematical Statistics, 22(3), 400–407."
  - "Keskar, N. S., Mudigere, D., Nocedal, J., Smelyanskiy, M., & Tang, P. T. P. (2016). [On large-batch training for deep learning: generalization gap and sharp minima](https://arxiv.org/abs/1609.04836). ICLR 2017."
near: [gradient-descent, momentum, adam, learning-rate]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-stochastic-gradient-descent.png
og_image_alt: "Descenso de gradiente estocástico, aprender por muestras"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/stochastic-gradient-descent.liquid %}

## Una encuesta en vez de un censo

Para saber qué piensa un país no se le pregunta cada vez a todos los habitantes. Se le pregunta a mil personas al azar, y la respuesta es bastante buena. El [gradiente](/glossary/gradient/) del error se puede medir igual. Es una media de todos los ejemplos, y una media se puede estimar con una pequeña muestra al azar.

La palabra «estocástico» significa aquí «aleatorio». La muestra se llama lote (*batch*), y una pasada por todos los datos se llama época.

## Cuánto se ahorra

Tomemos 100 000 ejemplos y un modelo que tiene que aprender un solo número, un peso cuyo valor correcto es 3. Empezamos en cero y contamos cuántos ejemplos hay que leer hasta que el peso quede a menos de 0,1 de la respuesta.

```python
import numpy as np

rng = np.random.default_rng(0)
x = rng.normal(size=100_000)
y = 3 * x + rng.normal(size=100_000)       # the right answer is 3

for batch in (100_000, 100, 1):
    rng = np.random.default_rng(1)
    weight, seen = 0.0, 0
    while abs(weight - 3) > 0.1:
        chosen = rng.integers(0, len(x), batch) if batch < len(x) else slice(None)
        slope = 2 * ((weight * x[chosen] - y[chosen]) * x[chosen]).mean()
        weight -= 0.02 * slope
        seen += batch
    print(f"examples in a step {batch:6}   examples read before the answer {seen:>9,}")
```

<pre class="gl-out" markdown="0"><code>examples in a step 100000   examples read before the answer 8,300,000
examples in a step    100   examples read before the answer     8,900
examples in a step      1   examples read before the answer        89</code></pre>

*Examples in a step* es la cantidad de ejemplos en un paso, y *examples read before the answer*, los leídos hasta llegar a la respuesta.

El número de pasos es casi igual en los tres casos, de 83 a 89. Pero cuando cada paso recorre todos los datos, se leen 8,3 millones de ejemplos. Con porciones de cien son 8900, y de uno en uno, solo 89. Una dirección aproximada resultó suficiente, porque el paso siguiente la corrige.

Esta tarea es muy sencilla, y en las reales el ruido de un solo ejemplo estorba más. Por eso se elige algo intermedio, desde unas decenas hasta varios miles de ejemplos por lote. Una tarjeta gráfica procesa un lote entero casi tan rápido como un solo ejemplo.

## Qué hace el ruido

Cerca del fondo los pasos no se calman. La dirección es distinta cada vez, y los pesos siguen temblando alrededor del mejor lugar. Para que se asienten, hacia el final del entrenamiento se reduce la [tasa de aprendizaje](/glossary/learning-rate/).

A veces ese mismo ruido es útil. Saca los pesos de las hondonadas poco profundas y los aparta de las [sillas de montar](/glossary/saddle-point/). También hay indicios de que los lotes pequeños llevan a soluciones que funcionan mejor con datos nuevos. En 2016 Nitish Keskar y sus colegas compararon lotes pequeños y grandes y lo observaron en varias redes.

## De dónde viene

En 1951 Herbert Robbins y Sutton Monro describieron cómo buscar una respuesta cuando cada medición tiene un error aleatorio. Demostraron que la búsqueda llega al lugar correcto si los pasos se reducen de una manera adecuada. En el aprendizaje automático la idea se volvió indispensable cuando hubo demasiados datos para recorrerlos antes de cada paso.

Hoy el método simple se usa poco en los modelos grandes. Se le añaden el [momento](/glossary/momentum/) y un tamaño de paso propio para cada peso, y así resulta [Adam](/glossary/adam/).
