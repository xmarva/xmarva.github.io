---
layout: term
permalink: /es/glossary/hessian/
term: hessian
title: "Hessiana"
aka: "Hessian, matriz hessiana, curvatura, segundas derivadas"
seo_title: "Matriz hessiana, o cómo la curvatura limita el paso"
seo_description: "La hessiana es una tabla de segundas derivadas que muestra cuán curvo es el error. Por qué un mismo paso sirve en un valle y falla en otro, con Python."
answer: "La hessiana es una tabla de segundas derivadas. El gradiente dice cuán empinado es el terreno, y la hessiana dice con qué rapidez cambia esa pendiente, es decir, cuán curvo es. Muestra qué tamaño puede tener un paso del entrenamiento. En un valle ancho un paso largo es seguro, y en uno estrecho ese mismo paso lo lanza a la ladera de enfrente. En las redes grandes la tabla es demasiado grande para guardarla, así que se trabaja con partes y estimaciones."
lessons:
  - url: /blog/2026/transformers-from-scratch-06-sweeps/
    why: "Cómo se elige el tamaño del paso al entrenar un modelo"
sources:
  - "Cohen, J. M., Kaur, S., Li, Y., Kolter, J. Z., & Talwalkar, A. (2021). [Gradient descent on neural networks typically occurs at the edge of stability](https://arxiv.org/abs/2103.00065). ICLR."
  - "Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2022). [GPTQ: accurate post-training quantization for generative pre-trained transformers](https://arxiv.org/abs/2210.17323). ICLR 2023."
near: [learning-rate, taylor-series, eigenvectors, gptq]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-hessian.png
og_image_alt: "Matriz hessiana, o cómo la curvatura limita el paso"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/hessian.liquid %}

## Dos valles

Usted baja a un valle, y la longitud de cada paso depende de la pendiente que tiene bajo los pies. Si el valle es ancho, la pendiente cambia despacio y usted llega al fondo con suavidad. Si es estrecho como una grieta, el mismo paso lo lleva a la pared de enfrente, y puede quedar más alto de lo que estaba.

La diferencia entre ellos es la curvatura. Para un solo peso, es decir, un solo número que la red puede cambiar, es la segunda [derivada](/glossary/derivative/), el ritmo con que cambia la propia pendiente. Para muchos pesos hace falta una tabla, porque la pendiente a lo largo de cada peso puede depender también de todos los demás. La celda de la fila $$i$$ y la columna $$j$$ dice cómo cambia la pendiente a lo largo del peso $$i$$ cuando se mueve el peso $$j$$.

$$H_{ij} = \frac{\partial^2 f}{\partial w_i \, \partial w_j}$$

Aquí $$f$$ es el error, y $$w_i$$ y $$w_j$$ son dos pesos. La tabla lleva el nombre del matemático alemán Otto Hesse.

## Qué tamaño puede tener un paso

Supongamos que el error depende de dos pesos, con curvatura 1 a lo largo del primero y 24 a lo largo del segundo, y que el fondo del valle está donde los dos pesos son cero. Empezamos con los pesos 4 y 1 y damos 50 pasos de [descenso de gradiente](/glossary/gradient-descent/) con tres tamaños distintos.

```python
import numpy as np

# the error grows slowly along the first weight and quickly along the second
hessian = np.array([[1.0, 0.0], [0.0, 24.0]])
print("curvature", np.linalg.eigvalsh(hessian), "  limit for a step", round(2 / 24, 4))

for step in (0.02, 0.08, 0.09):
    weights = np.array([4.0, 1.0])
    for _ in range(50):
        gradient = hessian @ weights
        weights = weights - step * gradient
    print(f"step {step}   weights after 50 steps {weights.round(2)}")
```

<pre class="gl-out" markdown="0"><code>curvature [ 1. 24.]   limit for a step 0.0833
step 0.02   weights after 50 steps [1.46 0.  ]
step 0.08   weights after 50 steps [0.06 0.02]
step 0.09   weights after 50 steps [4.0000e-02 1.6707e+03]</code></pre>

*Curvature* es la curvatura, *limit for a step*, el límite para el paso, y debajo se ve dónde quedan los pesos tras 50 pasos. El límite es sencillo. El paso debe ser menor que 2 dividido entre la curvatura más grande, aquí 0,0833. Un paso la mitad de largo llevaría por la pendiente fuerte directo al fondo, y uno exactamente de este tamaño saltaría por encima del fondo hasta la misma altura del otro lado. Con 0,08 los dos pesos están casi en cero. Con 0,09 el segundo ha volado hasta 1671 (`1.6707e+03` significa 1670,7). Estos dos pasos se diferencian en una sola centésima.

La línea del paso 0,02 muestra el problema contrario. Es seguro, pero el primer peso sigue en 1,46 después de 50 pasos, porque a lo largo de él la pendiente es suave. La dirección más empinada marca el límite, y las demás tienen que esperar. Por eso optimizadores como [Adam](/glossary/adam/) eligen un paso propio para cada peso.

En 2021 Jeremy Cohen y sus colegas notaron algo extraño en redes reales. Cuando una red se entrena con todos sus datos a la vez, la curvatura más grande crece hasta llegar a ese límite y luego se queda cerca de él.

## Por qué rara vez se escribe

La versión pequeña del modelo de lenguaje GPT-2 tiene 124 millones de pesos. Su hessiana tendría 124 millones de filas y otras tantas columnas. Con 4 bytes por número, son unos 61 millones de gigabytes. Por eso se usa solo la diagonal principal, es decir, la curvatura a lo largo de cada peso por separado, o bloques pequeños, o el producto de la tabla por un vector, que se puede hallar sin la propia tabla.

Estas estimaciones también sirven después del entrenamiento. Muestran qué pesos se pueden quitar o redondear con el menor daño. Así trabaja [GPTQ](/glossary/gptq/), un método que comprime cada peso a cuatro bits.
