---
layout: term
permalink: /es/glossary/saddle-point/
term: saddle-point
title: "Punto de silla"
aka: "Saddle point, punto silla"
seo_title: "Punto de silla, o por qué el entrenamiento se frena"
seo_description: "En un punto de silla el terreno es plano, pero algún camino sigue bajando. Superficies al azar en Python y por qué abundan en las redes grandes."
answer: "Un punto de silla es un lugar plano desde el que el terreno sube en unas direcciones y baja en otras, como en una silla de montar. Allí la pendiente es cero, y el entrenamiento se frena como si hubiera llegado al fondo. Pero hay un camino para seguir bajando, y solo falta encontrarlo. En las redes con muchos pesos, es decir, con muchos números que ajustar, casi todos los lugares planos son de este tipo, y los fondos verdaderos son raros."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Qué frena un descenso y qué lo ayuda"
sources:
  - "Dauphin, Y. N., Pascanu, R., Gulcehre, C., Cho, K., Ganguli, S., & Bengio, Y. (2014). [Identifying and attacking the saddle point problem in high-dimensional non-convex optimization](https://arxiv.org/abs/1406.2572). NeurIPS."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [local-minimum, hessian, eigenvectors, momentum]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-saddle-point.png
og_image_alt: "Punto de silla, o por qué el entrenamiento se frena"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/saddle-point.liquid %}

## Un lugar plano con un camino hacia abajo

Una silla de montar sube hacia el cuello y hacia la cola del caballo y baja por los lados. Ponga una bolita justo en el centro y se quedará allí. Empújela un poco hacia un lado y rodará.

Un lugar con pendiente cero puede ser de tres tipos. En el fondo de un valle todas las direcciones suben. En la cima de una colina todas bajan. En una silla unas suben y otras bajan.

Para distinguirlos se mira la curvatura en distintas direcciones. Está guardada en la [hessiana](/glossary/hessian/), una tabla de segundas derivadas. Sus [valores propios](/glossary/eigenvectors/) son las curvaturas a lo largo de las direcciones principales. Si todos son positivos, es un valle; si todos son negativos, una cima; y si los hay de los dos tipos, una silla.

## Por qué hay tantos

Imagine que la curvatura en cada dirección es positiva o negativa por azar, como una moneda que cae cara o cruz. Con un solo peso, un lugar plano es un valle la mitad de las veces. Con dos pesos tienen que caer bien las dos monedas, y con mil, las mil.

Comprobémoslo con tablas al azar. Para cada tamaño el programa toma 200 000, cada una en el papel de una hessiana, y cuenta valles, cimas y sillas.

```python
import numpy as np

rng = np.random.default_rng(0)
for size in (1, 2, 3, 4, 6):
    tables = rng.normal(size=(200000, size, size))
    curvature = np.linalg.eigvalsh(tables + tables.transpose(0, 2, 1))
    valley = (curvature > 0).all(axis=1).mean()
    peak = (curvature < 0).all(axis=1).mean()
    saddle = ((curvature > 0).any(axis=1) & (curvature < 0).any(axis=1)).mean()
    print(f"weights {size}   valley {valley:6.2%}   peak {peak:6.2%}   saddle {saddle:6.2%}")
```

<pre class="gl-out" markdown="0"><code>weights 1   valley 49.99%   peak 50.01%   saddle  0.00%
weights 2   valley 14.67%   peak 14.56%   saddle 70.77%
weights 3   valley  2.50%   peak  2.47%   saddle 95.02%
weights 4   valley  0.26%   peak  0.23%   saddle 99.52%
weights 6   valley  0.00%   peak  0.00%   saddle 100.00%</code></pre>

*Weights* es el número de pesos, *valley*, valle, *peak*, cima, y *saddle*, silla. Con dos pesos el 71% de los lugares planos son sillas, con tres, el 95%, y con seis, un valle o una cima sale menos de una vez en diez mil. Son aún más que con monedas, porque las curvaturas de una misma tabla dependen unas de otras. Una red real se diferencia de una tabla al azar, así que estos números no se le pueden aplicar directamente. Pero la tendencia es la misma. En 2014 Yann Dauphin y sus colegas hallaron que también en las redes los lugares planos con un error alto son sobre todo sillas, mientras que los valles verdaderos tienen un error bajo.

## Qué le hace una silla al entrenamiento

Cerca de una silla la pendiente es muy suave, así que los pasos se vuelven diminutos. El error apenas baja durante mucho tiempo, y parece que el entrenamiento ha terminado. Luego la bola llega al borde, y de pronto el error vuelve a caer.

Ayuda todo lo que empuje la bola. Los errores al azar del [descenso de gradiente estocástico](/glossary/stochastic-gradient-descent/) la apartan del centro. El [momento](/glossary/momentum/) la lleva a través del lugar plano. [Adam](/glossary/adam/) alarga los pasos en las direcciones donde la pendiente es suave.
