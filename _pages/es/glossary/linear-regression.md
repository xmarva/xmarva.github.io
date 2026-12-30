---
layout: term
permalink: /es/glossary/linear-regression/
term: linear-regression
title: "Regresión lineal"
aka: "Linear regression, mínimos cuadrados ordinarios"
seo_title: "Regresión lineal, una recta a través de una nube"
seo_description: "La regresión lineal traza la recta que pasa más cerca de una nube de puntos. Padres e hijos en Python, el origen del nombre y lo que la recta no dice."
answer: "La regresión lineal busca la recta que pasa más cerca de una nube de puntos. Con esa recta se puede predecir un número a partir de otro, por ejemplo, la estatura de un hijo a partir de la de su padre. Si hay varias entradas, cada una recibe su propio peso y los resultados se suman. Es el modelo más sencillo que aprende de los datos, y una red neuronal está hecha de las mismas piezas."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Dónde está la capa lineal dentro de un modelo"
sources:
  - "Galton, F. (1886). [Regression towards mediocrity in hereditary stature](https://doi.org/10.2307/2841583). The Journal of the Anthropological Institute of Great Britain and Ireland, 15, 246–263."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [mean-squared-error, logistic-regression, linear-probe, correlation]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-linear-regression.png
og_image_alt: "Regresión lineal, una recta a través de una nube"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/linear-regression.liquid %}

## Padres e hijos

En la década de 1880 Francis Galton reunió en Inglaterra las estaturas de padres y de sus hijos adultos. Vio que los padres altos tienen hijos altos, pero que los hijos suelen estar un poco más cerca de la media. Lo llamó regresión, que significa volver atrás, y la palabra quedó como nombre del método.

Repitámoslo con datos inventados de mil familias. Las estaturas están elegidas para que se comporten de un modo parecido.

```python
import numpy as np

# father's and son's heights in centimetres, in the spirit of Galton's data
rng = np.random.default_rng(0)
father = rng.normal(172, 7, 1000)
son = 175 + 0.5 * (father - 172) + rng.normal(0, 6, 1000)

table = np.column_stack([np.ones(1000), father])
start, slope = np.linalg.lstsq(table, son, rcond=None)[0]
print(f"son = {start:.1f} + {slope:.2f} * father")
for height in (160, 172, 190):
    print(f"father {height}   son on average {start + slope * height:.0f}")
```

<pre class="gl-out" markdown="0"><code>son = 79.9 + 0.55 * father
father 160   son on average 168
father 172   son on average 175
father 190   son on average 185</code></pre>

*Son* es la estatura del hijo, *father*, la del padre, y *son on average*, la del hijo en promedio. El programa halló dos números. El segundo es la pendiente, 0,55. Dice que si un padre es 10 centímetros más alto que otro, su hijo será en promedio 5,5 más alto. El primer número solo mueve la recta hacia arriba o hacia abajo.

Un padre de 190 centímetros puede esperar un hijo de unos 185, y uno de 160, un hijo de unos 168. Los dos hijos están más cerca del centro que sus padres. En los datos pusimos una pendiente de 0,5, y el programa obtuvo 0,55 porque en la muestra hay azar.

## Qué recta es la más cercana

Para cada punto se puede medir cuánto queda la recta por encima o por debajo. Esas distancias se elevan al cuadrado y se promedian, y sale el [error cuadrático medio](/glossary/mean-squared-error/). La mejor recta es la que lo tiene más pequeño.

No hace falta buscarla paso a paso, porque hay una fórmula que da la respuesta de una vez. Cuando hay muchísimas entradas la fórmula se vuelve lenta, y entonces se usa el [descenso de gradiente](/glossary/gradient-descent/). El error es [convexo](/glossary/convexity/), tiene forma de cuenco, así que los dos caminos llevan a la misma recta.

## Lo que una recta no puede decir

Una recta muestra que dos cantidades cambian juntas. No muestra que una sea la causa de la otra. Hay más sobre esto en la página de la [correlación](/glossary/correlation/).

Además, una recta está segura de sí misma mucho más allá de los datos. Para un padre de 3 metros diría tranquilamente la estatura del hijo, aunque no existan personas así.

Y el mundo rara vez es recto. Si los puntos forman un arco, hasta la mejor recta es mala.

## Lo mismo en una red neuronal

En una red neuronal cada neurona multiplica sus entradas por pesos y las suma. Eso es una regresión lineal. Muchas neuronas así, una junto a otra, forman una [matriz](/glossary/matrix/), y entre las capas se pone un doblez sencillo, por ejemplo [ReLU](/glossary/relu/). Gracias a esos dobleces una red describe arcos y formas mucho más complejas; sin ellos, cualquier número de capas equivaldría a una sola recta.

Los investigadores también usan la regresión lineal para mirar dentro de los modelos. Si una simple recta puede leer el tiempo de un verbo en los números de una capa, esa información está guardada allí. Esa prueba se llama [sonda lineal](/glossary/linear-probe/).
