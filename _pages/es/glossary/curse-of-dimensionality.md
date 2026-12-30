---
layout: term
permalink: /es/glossary/curse-of-dimensionality/
term: curse-of-dimensionality
title: "Maldición de la dimensionalidad"
aka: "Curse of dimensionality, geometría de muchas dimensiones"
seo_title: "Maldición de la dimensionalidad, cuando sobran columnas"
seo_description: "Con muchas dimensiones los datos escasean y todo queda casi igual de lejos. La maldición de la dimensionalidad en Python y cómo la evitan los embeddings."
answer: "La maldición de la dimensionalidad es el nombre de los problemas que empiezan cuando los datos tienen muchas dimensiones, es decir, cuando cada objeto se describe con cientos de números. El espacio se vuelve tan enorme que cualquier cantidad de datos lo deja casi vacío. Todos los puntos quedan más o menos igual de lejos, y buscar los parecidos pierde sentido. A los datos reales los salva que ocupan solo una pequeña parte del espacio."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Por qué aún se puede buscar entre vectores de mil números"
sources:
  - "Beyer, K., Goldstein, J., Ramakrishnan, R., & Shaft, U. (1999). [When is “nearest neighbor” meaningful?](https://doi.org/10.1007/3-540-49257-7_15) ICDT."
  - "Bellman, R. (1961). [Adaptive control processes](https://doi.org/10.1515/9781400874668). Princeton University Press."
near: [pca, hnsw, embedding, vector-index]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-curse-of-dimensionality.png
og_image_alt: "Maldición de la dimensionalidad, cuando sobran columnas"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/curse-of-dimensionality.liquid %}

## Espacio vacío

Describamos un apartamento con un solo número, su superficie, y dividamos las superficies en diez grupos. Con cien apartamentos hay diez en cada grupo.

Ahora añadamos el piso, la distancia al metro, la edad del edificio y así sucesivamente, cada una con diez grupos. Con dos números hay 100 celdas, con seis, un millón. Con cien números habría más celdas que átomos en el universo. Cien apartamentos se pierden allí, y para uno nuevo casi seguro que no hay ninguno parecido cerca.

El nombre lo puso el matemático Richard Bellman en los años cincuenta, cuando buscaba las mejores decisiones probando todas las opciones.

## Todos igual de lejos

Hay algo aún más extraño. Repartamos mil puntos al azar, primero en un cuadrado plano y luego en espacios de 10, 100 y 1000 dimensiones. Cada vez tomamos un punto y medimos las distancias a todos los demás.

```python
import numpy as np

rng = np.random.default_rng(0)
for size in (2, 10, 100, 1000):
    points = rng.uniform(size=(1000, size))
    away = np.linalg.norm(points[1:] - points[0], axis=1)
    print(f"numbers in a point {size:4}   nearest {away.min():6.2f}   farthest {away.max():6.2f}"
          f"   ratio {away.max() / away.min():6.1f}")

for size in (1, 2, 3, 100):
    print(f"size {size:3}   share of the volume near the edge {1 - 0.9 ** size:.3%}")
```

<pre class="gl-out" markdown="0"><code>numbers in a point    2   nearest   0.01   farthest   0.95   ratio  165.2
numbers in a point   10   nearest   0.57   farthest   1.97   ratio    3.5
numbers in a point  100   nearest   3.41   farthest   4.87   ratio    1.4
numbers in a point 1000   nearest  12.18   farthest  13.54   ratio    1.1
size   1   share of the volume near the edge 10.000%
size   2   share of the volume near the edge 19.000%
size   3   share of the volume near the edge 27.100%
size 100   share of the volume near the edge 99.997%</code></pre>

*Numbers in a point* es cuántos números tiene un punto, *nearest*, el más cercano, *farthest*, el más lejano, *ratio*, cuántas veces más lejos, *share of the volume near the edge*, la proporción del volumen junto al borde, y *size*, la cantidad de dimensiones. Cuando un punto tiene dos números, el más lejano está 165 veces más lejos que el más cercano. Con mil números la razón es solo 1,1. Todos los vecinos están casi a la misma distancia, y la pregunta «¿quién es el más cercano?» apenas tiene sentido.

La razón es sencilla. Una distancia suma las diferencias de todos los números. Cuando son mil, en unos la diferencia es grande y en otros pequeña, y las sumas salen casi iguales. Es la [ley de los grandes números](/glossary/law-of-large-numbers/).

## Una naranja que es toda cáscara

Las últimas líneas hablan del volumen. Tomemos un cubo y llamemos cáscara a su capa exterior, de modo que dentro quede un cubo con el lado un 10% menor. En un cuadrado plano la cáscara ocupa el 19% de la superficie, y en un cubo común, el 27% del volumen. Con 100 dimensiones es el 99,997%. Casi todo el espacio está en la cáscara, y en el centro no hay prácticamente nada.

Así que los puntos al azar en un espacio así están junto al borde, y un punto nuevo casi siempre queda fuera de la zona que el modelo ha visto.

## Por qué el aprendizaje automático funciona de todos modos

Una foto en color de 224 por 224 píxeles, con tres números por píxel, consta de 150 000 números. Según esta lógica no se podría aprender nada de ella. Pero los píxeles al azar parecen el ruido de un televisor, y las fotos de gatos ocupan una parte insignificante de todas las imágenes posibles. Si cada imagen se representa como un punto de ese espacio enorme, las fotos de gatos están en él sobre una superficie fina y curva, y para describir un lugar en ella bastan unas decenas de números: la postura, la luz, el color del pelo.

Una red neuronal encuentra esa superficie. Un [embedding](/glossary/embedding/) son cientos de números en los que un modelo convierte un texto. Están muy relacionados entre sí, así que los puntos cercanos de verdad se parecen en significado. En eso se apoya la búsqueda en las [bases de datos vectoriales](/glossary/vector-database/), donde se guardan esas listas de números.

## Qué hacer con sus propios datos

Si hay más columnas que filas, el modelo encontrará coincidencias con facilidad. Ayuda quitar lo que sobra, comprimir los datos con [PCA](/glossary/pca/), añadir [regularización](/glossary/regularization/) o tomar embeddings ya hechos de un modelo grande.
