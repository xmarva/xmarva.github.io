---
layout: term
permalink: /es/glossary/pca/
term: pca
title: "Análisis de componentes principales"
aka: "PCA, principal component analysis, ACP"
seo_title: "Análisis de componentes principales (PCA) con ejemplos"
seo_description: "El PCA halla las direcciones en las que más se diferencian los datos y se queda solo con ellas. Con dígitos en Python y un mapa de Europa hecho con genes."
answer: "El análisis de componentes principales, o PCA, busca las direcciones en las que más se diferencian los datos. Después describe cada objeto por su lugar en esas pocas direcciones, y decenas de números se convierten en dos o tres. Así se pueden dibujar datos complicados en una hoja y ver grupos en ellos. Es una de las herramientas más antiguas del análisis de datos y sigue siendo una de las primeras que se prueban."
lessons:
  - url: /blog/2026/math-for-ml-03-eigenvectors-pca/
    why: "PCA desde cero, el anillo de los días de la semana en GPT-2 y las curvas que dibuja con números aleatorios"
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Cómo una célula nerviosa puede hallar la dirección principal de sus señales"
sources:
  - "Pearson, K. (1901). [On lines and planes of closest fit to systems of points in space](https://doi.org/10.1080/14786440109462720). Philosophical Magazine, 2(11), 559–572."
  - "Novembre, J., Johnson, T., Bryc, K., et al. (2008). [Genes mirror geography within Europe](https://doi.org/10.1038/nature07331). Nature, 456, 98–101."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [svd, eigenvectors, variance, hebbian-learning]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-pca.png
og_image_alt: "Análisis de componentes principales (PCA) con ejemplos"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/pca.liquid %}

## El lado más largo de una nube

Supongamos que se ha medido la estatura y el peso de muchas personas. Cada persona es un punto en una hoja, más a la derecha si es más alta y más arriba si pesa más. Las personas altas suelen pesar más, así que los puntos forman una nube larga e inclinada.

El PCA traza una recta por donde la nube es más larga. El lugar de una persona en esa recta se puede llamar tamaño general. Ese único número dice casi todo lo que decían los dos. La segunda dirección es perpendicular a la primera y muestra si alguien pesa mucho o poco para su estatura, y en eso las personas se diferencian menos.

La primera dirección se llama primer componente principal, la siguiente, segundo, y así sucesivamente. Cada una forma un ángulo recto con todas las anteriores y recoge tantas de las diferencias restantes como puede.

Antes se resta a cada rasgo, aquí la estatura y el peso, su media, para que el centro de la nube quede en cero. Si los rasgos se miden en unidades distintas, también se llevan a la misma escala. De lo contrario, una estatura en milímetros parecería mil veces más importante que una en metros.

## Dígitos escritos a mano

La biblioteca scikit-learn tiene 1797 imágenes pequeñas de dígitos escritos a mano. Cada una tiene 8 × 8 puntos, es decir, 64 números. ¿Cuántos hacen falta de verdad?

```python
import numpy as np
from sklearn.datasets import load_digits

digits = load_digits().data                 # 1797 pictures, 64 dots in each
centred = digits - digits.mean(axis=0)
_, stretch, directions = np.linalg.svd(centred, full_matrices=False)
share = stretch ** 2 / (stretch ** 2).sum()

for count in (1, 2, 10, 21, 40):
    print(f"directions {count:2}   share of the differences {share[:count].sum():.0%}")
```

<pre class="gl-out" markdown="0"><code>directions  1   share of the differences 15%
directions  2   share of the differences 29%
directions 10   share of the differences 74%
directions 21   share of the differences 90%
directions 40   share of the differences 99%</code></pre>

*Directions* es cuántas direcciones se conservan, y *share of the differences*, qué parte de las diferencias entre las imágenes guardan. La primera dirección contiene el 15% de todas las diferencias, y las dos primeras, el 29%. Con 21 direcciones ya es el 90%. Por lo tanto, 64 números se pueden sustituir por 21 y conservar nueve décimas partes de las diferencias.

¿Por qué funciona? Los puntos vecinos de una imagen suelen ser oscuros o claros a la vez, y las esquinas casi siempre están vacías. Muchos de los 64 números se repiten unos a otros, y el PCA reúne esas repeticiones en una sola dirección.

En el programa las direcciones las encuentra la [SVD](/glossary/svd/). También son los [vectores propios](/glossary/eigenvectors/) de una tabla que dice cómo cambian juntos los rasgos.

## Un mapa dibujado por los genes

En 2008 John Novembre y sus colegas tomaron el ADN de 1387 europeos, unos 200 000 lugares por persona, y con el PCA redujeron los datos de cada una a dos números. Cuando colocaron a las personas como puntos en una hoja, el dibujo se parecía a un mapa de Europa. Se reconocían incluso la península ibérica y la itálica. El programa no sabía nada de geografía. Sencillamente, las personas que viven cerca tienen más parientes en común.

## Lo que no puede ver

El PCA solo busca direcciones rectas. Si los puntos siguen una espiral, ninguna recta la describirá bien. Para dibujar datos complicados se usan a menudo otros métodos, como t-SNE y UMAP, que intentan que los puntos cercanos sigan cerca.

Además, una diferencia grande no siempre es importante. La dirección principal en un conjunto de fotos puede resultar ser el brillo de la luz, cuando la pregunta era quién aparece en la imagen.
