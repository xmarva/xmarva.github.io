---
layout: term
permalink: /es/glossary/variance/
term: variance
title: "Varianza"
aka: "Variance, desviación estándar, dispersión"
seo_title: "Varianza y desviación estándar, con dos autobuses"
seo_description: "La varianza dice cuánto se dispersan los números alrededor de su media. Dos autobuses en Python, la desviación estándar y por qué la atención usa una raíz."
answer: "La varianza dice cuánto se alejan los números de su media. Cada distancia a la media se eleva al cuadrado, y los cuadrados se promedian. Si todos los números son iguales, la varianza es cero. Su raíz cuadrada se llama desviación estándar y es más fácil de leer, porque se mide en las mismas unidades que los datos. En las redes neuronales la varianza se vigila de cerca para que la señal no se apague ni se dispare por el camino."
lessons:
  - url: /blog/2026/transformers-from-scratch-01-tokenization/
    why: "Por qué las puntuaciones de la atención se dividen entre una raíz"
  - url: /blog/2026/math-for-ml-03-eigenvectors-pca/
    why: "Cómo la varianza se convierte en una matriz de covarianza que responde por todas las direcciones a la vez"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [scaled-dot-product, normal-distribution, expected-value, confidence-interval]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-variance.png
og_image_alt: "Varianza y desviación estándar, con dos autobuses"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/variance.liquid %}

## Dos autobuses con la misma media

A la estación van dos autobuses. Los dos llegan en promedio a los 10 minutos. Durante ocho días seguidos usted anotó cuánto esperó.

```python
import numpy as np

steady = np.array([9, 10, 11, 10, 9, 11, 10, 10])      # minutes until the bus comes
wild = np.array([1, 22, 4, 17, 2, 19, 5, 10])
for name, wait in (("steady", steady), ("wild", wild)):
    print(f"{name:6}   mean {wait.mean()}   variance {wait.var():5.1f}   deviation {wait.std():.1f}")

rng = np.random.default_rng(0)
for size in (4, 64, 1024):                             # dot products of random vectors
    dots = (rng.normal(size=(20_000, size)) * rng.normal(size=(20_000, size))).sum(1)
    print(f"size {size:4}   variance {dots.var():6.0f}   after dividing by the root {(dots / size ** 0.5).var():.2f}")
```

<pre class="gl-out" markdown="0"><code>steady   mean 10.0   variance   0.5   deviation 0.7
wild     mean 10.0   variance  60.0   deviation 7.7
size    4   variance      4   after dividing by the root 1.00
size   64   variance     64   after dividing by the root 1.01
size 1024   variance   1023   after dividing by the root 1.00</code></pre>

*Steady* («puntual») llega siempre entre 9 y 11 minutos. *Wild* («irregular») a veces llega en un minuto y a veces en 22. *Mean* es la media, *variance*, la varianza, y *deviation*, la desviación estándar. Si hay que alcanzar un tren, la media de 10 minutos no ayuda; hace falta conocer la dispersión.

Para medirla se toma la distancia de cada número a la media, se eleva al cuadrado y se promedian los resultados.

$$\text{Var}(x) = \frac{1}{n} \sum_{i=1}^{n} (x_i - \bar{x})^2$$

Aquí $$x_i$$ son los números, $$n$$ es cuántos hay y $$\bar{x}$$ es la media. Para el primer autobús la varianza es 0,5, y para el segundo, 60. Las unidades son extrañas, «minutos cuadrados», así que se saca la raíz. Esa es la desviación estándar, 0,7 y 7,7 minutos. A grandes rasgos, es lo que un día típico se aleja de la media.

## Por qué se elevan las distancias al cuadrado

Si las distancias simplemente se sumaran, las de los números menores que la media y las de los mayores se anularían, y siempre saldría cero. Al elevar al cuadrado desaparece el signo. Hay otra ventaja. Cuando se suman números aleatorios independientes, sus varianzas también se suman sin más, y las desviaciones estándar no.

## Por qué la atención divide entre una raíz

Esta última propiedad explica una línea de la fórmula de la [atención](/glossary/scaled-dot-product/). Allí un modelo de lenguaje compara las palabras de dos en dos, y cada una es un vector. Los números de los dos vectores se multiplican por parejas, y los productos se suman en una puntuación. Si cada producto tiene una varianza de alrededor de 1, para vectores de 64 números la varianza es 64, y para 1024 es 1024.

Eso muestra la segunda mitad de la salida. *Size* es la longitud de los vectores, y *after dividing by the root*, la varianza tras dividir entre la raíz. Cuanto más largos son los vectores, más saltan las puntuaciones. Al convertirlas en probabilidades, una de ellas se lo llevaría todo, y el modelo casi dejaría de aprender. Por eso las puntuaciones se dividen entre la raíz cuadrada de la longitud, y la varianza vuelve a ser 1 con cualquier tamaño.

En otros lugares se tiene el mismo cuidado. Los pesos iniciales se eligen para que la varianza de la señal no cambie de capa en capa, y la [normalización](/glossary/layernorm/) la devuelve a 1 por el camino.

## La varianza y la confianza en un resultado

Si el mismo modelo se entrena cinco veces desde inicios aleatorios distintos, los resultados difieren un poco. Si la dispersión entre las ejecuciones es mayor que la ganancia de una idea nueva, la ganancia puede ser casualidad. Por eso los buenos artículos escriben la desviación junto a la media, y con ella se calcula un [intervalo de confianza](/glossary/confidence-interval/).
