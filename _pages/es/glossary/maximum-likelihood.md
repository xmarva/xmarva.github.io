---
layout: term
permalink: /es/glossary/maximum-likelihood/
term: maximum-likelihood
title: "Máxima verosimilitud"
aka: "Maximum likelihood, estimación por máxima verosimilitud, MLE"
seo_title: "Máxima verosimilitud, el principio tras el entrenamiento"
seo_description: "La máxima verosimilitud elige la explicación con la que los datos sorprenden menos. Cinco huevos en Python, tanques secretos y los modelos de lenguaje."
answer: "La máxima verosimilitud es una manera de elegir entre explicaciones. De cada una se pregunta cuán probables serían los datos que hemos visto si fuera cierta. Gana la explicación que les da a los datos la probabilidad más alta. Así se entrenan los modelos de lenguaje. Sus pesos se cambian hasta que los textos reales resultan lo más probables posible desde el punto de vista del modelo."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "El principio con el que se entrena un modelo de lenguaje"
sources:
  - "Fisher, R. A. (1922). [On the mathematical foundations of theoretical statistics](https://doi.org/10.1098/rsta.1922.0009). Philosophical Transactions of the Royal Society A, 222, 309–368."
  - "Ruggles, R., & Brodie, H. (1947). [An empirical approach to economic intelligence in World War II](https://doi.org/10.1080/01621459.1947.10501915). Journal of the American Statistical Association, 42(237), 72–91."
near: [cross-entropy, bayes-theorem, logarithm, mean-squared-error]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-maximum-likelihood.png
og_image_alt: "Máxima verosimilitud, el principio tras el entrenamiento"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/maximum-likelihood.liquid %}

## Cinco huevos

Usted ha pesado cinco huevos, de 52, 55, 57, 58 y 63 gramos. El peso de los huevos sigue una [campana](/glossary/normal-distribution/) con una dispersión de unos 4 gramos. ¿Cuál es el peso medio de los huevos de esta granja?

Probemos varias suposiciones. Para cada una hallamos cuán probable es cada huevo bajo la campana con esa media y multiplicamos los cinco números. Ese producto se llama verosimilitud.

```python
import math

eggs = [52, 55, 57, 58, 63]                         # grams

def density(x, mean, spread=4):
    return math.exp(-((x - mean) / spread) ** 2 / 2) / (spread * math.sqrt(2 * math.pi))

for mean in (50, 55, 57, 59, 64):
    likelihood = math.prod(density(x, mean) for x in eggs)
    print(f"mean {mean}   likelihood {likelihood:.1e}   sum of logarithms {math.log(likelihood):6.1f}")
print("mean of the eggs", sum(eggs) / len(eggs))
```

<pre class="gl-out" markdown="0"><code>mean 50   likelihood 5.9e-10   sum of logarithms  -21.2
mean 55   likelihood 6.7e-07   sum of logarithms  -14.2
mean 57   likelihood 1.3e-06   sum of logarithms  -13.6
mean 59   likelihood 6.7e-07   sum of logarithms  -14.2
mean 64   likelihood 5.9e-10   sum of logarithms  -21.2
mean of the eggs 57.0</code></pre>

*Mean* es la media, *likelihood*, la verosimilitud, y *sum of logarithms*, la suma de los logaritmos. La escritura `5.9e-10` significa 0,00000000059.

Si la media fuera de 50 gramos, un huevo de 63 sería casi un milagro, y todo el producto es diminuto. Con 57 la verosimilitud es la mayor, más de dos mil veces mayor que con 50. Y la media común de los cinco huevos también es 57. Así debe ser: en una campana la máxima verosimilitud siempre lleva a la media, y de ahí sale el [error cuadrático medio](/glossary/mean-squared-error/).

## Logaritmos en lugar de productos

El producto de muchas probabilidades enseguida es demasiado pequeño para una computadora. Por eso se suman sus [logaritmos](/glossary/logarithm/). Cuanto mayor es el producto, mayor es la suma, y la mejor suposición sigue siendo la misma. Esa suma está en la última columna de la salida.

## Cómo se entrenan los modelos de lenguaje

Un modelo lee un texto real y le da una probabilidad a cada token siguiente, es decir, a cada palabra o trozo de palabra. La verosimilitud del texto es el producto de esas probabilidades. El entrenamiento la hace lo más grande posible.

La pérdida habitual de un modelo de lenguaje, la [entropía cruzada](/glossary/cross-entropy/), es la media de esos mismos logaritmos con signo menos. Reducir la entropía cruzada y aumentar la verosimilitud es lo mismo. Así que las palabras «el modelo se entrenó con internet» significan que sus pesos se eligieron para que internet lo sorprenda lo menos posible.

## Dónde engaña el método

No sabe nada aparte de los datos que recibió. Si una moneda se lanzó tres veces y cayó cara las tres, la explicación más verosímil es que siempre cae cara.

También puede desviarse hacia un lado. En la Segunda Guerra Mundial los aliados querían saber cuántos tanques fabricaba Alemania y miraban los números de serie de los capturados. Si el número más alto que se ha visto es 60, el método dice que hay 60 tanques. No puede haber menos, y cuantos más haya, menos probable era encontrar justo esos números. Pero difícilmente estará entre los capturados el tanque con el número más alto, de modo que la cifra real es casi seguro mayor. Los estadísticos añadieron una corrección y obtuvieron 246 tanques al mes. El espionaje común hablaba de 1400. Después de la guerra los registros alemanes mostraron 245.

Para no sacar conclusiones apresuradas se añade lo que ya se sabía. Así lo hace el [teorema de Bayes](/glossary/bayes-theorem/) con su [probabilidad a priori](/glossary/prior/), y en las redes, la [regularización](/glossary/regularization/).
