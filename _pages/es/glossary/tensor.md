---
layout: term
permalink: /es/glossary/tensor/
term: tensor
title: "Tensor"
aka: "Arreglo multidimensional, arreglo de n dimensiones"
seo_title: "Qué es un tensor en machine learning, con fotos reales"
seo_description: "Un tensor es un conjunto de números con cualquier cantidad de ejes. Un número, un vector y una matriz son sus casos más simples. Con fotos en Python."
answer: "Un tensor es un conjunto de números colocados a lo largo de varios ejes. Un solo número, una fila de números y una tabla común son sus casos más simples. Una foto en color necesita tres ejes, el alto, el ancho y el color, y un grupo de fotos necesita cuatro. PyTorch, TensorFlow y otras bibliotecas guardan todo en tensores, tanto los datos como los pesos de una red."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Cómo un texto se vuelve una tabla de números y pasa por un modelo"
sources:
  - "Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). [Array programming with NumPy](https://doi.org/10.1038/s41586-020-2649-2). Nature, 585, 357–362."
  - "Paszke, A., Gross, S., Massa, F., et al. (2019). [PyTorch: an imperative style, high-performance deep learning library](https://arxiv.org/abs/1912.01703). NeurIPS."
near: [matrix, vector, matrix-multiplication, number-formats]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-tensor.png
og_image_alt: "Qué es un tensor en machine learning, con fotos reales"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/tensor.liquid %}

## Un eje tras otro

Un eje es una dirección en la que se puede contar. Una fila de números tiene un eje, porque para encontrar un número basta con saber su lugar en la fila. Una tabla tiene dos, y hacen falta la fila y la columna.

Una foto en color son tres tablas, una detrás de otra. Guardan la intensidad de la luz roja, la verde y la azul en cada punto. Para encontrar un número hay que decir la fila, la columna y el color, así que hay tres ejes. Si hay varias fotos, también hay que decir cuál, y ya son cuatro.

Comprobémoslo con dos fotos reales que vienen con la biblioteca scikit-learn, un palacio chino y una flor.

```python
import numpy as np
from sklearn.datasets import load_sample_images

photos = np.stack(load_sample_images().images)   # a palace and a flower
print("both photos   ", photos.shape, "axes:", photos.ndim)
print("one photo     ", photos[0].shape)
print("one row       ", photos[0, 100].shape)
print("one dot       ", photos[0, 100, 200])
print("one number    ", photos[0, 100, 200, 2])
print("numbers in all", photos.size)
```

<pre class="gl-out" markdown="0"><code>both photos    (2, 427, 640, 3) axes: 4
one photo      (427, 640, 3)
one row        (640, 3)
one dot        [123  47  11]
one number     11
numbers in all 1639680</code></pre>

Los números entre paréntesis se llaman forma del tensor. Dicen cuántos lugares hay a lo largo de cada eje. En la primera línea están las dos fotos (*both photos*): son 2, cada una de 427 puntos de alto y 640 de ancho, con 3 colores. La palabra *axes* significa «ejes». Multiplicados, estos números dan el total, 1 639 680, que está en la última línea (*numbers in all*).

Cada línea siguiente fija un eje más. Cuando se elige la foto (*one photo*) quedan tres ejes. Cuando se elige la fila de puntos (*one row*) quedan dos. Cuando se elige el punto (*one dot*) quedan tres números, mucho rojo, poco verde y casi nada de azul, así que el punto es marrón. Si se elige también el color (*one number*), queda un solo número.

## Los tensores en un modelo de lenguaje

Un modelo de lenguaje suele trabajar con varios textos a la vez, porque así la tarjeta gráfica es más rápida. Imagine 8 textos de 1024 tokens. Un token es una palabra o un trozo de palabra, y en la versión pequeña de GPT-2 lo describen 768 números. El grupo entero es un tensor de forma (8, 1024, 768), que son el número del texto, el lugar en el texto y el número dentro de la descripción. Contiene 6 291 456 números.

Este tensor pasa por el modelo capa tras capa y conserva su forma. Por eso, al estudiar una red ajena, lo primero que se mira son las formas.

De ellas viene también el error más frecuente. Si un tensor tiene 768 números a lo largo de un eje y otro espera 512, no se pueden multiplicar. El programa se detiene y muestra las dos formas.

## Por qué tiene un nombre especial

La palabra viene de la física. Allí un tensor es más que una tabla. Describe, por ejemplo, cómo se comprime un material en distintas direcciones, y sus números deben cambiar según reglas estrictas cuando se giran los ejes. En el aprendizaje automático no se exigen esas reglas, y la palabra significa simplemente un arreglo de números con cualquier cantidad de ejes.

Google llamó a su biblioteca TensorFlow, «flujo de tensores», porque en ella los tensores pasan de una operación a otra.
