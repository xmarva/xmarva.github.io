---
layout: term
permalink: /es/glossary/dot-product/
term: dot-product
title: "Producto escalar"
aka: "Dot product, producto punto, producto interno"
seo_title: "Qué es el producto escalar y cómo lo usa la atención"
seo_description: "El producto escalar es un número que dice cuánto coinciden dos listas de números. Con películas y gustos en Python, la sombra de una flecha y la atención."
answer: "El producto escalar convierte dos listas de números en un solo número. Los números se multiplican por parejas, el primero por el primero, el segundo por el segundo y así sucesivamente, y luego se suman. El resultado es grande cuando dos vectores apuntan al mismo lado, cero cuando forman un ángulo recto y negativo cuando miran a lados opuestos. Por eso sirve para medir rápido cuánto coinciden. Sobre él está construida la atención, la parte principal de los modelos de lenguaje actuales."
lessons:
  - url: /blog/2026/math-for-ml-01-dot-products/
    why: "El producto escalar como una sombra y cómo se comporta en 4096 dimensiones"
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Cómo una palabra se compara con las demás mediante productos escalares"
sources:
  - "Boyd, S., & Vandenberghe, L. (2018). [Introduction to applied linear algebra](https://web.stanford.edu/~boyd/vmls/). Cambridge University Press."
  - "Koren, Y., Bell, R., & Volinsky, C. (2009). [Matrix factorization techniques for recommender systems](https://doi.org/10.1109/MC.2009.263). Computer, 42(8), 30–37."
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
near: [cosine-similarity, vector, matrix-multiplication, query-key-value]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-dot-product.png
og_image_alt: "Qué es el producto escalar y cómo lo usa la atención"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/dot-product.liquid %}

## Qué película elegir

Describamos cada película con tres números, cuántas bromas, cuántas persecuciones y cuánto amor tiene, de 0 a 5. Al espectador también lo describen tres números. Al nuestro le encantan las bromas, eso es 2, le gustan las historias de amor, eso es 1, y está cansado de las persecuciones, eso es −1.

```python
import numpy as np

# how much there is of: jokes, chases, love
films = {
    "Airplane!": np.array([5, 1, 1]),
    "Mad Max": np.array([0, 5, 1]),
    "Casablanca": np.array([1, 0, 5]),
}
# what a viewer likes, a minus means dislikes
viewer = np.array([2, -1, 1])

for name, film in films.items():
    print(name, viewer * film, "sum", viewer @ film)
```

<pre class="gl-out" markdown="0"><code>Airplane! [10 -1  1] sum 10
Mad Max [ 0 -5  1] sum -4
Casablanca [2 0 5] sum 7</code></pre>

Para cada película el programa muestra los tres productos y después su suma (*sum*), que es el producto escalar. En *Airplane!* hay muchas bromas y al espectador le encantan, así que 5 se multiplica por 2 y da 10. La única persecución quita 1, la única escena de amor lo devuelve, y la suma es 10.

En *Mad Max* casi todo son persecuciones. Un número grande se multiplica por uno negativo, y la película recibe −4. *Casablanca* recibe 7 puntos, y 5 de ellos vienen del amor.

Los números de aquí son inventados, pero el método es real. Cuando Netflix anunció un premio de un millón de dólares por la mejor predicción de calificaciones, los equipos más fuertes usaron listas así. Sus programas calculaban los números de las películas y de los espectadores a partir de millones de calificaciones, y el producto escalar predecía qué diría una persona de una película que aún no había visto.

## Lo mismo con flechas

Un vector se puede dibujar como una flecha. Entonces el producto escalar tiene una segunda fórmula.

$$a \cdot b = \lvert a \rvert \, \lvert b \rvert \cos\theta$$

Aquí $$\lvert a \rvert$$ y $$\lvert b \rvert$$ son las longitudes de las flechas, y $$\theta$$ (theta) es el ángulo entre ellas. El coseno es 1 cuando las flechas miran al mismo lado, 0 en ángulo recto y −1 cuando miran a lados opuestos.

De aquí se deduce que una flecha larga recibe un producto grande aunque mire un poco hacia un lado. Si solo importa la dirección, el producto se divide entre las dos longitudes, y queda el coseno. Es la [similitud del coseno](/glossary/cosine-similarity/), la manera habitual de comparar textos en un buscador.

## Dónde trabaja en un modelo de lenguaje

Cuando un modelo lee una frase, cada palabra tiene que averiguar cuáles de las demás le importan. Para eso cada palabra tiene dos vectores. El primero se llama consulta y dice qué busca la palabra. El segundo se llama clave y dice qué puede ofrecer.

El modelo calcula el producto escalar de la consulta de una palabra con las claves de las demás. Donde el producto es grande, esa palabra recibe más atención. Los detalles están en la página sobre [la consulta, la clave y el valor](/glossary/query-key-value/).

También hay una razón práctica. Una tarjeta gráfica solo sabe hacer cosas simples, pero hace miles de ellas al mismo tiempo. Multiplicar y sumar le va perfecto, y una tabla entera de productos escalares es una sola [multiplicación de matrices](/glossary/matrix-multiplication/).
