---
layout: term
permalink: /es/glossary/cosine-similarity/
term: cosine-similarity
title: "Similitud del coseno"
aka: "Cosine similarity, distancia del coseno"
seo_title: "Similitud del coseno, cuánto se parecen dos textos"
seo_description: "La similitud del coseno compara dos vectores por el ángulo entre ellos. La fórmula con un cálculo a mano, por qué no importa la longitud y qué indica un 0,8."
answer: "La similitud del coseno es un número que muestra cuánto se parecen dos vectores, es decir, dos listas de números. En listas así se convierten los textos para buscarlos y compararlos. Un vector se puede imaginar como una flecha. Si las dos flechas apuntan en la misma dirección, el coseno es 1. Si no tienen nada en común, es 0, y si son opuestas, −1. No importa si los números son grandes o pequeños, solo la proporción entre ellos, así que una nota corta y un artículo largo sobre lo mismo resultan parecidos."
draw:
  label: "Coseno entre una nota corta sobre café con leche y dos textos. 1,00 con un artículo largo sobre café, 0 con un horario de trenes."
  rows:
    - { name: "artículo de café", width: 100, text: "1,00" }
    - { name: "horario de trenes", width: 0, text: "0,00", rest: true }
  note: "Cuánto se parece una nota corta sobre café con leche a un artículo largo sobre café y a un horario de trenes. Los textos se compararon por las veces que aparecen en ellos cuatro palabras."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Cómo se encuentran artículos con el coseno y por qué los vectores ya hechos suelen parecerse demasiado"
sources:
  - "Manning, C. D., Raghavan, P., & Schütze, H. (2008). [Introduction to information retrieval, chapter 6](https://nlp.stanford.edu/IR-book/). Cambridge University Press."
near: [embedding, bi-encoder, vector-database, contrastive-learning]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-cosine-similarity.png
og_image_alt: "Similitud del coseno, cuánto se parecen dos textos"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## La fórmula

$$\cos(a, b) = \frac{a \cdot b}{\lVert a \rVert \, \lVert b \rVert} = \frac{a_1 b_1 + a_2 b_2 + \dots + a_n b_n}{\sqrt{a_1^2 + \dots + a_n^2}\,\sqrt{b_1^2 + \dots + b_n^2}}$$

Aquí $$a$$ y $$b$$ son dos listas de $$n$$ números. Arriba se multiplican los números que ocupan el mismo lugar y se suman los productos. Abajo están las longitudes de los dos vectores. Se hallan con el teorema de Pitágoras, como la longitud de una flecha en papel cuadriculado.

Tomemos $$a = (3, 4)$$ y $$b = (4, 3)$$. Arriba queda $$3 \cdot 4 + 4 \cdot 3 = 24$$. Cada vector mide 5, así que abajo queda 25. El coseno es $$24 / 25 = 0{,}96$$, así que las flechas apuntan casi en la misma dirección.

## Por qué no importa la longitud

Describimos tres textos por las veces que aparecen en ellos cuatro palabras: café, leche, tren y boleto. En una nota corta café y leche aparecen una vez cada una, y en un artículo largo, 20 y 18 veces, y además «tren» aparece allí una vez. En un horario de trenes solo están las otras dos.

```python
import numpy as np

def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

words = ["coffee", "milk", "train", "ticket"]            # how many times each word occurs in a text
note     = np.array([1, 1, 0, 0])
article  = np.array([20, 18, 1, 0])
schedule = np.array([0, 0, 2, 1])

for name, text in (("long article about coffee", article), ("train schedule", schedule)):
    print(f"{name:26} cosine {cosine(note, text):.2f}   distance {np.linalg.norm(note - text):.1f}")
```

<pre class="gl-out" markdown="0"><code>long article about coffee  cosine 1.00   distance 25.5
train schedule             cosine 0.00   distance 2.6</code></pre>

El coseno muestra que la nota y el artículo (*long article about coffee*) tratan de lo mismo (el coseno es 0,998, que redondeado da 1,00) y que la nota no tiene nada en común con el horario (*train schedule*, 0,00). La distancia corriente entre las listas (*distance*) dice lo contrario. Cuanto menor es, más cerca están los textos, y sale 2,6 hasta el horario y 25,5 hasta el artículo. Eso ocurre solo porque la nota y el horario son cortos.

## Qué indica un valor

A uno le gustaría tener una regla como «con más de 0,8 los textos se parecen». No la hay. Cada red neuronal que convierte textos en vectores tiene su propia escala. En una red un 0,3 ya es una buena coincidencia, y en otra dos textos cualesquiera dan un 0,7.

Ocurre porque los vectores de muchas redes apuntan más o menos hacia el mismo lado, y todos los cosenos salen altos. Si a cada vector se le resta la media de todos, las diferencias se hacen visibles.

Por eso compare los valores solo dentro de una misma red. Para elegir un umbral, tome un centenar de pares de sus propios textos, anote cuáles se parecen de verdad y mire por dónde pasa la frontera.

## Dónde se usa

| Tarea | Qué se compara |
|---|---|
| Búsqueda por significado | una pregunta y los documentos |
| Recomendaciones | el gusto de una persona y una película |
| Eliminar repetidos | dos noticias o dos imágenes |
| Comprobar un rostro | la foto de una cámara y la de un pasaporte |

Si antes se lleva cada vector a una longitud de 1, el coseno es simplemente la suma de productos de la parte de arriba de la fórmula. Así lo hacen muchas [bases de datos vectoriales](/glossary/vector-database/), porque es más rápido.

Cómo una red convierte palabras y textos en esas listas se cuenta en la página sobre los [embeddings](/glossary/embedding/).
