---
layout: term
permalink: /es/glossary/vector-index/
term: vector-index
title: "Índice vectorial"
aka: "Vector index, búsqueda aproximada de vecinos, IVF"
seo_title: "Índice vectorial, buscar rápido entre millones de vectores"
seo_description: "Un índice vectorial halla los vectores más cercanos sin revisarlos todos. Cómo funcionan los estantes (IVF), los grafos (HNSW) y la compresión (PQ), con código."
answer: "Un índice vectorial es una estructura que ayuda a hallar deprisa los vectores más cercanos a uno dado. Los vectores son listas de números en las que se convierten textos e imágenes, de modo que las cosas parecidas reciben listas parecidas. Sin un índice habría que comparar la pregunta con cada uno. El índice los reparte de antemano, y solo hay que revisar una parte pequeña. El precio es que a veces se pasa por alto alguno de los vectores más cercanos, que se llaman vecinos."
draw:
  label: "Proporción de vecinos verdaderos hallados al revisar solo una parte de los vectores. Revisado el 1%, hallado el 37%. Revisado el 6%, hallado el 67%. Revisado el 23%, hallado el 89%."
  rows:
    - { name: "1% revisado", width: 37, text: "37%", rest: true }
    - { name: "6% revisado", width: 67, text: "67%", rest: true }
    - { name: "23% revisado", width: 89, text: "89%" }
    - { name: "todos", width: 100, text: "100%" }
  note: "Qué proporción de las diez palabras más cercanas se halló al revisar solo una parte de los vectores. Se buscó entre 49 754 palabras del vocabulario de GPT-2, repartidas en 200 grupos."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Cuándo se pueden revisar todos los vectores sin ningún índice"
sources:
  - "Johnson, J., Douze, M., & Jégou, H. (2017). [Billion-scale similarity search with GPUs](https://arxiv.org/abs/1702.08734). IEEE Transactions on Big Data."
  - "Jégou, H., Douze, M., & Schmid, C. (2011). [Product quantization for nearest neighbor search](https://doi.org/10.1109/TPAMI.2010.57). IEEE TPAMI, 33(1), 117–128."
near: [hnsw, vector-database, cosine-similarity, recall]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-vector-index.png
og_image_alt: "Índice vectorial, buscar rápido entre millones de vectores"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Estantes con vectores parecidos

El índice más sencillo se parece a una biblioteca donde los libros parecidos están en el mismo estante. Todos los vectores se reparten antes en grupos, y en cada uno se calcula su centro, el vector medio. Cuando llega una pregunta, primero se compara con los centros. Después se abren solo los grupos con los centros más cercanos y se revisan solo los vectores que hay en ellos.

Un índice así se llama IVF, del inglés *inverted file*, «archivo invertido». Es una lista que indica, para cada grupo, qué vectores hay en él. Construyámoslo para las palabras de GPT-2, un modelo de lenguaje pequeño en el que cada palabra tiene un vector de 768 números. En su vocabulario hay también partes de palabras y signos, pero para simplificar a todo eso lo llamamos palabras.

Repartimos 49 754 palabras en 200 grupos y buscamos los diez vecinos más cercanos de otras 503.

```python
import numpy as np
from sklearn.cluster import KMeans
from transformers import AutoModelForCausalLM

V = AutoModelForCausalLM.from_pretrained("gpt2").transformer.wte.weight.detach().numpy()
V = V / np.linalg.norm(V, axis=1, keepdims=True)
Q, V = V[::100], np.delete(V, np.s_[::100], axis=0)        # 503 words ask, 49,754 are searched
true = np.argsort(-Q @ V.T, axis=1)[:, :10]                # the honest answer, every vector is checked

shelves = KMeans(200, n_init=1, max_iter=15, random_state=0).fit(V)
centres, shelf = shelves.cluster_centers_, shelves.labels_
order = np.argsort(((Q[:, None] - centres[None]) ** 2).sum(-1), axis=1)
print("shelves opened   vectors checked   true neighbours found")
for opened in (1, 5, 20, 50, 200):
    checked = found = 0
    for q, near, right in zip(Q, order, true):
        ids = np.flatnonzero(np.isin(shelf, near[:opened]))
        best = ids[np.argsort(-V[ids] @ q)[:10]]
        checked += len(ids) / len(V) / len(Q); found += len(set(best) & set(right)) / 10 / len(Q)
    print(f"{opened:8} of 200 {checked:14.0%} {found:20.0%}")
```

<pre class="gl-out" markdown="0"><code>shelves opened   vectors checked   true neighbours found
       1 of 200             1%                  37%
       5 of 200             6%                  67%
      20 of 200            23%                  89%
      50 of 200            46%                  96%
     200 of 200           100%                 100%</code></pre>

Cada línea muestra cuántos grupos se abrieron (*shelves opened*, «estantes abiertos»), qué proporción de los vectores se revisó (*vectors checked*) y qué proporción de los vecinos verdaderos se halló (*true neighbours found*). Al abrir un solo grupo se revisa el 1% de los vectores y se encuentra el 37% de los vecinos. Veinte grupos son el 23% del trabajo y el 89% de los vecinos. Los grupos son de distinto tamaño, y los grandes se abren más a menudo, así que veinte de doscientos contenían más del 10% de los vectores.

Los vecinos se pierden cuando están al otro lado de la frontera entre dos grupos. Por eso se suelen abrir varios.

## Tres formas de acelerar una búsqueda

**Grupos (IVF).** Es lo que acabamos de hacer. Se construye deprisa y casi no pide memoria extra.

**Un grafo ([HNSW](/glossary/hnsw/)).** Un grafo es un conjunto de puntos unidos por enlaces. Junto a cada vector se guardan enlaces a varios vecinos, y la búsqueda pasa de uno a otro acercándose a la pregunta. En el mismo tiempo encuentra más, pero los enlaces ocupan memoria y el índice tarda más en construirse.

**Compresión (PQ).** El vector se corta en partes. Cada parte se compara con una lista de partes típicas, y en su lugar se guarda solo el número de la más parecida. Un vector de 768 números de 32 bits ocupa 3072 bytes. Si se corta en 96 partes y de cada una se guarda un número de un byte, quedan 96 bytes. Las distancias pasan a ser aproximadas, así que los mejores resultados se comprueban de nuevo con los vectores completos.

A menudo se combinan. En 2017 Jeff Johnson y sus colegas de Facebook buscaron con compresión y grupos entre 1000 millones de vectores en tarjetas gráficas. De ese trabajo nació la biblioteca FAISS.

## Cuál elegir

| Cuántos vectores | Qué conviene |
|---|---|
| Hasta cien mil | sin índice, revisarlos todos |
| Hasta decenas de millones, caben en la memoria | HNSW |
| Más, o falta memoria | IVF con compresión |

Casi todo índice tiene un ajuste con el que se encuentran más vecinos a cambio de una búsqueda más lenta. Aquí era el número de grupos abiertos. Para elegirlo, tome unos cientos de preguntas reales, halle los vecinos verdaderos revisándolo todo y mire qué proporción encuentra el índice. Esa proporción se llama [exhaustividad](/glossary/recall/).

Una [base de datos vectorial](/glossary/vector-database/) suele construir el índice por sí misma, y solo queda elegir su tipo y ese ajuste.
