---
layout: term
permalink: /es/glossary/hnsw/
term: hnsw
title: HNSW
aka: Hierarchical navigable small world, búsqueda aproximada de vecinos
seo_title: HNSW, el grafo detrás de la búsqueda vectorial rápida
seo_description: "Cómo está hecho el grafo HNSW y qué hacen ef y M. Una imagen donde usted elige un punto y ve la búsqueda, y una prueba con 49 754 vectores de GPT-2."
answer: HNSW es una forma de encontrar rápido, entre muchísimos vectores, los más cercanos a uno dado. Enlaza de antemano cada vector con unos pocos vecinos y los reparte por pisos. La búsqueda empieza arriba, donde hay pocos puntos y los pasos son largos, y abajo llega al más cercano. A la mayoría de los puntos ni siquiera los mira.
play:
  picture: Un grafo de 220 puntos y el camino de una búsqueda
  compared: Puntos revisados
  all: Puntos en total
  hit: Encontró el más cercano
  found: sí
  missed: "no"
  ask: Preguntar en otro lugar
  note: Presione la imagen y la búsqueda irá hasta ese lugar. Los puntos grandes viven en los pisos altos, donde ella empieza. El control ef fija cuántos de sus mejores hallazgos recuerda la búsqueda. Si se atasca cerca de la meta, suba ef.
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Una búsqueda de artículos donde los 64 183 vectores todavía se revisan uno por uno"
sources:
  - "Malkov, Y. A., & Yashunin, D. A. (2016). [Efficient and robust approximate nearest neighbor search using hierarchical navigable small world graphs](https://arxiv.org/abs/1603.09320). *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 42(4), 824–836."
  - "[hnswlib](https://github.com/nmslib/hnswlib)."
near: [vector-index, cosine-similarity, bi-encoder, rag]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-hnsw.png
og_image_alt: HNSW, el grafo detrás de la búsqueda vectorial rápida
last_modified_at: 2026-12-29
---

{% include glossary/hnsw.liquid %}

## Cómo funciona

Para la búsqueda, los textos y las imágenes se convierten en [vectores](/glossary/embedding/), y los parecidos quedan cerca. Para cada vector nuevo se elige al azar un piso máximo, y el vector se coloca en él y en todos los de abajo. Por eso arriba hay muy pocos vectores y abajo están todos. En cada uno de sus pisos recuerda a varios de sus vecinos más cercanos. La búsqueda pasa siempre al vecino que esté más cerca de la pregunta, y cuando ya nadie lo está, baja un piso.

```python
import time
import hnswlib, numpy as np
from transformers import AutoModelForCausalLM

V = AutoModelForCausalLM.from_pretrained("gpt2").transformer.wte.weight.detach().numpy()
V = V / np.linalg.norm(V, axis=1, keepdims=True)              # 50,257 vectors of 768 numbers
V, Q = np.delete(V, np.s_[::100], axis=0), V[::100]             # 503 of them ask, the rest are searched

def ask(index):
    start = time.time(); found, _ = index.knn_query(Q, k=10, num_threads=1)
    return found, 1000 * (time.time() - start) / len(Q)

flat = hnswlib.BFIndex(space="cosine", dim=V.shape[1])
flat.init_index(max_elements=len(V)); flat.add_items(V)
true, spent = ask(flat)
print(f"every vector           {spent:.2f} ms a query")

index = hnswlib.Index(space="cosine", dim=V.shape[1])
index.init_index(max_elements=len(V), M=16, ef_construction=200)
index.add_items(V)
for ef in (10, 100, 400):
    index.set_ef(ef)
    found, spent = ask(index)
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, true)])
    print(f"ef {ef:3}  recall@10 {recall:.2f}  {spent:.2f} ms a query")
```

<pre class="gl-out" markdown="0"><code>every vector 30.49 ms a query
ef 10 recall@10 0.51 0.27 ms a query
ef 100 recall@10 0.93 1.53 ms a query
ef 400 recall@10 0.98 4.10 ms a query</code></pre>

Aquí 503 palabras del vocabulario de GPT-2 buscan a sus diez más cercanas entre las otras 49 754. Revisarlas todas lleva 30 milisegundos por pregunta. HNSW, con ef igual a 100, encuentra el 93% de los mismos vecinos (es el recall@10 de la salida) en un milisegundo y medio.

## Qué hacen ef y M

| Parámetro | Qué significa | Si se aumenta |
|---|---|---|
| ef | cuántos mejores hallazgos recuerda la búsqueda | más exacto y más lento |
| ef_construction | lo mismo durante la construcción | mejor grafo, más espera |
| M | cuántos vecinos recuerda un punto | más exacto, más memoria |

HNSW revisa solo una parte de los puntos y puede pasar por alto el más cercano; por eso esta búsqueda se llama aproximada. A cambio su tiempo crece muy despacio, más o menos como el logaritmo de la cantidad de puntos.

## Base de datos vectorial {#vector-database}

La base guarda los vectores junto con sus textos y etiquetas, construye con ellos un grafo como este (se llama índice) y sabe buscar con condiciones, por ejemplo, solo entre las cartas de marzo. HNSW está en pgvector, Qdrant, Milvus, Weaviate y la biblioteca FAISS. Mientras haya unas decenas de miles de documentos, alcanza con revisarlos todos.
