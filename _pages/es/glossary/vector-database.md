---
layout: term
permalink: /es/glossary/vector-database/
term: vector-database
title: "Base de datos vectorial"
aka: "Vector database, pgvector, Qdrant, Milvus"
seo_title: "Base de datos vectorial, buscar por significado"
seo_description: "Una base de datos vectorial guarda textos e imágenes como listas de números y halla los parecidos. Cómo filtra, qué más sabe hacer y cuándo no hace falta."
answer: "Una base de datos vectorial es un almacén que sabe hallar lo que se parece por su significado. Una red neuronal convierte antes los textos, imágenes o sonidos en vectores, listas de cientos de números, y las cosas parecidas reciben listas parecidas. La base las guarda junto con los originales y encuentra deprisa las más cercanas a una pregunta. Una base normal busca coincidencias exactas, y esta busca lo más parecido. Se usa sobre todo para hallar documentos para un modelo de lenguaje."
draw:
  label: "Cuántos de diez resultados quedaron cuando solo hacían falta correos de marzo. Primero la búsqueda y luego el filtro, 0. Primero el filtro y luego la búsqueda, 10."
  rows:
    - { name: "primero buscar", width: 0, text: "0 de 10", rest: true }
    - { name: "primero filtrar", width: 100, text: "10 de 10" }
  note: "Hacían falta los diez correos más cercanos, pero solo de marzo. Si primero se hallan los diez más cercanos de todos y luego se descartan los otros meses, en nuestro ejemplo no queda ninguno. Si primero se elige marzo, se hallan los diez."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Una búsqueda en 57 986 artículos sin ninguna base, comparando todos los vectores"
sources:
  - "Johnson, J., Douze, M., & Jégou, H. (2017). [Billion-scale similarity search with GPUs](https://arxiv.org/abs/1702.08734). IEEE Transactions on Big Data."
  - "[pgvector: open-source vector similarity search for Postgres](https://github.com/pgvector/pgvector)."
near: [hnsw, vector-index, embedding, chunking]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-vector-database.png
og_image_alt: "Base de datos vectorial, buscar por significado"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Qué se guarda en ella

Cada registro tiene tres partes.

| Parte | Ejemplo |
|---|---|
| Un vector | 384 números que una red hizo a partir de un texto |
| El original | el propio texto o un enlace al archivo |
| Etiquetas | la fecha, el autor, el idioma, quién puede leerlo |

La red que convierte textos en vectores se llama codificador, y los vectores, [embeddings](/glossary/embedding/). La pregunta pasa por la misma red, y la base halla los vectores más cercanos a ella.

## Cómo busca deprisa

Lo más sencillo es comparar la pregunta con todos los vectores. Con cien mil registros tarda centésimas de segundo, y no hace falta nada más ingenioso.

Cuando hay millones se construye un [índice](/glossary/vector-index/), una estructura gracias a la cual solo hay que revisar una parte pequeña de los vectores. El más popular es [HNSW](/glossary/hnsw/). Una búsqueda así a veces pasa por alto alguno de los vectores más cercanos, pero es decenas de veces más rápida, y en bases grandes, cientos.

## Qué sabe hacer además de buscar

Pocas veces hace falta buscar en todo a la vez. Suele haber una condición, por ejemplo que el correo sea de marzo, que el documento esté en inglés o que este empleado tenga permiso para verlo. Y es importante cuándo se comprueba esa condición.

Nuestro programa crea 10 000 correos con vectores y meses al azar y busca los diez más cercanos entre los de marzo. Lo hace de dos maneras.

```python
import sqlite3
import numpy as np

rng = np.random.default_rng(0)
vectors = rng.normal(size=(10_000, 64)).astype(np.float32)          # stand for the vectors of 10,000 emails
vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
months = rng.integers(1, 13, 10_000)

base = sqlite3.connect(":memory:")
base.execute("CREATE TABLE emails (id INTEGER PRIMARY KEY, month INTEGER, vector BLOB)")
base.executemany("INSERT INTO emails VALUES (?, ?, ?)",
                 [(i, int(m), v.tobytes()) for i, (m, v) in enumerate(zip(months, vectors))])

def nearest(question, rows, k=10):
    ids = [i for i, _ in rows]
    table = np.stack([np.frombuffer(v, np.float32) for _, v in rows])
    return [ids[j] for j in np.argsort(-table @ question)[:k]]

question = rng.normal(size=64).astype(np.float32)
march = {i for i, in base.execute("SELECT id FROM emails WHERE month = 3")}

found = nearest(question, base.execute("SELECT id, vector FROM emails").fetchall())
print("search, then keep March:", len([i for i in found if i in march]), "of 10")
found = nearest(question, base.execute("SELECT id, vector FROM emails WHERE month = 3").fetchall())
print("take March, then search:", len([i for i in found if i in march]), "of 10")
```

<pre class="gl-out" markdown="0"><code>search, then keep March: 0 of 10
take March, then search: 10 of 10</code></pre>

En el primer caso (*search, then keep March*, «buscar y luego dejar marzo») se hallaron los diez más cercanos de todos los correos, y ninguno era de marzo. De marzo es más o menos uno de cada doce correos, así que con otra pregunta podrían quedar uno o dos. En el segundo (*take March, then search*, «tomar marzo y luego buscar») se eligieron antes los de marzo y se buscó entre ellos, así que hubo diez resultados.

Tras el filtro, nuestro programa comparó la pregunta con todos los correos de marzo. Con millones de registros eso es lento, y el índice está construido sobre todos ellos a la vez. Por eso las buenas bases vectoriales comprueban la condición mientras buscan en el índice. Cuando elija una, pruebe justo eso, con una condición que cumplan pocos registros.

Una base permite además añadir y borrar registros sin reconstruirlo todo, conserva los datos tras un reinicio y atiende a muchos programas a la vez.

## Cuándo hace falta una base aparte

| Situación | Qué conviene |
|---|---|
| Hasta unos cien mil registros | guardarlos en una lista en memoria y revisarlos todos |
| Los datos ya están en PostgreSQL | la extensión pgvector |
| Millones de registros, mucha carga | Qdrant, Milvus, Weaviate |
| Investigación, los datos no cambian | la biblioteca FAISS |

La calidad de la búsqueda depende sobre todo del codificador y de cómo se [cortaron los documentos](/glossary/chunking/). Si la búsqueda devuelve documentos equivocados, cambiar de base no suele ayudar.

Y una cosa más. Los vectores hechos por codificadores distintos no se pueden comparar, así que al cambiar de codificador hay que calcular de nuevo todos los registros.
