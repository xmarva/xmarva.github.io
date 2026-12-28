---
layout: post
lang: es
permalink: /es/blog/2026/transformer-architectures-03-search/
title: "Búsqueda semántica, de Sentence-BERT a ColBERT"
date: 2026-04-08 12:00:00
last_updated: 2026-11-02
description: "Escribimos desde cero BM25, un bicodificador, un reordenador y ColBERT, y montamos con ellos un buscador para 58 000 artículos de machine learning."
tags: [transformer-architectures, sentence-bert, colbert, embeddings, retrieval, search]
categories: machine-learning
thumbnail: /assets/posts/arch/03/es/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/03/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Arquitecturas Transformer, de BERT a la difusión</strong> · lección 3 de 15 · <a href="/teaching/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-03-embeddings-search">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a03_search.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">código en GitHub</a></p>

En 2019 ningún modelo leía inglés mejor que BERT, y pocos buscaban peor. Para encontrar las dos frases más parecidas entre 10 000 tenía que leer todas las parejas posibles, unos 50 millones de pasadas y unas 65 horas de cómputo.

Nils Reimers e Iryna Gurevych, de la Universidad Técnica de Darmstadt, cambiaron una sola cosa. Hicieron que BERT leyera cada frase una vez y la resumiera en un vector, con lo que comparar dos textos se redujo a un producto escalar. La misma búsqueda pasó a tardar unos 5 segundos<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Reimers, N., &amp; Gurevych, I. (2019). Sentence-BERT: sentence embeddings using Siamese BERT-networks. EMNLP-IJCNLP 2019.">1</a>]</sup>.

Hoy Sentence-BERT está, con un nombre o con otro, detrás de la mayoría de los buscadores que usamos. Encuentra los documentos con los que responde un sistema RAG, propone los «artículos relacionados», detecta duplicados y responde en el cuadro de búsqueda de los sitios de documentación. También tiene rivales, con ventajas y costos muy distintos, y hay una fórmula de hace treinta años que ninguno de ellos puede permitirse ignorar.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/03/es/hero-light.png" width="760" alt="Tres maneras de comparar una consulta con un documento. El codificador cruzado lee los dos textos unidos en una sola entrada y devuelve una puntuación de relevancia, a costa de una pasada completa del codificador por cada par. El bicodificador, Sentence-BERT, convierte cada texto por separado en un vector y compara los vectores por el coseno, así que los documentos se pueden codificar antes de que llegue ninguna consulta. La interacción tardía, ColBERT, también los codifica por separado, pero guarda un vector por token; cada token de la consulta busca su mejor pareja en el documento, y la puntuación es la suma de esas similitudes" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/03/es/hero-dark.png" width="760" alt="Tres maneras de comparar una consulta con un documento. El codificador cruzado lee los dos textos unidos en una sola entrada y devuelve una puntuación de relevancia, a costa de una pasada completa del codificador por cada par. El bicodificador, Sentence-BERT, convierte cada texto por separado en un vector y compara los vectores por el coseno, así que los documentos se pueden codificar antes de que llegue ninguna consulta. La interacción tardía, ColBERT, también los codifica por separado, pero guarda un vector por token; cada token de la consulta busca su mejor pareja en el documento, y la puntuación es la suma de esas similitudes" loading="lazy">

En esta lección construiremos los tres buscadores de la figura, comprobaremos cada uno con los pesos reales y los enfrentaremos en una tarea en la que es fácil distinguir una búsqueda buena de una mala: encontrar artículos de machine learning a partir de las preguntas que de verdad hacen los investigadores.

**Qué vamos a hacer**

1. Escribir BM25, la fórmula que todo buscador neuronal todavía tiene que superar, y ver hasta dónde se llega contando palabras.
2. Entender por qué los vectores de un codificador, tal como salen, no sirven para buscar, y arreglarlo como lo hace Sentence-BERT. Entrenaremos un bicodificador (bi-encoder) con negativos del mismo lote y sin más datos que los títulos y los resúmenes de los propios artículos.
3. Cargar en el mismo código el modelo más descargado del Hub de Hugging Face, averiguar qué se gana con mil millones de pares de entrenamiento y adaptarlo a nuestro corpus en diez minutos.
4. Escribir un reordenador, que es un codificador cruzado (cross-encoder), y la interacción tardía de ColBERT, y comprobar los dos con los pesos reales.
5. Montar un buscador con esas piezas y medir qué aporta cada una en calidad y qué cuesta en tiempo y en memoria.

**Qué hace falta**: una GPU. En Kaggle, *Settings → Accelerator → GPU*; en Colab, *Runtime → Change runtime type → T4 GPU*. El notebook descarga cinco codificadores pequeños y los títulos y resúmenes de 64 000 artículos, y entrena dos codificadores durante diez minutos cada uno. En una T4 tarda unos 45 minutos.

## Preparativos
{: id="setup"}

Un pequeño paquete auxiliar, `tfs`, dibuja los gráficos y los tokens coloreados del curso y sabe dónde se ejecuta el notebook (en Kaggle, en Colab o en su máquina). Todo lo que la lección enseña está escrito en el propio notebook.

```python
import importlib.util
import subprocess
import sys

TFS = "git+https://github.com/mlsamurai/transformers-from-scratch@main"
if importlib.util.find_spec("tfs") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", TFS])

from tfs import env
from tfs.viz import table, token_chips, use_course_style

env.quiet()  # no progress bars or environment warnings in the outputs
SEED = 42
env.seed_everything(SEED)
COLORS = use_course_style()
WORK_DIR = env.work_dir()
```

```python
import json
import math
import re
import string
import time
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from IPython.display import display
from safetensors.torch import load_file
from tfs.viz import bars, heatmap
from transformers import AutoTokenizer
# the reference implementations, for the checks
from transformers import AutoModelForSequenceClassification, BertModel

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda" or SMOKE, "This lesson encodes 58,000 papers six times: use a GPU."
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
half = torch.float16 if device == "cuda" else torch.float32  # what indexes are stored in
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Las 597 preguntas y los 64 183 artículos
{: id="1-the-task-597-questions-64183-papers"}

LitSearch es un benchmark creado en Princeton a partir de la manera en que los investigadores buscan artículos<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Ajith, A., Xia, M., Chevalier, A., Goyal, T., Chen, D., &amp; Gao, T. (2024). LitSearch: a retrieval benchmark for scientific literature search. EMNLP 2024.">2</a>]</sup>. Tiene 597 preguntas. Una parte las redactó GPT-4 con párrafos de artículos reales que citan otro trabajo, y lo que hay que encontrar es el trabajo citado. Las demás las escribieron autores de artículos de ACL 2023 y de ICLR 2024 sobre sus propios artículos.

Los creadores del benchmark revisaron a mano todas las preguntas. El corpus reúne 64 183 artículos de la ACL Anthology y de ICLR, y cada pregunta busca uno de ellos, o unos pocos.

La prueba no se hizo para halagar a nadie. En el artículo que la presenta, el buscador de Google y las herramientas para investigadores quedan hasta 32 puntos de recall por detrás del mejor buscador neuronal. Enseguida veremos qué es el recall.

Los archivos del corpus traen además el texto completo de los artículos, más de un gigabyte. A nosotros nos bastan los títulos y los resúmenes, y como Parquet guarda cada columna aparte, leemos solo esas dos y la del identificador, directamente del Hub de Hugging Face. Son unos 35 MB en lugar de 1,2 GB.

```python
LITSEARCH = "hf://datasets/princeton-nlp/LitSearch/"
queries = pd.read_parquet(LITSEARCH + "query/full-00000-of-00001.parquet")
shards = [pd.read_parquet(LITSEARCH + f"corpus_clean/full-{k:05d}-of-00006.parquet",
                          columns=["corpusid", "title", "abstract"])
          for k in range(1 if SMOKE else 6)]
papers = pd.concat(shards, ignore_index=True)
print(f"{len(queries)} questions, {len(papers):,} papers")

has_text = (papers["title"].str.len() > 0) | (papers["abstract"].str.len() > 0)
print(f"{(~has_text).sum():,} papers have neither a title nor an abstract: we drop them")
papers = papers[has_text].reset_index(drop=True)
if SMOKE:  # a small corpus that still holds the answers to a few questions
    wanted = {i for ids in queries["corpusids"] for i in ids}
    keep = papers["corpusid"].isin(wanted) | (papers.index < 600)
    papers = papers[keep].reset_index(drop=True)

titles = papers["title"].str.strip().tolist()
texts = [f"{t}. {a}" if t and a else t or a
         for t, a in zip(titles, papers["abstract"].str.strip())]
row_of = {paper: i for i, paper in enumerate(papers["corpusid"])}
queries["gold"] = [[row_of[i] for i in ids if i in row_of] for ids in queries["corpusids"]]
queries = queries[queries["gold"].map(len) > 0].reset_index(drop=True)
if SMOKE:
    queries = queries.head(24)
questions, gold = queries["query"].tolist(), queries["gold"].tolist()
print(f"{len(questions)} questions keep at least one paper to find, among {len(texts):,}")
```

<pre class="tfs-printed" markdown="0"><code>597 questions, 64,183 papers
6,197 papers have neither a title nor an abstract: we drop them
593 questions keep at least one paper to find, among 57,986</code></pre>

Estas son algunas de las preguntas, con el artículo que busca cada una:

```python
examples = queries.groupby("query_set").head(1)
table(pd.DataFrame({"question": examples["query"],
                    "the paper it wants": [titles[g[0]] for g in examples["gold"]],
                    "set": examples["query_set"]}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">the paper it wants</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">set</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Are there any research papers on methods to compress large-scale language models using task-agnostic knowledge distillation techniques?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">TinyBERT: Distilling BERT for Natural Language Understanding</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">inline_acl</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">*Could you suggest a dataset with legally or ethically contentious content, and labels for acceptable and non-acceptable questions.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">SQUARE: A Large-Scale Dataset of Sensitive Questions and Acceptable Responses Created Through Human-Machine Collaboration</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">inline_nonacl</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Are there any examples of using dense phrase retrieval systems in the automatic curation of entity dictionaries?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Automatic Creation of Named Entity Recognition Datasets by Querying Phrase Representations</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">manual_acl</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Can we reduce visual tokens in vision transformers right from the beginning?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">SparseFormer: Sparse Visual Recognition via Limited Latent Tokens</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">manual_iclr</td></tr></tbody></table></div>

Suenan como las de un colega que nos detiene en el pasillo. Unas son muy concretas, como «¿hay algún artículo que aplique grandes modelos de lenguaje a las matrices progresivas visuales de Raven?», y otras, tan amplias que tienen varias respuestas correctas. LitSearch marca estas últimas con `specificity = 0`.

Los títulos están en el corpus tal como salieron de los PDF, unos en mayúsculas, otros con el encabezado de la conferencia por delante. Así son los corpus reales.

LitSearch evalúa los buscadores por su **recall@k** (en español, exhaustividad). De los artículos que busca una pregunta, mide qué proporción aparece entre los *k* primeros resultados.

La mayoría de las preguntas busca un único artículo, así que el recall@5 dice, más o menos, con qué frecuencia sale el artículo correcto en la primera pantalla. Junto a él anotaremos lo que cuesta cada método, en milisegundos por pregunta y en tamaño del índice.

```python
results = []


def evaluate(name, scores, seconds, index_bytes):
    """Recall@5 and @20, from the score of every paper for every question."""
    top = torch.as_tensor(scores).topk(20, dim=1).indices.cpu().numpy()
    row = {"method": name}
    for k in (5, 20):
        found = [len(set(g) & set(t[:k])) / len(g) for g, t in zip(gold, top)]
        row[f"recall@{k}"] = np.mean(found)
    row["ms per question"] = 1000 * seconds / len(questions)
    row["index, MB"] = index_bytes / 1e6
    results.append(row)
    return table(pd.DataFrame([row]))
```

## 2. BM25 cuenta palabras con cuidado
{: id="2-bm25-counting-words-carefully"}

Antes de las redes neuronales, los buscadores puntuaban un documento por las palabras que compartía con la consulta, y la mayoría acabó adoptando la misma fórmula, **BM25**. Nació en los años noventa en el sistema Okapi, de Stephen Robertson, en la City University de Londres. El informe para la conferencia TREC-3 la presenta sin ninguna ceremonia: «en la práctica, combinamos BM11 y BM15 en una sola función, BM25»<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Robertson, S. E., Walker, S., Jones, S., Hancock-Beaulieu, M., &amp; Gatford, M. (1995). Okapi at TREC-3. The Third Text REtrieval Conference (TREC-3), NIST SP 500-226.">3</a>]</sup>.

Treinta años después es la que usan por defecto Lucene, Elasticsearch y OpenSearch, y el primer modelo de referencia de cualquier artículo sobre búsqueda. Para una consulta $$q$$ y un documento $$d$$:

$$\text{BM25}(q, d) = \sum_{w \in q} \text{IDF}(w) \cdot
\frac{f(w, d)\,(k_1 + 1)}{f(w, d) + k_1 \left(1 - b + b\,\frac{|d|}{\text{avgdl}}\right)},
\qquad \text{IDF}(w) = \ln\left(1 + \frac{N - n(w) + 0{,}5}{n(w) + 0{,}5}\right)$$

donde $$f(w, d)$$ es cuántas veces aparece la palabra en el documento; $$|d|$$, la longitud del documento en palabras; avgdl, la longitud media; $$N$$, el número de documentos, y $$n(w)$$, cuántos de ellos contienen la palabra.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/03/es/bm25-light.png" width="760" alt="BM25 suma lo que vale en el documento cada palabra de la consulta. Ese valor es el producto de tres factores. El primero es lo rara que resulta la palabra en la colección (la frecuencia inversa de documento, IDF); el segundo, cuántas veces aparece en el documento, con un rendimiento decreciente que regula k1; el tercero, la longitud del documento respecto a la media, que regula b, para que un documento largo no gane a fuerza de repetirlo todo" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/03/es/bm25-dark.png" width="760" alt="BM25 suma lo que vale en el documento cada palabra de la consulta. Ese valor es el producto de tres factores. El primero es lo rara que resulta la palabra en la colección (la frecuencia inversa de documento, IDF); el segundo, cuántas veces aparece en el documento, con un rendimiento decreciente que regula k1; el tercero, la longitud del documento respecto a la media, que regula b, para que un documento largo no gane a fuerza de repetirlo todo" loading="lazy">

Los tres factores son sentido común puesto por escrito. Una palabra rara dice más que una corriente. Si se repite, la segunda vez cuenta; la vigésima ya casi no añade nada.

Un resumen largo menciona más palabras solo por ser largo, de modo que tiene que repetirlas más para obtener la misma puntuación. BM25 se implementa con un **índice invertido**, una lista que para cada palabra guarda en qué documentos está y cuántas veces. Así una consulta solo toca los documentos con los que comparte al menos una palabra.

```python
STOP = set("""a an and are as at be been by can for from has have in into is it its
of on or our such than that the their these they this to using was we were which
with""".split())


def words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class BM25:
    def __init__(self, texts, k1=1.2, b=0.75):
        self.k1 = k1
        postings = defaultdict(list)
        self.lengths = np.zeros(len(texts), dtype=np.float32)
        for doc, text in enumerate(texts):
            counts = Counter(words(text))
            self.lengths[doc] = sum(counts.values())
            for word, count in counts.items():
                postings[word].append((doc, count))
        self.index = {}
        for w, p in postings.items():
            docs, counts = zip(*p)
            self.index[w] = (np.array(docs), np.array(counts, dtype=np.float32))
        n = len(texts)
        self.idf = {w: math.log(1 + (n - len(d) + 0.5) / (len(d) + 0.5))
                    for w, (d, _) in self.index.items()}
        # the length part of the denominator, the same for every query
        self.norm = k1 * (1 - b + b * self.lengths / self.lengths.mean())

    def scores(self, query):
        out = np.zeros(len(self.lengths), dtype=np.float32)
        for w in set(words(query)):
            if w in self.index:
                docs, f = self.index[w]
                out[docs] += self.idf[w] * f * (self.k1 + 1) / (f + self.norm[docs])
        return out


start = time.time()
bm25 = BM25(texts)
postings = sum(len(docs) for docs, _ in bm25.index.values())
print(f"index: {len(bm25.index):,} words, {postings:,} postings, "
      f"built in {time.time() - start:.0f} s")
```

<pre class="tfs-printed" markdown="0"><code>index: 107,892 words, 4,346,702 postings, built in 9 s</code></pre>

Esto es lo que BM25 considera importante en la primera pregunta. Palabras como *models* o *methods* aparecen en miles de resúmenes y pesan poco; *distillation* y *agnostic* son raras y llevan el peso de la consulta.

```python
query = questions[0]
weights = {w: bm25.idf.get(w, 0.0) for w in dict.fromkeys(words(query))}
bars(dict(sorted(weights.items(), key=lambda kv: -kv[1])), fmt="{:.1f}",
     title="IDF of each word of the first question")
plt.show()

fig, ax = plt.subplots(figsize=(6.4, 3.4))
f = np.arange(0, 21)
for ratio, color in [(0.5, COLORS["enc"]), (1.0, COLORS["att"]), (2.0, COLORS["dec"])]:
    norm = 1.2 * (1 - 0.75 + 0.75 * ratio)
    ax.plot(f, f * 2.2 / (f + norm), color=color, marker="o", ms=3,
            label=f"document {ratio:g}× the average length")
ax.set_xlabel("occurrences of the word in the document")
ax.set_ylabel("multiplier of the word's IDF")
ax.set_title("Diminishing returns for repetition, a handicap for length")
ax.legend()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/03/es/output-01.png" alt="Cuanto más rara es la palabra, más pesa. IDF de cada palabra de la primera pregunta: compress encabeza la lista con 6,3; la siguen distillation, agnostic y papers; al final están models, con 1,2, y language, con 1,0" loading="lazy">

<img class="tfs-output" src="/assets/posts/arch/03/es/output-02.png" alt="Cada repetición de una palabra vale menos que la anterior. Multiplicador del IDF según cuántas veces aparece la palabra en el documento: las tres curvas suben deprisa y luego se aplanan sin llegar a 2,2; la de un documento el doble de largo que la media va siempre por debajo, y la de uno que mide la mitad, por encima" loading="lazy">

El multiplicador nunca pasa de $$k_1 + 1 = 2{,}2$$, por mucho que se repita la palabra, y un documento el doble de largo que la media necesita 1,75 veces el número de apariciones para obtener la misma puntuación. Ya podemos buscar:

```python
start = time.time()
bm25_scores = torch.from_numpy(np.stack([bm25.scores(q) for q in questions]))
evaluate("BM25", bm25_scores, time.time() - start, postings * 8)  # int32 id + float32 count
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BM25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.45</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.03</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34.77</td></tr></tbody></table></div>

<p class="takeaway" markdown="1">Sin entrenamiento, sin GPU y con dos parámetros, BM25 pone el artículo correcto entre los cinco primeros en casi la mitad de las preguntas, un recall@5 de 0,45.</p>

Es el número que tendrán que superar los modelos que siguen, y la respuesta para quien dé por muerta la búsqueda por palabras.

## 3. Los vectores de un codificador se amontonan
{: id="3-an-encoders-own-vectors-a-crowd-in-a-narrow-cone"}

La manera obvia de convertir un codificador en buscador es promediar los vectores que calcula para los tokens de un texto y comparar los promedios por el coseno.

Reimers y Gurevych lo probaron con BERT y encontraron que «da embeddings de frase bastante malos, a menudo peores que el promedio de los embeddings GloVe». En sus pruebas de similitud semántica, el promedio de los vectores de BERT obtuvo 54,8 puntos y el vector `[CLS]` se quedó en 29,2, mientras que el promedio de los vectores de palabras GloVe, que son de 2014, llegaba a 61,3. Veamos por qué.

Tomemos **MiniLM-L6**, un codificador pequeño con la arquitectura de BERT. Microsoft destiló de un modelo mayor un MiniLM de 12 capas y 384 de ancho<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., &amp; Zhou, M. (2020). MiniLM: deep self-attention distillation for task-agnostic compression of pre-trained transformers. NeurIPS 2020.">4</a>]</sup>, y Nils Reimers, el mismo de antes, le quitó una capa de cada dos y lo dejó en seis.

Tiene cinco veces menos parámetros que BERT-base y, como se verá en la sección 5, de él salió el modelo de embeddings más popular que existe. Nuestro BERT de las lecciones anteriores carga estos pesos tal cual en cuanto le enseñamos a aceptar los identificadores de segmento, que le harán falta al codificador cruzado de la sección 6.

```python
class Embeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config["hidden_size"]
        self.words = nn.Embedding(config["vocab_size"], d)
        self.positions = nn.Embedding(config["max_position_embeddings"], d)
        self.segments = nn.Embedding(config["type_vocab_size"], d)
        self.norm = nn.LayerNorm(d, eps=config["layer_norm_eps"])
        self.dropout = nn.Dropout(config["hidden_dropout_prob"])

    def forward(self, ids, segments):
        positions = torch.arange(ids.shape[1], device=ids.device)
        x = self.words(ids) + self.positions(positions) + self.segments(segments)
        return self.dropout(self.norm(x))


class Layer(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, eps = config["hidden_size"], config["layer_norm_eps"]
        self.heads = config["num_attention_heads"]
        self.q, self.k, self.v, self.out = (nn.Linear(d, d) for _ in range(4))
        self.norm1 = nn.LayerNorm(d, eps=eps)
        self.up = nn.Linear(d, config["intermediate_size"])
        self.down = nn.Linear(config["intermediate_size"], d)
        self.norm2 = nn.LayerNorm(d, eps=eps)
        self.dropout = nn.Dropout(config["hidden_dropout_prob"])

    def split(self, x):
        batch, length, d = x.shape
        return x.view(batch, length, self.heads, d // self.heads).transpose(1, 2)

    def forward(self, x, padding):
        q, k, v = self.split(self.q(x)), self.split(self.k(x)), self.split(self.v(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        lowest = torch.finfo(scores.dtype).min  # not -inf: a row of -inf turns into NaN
        scores = scores.masked_fill(padding[:, None, None, :], lowest)
        y = (self.dropout(scores.softmax(dim=-1)) @ v).transpose(1, 2).reshape(x.shape)
        x = self.norm1(x + self.dropout(self.out(y)))
        return self.norm2(x + self.dropout(self.down(F.gelu(self.up(x)))))


class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embeddings = Embeddings(config)
        n_layers = config["num_hidden_layers"]
        self.layers = nn.ModuleList(Layer(config) for _ in range(n_layers))
        self.dim = config["hidden_size"]

    def forward(self, ids, padding, segments=None):
        segments = torch.zeros_like(ids) if segments is None else segments
        x = self.embeddings(ids, segments)
        for layer in self.layers:
            x = layer(x, padding)
        return x
```

Todos los modelos de esta lección llevan un BERT dentro y guardan sus tensores con los mismos nombres, con `bert.` por delante o sin él, así que un solo cargador sirve para todos. Devuelve aparte lo que el checkpoint traiga además del codificador, sea un pooler, un clasificador o la proyección de ColBERT.

```python
PARTS = {"q": "attention.self.query", "k": "attention.self.key",
         "v": "attention.self.value", "out": "attention.output.dense",
         "norm1": "attention.output.LayerNorm", "up": "intermediate.dense",
         "down": "output.dense", "norm2": "output.LayerNorm"}


def bert_names(config):
    names = {"embeddings.words.weight": "embeddings.word_embeddings.weight",
             "embeddings.positions.weight": "embeddings.position_embeddings.weight",
             "embeddings.segments.weight": "embeddings.token_type_embeddings.weight",
             "embeddings.norm.weight": "embeddings.LayerNorm.weight",
             "embeddings.norm.bias": "embeddings.LayerNorm.bias"}
    for i in range(config["num_hidden_layers"]):
        for ours, theirs in PARTS.items():
            for p in ("weight", "bias"):
                names[f"layers.{i}.{ours}.{p}"] = f"encoder.layer.{i}.{theirs}.{p}"
    return names


def load_encoder(repo, file="model.safetensors"):
    with open(hf_hub_download(repo, "config.json")) as f:
        config = json.load(f)
    path = hf_hub_download(repo, file)
    if file.endswith(".safetensors"):
        weights = load_file(path)
    else:
        weights = torch.load(path, map_location="cpu", weights_only=True)
    prefix = "bert." if "bert.embeddings.word_embeddings.weight" in weights else ""
    encoder = Encoder(config)
    names = bert_names(config)
    encoder.load_state_dict({ours: weights[prefix + t] for ours, t in names.items()})
    used = {prefix + theirs for theirs in names.values()}
    extra = {k.removeprefix(prefix): v for k, v in weights.items()
             if k not in used and not k.endswith("position_ids")}
    return encoder.to(device).eval(), extra


BASE = "nreimers/MiniLM-L6-H384-uncased"
base, _ = load_encoder(BASE, "pytorch_model.bin")
tokenizer = AutoTokenizer.from_pretrained(BASE)
print(f"{sum(p.numel() for p in base.parameters()) / 1e6:.1f}M parameters")
```

<pre class="tfs-printed" markdown="0"><code>22.6M parameters</code></pre>

El **embedding** de un texto es un solo vector. Lo obtenemos por **mean pooling**, es decir, promediamos los vectores de los tokens sin contar el relleno, y lo normalizamos a longitud uno para que el producto escalar de dos embeddings sea su coseno.

Antes de formar los lotes ordenamos los artículos por longitud. Así en cada lote caen textos de tamaño parecido, casi no hay relleno y la codificación va más o menos el doble de rápido.

```python
def pool(hidden, padding, how):
    if how == "cls":
        return hidden[:, 0]
    keep = (~padding).unsqueeze(-1).to(hidden.dtype)
    return (hidden * keep).sum(1) / keep.sum(1)


@torch.no_grad()
def embed(encoder, texts, max_length, how="mean", prefix="", batch_size=128, tok=None):
    tok = tok or tokenizer
    order = np.argsort([-len(t) for t in texts])
    out = torch.empty(len(texts), encoder.dim, device=device)
    for start in range(0, len(texts), batch_size):
        rows = order[start:start + batch_size]
        batch = tok([prefix + texts[i] for i in rows], padding=True, truncation=True,
                    max_length=max_length, return_tensors="pt").to(device)
        padding = batch["attention_mask"] == 0
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            hidden = encoder(batch["input_ids"], padding)
        vectors = pool(hidden.float(), padding, how)
        out[torch.as_tensor(rows, device=device)] = F.normalize(vectors, dim=-1)
    return out


def dense_search(name, encoder, how="mean", prefix="", tok=None):
    """Encode the corpus once, then every question, and score all papers by cosine."""
    docs = embed(encoder, texts, 256, how, tok=tok)
    start = time.time()
    found = embed(encoder, questions, 64, how, prefix, tok=tok) @ docs.T
    if device == "cuda":
        torch.cuda.synchronize()
    display(evaluate(name, found, time.time() - start, docs.numel() * 2))  # as float16
    return docs, found


start = time.time()
base_docs, base_scores = dense_search("MiniLM-L6, as pre-trained", base)
print(f"{len(texts):,} papers encoded in {time.time() - start:.0f} s")
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MiniLM-L6, as pre-trained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.53</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>57,986 papers encoded in 105 s</code></pre>

El recall, redondeado, es de 0,00 incluso entre los veinte primeros. El histograma muestra por qué. Compara los cosenos de parejas de artículos elegidos al azar con los de cada pregunta y el artículo que busca.

```python
def cosines(docs, found, n=4000):
    rng = torch.Generator().manual_seed(SEED)
    pairs = torch.randint(0, len(docs), (n, 2), generator=rng).to(device)
    random_pairs = (docs[pairs[:, 0]] * docs[pairs[:, 1]]).sum(1).cpu()
    right = torch.stack([found[i, wanted[0]] for i, wanted in enumerate(gold)]).cpu()
    return random_pairs, right


def cosine_histogram(ax, docs, found, title):
    random_pairs, right = cosines(docs, found)
    bins = np.linspace(-0.2, 1.0, 61)
    ax.hist(random_pairs, bins=bins, density=True, color=COLORS["line"], alpha=0.9,
            label="two random papers")
    ax.hist(right, bins=bins, density=True, color=COLORS["enc"], alpha=0.75,
            label="a question and its paper")
    ax.set_title(title)
    ax.set_xlabel("cosine")
    ax.set_yticks([])


fig, ax = plt.subplots(figsize=(6.4, 3.2))
cosine_histogram(ax, base_docs, base_scores, "MiniLM-L6 as pre-trained: all alike")
ax.legend(loc="upper left")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/03/es/output-03.png" alt="Para MiniLM-L6, tal como viene, todos los textos se parecen. Los cosenos de dos artículos elegidos al azar se apiñan alrededor de 0,95; los de una pregunta con su artículo, alrededor de 0,85" loading="lazy">

Dos resúmenes elegidos al azar tienen un coseno de alrededor de 0,95; una pregunta y el artículo que busca, de solo 0,85, más o menos.

Según este modelo, una pregunta suele estar más lejos de su propia respuesta que un resumen de otro elegido al azar. Los vectores dicen «esto es un resumen» o «esto es una pregunta» con mucha más fuerza que de qué trata el texto.

Y todos los vectores se amontonan. [Ethayarajh (2019)](https://arxiv.org/abs/1909.00512) encontró lo mismo en casi todas las capas de BERT, ELMo y GPT-2. Las representaciones de los tres son **anisótropas**, es decir, en lugar de repartirse en todas las direcciones «ocupan un cono estrecho del espacio vectorial».

¿Qué devuelve entonces este buscador? Estos son los artículos que más a menudo coloca entre los cinco primeros:

```python
top5 = base_scores.topk(5, dim=1).indices
n_papers = top5.unique().numel()
print(f"{n_papers} different papers fill the top five of {len(questions)} questions")
for paper, count in Counter(top5.flatten().tolist()).most_common(3):
    name = re.sub(r"\s+", " ", titles[paper] or "(no title) " + texts[paper])
    print(f"{count:>4} questions get: {name[:72]}")
```

<pre class="tfs-printed" markdown="0"><code>556 different papers fill the top five of 593 questions
  82 questions get: Why Neural Translations are the Right Length
  79 questions get: (no title) We detail methods for entity span identification and entity c
  70 questions get: Can language models capture syntactic associations without surface cues?</code></pre>

Los cinco primeros suelen cambiar de una pregunta a otra, pero unos cuantos artículos aparecen en todas partes. *Why Neural Translations are the Right Length* está entre las cinco mejores respuestas a 82 de las 593 preguntas, traten de lo que traten. Esos puntos están cerca del centro del montón y, por eso, cerca de todos los demás; los especialistas en búsqueda los llaman **hubs**.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

El preentrenamiento con máscaras nunca le pidió al modelo que juntara los textos de significado parecido y alejara los demás. Sus vectores están hechos para la capa siguiente, y nadie los preparó para que se compararan unos con otros. Si queremos que un codificador compare, hay que entrenarlo para eso.
</div>

## 4. Sentence-BERT aprende a comparar
{: id="4-sentence-bert-teaching-an-encoder-to-compare"}

Por su arquitectura, Sentence-BERT es un único codificador que se aplica a cada texto por separado, un **bicodificador** (el artículo lo llama siamés), con mean pooling encima. Toda la novedad está en el entrenamiento. En 2019 aprendió de SNLI y MultiNLI, dos conjuntos de pares de frases en los que unas personas habían anotado si la segunda se deduce de la primera, la contradice o ninguna de las dos cosas.

Hoy lo habitual es el **entrenamiento contrastivo con negativos del mismo lote**, que no necesita etiquetas. Le bastan pares de textos que van juntos, una pregunta con su respuesta o un título con su resumen.

El equipo de Smart Reply, de Google, lo contó en una frase: «usamos las respuestas de otros ejemplos del lote de entrenamiento […] como respuestas negativas»<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Henderson, M., Al-Rfou, R., Strope, B., Sung, Y., Lukács, L., Guo, R., Kumar, S., Miklos, B., &amp; Kurzweil, R. (2017). Efficient natural language response suggestion for Smart Reply. arXiv:1705.00652.">5</a>]</sup>. Dense Passage Retrieval convirtió el truco en la práctica habitual de la búsqueda<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Karpukhin, V., Oğuz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., &amp; Yih, W. (2020). Dense passage retrieval for open-domain question answering. EMNLP 2020.">6</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/03/es/inbatch-light.png" width="760" alt="Los demás resúmenes del lote sirven de respuestas incorrectas. Un lote con los títulos y los resúmenes de cuatro artículos: cada título se compara con todos los resúmenes, el suyo es la respuesta correcta y los demás son las incorrectas, así que la pérdida es la entropía cruzada de cada fila de la matriz de similitud" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/03/es/inbatch-dark.png" width="760" alt="Los demás resúmenes del lote sirven de respuestas incorrectas. Un lote con los títulos y los resúmenes de cuatro artículos: cada título se compara con todos los resúmenes, el suyo es la respuesta correcta y los demás son las incorrectas, así que la pérdida es la entropía cruzada de cada fila de la matriz de similitud" loading="lazy">

En un lote hay $$B$$ pares $$(t_i, a_i)$$, un título y su resumen. Cada título se compara con todos los resúmenes, y la pérdida le pide que reconozca el suyo entre los $$B$$, como en una clasificación con $$B$$ clases:

$$\mathcal{L} = -\frac{1}{B} \sum_{i=1}^{B} \log
\frac{\exp\left(s \cdot \cos(t_i, a_i)\right)}{\sum_{j=1}^{B} \exp\left(s \cdot \cos(t_i, a_j)\right)}$$

Esta pérdida tiene muchos nombres: InfoNCE<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: van den Oord, A., Li, Y., &amp; Vinyals, O. (2018). Representation learning with contrastive predictive coding. arXiv:1807.03748.">7</a>]</sup>, multiple negatives ranking loss, NT-Xent. La escala $$s = 20$$, que equivale a una temperatura de 0,05, es la que la biblioteca sentence-transformers usa por defecto. Los cosenos están en $$[-1, 1]$$, y sin la escala su softmax sería casi plano.

Nuestros pares son los títulos y los resúmenes del propio corpus, y ahí está el interés práctico. Para entrenar no usamos ni una pregunta de LitSearch, solo los artículos en los que vamos a buscar.

<div class="callout" markdown="1">
<p class="callout-label">En la práctica</p>

Una empresa que quiere un buscador para sus documentos rara vez tiene miles de consultas etiquetadas. Lo que siempre tiene son documentos, y los documentos tienen estructura: el título y el texto, la pregunta del cliente y la respuesta de soporte, el docstring de una función y su código.
</div>

```python
both = [i for i, (t, a) in enumerate(zip(titles, papers["abstract"])) if t and a.strip()]
pairs = [(titles[i], papers["abstract"][i]) for i in both]
BATCH, EPOCHS = (16, 1) if SMOKE else (128, 2)
steps = EPOCHS * (len(pairs) // BATCH)
if SMOKE:
    steps = 6
print(f"{len(pairs):,} title–abstract pairs, {steps:,} steps of {BATCH}")

student, _ = load_encoder(BASE, "pytorch_model.bin")


def pooled(model, texts, max_length):
    batch = tokenizer(texts, padding=True, truncation=True, max_length=max_length,
                      return_tensors="pt").to(device)
    padding = batch["attention_mask"] == 0
    with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        hidden = model(batch["input_ids"], padding)
    return F.normalize(pool(hidden.float(), padding, "mean"), dim=-1)


def train_bi_encoder(model, scale=20.0, lr=5e-5, warmup=100):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, 1 - s / steps))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    g = torch.Generator().manual_seed(SEED)
    order = torch.cat([torch.randperm(len(pairs), generator=g) for _ in range(EPOCHS)])
    log = []
    for step in range(steps):
        batch = [pairs[i] for i in order[step * BATCH:(step + 1) * BATCH]]
        t = pooled(model, [title for title, _ in batch], 32)
        a = pooled(model, [abstract for _, abstract in batch], 256)
        logits = scale * t @ a.T  # row i: title i against every abstract of the batch
        target = torch.arange(len(batch), device=device)
        loss = F.cross_entropy(logits, target)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        accuracy = (logits.argmax(1) == target).float().mean().item()
        log.append((loss.item(), accuracy))
    return model.eval(), np.array(log)


start = time.time()
student, log = train_bi_encoder(student)
print(f"trained in {time.time() - start:.0f} s")

fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 3.0))
window = max(1, len(log) // 40)
smooth = np.array([log[max(0, i - window):i + 1].mean(0) for i in range(len(log))])
left.plot(smooth[:, 0], color=COLORS["enc"])
left.set_title("loss")
right.plot(smooth[:, 1], color=COLORS["att"])
right.set_title(f"title finds its abstract among {BATCH}")
for ax in (left, right):
    ax.set_xlabel("step")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>55,631 title–abstract pairs, 868 steps of 128
trained in 529 s</code></pre>

<img class="tfs-output" src="/assets/posts/arch/03/es/output-04.png" alt="El modelo aprende en unos cientos de pasos. A la izquierda, la pérdida baja de 4,6 a unos 0,4; a la derecha, la proporción de títulos que encuentran su resumen entre 128 sube hasta alrededor de 0,9" loading="lazy">

En unos cientos de pasos, un título ya encuentra su resumen entre 128 nueve veces de cada diez. Pero esa es la tarea de entrenamiento. La evaluación dirá si lo aprendido sirve para preguntas que el modelo no ha visto nunca.

```python
student_docs, student_scores = dense_search("MiniLM-L6, trained here", student)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MiniLM-L6, trained here</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.46</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.53</td></tr></tbody></table></div>

En diez minutos el modelo ha pasado de no acertar nada a resolver un tercio de las preguntas, sin haber visto ni una sola en el entrenamiento. Sigue muy por debajo de BM25, y se entiende por qué. Un título no es una pregunta, y 55 000 pares no son muchos.

Así queda, después de entrenar, la matriz de similitud de ocho de los artículos con los que aprendió. Seis de los ocho títulos encuentran su resumen, en la diagonal. De los fallos también se aprende. SPREADING VECTORS FOR SIMILARITY SEARCH apenas comparte palabras con su resumen, que habla de cuantizadores para indexar.

Y las casillas oscuras de fuera de la diagonal no son ruido. Los dos artículos sobre aprendizaje federado, en las filas 3 y 5, quedan cada uno cerca del resumen del otro, que es justo lo que se le pide a un buscador.

```python
sample = both[:8]
short = [re.sub(r"\s+", " ", titles[i])[:38] for i in sample]
with torch.no_grad():
    t = pooled(student, [titles[i] for i in sample], 32)
    a = pooled(student, [papers["abstract"][i] for i in sample], 256)
heatmap((t @ a.T).cpu().numpy(), rows=short, cols=[f"abstract {k + 1}" for k in range(8)],
        annotate=True, fmt="{:.2f}", cell=0.62, vmin=-0.2, vmax=1.0, role="enc",
        title="Titles against abstracts after training")
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.0), sharex=True)
cosine_histogram(axes[0], base_docs, base_scores, "before")
cosine_histogram(axes[1], student_docs, student_scores, "after training on our pairs")
axes[0].legend(loc="upper left", fontsize=8)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/03/es/output-05.png" alt="Seis de los ocho títulos eligen su propio resumen. Similitud de ocho títulos, en las filas, con sus ocho resúmenes, en las columnas, después del entrenamiento: los seis aciertos están en la diagonal, entre 0,54 y 0,67; el cuarto título no se parece a ningún resumen y el séptimo prefiere el del sexto" loading="lazy">

<img class="tfs-output" src="/assets/posts/arch/03/es/output-06.png" alt="Con el entrenamiento, los cosenos se separan. A la izquierda, antes: los pares aleatorios de artículos y los de una pregunta con su artículo se apiñan casi todos por encima de 0,75. A la derecha, después: los pares aleatorios rodean el cero y las preguntas con su artículo quedan alrededor de 0,5" loading="lazy">

El cono se ha abierto. Los pares aleatorios de artículos se reparten ahora alrededor de cero, y las preguntas, que el modelo no vio durante el entrenamiento, quedan a su derecha, alrededor de 0,5. El modelo ha aprendido cuándo dos textos de este corpus dicen lo mismo, y se lo ha enseñado el propio corpus.

## 5. Qué se gana con mil millones de pares
{: id="5-what-a-billion-pairs-buy"}

Decir que **all-MiniLM-L6-v2** es el modelo de embeddings más popular es decir poco. Con 184 millones de descargas en el mes anterior a esta lección, es el modelo más descargado, de cualquier clase, de todo el Hub de Hugging Face.

Según su ficha, partió del mismo `nreimers/MiniLM-L6-H384-uncased` que nosotros y se entrenó con la misma pérdida y con 1 170 060 424 pares de 290 fuentes, entre ellas Reddit, Stack Exchange, WikiAnswers y PAQ. De esos pares, 41 769 185 son títulos con su resumen, del corpus de artículos científicos S2ORC, es decir, nuestra tarea a una escala 750 veces mayor. El entrenamiento duró 100 000 pasos de 1024 pares en una TPU v3-8.

La arquitectura, el punto de partida y la pérdida son los nuestros; solo cambian los datos, así que la comparación con nuestro modelo dirá cuánto valen. Cargamos los pesos en nuestro código y comprobamos el resultado con el `BertModel` de Hugging Face:

```python
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
minilm, _ = load_encoder(MINILM)
reference = BertModel.from_pretrained(MINILM).to(device).eval()
check = tokenizer(questions[:4], padding=True, return_tensors="pt").to(device)
padding = check["attention_mask"] == 0
with torch.no_grad():
    theirs = reference(**check).last_hidden_state
    ours = minilm(check["input_ids"], padding)
gap = (ours - theirs)[~padding].abs().max().item()
print(f"largest difference from Hugging Face: {gap:.1e}")
assert gap < 1e-3
del reference

minilm_docs, minilm_scores = dense_search("all-MiniLM-L6-v2", minilm)
```

<pre class="tfs-printed" markdown="0"><code>largest difference from Hugging Face: 1.8e-06</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.53</td></tr></tbody></table></div>

El modelo queda diez puntos por encima del nuestro, entrenado diez minutos, y todavía tres por debajo de BM25. Para ganar esos diez puntos hicieron falta 750 veces más títulos con resumen y otros mil millones de pares de todo tipo. Antes de seguir, hagamos una comprobación que no cuesta nada. El modelo se entrenó con mean pooling; vamos a leerlo con el vector `[CLS]`, la otra opción habitual:

```python
_ = dense_search("all-MiniLM-L6-v2, [CLS] instead of the mean", minilm, "cls")
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2, [CLS] instead of the mean</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.53</td></tr></tbody></table></div>

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

Doce puntos perdidos, sin un error y sin una advertencia. Los vectores parecen vectores y la búsqueda sigue funcionando, solo que peor. Un modelo son sus pesos y su pooling, y la ficha dice qué pooling le corresponde.
</div>

Ahora la pregunta más práctica de la sección. Tenemos un modelo general, entrenado con mil millones de pares, y un corpus con 55 000 pares propios. Si partimos de all-MiniLM-L6-v2, en vez del MiniLM-L6 original, y le damos unos minutos del mismo entrenamiento con nuestros títulos y resúmenes, ¿se adaptará a este corpus?

```python
adapted, _ = load_encoder(MINILM)
start = time.time()
adapted, adapted_log = train_bi_encoder(adapted, lr=2e-5)
found = adapted_log[-50:, 1].mean()
print(f"adapted in {time.time() - start:.0f} s; in the last 50 steps a title found "
      f"its abstract {found:.0%} of the time")
adapted_docs, adapted_scores = dense_search("all-MiniLM-L6-v2, adapted here", adapted)
```

<pre class="tfs-printed" markdown="0"><code>adapted in 527 s; in the last 50 steps a title found its abstract 97% of the time</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2, adapted here</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.51</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.65</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.53</td></tr></tbody></table></div>

<p class="takeaway" markdown="1">Con diez minutos del mismo entrenamiento, all-MiniLM-L6-v2 pasó de 0,42 a 0,51 y superó a BM25.</p>

El modelo general aportó lo que mil millones de pares enseñan sobre la lengua, y nuestros pares le mostraron cómo son los títulos y los resúmenes de este corpus. Es la mejora más barata de la lección, y está al alcance de cualquiera que tenga un corpus. No pide etiquetas ni preguntas, y le basta una T4.

Los modelos **BGE**, de la Academia de Inteligencia Artificial de Pekín, son una versión más reciente de la misma idea<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Xiao, S., Liu, Z., Zhang, P., Muennighoff, N., Lian, D., &amp; Nie, J.-Y. (2023). C-Pack: packed resources for general Chinese embeddings. SIGIR 2024.">8</a>]</sup>. La arquitectura vuelve a ser la de BERT; lo nuevo es un preentrenamiento orientado a la búsqueda, un entrenamiento contrastivo con una colección más grande y más limpia, y una última fase con datos etiquetados.

El de tamaño base tiene 12 capas y 768 dimensiones. Su ficha dice dos cosas que es fácil pasar por alto. Una, que el embedding es el vector de `[CLS]` en lugar de la media. Otra, que la consulta, a diferencia del documento, debe empezar con una instrucción; si falta, avisa la ficha, habrá «una ligera degradación».

```python
BGE = "BAAI/bge-base-en-v1.5"
INSTRUCTION = "Represent this sentence for searching relevant passages: "
bge, _ = load_encoder(BGE)
bge_tokenizer = AutoTokenizer.from_pretrained(BGE)
bge_docs, bge_scores = dense_search("bge-base-en-v1.5", bge, "cls", INSTRUCTION,
                                   tok=bge_tokenizer)
_ = dense_search("bge-base-en-v1.5, mean pooling, no instruction", bge,
                 tok=bge_tokenizer)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">bge-base-en-v1.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.83</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.07</td></tr></tbody></table></div>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">bge-base-en-v1.5, mean pooling, no instruction</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.51</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.66</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.07</td></tr></tbody></table></div>

bge-base-en-v1.5, con el doble de capas y el doble de ancho, obtiene 0,50, prácticamente lo mismo que el modelo pequeño adaptado a nuestro corpus, con un índice el doble de grande y el triple de tiempo por pregunta. La segunda línea trae una sorpresa.

Usado en contra de lo que aconseja su ficha, con mean pooling y sin instrucción, bge no rinde peor. La ligera degradación que la ficha anuncia cuando falta la instrucción se pierde aquí en el ruido, mientras que all-MiniLM-L6-v2 leído con `[CLS]` perdió doce puntos. El pooling importa en unos modelos y en otros no, y la única forma de saberlo es probarlo.

```python
table(pd.DataFrame(results))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BM25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.45</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.03</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34.77</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MiniLM-L6, as pre-trained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.53</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MiniLM-L6, trained here</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.46</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.53</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.53</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2, [CLS] instead of the mean</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.53</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2, adapted here</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.51</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.65</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.53</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">bge-base-en-v1.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.83</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.07</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">bge-base-en-v1.5, mean pooling, no instruction</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.51</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.66</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.07</td></tr></tbody></table></div>

## 6. El codificador cruzado lee la pregunta y el artículo juntos
{: id="6-the-cross-encoder-reading-the-question-and-the-paper-together"}

Un bicodificador nunca ve la consulta y el documento a la vez. Compara dos resúmenes hechos por separado.

Un **codificador cruzado** es un BERT corriente que lee un par de textos en el formato de entrada de la lección 1. La consulta y el documento entran como una sola secuencia, `[CLS] query [SEP] document [SEP]`, cada parte con su identificador de segmento, y en todas las capas cada token de la consulta atiende a cada token del documento.

Encima lleva un clasificador que convierte el vector `[CLS]` en un número, la puntuación de relevancia.

BERT consiguió uno de sus primeros éxitos en la búsqueda justo así, como segunda etapa después de BM25<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Nogueira, R., &amp; Cho, K. (2019). Passage re-ranking with BERT. arXiv:1901.04085.">9</a>]</sup>. De las tres arquitecturas, el codificador cruzado es la más precisa y también la más cara, porque hasta que no llega la consulta no se puede calcular nada.

Puntuar los 58 000 artículos para una sola pregunta exigiría 58 000 pasadas del codificador. Por eso el codificador cruzado se usa como **reordenador** (reranker). Un buscador rápido propone unas decenas de candidatos y el reordenador los pone en orden.

Tomamos `cross-encoder/ms-marco-MiniLM-L6-v2`, el mismo MiniLM de seis capas entrenado con MS MARCO, una colección de consultas reales de Bing con los pasajes en los que unos editores humanos encontraron la respuesta. Además del codificador tiene el **pooler** de BERT, una capa densa con tanh sobre el vector `[CLS]`, y el clasificador, con una sola salida.

```python
class CrossEncoder(nn.Module):
    def __init__(self, repo):
        super().__init__()
        self.encoder, extra = load_encoder(repo)
        d = self.encoder.dim
        self.pooler, self.classifier = nn.Linear(d, d), nn.Linear(d, 1)
        self.pooler.load_state_dict({"weight": extra["pooler.dense.weight"],
                                     "bias": extra["pooler.dense.bias"]})
        self.classifier.load_state_dict({"weight": extra["classifier.weight"],
                                         "bias": extra["classifier.bias"]})

    def forward(self, ids, padding, segments):
        hidden = self.encoder(ids, padding, segments)
        return self.classifier(torch.tanh(self.pooler(hidden[:, 0]))).squeeze(-1)


RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
reranker = CrossEncoder(RERANKER).to(device).eval()
reranker_tokenizer = AutoTokenizer.from_pretrained(RERANKER)
# the reference reads the PyTorch file: this model's safetensors file keeps its tensors at
# offsets that aren't multiples of four bytes; Apple's CPU math library returns NaN there
reference = AutoModelForSequenceClassification.from_pretrained(RERANKER,
                                                               use_safetensors=False)
reference = reference.to(device).eval()
pair = reranker_tokenizer([questions[0]] * 2, [texts[gold[0][0]], texts[0]], padding=True,
                          truncation=True, max_length=256, return_tensors="pt").to(device)
with torch.no_grad():
    theirs = reference(**pair).logits.squeeze(-1)
    ours = reranker(pair["input_ids"], pair["attention_mask"] == 0, pair["token_type_ids"])
print("Hugging Face:", theirs.cpu().numpy().round(3), " ours:", ours.cpu().numpy().round(3))
assert (ours - theirs).abs().max() < 1e-3
del reference
print(reranker_tokenizer.convert_ids_to_tokens(pair["input_ids"][0])[:24])
```

<pre class="tfs-printed" markdown="0"><code>Hugging Face: [ 1.074 -9.094]  ours: [ 1.074 -9.094]
[&#x27;[CLS]&#x27;, &#x27;are&#x27;, &#x27;there&#x27;, &#x27;any&#x27;, &#x27;research&#x27;, &#x27;papers&#x27;, &#x27;on&#x27;, &#x27;methods&#x27;, &#x27;to&#x27;, &#x27;com&#x27;, &#x27;##press&#x27;, &#x27;large&#x27;, &#x27;-&#x27;, &#x27;scale&#x27;, &#x27;language&#x27;, &#x27;models&#x27;, &#x27;using&#x27;, &#x27;task&#x27;, &#x27;-&#x27;, &#x27;ag&#x27;, &#x27;##nostic&#x27;, &#x27;knowledge&#x27;, &#x27;di&#x27;, &#x27;##sti&#x27;]</code></pre>

El primer par es la primera pregunta con el artículo que busca; el segundo, la misma pregunta con un artículo cualquiera. Las puntuaciones son logits, y de ellas solo importa el orden. El reordenador toma los 50 primeros artículos de una búsqueda previa y sustituye sus puntuaciones por otras nuevas; los que estaban por debajo del puesto 50 siguen por debajo.

```python
@torch.no_grad()
def rerank(name, scores, depth=50, max_length=320):
    start = time.time()
    candidates = scores.topk(depth, dim=1).indices
    reranked = torch.full_like(scores, -1e4)
    for i, question in enumerate(questions):
        docs = candidates[i].tolist()
        batch = reranker_tokenizer([question] * depth, [texts[j] for j in docs],
                                   padding=True, truncation="only_second",
                                   max_length=max_length, return_tensors="pt").to(device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            logits = reranker(batch["input_ids"], batch["attention_mask"] == 0,
                              batch["token_type_ids"])
        reranked[i, candidates[i]] = logits.float()
    seconds = time.time() - start
    display(evaluate(name, reranked, seconds, 0))
    return reranked


reranked_minilm = rerank("all-MiniLM-L6-v2 → reranker", minilm_scores.to(device))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2 → reranker</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">131.45</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr></tbody></table></div>

<p class="takeaway" markdown="1">El reordenador lleva a all-MiniLM-L6-v2 de 0,42 a 0,54. Como lee cada uno de los 50 candidatos junto con la pregunta, coloca el artículo correcto entre los cinco primeros en unas 70 preguntas más.</p>

A cambio, tarda 131 ms por pregunta, quinientas veces lo que tardó la búsqueda que encontró los candidatos. Un reordenador siempre ofrece ese intercambio, más calidad por más tiempo.

## 7. ColBERT guarda un vector por token
{: id="7-colbert-a-vector-for-every-token"}

Entre los dos extremos está la **interacción tardía**, de Omar Khattab y Matei Zaharia, de Stanford<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Referencia 10: Khattab, O., &amp; Zaharia, M. (2020). ColBERT: efficient and effective passage search via contextualized late interaction over BERT. SIGIR 2020.">10</a>]</sup>. Como un bicodificador, ColBERT codifica la consulta y el documento por separado, de modo que los documentos se pueden indexar de antemano.

Pero en lugar de resumir el texto en un solo vector, conserva uno por token. Una capa lineal reduce cada vector de 768 dimensiones a 128, y después se normaliza.

La consulta y el documento se encuentran solo al final, en **MaxSim**. Cada token de la consulta busca en el documento el token que más se le parece, y la puntuación del documento es la suma de esas similitudes máximas. Comparada con un reordenador hecho con BERT, la búsqueda es, según los autores, «dos órdenes de magnitud más rápida y requiere cuatro órdenes de magnitud menos de FLOP por consulta».

$$\text{puntuación}(q, d) = \sum_{i \in q} \max_{j \in d} \cos(q_i, d_j)$$

<img class="tfs-figure tfs-light" src="/assets/posts/arch/03/es/maxsim-light.png" width="760" alt="En MaxSim cada token de la consulta se queda con su mejor pareja. Se compara por el coseno con todos los tokens del documento y conserva solo el valor más alto; la puntuación del documento es la suma de esos máximos. Aquí «rotary» encuentra «rotation» y «position» encuentra «position»; los tokens [MASK] que rellenan la consulta también buscan pareja" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/03/es/maxsim-dark.png" width="760" alt="En MaxSim cada token de la consulta se queda con su mejor pareja. Se compara por el coseno con todos los tokens del documento y conserva solo el valor más alto; la puntuación del documento es la suma de esos máximos. Aquí «rotary» encuentra «rotation» y «position» encuentra «position»; los tokens [MASK] que rellenan la consulta también buscan pareja" loading="lazy">

Para cargar el modelo real, ColBERTv2<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Referencia 11: Santhanam, K., Khattab, O., Saad-Falcon, J., Potts, C., &amp; Zaharia, M. (2022). ColBERTv2: effective and efficient retrieval via lightweight late interaction. NAACL 2022.">11</a>]</sup>, hay que cuidar unos cuantos detalles. El codificador es BERT-base. Después de `[CLS]`, la consulta lleva un token que la señala como consulta, y el documento lleva otro; el código de ColBERT los coloca en dos huecos libres del vocabulario de BERT, `[unused0]` y `[unused1]`.

Una consulta mide siempre 32 tokens. Lo que la pregunta no ocupa se llena con `[MASK]`. El modelo no atiende a esas máscaras, pero sus vectores de salida sí entran en MaxSim.

El artículo lo llama **query augmentation**, ampliación de la consulta. Las máscaras funcionan como términos de búsqueda adicionales, algo difusos, que el modelo rellena con lo que la pregunta da a entender. Los signos de puntuación del documento no entran en el índice.

```python
class ColBERT(nn.Module):
    def __init__(self, repo):
        super().__init__()
        self.encoder, extra = load_encoder(repo)
        self.linear = nn.Linear(self.encoder.dim, 128, bias=False)
        self.linear.load_state_dict({"weight": extra["linear.weight"]})

    def forward(self, ids, padding):
        return F.normalize(self.linear(self.encoder(ids, padding)), dim=-1)


COLBERT = "colbert-ir/colbertv2.0"
colbert = ColBERT(COLBERT).to(device).eval()
colbert_tokenizer = AutoTokenizer.from_pretrained(COLBERT)
Q_MARKER, D_MARKER = colbert_tokenizer.convert_tokens_to_ids(["[unused0]", "[unused1]"])
punctuation = colbert_tokenizer.convert_tokens_to_ids(list(string.punctuation))
PUNCTUATION = torch.tensor(punctuation, device=device)

reference = BertModel.from_pretrained(COLBERT).to(device).eval()
check = colbert_tokenizer(questions[:4], padding=True, return_tensors="pt").to(device)
padding = check["attention_mask"] == 0
with torch.no_grad():
    theirs = reference(**check).last_hidden_state
    ours = colbert.encoder(check["input_ids"], padding)
gap = (ours - theirs)[~padding].abs().max().item()
print(f"ColBERTv2's encoder, largest difference from Hugging Face: {gap:.1e}")
assert gap < 1e-3
del reference


@torch.no_grad()
def colbert_queries(texts, length=32):
    batch = colbert_tokenizer([". " + t for t in texts], padding="max_length",
                              truncation=True, max_length=length,
                              return_tensors="pt").to(device)
    ids, attended = batch["input_ids"], batch["attention_mask"]
    ids[:, 1] = Q_MARKER  # the original ColBERT code's trick: ". " held the marker's place
    ids[ids == colbert_tokenizer.pad_token_id] = colbert_tokenizer.mask_token_id
    with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        return colbert(ids, attended == 0).to(half), ids


@torch.no_grad()
def colbert_documents(texts, length=180):
    batch = colbert_tokenizer([". " + t for t in texts], padding=True, truncation=True,
                              max_length=length, return_tensors="pt").to(device)
    ids, attended = batch["input_ids"], batch["attention_mask"]
    ids[:, 1] = D_MARKER
    with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        vectors = colbert(ids, attended == 0)
    keep = (attended == 1) & ~torch.isin(ids, PUNCTUATION)
    return (vectors * keep.unsqueeze(-1)).to(half), keep, ids
```

<pre class="tfs-printed" markdown="0"><code>ColBERTv2&#x27;s encoder, largest difference from Hugging Face: 2.1e-06</code></pre>

Antes de indexar nada, miremos cómo trabaja MaxSim con la primera pregunta y el artículo que busca. Cada fila es un token de la pregunta y cada columna, un token del resumen; la casilla más oscura de la fila es la pareja que esa fila aporta a la suma.

```python
q_vectors, q_ids = colbert_queries(questions[:1])
d_vectors, d_keep, d_ids = colbert_documents([texts[gold[0][0]]])
q_tokens = colbert_tokenizer.convert_ids_to_tokens(q_ids[0])
d_tokens = colbert_tokenizer.convert_ids_to_tokens(d_ids[0])
shown = [j for j in range(len(d_tokens)) if d_keep[0, j]][:36]
n_words = q_tokens.index("[SEP]") + 1
similarity = (q_vectors[0, :n_words].float() @ d_vectors[0, shown].float().T).cpu().numpy()
heatmap(similarity, rows=q_tokens[:n_words], cols=[d_tokens[j] for j in shown], cell=0.26,
        vmin=0.0, vmax=1.0, title="MaxSim: the question against the paper's first tokens")
plt.show()
print("best match of each question token:")
print(", ".join(f"{q}→{d_tokens[shown[j]]}" for q, j in zip(q_tokens[2:n_words - 1],
                                                          similarity.argmax(1)[2:-1])))
```

<img class="tfs-output" src="/assets/posts/arch/03/es/output-07.png" alt="Las similitudes más altas son las de tokens iguales. La primera pregunta, en las filas, frente a los primeros tokens del artículo, en las columnas: las casillas más oscuras unen language con language, models con model y con models, di con di y ##sti con ##sti" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>best match of each question token:
are→the, there→are, any→the, research→natural, papers→[unused1], on→of, methods→of, to→of, com→pre, ##press→##sti, large→tiny, -→of, scale→models, language→language, models→models, using→of, task→tasks, -→[CLS], ag→natural, ##nostic→bert, knowledge→understanding, di→di, ##sti→##sti, ##llation→##lling, techniques→of, ?→models</code></pre>

La palabra *distillation* encuentra a su pariente trozo a trozo. Los trozos *di*, *##sti* y *##llation* se emparejan con *di*, *##sti* y *##lling*, de *TinyBERT: Distilling BERT*, y *language* y *models* se encuentran a sí mismas.

En otras parejas pesa más el significado que las letras, y *large* encuentra *tiny*. Las palabras vacías de la pregunta (stop words), *are*, *there*, *on*, *to*, se conforman con la palabra vacía que tengan más cerca. Suman un poco a la puntuación de todos los artículos y no deciden nada.

Ahora, el corpus entero. El índice guarda hasta 180 vectores de 128 números por artículo. En una GPU podemos permitirnos recorrerlo entero y calcular, para cada pregunta, el MaxSim con todos los artículos, por bloques.

```python
start = time.time()
order = np.argsort([-len(t) for t in texts])
index = torch.zeros(len(texts), 180, 128, dtype=half, device=device)
n_vectors = 0
for s in range(0, len(texts), 128):
    rows = order[s:s + 128]
    vectors, keep, _ = colbert_documents([texts[i] for i in rows])
    index[torch.as_tensor(rows, device=device), :vectors.shape[1]] = vectors
    n_vectors += keep.sum().item()
print(f"indexed in {time.time() - start:.0f} s: {n_vectors:,} vectors, "
      f"{n_vectors / len(texts):.0f} per paper")


@torch.no_grad()
def maxsim_search(query_vectors, block=2048):
    scores = torch.empty(len(query_vectors), len(index), device=device)
    for qs in range(0, len(query_vectors), 16):
        q = query_vectors[qs:qs + 16]
        for ds in range(0, len(index), block):
            sim = torch.einsum("aqd,nld->anql", q, index[ds:ds + block])
            scores[qs:qs + 16, ds:ds + block] = sim.amax(-1).float().sum(-1)
    return scores


start = time.time()
colbert_scores = maxsim_search(colbert_queries(questions)[0])
if device == "cuda":
    torch.cuda.synchronize()
evaluate("ColBERTv2", colbert_scores, time.time() - start, n_vectors * 128 * 2)
```

<pre class="tfs-printed" markdown="0"><code>indexed in 209 s: 7,982,607 vectors, 138 per paper</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ColBERTv2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.47</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.62</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13.77</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,043.55</td></tr></tbody></table></div>

ColBERTv2 queda a media tabla, con 0,47, por encima de BM25 y de all-MiniLM-L6-v2 y por debajo de bge y del MiniLM adaptado. Lo caro es el índice, con ocho millones de vectores y 2 GB en float16, más de veinte veces el de bge. Además, cada pregunta tarda 14 ms, incluso en una GPU.

Como el reordenador, ColBERTv2 aprendió qué es relevante con las consultas web de MS MARCO; nunca ha visto preguntas sobre artículos.

## 8. Un buscador completo
{: id="8-a-search-engine"}

Cada método ve las preguntas a su manera, y cada uno comete errores distintos. BM25 no puede saber que *comprimir un modelo* y *destilación* están relacionados; a un embedding se le puede escapar que la pregunta nombra un conjunto de datos concreto.

La forma más sencilla de juntar varias listas de resultados es la **fusión por rango recíproco** (reciprocal rank fusion, RRF)<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Referencia 12: Cormack, G. V., Clarke, C. L. A., &amp; Büttcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. SIGIR 2009.">12</a>]</sup>. Cada artículo recibe $$\sum_r 1 / (60 + \text{puesto}_r)$$, una suma sobre las listas $$r$$ en las que aparece. No hay que entrenar nada ni calibrar puntuaciones, y ese es su mérito. Las puntuaciones de BM25 y los cosenos están en escalas que no tienen nada que ver entre sí, mientras que un tercer puesto es un tercer puesto en cualquier lista.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/03/es/pipeline-light.png" width="760" alt="Un buscador en tres etapas. Todos los artículos pasan por dos buscadores, BM25, que se fija en las palabras, y un bicodificador, que se fija en el significado, y cada uno devuelve sus 100 mejores; la fusión por rango recíproco une las dos listas; un codificador cruzado lee la consulta con cada uno de los 50 mejores candidatos y devuelve los cinco finales" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/03/es/pipeline-dark.png" width="760" alt="Un buscador en tres etapas. Todos los artículos pasan por dos buscadores, BM25, que se fija en las palabras, y un bicodificador, que se fija en el significado, y cada uno devuelve sus 100 mejores; la fusión por rango recíproco une las dos listas; un codificador cruzado lee la consulta con cada uno de los 50 mejores candidatos y devuelve los cinco finales" loading="lazy">

```python
def fuse(*rankings, k=60, depth=100):
    fused = torch.zeros_like(rankings[0])
    weight = 1 / (k + torch.arange(1, depth + 1, device=fused.device, dtype=fused.dtype))
    for scores in rankings:
        top = scores.topk(depth, dim=1).indices
        fused.scatter_add_(1, top, weight.expand_as(top).contiguous())
    return fused


bm25_gpu = bm25_scores.to(device)
for name, scores in [("MiniLM-L6, trained here", student_scores),
                     ("all-MiniLM-L6-v2", minilm_scores),
                     ("all-MiniLM-L6-v2, adapted here", adapted_scores),
                     ("bge-base-en-v1.5", bge_scores)]:
    evaluate(f"BM25 + {name}", fuse(bm25_gpu, scores), 0, 0)
hybrid = fuse(bm25_gpu, adapted_scores)
reranked = rerank("BM25 + MiniLM adapted → reranker", hybrid)
engine_scores = fuse(hybrid, reranked, depth=50)  # the reranker's order and the hybrid's
evaluate("BM25 + MiniLM adapted + reranker, fused", engine_scores, 0, 0)
table(pd.DataFrame(results).drop(columns=["ms per question", "index, MB"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BM25 + MiniLM adapted → reranker</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">132.62</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr></tbody></table></div>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BM25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.45</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.60</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MiniLM-L6, as pre-trained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MiniLM-L6, trained here</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.46</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.59</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2, [CLS] instead of the mean</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.43</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2, adapted here</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.51</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.65</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">bge-base-en-v1.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.67</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">bge-base-en-v1.5, mean pooling, no instruction</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.51</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.66</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2 → reranker</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.64</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ColBERTv2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.47</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.62</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BM25 + MiniLM-L6, trained here</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.47</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.63</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BM25 + all-MiniLM-L6-v2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.68</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BM25 + all-MiniLM-L6-v2, adapted here</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.70</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BM25 + bge-base-en-v1.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.69</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BM25 + MiniLM adapted → reranker</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BM25 + MiniLM adapted + reranker, fused</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.73</td></tr></tbody></table></div>

En toda la tabla no hay nada más rentable que la fusión. BM25 + all-MiniLM-L6-v2 llega a 0,53, once puntos más que el modelo solo y ocho más que BM25, porque cada lista encuentra lo que a la otra se le escapa. Hasta nuestro modelo de diez minutos, que por sí solo obtiene 0,32, le suma dos puntos a BM25.

Con el MiniLM adaptado, la fusión llega a 0,56, prácticamente lo mismo que la de bge con BM25. Añadirle el reordenador no mejora los cinco primeros, porque entre candidatos tan buenos su criterio, aprendido de las consultas de Bing, no supera al de la fusión.

<p class="takeaway" markdown="1">Pero si el orden del reordenador se fusiona con el que ya había, los dos criterios juntos dan el mejor resultado de la lección, 0,59 entre los cinco primeros y 0,73 entre los veinte.</p>

Ni la fusión ni el reordenador añaden un índice propio, así que el buscador cuesta lo que suman sus partes. Aquí está el cuadro completo, la calidad frente al tiempo que tarda una pregunta y a la memoria que ocupa el índice:

```python
frame = pd.DataFrame(results).set_index("method")
single = ["BM25", "MiniLM-L6, trained here", "all-MiniLM-L6-v2",
          "all-MiniLM-L6-v2, adapted here", "bge-base-en-v1.5", "ColBERTv2"]
points = {name: frame.loc[name] for name in single}
parts = frame.loc[["BM25", "all-MiniLM-L6-v2, adapted here",
                   "BM25 + MiniLM adapted → reranker"]].sum()
engine = "BM25 + MiniLM adapted + reranker, fused"
points["the search engine"] = pd.Series({"recall@5": frame.loc[engine, "recall@5"],
                                         "ms per question": parts["ms per question"],
                                         "index, MB": parts["index, MB"]})

fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
for name, row in points.items():
    special = {"BM25": COLORS["data"], "the search engine": COLORS["att"]}
    color = special.get(name, COLORS["enc"])
    for ax, x in ((left, row["ms per question"]), (right, row["index, MB"])):
        ax.scatter(x, row["recall@5"], s=55, color=color, zorder=3)
        left_side = name in ("all-MiniLM-L6-v2, adapted here", "BM25")
        ax.annotate(name, (x, row["recall@5"]), xytext=(-6 if left_side else 6, 4),
                    textcoords="offset points", fontsize=8,
                    ha="right" if left_side else "left")
for ax in (left, right):
    ax.set_xscale("log")
    ax.margins(x=0.3)
left.set_xlabel("milliseconds per question, log scale")
right.set_xlabel("index size, MB, log scale")
left.set_ylabel("recall@5")
left.set_title("Quality against time")
right.set_title("Quality against memory")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/03/es/output-08.png" alt="El buscador completo es el que más acierta y el que más tarda. Recall@5 de seis métodos y del buscador, frente a los milisegundos por pregunta, a la izquierda, y al tamaño del índice en MB, a la derecha, con los ejes horizontales en escala logarítmica. ColBERTv2 es el que más memoria ocupa, con mucha diferencia" loading="lazy">

El buscador está solo en lo alto de los dos gráficos. Casi todo el tiempo se lo lleva el reordenador, unos 130 ms por pregunta en una T4. Los demás métodos contestan en un milisegundo o menos, salvo ColBERT, que además necesita veinte veces la memoria de cualquier otro.

Los desacuerdos enseñan más que los promedios. Para cada pregunta miramos en qué puesto deja BM25 el primer artículo correcto y en cuál lo deja el MiniLM adaptado, y nos quedamos con las preguntas en las que uno lo encuentra enseguida y el otro lo entierra.

```python
def first_rank(scores):
    order = scores.argsort(dim=1, descending=True).cpu().numpy()
    position = np.empty_like(order)
    position[np.arange(len(order))[:, None], order] = np.arange(order.shape[1])
    return np.array([min(position[i, g]) + 1 for i, g in enumerate(gold)])


ranks = pd.DataFrame({"question": questions, "BM25": first_rank(bm25_gpu),
                      "MiniLM": first_rank(adapted_scores),
                      "engine": first_rank(engine_scores)})
words_win = ranks[(ranks["BM25"] <= 3) & (ranks["MiniLM"] > 50)]
meaning_wins = ranks[(ranks["MiniLM"] <= 3) & (ranks["BM25"] > 50)]
print(f"BM25 in the top 3, MiniLM below 50: {len(words_win)} questions; "
      f"the other way round: {len(meaning_wins)}")
display(table(pd.concat([words_win.head(3), meaning_wins.head(3)])))
```

<pre class="tfs-printed" markdown="0"><code>BM25 in the top 3, MiniLM below 50: 13 questions; the other way round: 22</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BM25</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">MiniLM</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">engine</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">In the context of natural language processing, I am looking for research that explores the relationship between a model&#x27;s prediction entropy and its tendencies to copy existing text versus generating novel content. Can you recommend a paper?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">162</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">How to achieve zero-shot lip reading?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">187</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Is there any work that allows large numbers of model outputs to be encoded and compared by causal language models in a single forward pass?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">846</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Can you recommend a conversational QA dataset where the human questioner does not have access to the evidence passage to simulate a more real-world information-seeking environment?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">155</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">23</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Can you suggest any literature that explores the idea of training neural networks to translate text passages into related questions?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">When using pretrained transformer models for generating sentence embeddings, I&#x27;ve heard different strategies such as mean pooling and using the CLS token&#x27;s embedding. What study shows that mean pooling outperforms CLS in semantic similarity tasks?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td></tr></tbody></table></div>

BM25 gana cuando la pregunta depende de un término raro y exacto, como *zero-shot lip reading*, *prediction entropy* o *a single forward pass*. El modelo adaptado gana con las paráfrasis. La pregunta por las redes que «traducen fragmentos de texto a preguntas relacionadas» busca *Learning to Ask: Neural Question Generation for Reading Comprehension*, un título con el que apenas comparte palabras.

La fusión conserva casi todo lo bueno de ambos, aunque no todo. QuAC, el conjunto de preguntas y respuestas que pide la cuarta fila, era el segundo para MiniLM y en el buscador cae al puesto 23, arrastrado por BM25, que lo tenía en el 155.

La última pregunta de la tabla trata de esta lección. Quiere saber qué estudio demostró que el mean pooling supera a `[CLS]` en similitud entre frases, y el artículo que busca es Sentence-BERT, que BM25 deja en el puesto 59 y el MiniLM adaptado, en el 3.

## 9. Su propio buscador
{: id="9-your-own-search-engine"}

Ya lo tenemos todo para el resultado práctico de la lección, una función que recibe una pregunta en lenguaje corriente y devuelve artículos. Preguntémosle por los artículos en los que se apoya este curso.

```python
@torch.no_grad()
def search(question, k=5, depth=50):
    words_ranked = torch.from_numpy(bm25.scores(question)).to(device)[None]
    meaning = embed(adapted, [question], 64) @ adapted_docs.T
    candidates = fuse(words_ranked, meaning).topk(depth, dim=1).indices[0].tolist()
    batch = reranker_tokenizer([question] * depth, [texts[j] for j in candidates],
                               padding=True, truncation="only_second", max_length=320,
                               return_tensors="pt").to(device)
    padding = batch["attention_mask"] == 0
    logits = reranker(batch["input_ids"], padding, batch["token_type_ids"])
    # fuse the two orders, as above: the candidates' own and the reranker's
    by_reranker = logits.argsort(descending=True).argsort()
    by_hybrid = torch.arange(depth, device=device)
    score = 1 / (61 + by_hybrid) + 1 / (61 + by_reranker)
    best = score.topk(k).indices.tolist()
    return [re.sub(r"\s+", " ", titles[candidates[j]])[:110] for j in best]


for question in [
    "a pre-training task where a discriminator spots tokens replaced by a small generator",
    "attention that keeps separate vectors for a token's content and its relative position",
    "do contextual word vectors of BERT occupy a narrow cone of the space?",
    "fast sentence similarity search with siamese BERT networks",
    "late interaction retrieval with compressed token vectors",
]:
    print(question)
    for rank, title in enumerate(search(question), 1):
        print(f"   {rank}. {title}")
```

<pre class="tfs-printed" markdown="0"><code>a pre-training task where a discriminator spots tokens replaced by a small generator
   1. ELECTRA: PRE-TRAINING TEXT ENCODERS AS DISCRIMINATORS RATHER THAN GENERATORS
   2. Learning to Sample Replacements for ELECTRA Pre-Training
   3. ELECTRA: PRE-TRAINING TEXT ENCODERS AS DISCRIMINATORS RATHER THAN GENERATORS
   4. Training ELECTRA Augmented with Multi-word Selection
   5. Published as a conference paper at ICLR 2022 PRETRAINING TEXT ENCODERS WITH ADVERSARIAL MIXTURE OF TRAINING SI
attention that keeps separate vectors for a token&#x27;s content and its relative position
   1. Self-Attention with Relative Position Representations
   2. PermuteFormer: Efficient Relative Position Encoding for Long Sequences
   3. A Simple and Effective Positional Encoding for Transformers
   4. Published as a conference paper at ICLR 2017 FRUSTRATINGLY SHORT ATTENTION SPANS IN NEURAL LANGUAGE MODELING
   5. A Target Attention Model for Neural Machine Translation
do contextual word vectors of BERT occupy a narrow cone of the space?
   1. How does BERT capture semantics? A closer look at polysemous words
   2. Unsupervised Contextualized Document Representation
   3. Open Sesame: Getting Inside BERT&#x27;s Linguistic Knowledge
   4. Sentence Selection Strategies for Distilling Word Embeddings from BERT
   5. OoMMix: Out-of-manifold Regularization in Contextual Embedding Space for Text Classification
fast sentence similarity search with siamese BERT networks
   1. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks
   2. Structure-aware Sentence Encoder in BERT-Based Siamese Network
   3. Efficient Nearest Neighbor Emotion Classification with BERT-whitening
   4. Semantic Textual Similarity with Siamese Neural Networks
   5. An Unsupervised Sentence Embedding Method by Mutual Information Maximization
late interaction retrieval with compressed token vectors
   1. ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction
   2. CITADEL: Conditional Token Interaction via Dynamic Lexical Routing for Efficient and Effective Multi-Vector Re
   3. LI-RAGE: Late Interaction Retrieval Augmented Generation with Explicit Signals for Open-Domain Table Question 
   4. SDR: Efficient Neural Re-ranking using Succinct Document Representation
   5. Inflate and Shrink: Enriching and Reducing Interactions for Fast Text-Image Retrieval</code></pre>

Tres de los cinco que buscábamos salen en primer lugar. ELECTRA aparece dos veces porque en el corpus está dos veces, un duplicado que estos mismos embeddings descubrirían en una limpieza.

La pregunta por DeBERTa devuelve un artículo anterior sobre posiciones relativas, el de Shaw et al., y otras maneras de codificar las posiciones, pero no el de DeBERTa. La pregunta por el cono estrecho no encuentra el artículo de Ethayarajh, que sí está en el corpus. El buscador prefiere otros sobre la semántica de BERT, que comparten más palabras con la pregunta.

## 10. Cuál elegir hoy
{: id="10-which-one-to-use-today"}

La tabla de esta lección repite en pequeño lo que los benchmarks de búsqueda encuentran una y otra vez. BM25 es un punto de partida que, cuando pierde, pierde por poco, y nunca conviene descartarlo, porque encuentra los nombres, números, códigos y términos raros que un embedding confunde con otros cercanos.

Un bicodificador capta las paráfrasis y el significado, y cuesta un vector por documento. Fusionar su lista con la de BM25 sale casi gratis y suele dar mejor resultado que cualquiera de las dos por separado.

Un codificador cruzado sobre las primeras decenas de candidatos mejora todavía más la calidad, a cambio de latencia en cada consulta. Aquí le dio doce puntos a un buscador débil; la fusión, que ya era buena, solo mejoró cuando su orden se combinó con el del reordenador.

ColBERT lleva la comparación token a token a la primera etapa, y la paga en memoria. La compresión residual de ColBERTv2 reduce ese índice «entre 6 y 10 veces», y el motor PLAID busca en él hasta «7 veces más rápido en una GPU y 45 veces en una CPU» que el ColBERTv2 original<sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Referencia 13: Santhanam, K., Khattab, O., Potts, C., &amp; Zaharia, M. (2022). PLAID: an efficient engine for late interaction retrieval. CIKM 2022.">13</a>]</sup>.

Hoy, para elegir un modelo de embeddings, se consulta una clasificación como la de MTEB<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Referencia 14: Muennighoff, N., Tazi, N., Magne, L., &amp; Reimers, N. (2022). MTEB: massive text embedding benchmark. EACL 2023.">14</a>]</sup> y después se prueba con los datos propios, porque las tareas de la clasificación son las de otros.

Desde 2024 los primeros puestos son casi siempre de los decodificadores, grandes modelos de lenguaje como NV-Embed y Qwen3-Embedding, a los que la misma receta contrastiva ha convertido en modelos de embeddings.

En el propio LitSearch, el mejor modelo de embeddings del artículo era uno de ellos, GritLM, de 7 mil millones de parámetros, con un recall@5 del 74,8% en las preguntas específicas. De los decodificadores se ocupan las lecciones siguientes.

Dos resultados de esta lección sirven para los proyectos propios. El primero es que diez minutos de entrenamiento con los títulos y los resúmenes del corpus, sin etiquetas y sin consultas, le dieron nueve puntos a un modelo general. Si sus documentos tienen esa clase de estructura, aprovéchela antes de comprar un modelo más grande.

El segundo es que la ficha forma parte del modelo. Los mismos pesos, leídos con el pooling equivocado, perdieron doce puntos sin una sola advertencia.

El pasaporte de Sentence-BERT:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/03/es/passport-light.png" width="760" alt="Pasaporte de Sentence-BERT. Publicado en agosto de 2019 por Reimers y Gurevych, de la Universidad Técnica de Darmstadt; bicodificador, un mismo codificador aplicado a cada texto por separado; construido sobre BERT o RoBERTa; un vector por texto, la media de los vectores de sus tokens, que se compara por el coseno; entrenado en 2019 con cerca de un millón de pares de frases de SNLI y MultiNLI, hoy de forma contrastiva, con negativos del mismo lote y hasta mil millones de pares; parientes suyos son el codificador cruzado y ColBERT; sirve para la búsqueda semántica, la recuperación de documentos, los agrupamientos y los duplicados; no sirve para nombres y números exactos" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/03/es/passport-dark.png" width="760" alt="Pasaporte de Sentence-BERT. Publicado en agosto de 2019 por Reimers y Gurevych, de la Universidad Técnica de Darmstadt; bicodificador, un mismo codificador aplicado a cada texto por separado; construido sobre BERT o RoBERTa; un vector por texto, la media de los vectores de sus tokens, que se compara por el coseno; entrenado en 2019 con cerca de un millón de pares de frases de SNLI y MultiNLI, hoy de forma contrastiva, con negativos del mismo lote y hasta mil millones de pares; parientes suyos son el codificador cruzado y ColBERT; sirve para la búsqueda semántica, la recuperación de documentos, los agrupamientos y los duplicados; no sirve para nombres y números exactos" loading="lazy">

## Fuentes
{: id="references"}

1. {:#ref-1} Reimers, N., & Gurevych, I. (2019). [Sentence-BERT: sentence embeddings using Siamese BERT-networks](https://arxiv.org/abs/1908.10084). *EMNLP-IJCNLP 2019*. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Ajith, A., Xia, M., Chevalier, A., Goyal, T., Chen, D., & Gao, T. (2024). [LitSearch: a retrieval benchmark for scientific literature search](https://arxiv.org/abs/2407.18940). *EMNLP 2024*. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Robertson, S. E., Walker, S., Jones, S., Hancock-Beaulieu, M., & Gatford, M. (1995). [Okapi at TREC-3](https://trec.nist.gov/pubs/trec3/papers/city.ps.gz). *The Third Text REtrieval Conference (TREC-3)*, NIST SP 500-226. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., & Zhou, M. (2020). [MiniLM: deep self-attention distillation for task-agnostic compression of pre-trained transformers](https://arxiv.org/abs/2002.10957). *NeurIPS 2020*. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Henderson, M., Al-Rfou, R., Strope, B., Sung, Y., Lukács, L., Guo, R., Kumar, S., Miklos, B., & Kurzweil, R. (2017). [Efficient natural language response suggestion for Smart Reply](https://arxiv.org/abs/1705.00652). arXiv:1705.00652. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Karpukhin, V., Oğuz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., & Yih, W. (2020). [Dense passage retrieval for open-domain question answering](https://arxiv.org/abs/2004.04906). *EMNLP 2020*. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} van den Oord, A., Li, Y., & Vinyals, O. (2018). [Representation learning with contrastive predictive coding](https://arxiv.org/abs/1807.03748). arXiv:1807.03748. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Xiao, S., Liu, Z., Zhang, P., Muennighoff, N., Lian, D., & Nie, J.-Y. (2023). [C-Pack: packed resources for general Chinese embeddings](https://arxiv.org/abs/2309.07597). *SIGIR 2024*. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Nogueira, R., & Cho, K. (2019). [Passage re-ranking with BERT](https://arxiv.org/abs/1901.04085). arXiv:1901.04085. <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Khattab, O., & Zaharia, M. (2020). [ColBERT: efficient and effective passage search via contextualized late interaction over BERT](https://arxiv.org/abs/2004.12832). *SIGIR 2020*. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Santhanam, K., Khattab, O., Saad-Falcon, J., Potts, C., & Zaharia, M. (2022). [ColBERTv2: effective and efficient retrieval via lightweight late interaction](https://arxiv.org/abs/2112.01488). *NAACL 2022*. <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). [Reciprocal rank fusion outperforms Condorcet and individual rank learning methods](https://doi.org/10.1145/1571941.1572114). *SIGIR 2009*. <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Santhanam, K., Khattab, O., Potts, C., & Zaharia, M. (2022). [PLAID: an efficient engine for late interaction retrieval](https://arxiv.org/abs/2205.09707). *CIKM 2022*. <a class="ref-back" href="#cite-13" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Muennighoff, N., Tazi, N., Magne, L., & Reimers, N. (2022). [MTEB: massive text embedding benchmark](https://arxiv.org/abs/2210.07316). *EACL 2023*. <a class="ref-back" href="#cite-14" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Ethayarajh, K. (2019). [How contextual are contextualized word representations? Comparing the geometry of BERT, ELMo, and GPT-2 embeddings](https://arxiv.org/abs/1909.00512). *EMNLP-IJCNLP 2019*.
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformer-architectures-02-modernbert/">← Lección 2. Cómo maduró BERT, de RoBERTa a ModernBERT</a> <a href="/blog/2026/transformer-architectures-04-gpt/">Lección 4. GPT-2 desde cero y un pequeño GPT que juega al ajedrez →</a></p>

{% endraw %}
