---
layout: term
permalink: /es/glossary/rag/
term: rag
title: RAG
aka: Retrieval-augmented generation, generación aumentada por recuperación
seo_title: RAG en IA, qué es y cómo un modelo consulta documentos
seo_description: "Qué es RAG, por qué los documentos se dividen en fragmentos y en qué se distingue del ajuste fino. Respuestas reales de GPT-2 con ayuda y sin ella, y código."
answer: RAG primero busca el texto que hace falta, después lo pone en el prompt y solo entonces le pide al modelo que responda. El modelo contesta como quien tiene permiso de abrir el manual.
play:
  asks: [Un filósofo, Una ciudad, Una lección]
  alone: De memoria
  found: Con un fragmento
  note: Las cinco palabras siguientes más probables, según GPT-2 con 124 millones de parámetros. El fragmento se puso antes de la frase, y nada más cambió. El modelo cuenta las palabras por pedazos, por eso Searle empieza con Sear.
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Una búsqueda entre 64 183 artículos, de BM25 a las redes que entienden el sentido"
sources:
  - "Lewis, P., Perez, E., Piktus, A., et al. (2020). [Retrieval-augmented generation for knowledge-intensive NLP tasks](https://arxiv.org/abs/2005.11401). NeurIPS."
  - "Anthropic (2025). [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)."
near: [bm25, hnsw, reranking, hallucination]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-rag.png
og_image_alt: RAG en IA, qué es y cómo un modelo consulta documentos
last_modified_at: 2026-12-28
---

{% include glossary/rag.liquid %}

## Cómo funciona

La memoria del modelo terminó junto con su entrenamiento. No sabe qué pasó después y nunca vio los documentos de usted. Volver a entrenarlo por cada archivo nuevo es caro, mientras que poner la página adecuada antes de la pregunta cuesta unos miles de tokens.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

notes = [
    "The Chinese room argument was published by John Searle, a philosopher from Berkeley.",
    "Tit for Tat won Axelrod's tournament. It was the shortest program of all and came from Toronto.",
    "The search engine of lesson 3 reads 64,183 abstracts of papers about language.",
]
tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

def find(question):                       # the note that shares the most words with the question
    words = set(question.lower().split())
    return max(notes, key=lambda note: len(words & set(note.lower().split())))

def answer(prompt):
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    out = model.generate(ids, max_new_tokens=2, do_sample=False, pad_token_id=50256)
    return tokenizer.decode(out[0, ids.shape[1]:])

question = "The Chinese room argument was invented by a philosopher named John"
print("from memory:", answer(question))
print("with a note:", answer(find(question) + "\n" + question))
```

<pre class="gl-out" markdown="0"><code>from memory: Stuart Mill
with a note: Searle</code></pre>

De memoria, el pequeño GPT-2 decidió que la habitación china la inventó John Stuart Mill. Con la nota nombra a Searle con una probabilidad del 98,9%.

## División en fragmentos {#chunking}

Un libro entero no cabe en el prompt, así que los documentos se cortan de antemano y se busca entre los pedazos. Uno demasiado pequeño pierde el sentido, porque «él» quedó en ese y el nombre en otro. Uno demasiado grande ahoga la respuesta. Lo habitual es cortar por párrafos o cada unos cientos de tokens, con un pequeño solape entre vecinos.

## RAG o ajuste fino

| | RAG | Ajuste fino |
|---|---|---|
| Qué cambia | el prompt | los pesos |
| Un documento nuevo | se agrega al índice y listo | hay que entrenar otra vez |
| De dónde salió la respuesta | se puede mostrar la página | no hay nada que mostrar |
| Qué enseña | hechos | una manera, un formato, una destreza |

Si la búsqueda trae la página equivocada, el modelo responderá con ella igual de seguro. Por eso primero se mide la búsqueda y después las respuestas.
