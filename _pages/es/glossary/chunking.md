---
layout: term
permalink: /es/glossary/chunking/
term: chunking
title: "División en fragmentos"
aka: "Chunking, segmentación de texto"
seo_title: "Chunking, cómo cortar documentos para una búsqueda con IA"
seo_description: "El chunking corta documentos largos en trozos para que una IA encuentre el adecuado. Qué tamaño elegir, por qué se solapan y qué estropea un mal corte."
answer: "La división en fragmentos, o chunking, consiste en cortar documentos largos en trozos para que un programa pueda encontrar el adecuado y dárselo a un modelo de lenguaje. Un libro entero a menudo no cabe en una petición al modelo o sale demasiado caro, y buscar entre libros enteros da resultados poco precisos. Los trozos se hacen de varios párrafos o de unos cientos de palabras, de modo que cada uno se entienda solo. Si el corte cae en medio de una idea, la búsqueda puede encontrar solo la mitad, y entonces el modelo contestará mal."
draw:
  label: "Cinco oraciones cortadas en cuatro trozos de dos. Los trozos vecinos comparten una oración."
  cells:
    - { name: "trozo 1", cells: ["+1", "+2", "-", "-", "-"] }
    - { name: "trozo 2", cells: ["-", "+2", "+3", "-", "-"] }
    - { name: "trozo 3", cells: ["-", "-", "+3", "+4", "-"] }
    - { name: "trozo 4", cells: ["-", "-", "-", "+4", "+5"] }
  note: "Un texto de cinco oraciones cortado en trozos de dos. Cada trozo empieza con la última oración del anterior, así que dos oraciones vecinas siempre están juntas en alguno."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Una búsqueda en 57 986 textos cortos, donde un texto es un trozo"
sources:
  - "Lewis, P., Perez, E., Piktus, A., et al. (2020). [Retrieval-augmented generation for knowledge-intensive NLP tasks](https://arxiv.org/abs/2005.11401). NeurIPS."
near: [rag, vector-database, hybrid-search, recall]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-chunking.png
og_image_alt: "Chunking, cómo cortar documentos para una búsqueda con IA"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Para qué hace falta

Un modelo de lenguaje no ha leído los documentos que usted tiene. Para que conteste a partir de ellos, un programa busca primero un pasaje adecuado y lo pone en la petición junto a la pregunta. Eso se llama [RAG](/glossary/rag/).

La búsqueda compara la pregunta con trozos de los documentos. Si un trozo es un libro entero, trata de todo a la vez y no encaja bien con ninguna pregunta. Si es una sola línea, se la puede encontrar, pero no se sabrá a qué se refiere.

## Un corte malo y uno bueno

Tomemos las normas de devolución de una zapatería, que están en inglés. En el primer caso las cortamos cada 60 caracteres, y en el segundo por oraciones, dos en cada trozo, con una compartida entre vecinos. Después preguntamos qué plazo hay para una cremallera rota o una costura descosida. La búsqueda toma el trozo que tiene más palabras en común con la pregunta.

```python
import re

text = ("Shoes can be returned within 30 days if they have not been worn outside. "
        "Send them in the box they came in. "
        "Money goes back to the card within five days after the parcel reaches us. "
        "Gift cards and socks can not be returned at all. "
        "For a broken zip or a torn seam the period is two years, and we pay for the parcel.")

def by_letters(size):
    return [text[i:i + size] for i in range(0, len(text), size)]

def by_sentences(count, overlap):
    parts = re.split(r"(?<=\.) ", text)
    return [" ".join(parts[i:i + count]) for i in range(0, len(parts) - overlap, count - overlap)]

def find(pieces, question):                    # the piece that has the most words of the question
    words = set(re.findall(r"\w+", question.lower()))
    return max(pieces, key=lambda piece: len(words & set(re.findall(r"\w+", piece.lower()))))

question = "what is the period for a torn seam or a broken zip"
print("60 letters:   ", find(by_letters(60), question))
print("two sentences:", find(by_sentences(2, 1), question))
```

<pre class="gl-out gl-told" markdown="0"><code>60 letters:    ken zip or a torn seam the period is two years, and we pay f
two sentences: Gift cards and socks can not be returned at all. For a broken zip or a torn seam the period is two years, and we pay for the parcel.</code></pre>

La primera forma (*60 letters*, «60 letras») encontró un pedazo, «…llera rota o una costura descosida el plazo es de dos años, y pag…». La primera palabra está partida, y no se sabe qué paga la tienda. La segunda (*two sentences*, «dos oraciones») halló la oración entera, junto con la vecina sobre las tarjetas de regalo, «para una cremallera rota o una costura descosida el plazo es de dos años, y el envío lo pagamos nosotros». Aquí bastan dos oraciones porque el texto es muy corto. En documentos reales los trozos son mayores.

## Qué tamaño elegir

| Trozo | Qué pasa |
|---|---|
| Una o dos oraciones | la búsqueda es precisa, pero palabras como «él» y «allí» pierden su sentido |
| Varios párrafos, 200–500 palabras | es el punto de partida habitual |
| Varias páginas | está todo dentro, pero la línea necesaria se pierde entre las demás |

Los trozos vecinos suelen solaparse un 10–20%, para que una idea que caiga en el borde esté entera al menos en uno. En nuestro ejemplo los trozos son muy pequeños, así que cada uno comparte la mitad con el siguiente.

Es mejor cortar donde el propio documento se divide, por títulos, párrafos y puntos de una lista. Las tablas y los programas conviene no cortarlos, y si una tabla es demasiado larga, repita su encabezado en cada trozo. Una fila de una tabla sin su encabezado es solo un conjunto de números.

## Cómo devolverle a un trozo su contexto

Un trozo puede decir «el plazo se amplió a tres años», y nadie sabrá qué plazo. El remedio más sencillo es poner al principio de cada trozo el título del documento y el de la sección. También se puede pedir a un modelo de lenguaje que escriba para cada trozo una oración sobre su procedencia.

Otra forma es buscar con trozos pequeños y dar al modelo uno mayor, por ejemplo toda la sección en la que se encontró el pequeño.

No hay un tamaño que sirva para todo. Tome veinte o treinta preguntas reales, anote dónde está la respuesta a cada una y compruebe en qué proporción de las preguntas la búsqueda trae el pasaje correcto con distintos tamaños. Esa proporción se llama [exhaustividad](/glossary/recall/) (en inglés, *recall*).
