---
layout: term
permalink: /es/glossary/cross-encoder/
term: cross-encoder
title: "Codificador cruzado"
aka: "Cross-encoder, reranker"
seo_title: "Codificador cruzado, leer juntos la pregunta y el texto"
seo_description: "Un codificador cruzado lee la pregunta junto con un documento y puntúa cuánto encajan. Por qué es más exacto que comparar vectores, y por qué es lento."
answer: "Un codificador cruzado, o cross-encoder, es una red neuronal que lee juntos una pregunta y un documento, como un solo texto, y da una nota de lo bien que el documento contesta a la pregunta. Puede relacionar cada palabra de la pregunta con cada palabra del documento, así que advierte quién hizo qué a quién. Pero nada se puede calcular de antemano. Para cada pregunta nueva la red vuelve a leer cada documento, y por eso solo se le dan unas decenas de documentos, elegidos antes con una búsqueda rápida."
draw:
  label: "Qué leen los dos tipos de redes. Un codificador cruzado lee la pregunta y el texto en una sola pasada. Un bicodificador los lee en dos pasadas separadas."
  cells:
    - { name: "cruzado", cells: ["+pregunta + texto"] }
    - { name: "bicodificador, 1", cells: ["-pregunta"] }
    - { name: "bicodificador, 2", cells: ["-texto"] }
  note: "Un codificador cruzado recibe la pregunta y el texto en una sola pasada y puede relacionar sus palabras. Un bicodificador los lee de uno en uno, y solo se comparan dos listas de números ya terminadas."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Cómo es un codificador cruzado por dentro y qué aportó a una búsqueda de artículos"
sources:
  - "Nogueira, R., & Cho, K. (2019). [Passage re-ranking with BERT](https://arxiv.org/abs/1901.04085). arXiv."
near: [reranking, bi-encoder, colbert, bert]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-cross-encoder.png
og_image_alt: "Codificador cruzado, leer juntos la pregunta y el texto"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Quién mordió a quién

Aquí hay cuatro textos y la pregunta «¿Al jugador de qué equipo mordió el perro?» (*Which team did the dog bite?*). Los dos primeros textos tienen las mismas palabras en distinto orden, pero solo el primero contesta a la pregunta.

Se puede obtener una nota sin ninguna red especial. Tomamos el pequeño modelo de lenguaje GPT-2 y miramos lo probable que le parece la pregunta después de cada texto. Cuanto mejor prepara el texto al modelo para la pregunta, más alta es la nota.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def score(question, text):                     # how well the text prepares the model for the question
    start = tokenizer(text + "\nQuestion:", return_tensors="pt").input_ids
    end = tokenizer(" " + question, return_tensors="pt").input_ids
    with torch.no_grad():
        logits = model(torch.cat([start, end], 1)).logits[0, start.shape[1] - 1:-1]
    return logits.log_softmax(-1).gather(1, end[0, :, None]).mean().item()

question = "Which team did the dog bite?"
texts = ["The dog bit a player of the red team.", "A player of the red team bit the dog.",
         "The red team bought a dog.", "The train to Boston leaves at nine."]
for s, text in sorted(((score(question, t), t) for t in texts), reverse=True):
    print(f"{s:.2f}  {text}")
```

<pre class="gl-out" markdown="0"><code>-2.41  The dog bit a player of the red team.
-3.24  A player of the red team bit the dog.
-3.46  The red team bought a dog.
-5.06  The train to Boston leaves at nine.</code></pre>

El número es la media de los logaritmos de la probabilidad de las palabras de la pregunta. Siempre es menor que cero, y cuanto más cerca de cero, mejor. El primer puesto fue para el texto correcto, «El perro mordió a un jugador del equipo rojo», con −2,41. El texto en que el jugador mordió al perro obtuvo −3,24. Después van «El equipo rojo compró un perro», con −3,46, y «El tren a Boston sale a las nueve», con −5,06. El modelo vio el orden de las palabras porque lo leyó todo junto.

Una búsqueda por palabras comunes no distinguiría estos dos textos, porque tienen las mismas.

## Cómo es un codificador cruzado de verdad

Suele hacerse a partir de BERT, una red que lee un texto en ambas direcciones. La pregunta y el documento se pegan con una marca especial en medio, y a la salida hay un solo número, la nota. A la red se le enseña con pares en los que personas anotaron si el texto contesta a la pregunta. Una colección conocida de este tipo es MS MARCO, con preguntas reales al buscador Bing.

Así lo hicieron en 2019 Rodrigo Nogueira y Kyunghyun Cho. Su codificador cruzado mejoró en un 27% el mejor resultado en MS MARCO, y después estas redes se extendieron por los buscadores.

## Por qué no puede buscar solo

Un [bicodificador](/glossary/bi-encoder/) lee los documentos una vez y luego compara vectores ya hechos. Un codificador cruzado no tiene nada hecho. En nuestra lección un par tardaba unas 2,6 milésimas de segundo en una tarjeta gráfica. Cincuenta documentos son 0,13 segundos, y los 57 986 artículos serían unos dos minutos y medio por cada pregunta.

Por eso primero una búsqueda rápida elige unas decenas de documentos, y el codificador cruzado solo los ordena. En la lección eso subió del 42 al 54% la proporción de preguntas con el artículo correcto entre los cinco primeros. Ese segundo paso se llama [reordenamiento](/glossary/reranking/).

## Cuándo usarlo

Vale la pena cuando por una respuesta exacta se puede esperar una décima de segundo más, por ejemplo al buscar entre leyes o instrucciones, o antes de pasar los documentos a un modelo de lenguaje.

Un codificador cruzado puntúa como le enseñaron. Uno entrenado con preguntas a un buscador puede funcionar peor con código de programas o con historiales médicos. Compruébelo con sus propias preguntas antes de confiar en él.
