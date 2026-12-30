---
layout: term
permalink: /es/glossary/reranking/
term: reranking
title: "Reordenamiento"
aka: "Reranking, reranker, búsqueda en dos etapas"
seo_title: "Reranking, el segundo paso cuidadoso de una búsqueda"
seo_description: "El reranking ordena de nuevo los resultados de una búsqueda rápida con un modelo más lento y exacto. Cuántos reordenar, qué cuesta y cuándo no ayuda."
answer: "El reordenamiento, o reranking, es el segundo paso de una búsqueda. Primero un método rápido recorre todos los documentos y elige unas decenas que parecen adecuados. Después un modelo lento y más exacto lee cada uno junto con la pregunta y los pone en un orden nuevo. Así la búsqueda es más exacta que con el paso rápido solo, y la espera es de una fracción de segundo. Si con lo encontrado contesta un modelo de lenguaje, se le dan solo los primeros documentos tras el reordenamiento."
draw:
  label: "Proporción de preguntas con el artículo correcto entre los cinco primeros. 42% tras una búsqueda rápida, 54% tras el reordenamiento."
  rows:
    - { name: "búsqueda rápida", width: 42, text: "42%", rest: true }
    - { name: "+ segundo paso", width: 54, text: "54%" }
  note: "Con qué frecuencia el artículo correcto estaba entre los cinco primeros resultados antes y después del reordenamiento. 593 preguntas, 57 986 artículos. La búsqueda rápida elegía 50 artículos por pregunta, y una red pequeña los leía de nuevo."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Qué aportó el reordenamiento en una búsqueda real de artículos y cuánto tardó"
sources:
  - "Nogueira, R., & Cho, K. (2019). [Passage re-ranking with BERT](https://arxiv.org/abs/1901.04085). arXiv."
near: [cross-encoder, hybrid-search, rag, recall]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-reranking.png
og_image_alt: "Reranking, el segundo paso cuidadoso de una búsqueda"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Dos pasos

**El primer paso no debe perder nada.** Recorre toda la biblioteca, así que tiene que ser rápido. Es una búsqueda por palabras, por significado o [de ambas maneras a la vez](/glossary/hybrid-search/). No importa si entre los cincuenta resultados hay algo que sobra. Importa que esté el correcto.

**El segundo paso debe subir lo mejor.** El modelo lee juntos la pregunta y cada documento y da una nota. Suele ser un [codificador cruzado](/glossary/cross-encoder/), una red pequeña a la que se enseñó solo esto. También puede hacerlo un modelo de lenguaje grande, pero es más lento y más caro.

## Un ejemplo

Una aerolínea tiene ocho normas, en inglés, y la pregunta es «¿Quién puede cancelar un vuelo gratis?». En el primer paso elegimos las cuatro normas con más palabras en común con la pregunta. En el segundo GPT-2, un modelo de lenguaje pequeño, puntúa lo bien que encaja cada una de las cuatro con la pregunta.

```python
import re, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def careful(question, text):                              # slow, reads the question and the text together
    start = tokenizer(text + "\nQuestion:", return_tensors="pt").input_ids
    end = tokenizer(" " + question, return_tensors="pt").input_ids
    with torch.no_grad():
        logits = model(torch.cat([start, end], 1)).logits[0, start.shape[1] - 1:-1]
    return logits.log_softmax(-1).gather(1, end[0, :, None]).mean().item()

words = lambda text: set(re.findall(r"\w+", text.lower()))
question = "Who can cancel a flight for free?"
library = ["A flight for a child under two is free.", "If you cancel a flight a week before, you get half of the money back.",
           "Passengers with a flexible ticket pay nothing if they cancel.", "Water is served on every flight.",
           "Bags over 20 kg cost extra.", "The airline has flown to Oslo since 1998.",
           "A seat by the window can be chosen for 10 euros.", "Pets travel in the cabin if they weigh less than 8 kg."]

first = sorted(library, key=lambda text: -len(words(question) & words(text)))[:4]      # fast, over everything
second = sorted(first, key=lambda text: -careful(question, text))                      # slow, over four texts
print("after the first step");  print("\n".join(f"  {i} {t}" for i, t in enumerate(first, 1)))
print("after reranking");       print("\n".join(f"  {i} {t}" for i, t in enumerate(second, 1)))
```

<pre class="gl-out" markdown="0"><code>after the first step
  1 A flight for a child under two is free.
  2 If you cancel a flight a week before, you get half of the money back.
  3 A seat by the window can be chosen for 10 euros.
  4 Passengers with a flexible ticket pay nothing if they cancel.
after reranking
  1 If you cancel a flight a week before, you get half of the money back.
  2 Passengers with a flexible ticket pay nothing if they cancel.
  3 A flight for a child under two is free.
  4 A seat by the window can be chosen for 10 euros.</code></pre>

La norma correcta es «Los pasajeros con boleto flexible no pagan nada si cancelan». No contiene las palabras *flight* («vuelo») ni *free* («gratis»), así que tras el primer paso (*after the first step*) era la última. Tras el reordenamiento (*after reranking*) es la segunda, y por encima solo hay otra norma sobre cancelaciones, en la que se devuelve la mitad del dinero. La norma sobre el vuelo gratis para niños bajó.

GPT-2 es débil y no se entrenó para esta tarea. Los modelos especiales la hacen mejor.

## Cuántos reordenar

El tiempo crece con el número de documentos. En nuestra lección una red pequeña tardaba unas 2,6 milésimas de segundo en leer cada documento.

| Cuántos se reordenan | Tiempo por pregunta |
|---|---|
| 10 | 0,03 segundos |
| 50 | 0,13 segundos |
| 200 | 0,5 segundos |
| los 57 986 | unos 2,5 minutos |

A menudo se toman de 30 a 100. Cuantos más son, menos veces se pierde el documento correcto, pero más hay que esperar. En el artículo de 2019 con el que empezaron estas redes se reordenaban mil pasajes.

## Cuándo no ayuda

**El documento correcto no apareció en el primer paso.** El reordenamiento no puede añadirlo. Así que mire primero con qué frecuencia está entre los cincuenta, y solo después el orden.

**El primer paso ya es bueno.** En la lección el reordenamiento subió el resultado de una búsqueda por significado del 42 al 54%. Después la red de esa búsqueda se siguió entrenando con artículos de ese tipo, y se añadió una búsqueda por palabras. Las dos juntas ya daban un 56% sin reordenamiento, y ahí este no cambió nada.

**El modelo se entrenó con otro tipo de textos.** Entonces su orden puede ser peor que el primero. El mejor resultado de la lección, un 59%, salió al unir en una sola nota los puestos de cada documento antes y después del reordenamiento.
