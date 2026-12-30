---
layout: term
permalink: /es/glossary/hybrid-search/
term: hybrid-search
title: "Búsqueda híbrida"
aka: "Hybrid search, reciprocal rank fusion, RRF"
seo_title: "Búsqueda híbrida, por palabras y por significado"
seo_description: "La búsqueda híbrida une la búsqueda por palabras y la búsqueda por significado. Qué se le escapa a cada una y cómo la fórmula RRF junta las dos listas."
answer: "La búsqueda híbrida busca documentos de dos maneras a la vez y une los resultados. Una busca las mismas palabras que hay en la pregunta. La otra compara el significado y puede hallar un texto donde lo mismo está dicho de otra forma. La primera es fuerte en nombres y números exactos, y la segunda, en paráfrasis. Juntas encuentran por lo general el documento adecuado más a menudo que cada una por separado, y por eso la búsqueda para modelos de lenguaje suele construirse de este modo."
draw:
  label: "Con qué frecuencia el artículo adecuado estaba entre los cinco primeros. Palabras 45%, significado 51%, ambas 56%."
  rows:
    - { name: "palabras", width: 80, text: "45%", rest: true }
    - { name: "significado", width: 91, text: "51%", rest: true }
    - { name: "ambas", width: 100, text: "56%" }
  note: "Con qué frecuencia el artículo adecuado quedó entre los cinco primeros resultados en nuestra lección. Se hicieron 593 preguntas y se buscó en 57 986 artículos. Las palabras se buscaron con la fórmula BM25, y el significado lo comparó una red pequeña entrenada con artículos así."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Cómo se construyó y se midió una búsqueda híbrida en 57 986 artículos"
sources:
  - "Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). [Reciprocal rank fusion outperforms Condorcet and individual rank learning methods](https://doi.org/10.1145/1571941.1572114). SIGIR, 758–759."
near: [bm25, vector-database, reranking, rag]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-hybrid-search.png
og_image_alt: "Búsqueda híbrida, por palabras y por significado"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Qué se le escapa a cada una

**La búsqueda por palabras** cuenta cuántas palabras comparten la pregunta y el documento y da más peso a las raras. La fórmula habitual es [BM25](/glossary/bm25/). Encontrará enseguida «error E-4012», pero ante «la pantalla está negra» no hallará un texto que hable de un visor oscuro.

**La búsqueda por significado** convierte la pregunta y los documentos en [vectores](/glossary/embedding/), listas de números, de modo que los textos parecidos reciben números parecidos. Entiende las paráfrasis, pero puede confundir dos códigos que se distinguen en una cifra, porque se usan de la misma manera.

## Cómo se unen dos listas

Las dos maneras dan notas en escalas distintas, y no se pueden sumar sin más. Por eso se suele usar el puesto que ocupa cada documento en su lista. El método se llama *reciprocal rank fusion*, o RRF, «fusión por puestos inversos».

$$S(d) = \frac{1}{60 + r_1(d)} + \frac{1}{60 + r_2(d)}$$

Aquí $$r_1$$ es el puesto del documento $$d$$ en la primera lista, $$r_2$$, en la segunda, y $$S$$ es la nota final. Si un documento no está en una lista, esa parte se omite. El número 60 se eligió con experimentos. Con él la diferencia entre el primer puesto y el tercero es pequeña, así que un documento que está arriba en las dos listas supera a uno que es el primero solo en una.

Gordon Cormack y sus colegas propusieron la fórmula en 2009, y en sus pruebas fue mejor que maneras más complicadas de unir listas.

## Una prueba con una lavadora

Tenemos diez notas del manual de una lavadora, en inglés, y cuatro preguntas. Para cada una miramos en qué puesto está la nota correcta. La búsqueda por palabras es aquí muy sencilla, solo cuenta las palabras en común. Para comparar el significado usamos una parte de una pequeña red de traducción, la que convierte una oración en números. A cada vector le restamos la media de los vectores de todas las notas, para que las diferencias se noten más.

```python
import re
import torch
from transformers import AutoTokenizer, MarianMTModel

tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-ru")
encoder = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-ru").get_encoder().eval()

notes = ["Error E-4012 means that the pump is blocked.",
         "Error E-4017 means that the filter is full of dust.",
         "Error E-4018 means that the door is open.",
         "Error E-4027 means that the water is too hot.",
         "Error E-4071 means that the motor has stopped.",
         "The display stays dark when the cable is loose.",
         "Clean the drum with a soft cloth once a month.",
         "The machine shakes if the floor is not level.",
         "Water stays inside when the hose is bent.",
         "A burning smell means that the belt is worn."]

def vector(text):
    ids = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        return encoder(**ids).last_hidden_state[0, :-1].mean(0)

table = torch.stack([vector(n) for n in notes])
center = table.mean(0)
words = lambda text: set(re.findall(r"[\w-]+", text.lower())) - {"the", "a", "is", "it", "what", "of", "my", "and", "does"}

def by_words(question):
    return [len(words(question) & words(n)) for n in notes]

def by_meaning(question):
    return torch.cosine_similarity(table - center, vector(question) - center).tolist()

def places(scores):                    # 1 for the best note, 2 for the next one; no place without any score
    order = sorted((i for i in range(len(notes)) if scores[i] > 0), key=lambda i: -scores[i])
    return {i: order.index(i) + 1 for i in order}

for question, right in (("E-4012, is it dangerous?", 0), ("The drum smells", 6),
                        ("The screen is black", 5), ("It is jumping and trembling", 7)):
    a, b = places(by_words(question)), places(by_meaning(question))
    both = places([sum(1 / (60 + p[i]) for p in (a, b) if i in p) for i in range(len(notes))])
    print(f"{question:28} words {a.get(right, '-')}   meaning {b.get(right, '-')}   both {both.get(right, '-')}")
```

<pre class="gl-out" markdown="0"><code>E-4012, is it dangerous?     words 1   meaning 4   both 1
The drum smells              words 1   meaning 2   both 1
The screen is black          words -   meaning 1   both 1
It is jumping and trembling  words -   meaning 1   both 1</code></pre>

En la columna *words* está el puesto al buscar por palabras, en *meaning*, por significado, y en *both*, el de la búsqueda híbrida. Un guion significa que la nota correcta no apareció.

Las preguntas eran «E-4012, ¿es peligroso?», «El tambor huele», «La pantalla está negra» y «Salta y tiembla». Para el tambor, la nota correcta es la que pide limpiarlo una vez al mes. Con el código de error y con el tambor acertó la búsqueda por palabras, mientras que la búsqueda por significado dejó la nota correcta en los puestos 4 y 2.

El programa no cuenta palabras auxiliares como *the* («el» o «la») e *is* («es» o «está»). «La pantalla está negra» no tiene ninguna otra palabra en común con la nota «El visor queda oscuro si el cable está suelto», y ahí solo ayudó el significado. Lo mismo pasó con «Salta y tiembla» y la nota «La máquina vibra si el suelo no está nivelado». La búsqueda híbrida puso la nota correcta en primer lugar en los cuatro casos.

No siempre es así. Si una de las dos maneras falla mucho, el buen resultado puede bajar un poco tras la unión. Pero en promedio, con muchas preguntas, se gana, como muestra la figura de arriba.

## Cuándo conviene

Casi siempre que los documentos tengan nombres, números de artículo, códigos o términos técnicos. Muchas [bases de datos vectoriales](/glossary/vector-database/) saben hacer las dos búsquedas y unir ellas mismas los resultados.

Si el tiempo lo permite, después una red más exacta vuelve a ordenar las primeras decenas de resultados. Eso se llama [reordenamiento](/glossary/reranking/).
