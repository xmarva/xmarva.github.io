---
layout: term
permalink: /es/glossary/bi-encoder/
term: bi-encoder
title: "Bicodificador"
aka: "Bi-encoder, Sentence-BERT, SBERT"
seo_title: "Bicodificador, la red que busca por significado"
seo_description: "Un bicodificador convierte por separado la pregunta y cada documento en vectores, y así la búsqueda es inmediata. Cómo funciona, dónde falla y qué aportó SBERT."
answer: "Un bicodificador, o bi-encoder, es una red neuronal que lee por separado una pregunta y un documento y convierte cada uno en un vector, una lista de números. Si las listas se parecen, es probable que el documento responda a la pregunta. La ventaja principal es que los documentos se pueden leer una sola vez y de antemano. Cuando llega una pregunta solo hay que leerla a ella, y comparar listas ya hechas tarda una fracción de segundo incluso con decenas de miles de documentos. Así funciona la búsqueda por significado."
draw:
  label: "Cuánto se tarda en hallar el par más parecido entre 10 000 oraciones. 65 horas si una red lee juntos los dos textos de cada par, 5 segundos con un bicodificador."
  rows:
    - { name: "lee por pares", width: 100, text: "65 horas", rest: true }
    - { name: "bicodificador", width: 1, text: "5 segundos" }
  note: "Cuánto se tarda en hallar el par más parecido entre 10 000 oraciones. Si una red lee las dos oraciones juntas, hay que recorrer 50 millones de pares. Un bicodificador lee cada oración una vez. Las cifras son del artículo sobre Sentence-BERT."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Cómo se entrena una red así para buscar artículos"
sources:
  - "Reimers, N., & Gurevych, I. (2019). [Sentence-BERT: sentence embeddings using Siamese BERT-networks](https://arxiv.org/abs/1908.10084). EMNLP."
near: [cross-encoder, cosine-similarity, contrastive-learning, vector-index]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-bi-encoder.png
og_image_alt: "Bicodificador, la red que busca por significado"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Leer antes, comparar después

Una búsqueda con bicodificador tiene dos partes.

**De antemano.** La red, llamada codificador, lee cada documento y anota su vector. Con bibliotecas grandes puede tardar horas, pero se hace una sola vez.

**Cuando hay una pregunta.** La misma red lee la pregunta y hace de ella un vector. Después ese vector se compara con todos los que ya están hechos, normalmente por el [coseno](/glossary/cosine-similarity/), y se toman los más cercanos.

El prefijo *bi* significa dos, porque hay dos entradas, la pregunta y el documento. Por lo general las lee una misma red.

## Una búsqueda pequeña

Tenemos seis normas de un museo y tres preguntas, todo en inglés. Para los vectores tomamos una parte de una red que traduce del inglés al ruso, la que lee la oración. El vector de una oración es la media de los vectores de sus palabras.

```python
import numpy as np, torch
from transformers import AutoTokenizer, MarianMTModel

name = "Helsinki-NLP/opus-mt-en-ru"                       # we take only the half that reads
tokenizer, encoder = AutoTokenizer.from_pretrained(name), MarianMTModel.from_pretrained(name).get_encoder().eval()

def vectors(texts):
    batch = tokenizer(texts, return_tensors="pt", padding=True)
    with torch.no_grad():
        states = encoder(**batch).last_hidden_state
    mask = batch.attention_mask[..., None]
    return ((states * mask).sum(1) / mask.sum(1)).numpy()     # the mean over the words

notes = ["The museum is closed on Mondays.", "Children under seven enter free of charge.",
         "Dogs are not allowed inside the building.", "The café on the second floor opens at ten.",
         "Taking pictures with flash is forbidden.", "The last tour begins at five in the evening."]
library = vectors(notes)                                  # done once, in advance
centre = library.mean(0)
library = (library - centre) / np.linalg.norm(library - centre, axis=1, keepdims=True)

for question in ["Can I bring my puppy?", "Do I have to pay for my little son?", "Where can I drink something hot?"]:
    q = vectors([question])[0] - centre
    scores = library @ (q / np.linalg.norm(q))
    best = scores.argmax()
    print(f"{question:38} {scores[best]:.2f}  {notes[best]}")
```

<pre class="gl-out gl-told" markdown="0"><code>Can I bring my puppy?                  0.21  Dogs are not allowed inside the building.
Do I have to pay for my little son?    0.21  Children under seven enter free of charge.
Where can I drink something hot?       0.20  Taking pictures with flash is forbidden.</code></pre>

Las preguntas son «¿Puedo llevar a mi cachorro?», «¿Tengo que pagar por mi hijo pequeño?» y «¿Dónde puedo tomar algo caliente?». Las dos primeras hallaron las normas correctas, «No se admiten perros en el edificio» y «Los menores de siete años entran gratis», aunque «cachorro» y «perros» son palabras distintas, igual que «hijo» y «menores». La tercera halló otra, sobre las fotos con flash, aunque en la lista está la norma correcta, «La cafetería del segundo piso abre a las diez».

El número es el coseno. Antes de comparar, el programa resta a cada vector la media de los vectores de todas las normas. Sin ese paso, aquí cualquier pregunta con cualquier norma da entre 0,7 y 0,8, y la diferencia apenas se nota.

A nuestra red le enseñaron a traducir, y nadie le enseñó a comparar oraciones. Por eso se equivocó en la tercera pregunta.

## Por qué hay que entrenar un bicodificador

Una red de lenguaje corriente tiene vectores para las palabras, pero la media de esos vectores dice poco sobre si dos oraciones se parecen. En nuestra lección sobre búsqueda, la red MiniLM, tomada tal cual, no halló casi nada en una biblioteca de 57 986 artículos. Tras diez minutos de entrenamiento con pares «título y resumen», el artículo correcto estaba entre los cinco primeros en el 32% de los casos.

Ese entrenamiento se llama [contrastivo](/glossary/contrastive-learning/). Se le dan a la red pares de textos que van juntos y se la corrige para que sus vectores se acerquen y los de textos sin relación se alejen.

En 2019 Nils Reimers e Iryna Gurevych convirtieron en bicodificador la conocida red [BERT](/glossary/bert/), que lee textos, y la llamaron Sentence-BERT. La entrenaron con pares de oraciones en los que unas personas habían anotado si una se deduce de la otra. Publicaron modelos ya hechos y una biblioteca, y así resultó mucho más fácil construir una búsqueda por significado.

## Dónde es más débil

Un documento entero tiene que caber en una sola lista de unos cientos de números, y los detalles se pierden. «El perro mordió a un jugador» y «Un jugador mordió al perro» tendrán casi los mismos vectores.

| | Bicodificador | [Codificador cruzado](/glossary/cross-encoder/) |
|---|---|---|
| Cómo lee | la pregunta y el documento por separado | los dos juntos |
| Qué se prepara de antemano | todos los documentos | nada |
| Velocidad | decenas de miles de documentos en una fracción de segundo | decenas por pregunta |
| Precisión | menor | mayor |

Por eso se suelen usar juntos. El bicodificador elige deprisa unas decenas de documentos, y el codificador cruzado los ordena. Eso se llama [reordenamiento](/glossary/reranking/).
