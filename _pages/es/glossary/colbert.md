---
layout: term
permalink: /es/glossary/colbert/
term: colbert
title: "ColBERT"
aka: "Interacción tardía, late interaction, MaxSim"
seo_title: "ColBERT, una búsqueda con un vector por palabra"
seo_description: "ColBERT guarda un vector para cada palabra de un documento y busca pareja a cada palabra de la pregunta. Cómo se calcula MaxSim y cuánta memoria cuesta."
answer: "ColBERT es una forma de búsqueda por significado en la que cada palabra de un documento recibe su propio vector, una lista de números. Lo habitual es un solo vector para todo el texto. Al llegar una pregunta, para cada palabra suya se halla la más parecida del documento, y esos parecidos se suman. Así la búsqueda ve detalles que se pierden en un único vector común, y los vectores de los documentos se pueden seguir calculando de antemano, antes de cualquier pregunta. El precio es la memoria, porque hay cien veces más vectores."
draw:
  label: "Parejas que las palabras de la pregunta vuelos baratos a Roma hallaron en el texto Precios bajos en boletos de avión a Roma. cheap y Low, 0,63; flights y plane, 0,76; to y to, 0,93; Rome y Rome, 0,98."
  rows:
    - { name: "cheap → Low", width: 63, text: "0,63", rest: true }
    - { name: "flights → plane", width: 76, text: "0,76" }
    - { name: "to → to", width: 93, text: "0,93", rest: true }
    - { name: "Rome → Rome", width: 98, text: "0,98" }
  note: "Qué palabras del texto «Low prices on plane tickets to Rome» («Precios bajos en boletos de avión a Roma») resultaron más parecidas a las de la pregunta «cheap flights to Rome» («vuelos baratos a Roma»). La suma de los cuatro números es la nota del texto, 3,31 (los números de la figura están redondeados)."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Cómo busca ColBERT entre 58 000 artículos y cuánta memoria necesita"
sources:
  - "Khattab, O., & Zaharia, M. (2020). [ColBERT: efficient and effective passage search via contextualized late interaction over BERT](https://arxiv.org/abs/2004.12832). SIGIR."
  - "Santhanam, K., Khattab, O., Saad-Falcon, J., Potts, C., & Zaharia, M. (2021). [ColBERTv2: effective and efficient retrieval via lightweight late interaction](https://arxiv.org/abs/2112.01488). NAACL 2022."
near: [bi-encoder, cross-encoder, cosine-similarity, vector-index]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-colbert.png
og_image_alt: "ColBERT, una búsqueda con un vector por palabra"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo se calcula la nota

$$S(q, d) = \sum_{i \in q} \max_{j \in d} \cos(q_i, d_j)$$

Aquí $$S$$ es la nota del documento, $$q$$, la pregunta, $$d$$, un documento, $$q_i$$, el vector de la palabra número $$i$$ de la pregunta, y $$d_j$$, el vector de la palabra $$j$$ del documento. El [coseno](/glossary/cosine-similarity/) muestra cuánto se parecen, y para dos vectores que apuntan en la misma dirección es 1. Para cada palabra de la pregunta se toma el coseno mayor (*max*), y después se suman esos máximos. Eso se llama MaxSim.

Calculémoslo para la pregunta «vuelos baratos a Roma» y tres textos, todo en inglés. Para los vectores tomamos una parte de una red de traducción, la que lee la oración y hace un vector para cada palabra teniendo en cuenta a sus vecinas.

```python
import torch
from transformers import AutoTokenizer, MarianMTModel

name = "Helsinki-NLP/opus-mt-en-ru"
tokenizer, encoder = AutoTokenizer.from_pretrained(name), MarianMTModel.from_pretrained(name).get_encoder().eval()

def words(text):                                          # a vector for every token
    ids = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        v = encoder(**ids).last_hidden_state[0, :-1]
    return tokenizer.convert_ids_to_tokens(ids.input_ids[0])[:-1], torch.nn.functional.normalize(v, dim=-1)

tokens, Q = words("cheap flights to Rome")
for text in ("Low prices on plane tickets to Rome", "The history of ancient Rome", "Cheap shoes in the city centre"):
    names, D = words(text)
    best, place = (Q @ D.T).max(dim=1)                    # the best partner for every word of the question
    print(f"{best.sum():.2f}  {text}")
    print("      " + ", ".join(f"{t.strip('▁')}→{names[p].strip('▁')} {s:.2f}" for t, p, s in zip(tokens, place, best)))
```

<pre class="gl-out" markdown="0"><code>3.31  Low prices on plane tickets to Rome
      cheap→Low 0.63, flights→plane 0.76, to→to 0.93, Rome→Rome 0.98
2.31  The history of ancient Rome
      cheap→ancient 0.42, flights→of 0.45, to→of 0.55, Rome→Rome 0.90
2.28  Cheap shoes in the city centre
      cheap→Che 0.69, flights→in 0.46, to→in 0.66, Rome→city 0.48</code></pre>

Para cada texto se imprime primero la suma y debajo las parejas de palabras con su parecido. Toda palabra de la pregunta recibe una pareja, aunque se parezca poco, y por eso aparecen algunas como *flights→of*. En el primero *cheap* («baratos») halló *Low* («bajos»), y *flights* («vuelos») halló *plane* («avión»), aunque las palabras no coinciden. En el segundo, «La historia de la antigua Roma», solo se parece *Rome*. En el tercero, «Zapatos baratos en el centro de la ciudad», está la palabra *Cheap*, que el programa cortó en trozos y por eso se ve *Che*, pero no hay vuelos ni Roma. La nota más alta, 3,31, fue para el texto correcto. Los otros dos obtuvieron 2,31 y 2,28.

## Entre dos extremos

| | Qué se guarda de un documento | Exactitud habitual | Velocidad |
|---|---|---|---|
| [Bicodificador](/glossary/bi-encoder/) | un vector | menor | muy rápido |
| ColBERT | un vector por palabra | intermedia | rápido |
| [Codificador cruzado](/glossary/cross-encoder/) | nada, cada vez lee de nuevo | mayor | lento |

Un bicodificador compara la pregunta y el documento cuando cada uno ya está comprimido en un solo vector. Un codificador cruzado es una red que lee la pregunta y el documento juntos, como un solo texto, y por eso relaciona sus palabras desde el principio. En ColBERT las palabras de la pregunta y del documento se comparan al final, cuando todos los vectores están listos, y por eso el método se llama interacción tardía.

El nombre viene de *contextualized late interaction over BERT*, «interacción tardía con contexto sobre BERT». BERT es una red neuronal que lee un texto y hace un vector para cada palabra, y en ColBERT se la entrenó para la búsqueda. Lo propusieron en 2020 Omar Khattab y Matei Zaharia, de Stanford.

## Cuánto cuesta

En nuestra lección 57 986 artículos se convirtieron en casi 8 millones de vectores, unos 138 por artículo. Ocuparon 2 GB, mientras que un modelo sencillo con un vector por artículo ocupó 45 MB. Guardamos los vectores sin comprimir. La segunda versión del método, ColBERTv2, puede reducirlos de 6 a 10 veces.

En cuanto a la calidad, con ColBERTv2 el artículo correcto estaba entre los cinco primeros en el 47% de las preguntas. Con un bicodificador corriente, en el 42%, y tras diez minutos de entrenamiento adicional con estos mismos artículos, en el 51%. A ColBERTv2 no lo entrenamos con ellos. Así que antes de gastar tanta memoria, pruebe un modelo sencillo ajustado a sus textos.

## Cuándo usarlo

ColBERT va bien con preguntas exactas de varias condiciones, por ejemplo «una chaqueta roja impermeable para niño». Cada condición se busca por separado entre las palabras del documento. Además muestra por qué se encontró un documento, porque las parejas de palabras están a la vista.

Una idea parecida funciona con imágenes de páginas. Cada parte pequeña de la página recibe su vector, y la pregunta halla el lugar correcto en una tabla o en un dibujo.
