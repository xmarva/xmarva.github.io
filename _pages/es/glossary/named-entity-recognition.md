---
layout: term
permalink: /es/glossary/named-entity-recognition/
term: named-entity-recognition
title: "Reconocimiento de entidades nombradas"
aka: "Named entity recognition, NER"
seo_title: "NER, cómo un programa encuentra nombres en un texto"
seo_description: "El reconocimiento de entidades nombradas (NER) halla personas, lugares, empresas y fechas en un texto. Cómo son las etiquetas BIO y cuándo basta un patrón."
answer: "El reconocimiento de entidades nombradas, o NER, es una tarea en la que un programa halla en un texto nombres y otros datos importantes, como las fechas, y dice de qué tipo es cada uno. Marca personas, empresas, ciudades, fechas, números de cuenta. Sirve para ocultar datos personales antes de enviar un documento, para llenar una tabla a partir de un contrato o para reunir noticias sobre una empresa. Una red neuronal lo hace dando una etiqueta a cada palabra, por ejemplo «comienzo del nombre de una persona» o «no es un nombre»."
draw:
  label: "Etiquetas de las palabras Maria Lopez se mudó a New York. Comienzo de una persona, continuación, nada, nada, comienzo de un lugar, continuación."
  cells:
    - { name: "Maria", cells: ["+B-PERSON"] }
    - { name: "Lopez", cells: ["+I-PERSON"] }
    - { name: "moved", cells: ["-O"] }
    - { name: "to", cells: ["-O"] }
    - { name: "New", cells: ["+B-PLACE"] }
    - { name: "York", cells: ["+I-PLACE"] }
  note: "Una etiqueta para cada palabra de la frase <em>Maria Lopez moved to New York</em> («Maria Lopez se mudó a Nueva York»). B es el comienzo de un nombre (begin), I, su continuación (inside), y O, una palabra fuera de todo nombre (outside). PERSON es una persona, y PLACE, un lugar."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "Cómo se entrena una red para hallar datos personales en documentos financieros"
sources:
  - "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2018). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). NAACL 2019."
near: [bert, f1, fine-tuning, token]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-named-entity-recognition.png
og_image_alt: "NER, cómo un programa encuentra nombres en un texto"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Una etiqueta para cada palabra

Los nombres suelen tener varias palabras, y dos nombres pueden estar juntos. Por eso cada etiqueta tiene dos partes. La primera dice en qué lugar del nombre está la palabra, y la segunda, de qué tipo es el nombre. Esta forma de escribir se llama BIO.

- **B-** (*begin*), aquí comienza un nombre.
- **I-** (*inside*), sigue el mismo nombre.
- **O** (*outside*), esta palabra no forma parte de un nombre.

Cuando cada palabra tiene su etiqueta, un programa corriente reúne los nombres. Aquí las etiquetas están escritas a mano, como si las hubiera dado una red. La frase es «Maria Lopez se mudó a Nueva York y empezó a trabajar en Green Apple en mayo de 2024».

```python
words = "Maria Lopez moved to New York and joined Green Apple in May 2024".split()
labels = "B-PERSON I-PERSON O O B-PLACE I-PLACE O O B-COMPANY I-COMPANY O B-DATE I-DATE".split()

def entities(words, labels):
    found = []
    for word, label in zip(words, labels):
        if label.startswith("B-"):
            found.append([label[2:], word])                # a new name begins
        elif label.startswith("I-") and found:
            found[-1][1] += " " + word                     # the same name goes on
    return found

def hide(words, labels, kinds):
    out = []
    for word, label in zip(words, labels):
        if label[2:] not in kinds: out.append(word)
        elif label.startswith("B-"): out.append(f"[{label[2:]}]")
    return " ".join(out)

for kind, name in entities(words, labels):
    print(f"{kind:8} {name}")
print(hide(words, labels, {"PERSON", "PLACE"}))
```

<pre class="gl-out" markdown="0"><code>PERSON   Maria Lopez
PLACE    New York
COMPANY  Green Apple
DATE     May 2024
[PERSON] moved to [PLACE] and joined Green Apple in May 2024</code></pre>

Primero se imprimen los nombres hallados con su tipo (*person*, persona; *place*, lugar; *company*, empresa; *date*, fecha), y después el texto con las personas y los lugares ocultos. *Green Apple*, «manzana verde», es aquí el nombre de una empresa, y un programa que solo consultara una lista de palabras lo habría tomado por una fruta. Una red entrenada decide por las palabras vecinas, y después de *joined* («empezó a trabajar en») suele venir una organización.

## Por qué no basta una lista de nombres

Los nombres son infinitos, y una misma palabra puede significar cosas distintas. Washington es una persona, una ciudad y un estado. Rosa es un nombre, una flor y un color. Una persona mira la oración entera, y lo mismo hace una red como [BERT](/glossary/bert/), que lee cada palabra junto con lo que hay a ambos lados.

Para lo que siempre se escribe igual, como una dirección de correo electrónico, basta un patrón, una regla que describe la forma del texto. Los teléfonos y las fechas se escriben de muchas maneras, y ahí los patrones fallan más. En nuestra lección buscamos datos personales en documentos financieros de las dos maneras. Los documentos son inventados, los escribió un modelo de lenguaje, y BERT se entrenó con unos 26 000 de ellos. Los números son la [medida F1](/glossary/f1/), que cuenta tanto lo que se pasó por alto como lo marcado por error, y 1 es lo mejor.

| Qué se buscaba | BERT | Patrones |
|---|---|---|
| Direcciones de correo electrónico | 0,86 | 0,93 |
| Teléfonos | 0,90 | 0,58 |
| Fechas | 0,82 | 0,45 |
| Personas | 0,85 | no se hizo, los nombres no tienen una forma fija |

Por eso a menudo se combinan, patrones para los correos y una red para todo lo demás.

## Cómo hacer uno propio

**Tomar uno ya hecho.** Para personas, lugares y organizaciones hay muchos modelos gratuitos en decenas de idiomas.

**Entrenar uno pequeño.** Si los nombres son especiales, por ejemplo medicamentos o piezas de máquinas, unas personas etiquetan varios cientos de documentos y BERT se sigue entrenando con ellos. Cuantos más documentos, mejor. En la lección, la F1 de todos los tipos juntos fue de 0,53 con cien documentos, de 0,64 con 1600 y de 0,82 con 26 000.

**Pedirlo a un modelo de lenguaje grande.** Describa los tipos de nombres y pídale que devuelva una lista. No hacen falta ejemplos etiquetados, pero es más lento y más caro, y a veces el modelo cambia un nombre al copiarlo. Así que compruebe que cada uno esté de verdad en el texto.

Si con esto se ocultan datos personales, recuerde que ningún método lo halla todo. Con historiales médicos o documentos bancarios, una persona debe revisar el resultado.
