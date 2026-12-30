---
layout: term
permalink: /es/glossary/masked-language-modelling/
term: masked-language-modelling
title: "Modelado de lenguaje enmascarado"
aka: "Masked language modeling, MLM, prueba cloze"
seo_title: "Modelado de lenguaje enmascarado, cómo aprendió BERT"
seo_description: "En el modelado de lenguaje enmascarado se ocultan palabras y el modelo las restituye por ambos lados. Por qué sirve para BERT y no para los chatbots."
answer: "El modelado de lenguaje enmascarado es una forma de enseñar a un modelo de lenguaje en la que se ocultan algunas palabras de un texto y el modelo debe restituirlas. Puede mirar las palabras de los dos lados del hueco. Las respuestas están en el propio texto, así que sirve cualquier texto, sin preparación previa. Así se entrenó BERT, un modelo que lee textos y ayuda a buscarlos y clasificarlos."
draw:
  label: "Con qué frecuencia se acierta la palabra oculta. Un 14% con una palabra anterior, un 17% con dos palabras anteriores, un 21% con una palabra a cada lado."
  rows:
    - { name: "una palabra antes", width: 67, text: "14%", rest: true }
    - { name: "dos palabras antes", width: 81, text: "17%", rest: true }
    - { name: "ambos lados", width: 100, text: "21%" }
  note: "Con qué frecuencia un programa sencillo acierta una palabra oculta del manual de Python. Primero ve una palabra anterior al hueco, después dos palabras anteriores y después una a cada lado."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "BERT completa los huecos, con la probabilidad de cada respuesta"
  - url: /blog/2026/transformer-architectures-02-modernbert/
    why: "Qué conservó de este método una versión más nueva de BERT y qué cambió"
sources:
  - "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2018). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). NAACL 2019."
  - "Taylor, W. L. (1953). [“Cloze procedure”: a new tool for measuring readability](https://doi.org/10.1177/107769905303000401). Journalism Quarterly, 30(4), 415–433."
near: [bert, pretraining, causal-mask, encoder]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-masked-language-modelling.png
og_image_alt: "Modelado de lenguaje enmascarado, cómo aprendió BERT"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Un ejercicio de los cursos de idiomas

A las personas se les dan estos ejercicios desde hace mucho. En 1953 Wilson Taylor propuso medir lo claro que es un texto ocultando algunas palabras y pidiendo a los lectores que las restituyeran. Lo llamó procedimiento *cloze*. Los autores de BERT recordaron ese nombre al describir su método.

Pruebe con «Se llevó el ___, porque estaba lloviendo». Después de «se llevó el» puede venir casi cualquier cosa, y el final de la frase sugiere que era un paraguas.

## Si ayudan los dos lados

Comprobémoslo con un programa muy sencillo. No hay en él ninguna red neuronal, solo cuenta palabras. Lee 70 mil palabras del manual de Python en inglés (*words to learn from*) y recuerda qué palabra iba después de cuál y qué palabra iba entre otras dos. Después restituye las palabras en una parte del manual que no ha visto. Si no ha visto antes ese par de vecinas, se guía por la palabra anterior.

```python
import re
from collections import Counter, defaultdict
from pydoc_data.topics import topics  # the manual that comes with Python

words = re.findall(r"[a-z]+", " ".join(topics.values()).lower())
seen, new = words[:-10_000], words[-10_000:]
print(f"{len(seen):,} words to learn from")

before = defaultdict(Counter)    # what comes after this word
two = defaultdict(Counter)       # what comes after these two
between = defaultdict(Counter)   # what stands between these two
for first, left, word, right in zip(seen, seen[1:], seen[2:], seen[3:]):
    before[left][word] += 1
    two[first, left][word] += 1
    between[left, right][word] += 1

hits = Counter()
for first, left, word, right in zip(new, new[1:], new[2:], new[3:]):
    simple = before[left].most_common(1)
    for name, found in (("one word before the gap", simple),
                        ("two words before the gap", two[first, left].most_common(1)),
                        ("one word on each side", between[left, right].most_common(1))):
        best = found or simple   # an unknown pair, so go by the word before
        hits[name] += bool(best) and best[0][0] == word
for name, count in hits.items():
    print(f"{name:25} {count / len(new):.0%} right")
```

<pre class="gl-out" markdown="0"><code>70,153 words to learn from
one word before the gap   14% right
two words before the gap  17% right
one word on each side     21% right</code></pre>

Cuando conoce una palabra anterior al hueco (*one word before the gap*), acierta (*right*) en el 14% de los casos, y cuando conoce dos (*two words before*), en el 17%. Cuando conoce una a cada lado (*one word on each side*), en el 21%. En los dos últimos casos conoce dos palabras, pero la que sigue al hueco ayuda más. Esa es la razón del método.

## Cómo se hace en BERT

BERT trabaja con [tokens](/glossary/token/), es decir, palabras y trozos de palabras. En cada texto se elige al azar el 15% de ellos, y el error del modelo se calcula solo con estos.

La mayoría de los elegidos, el 80%, se sustituye por la marca `[MASK]`. Otro 10% se sustituye por un token al azar, y el último 10% se deja como está. Si solo se usaran marcas, el modelo se acostumbraría a textos llenos de `[MASK]`, y en los textos reales no hay ninguna.

El error es la [entropía cruzada](/glossary/cross-entropy/). Cuanta menos probabilidad dio el modelo a la palabra oculta, mayor es.

## Por qué los chatbots se entrenan de otra manera

Un modelo que escribe no tiene nada que mirar a la derecha, porque las palabras siguientes todavía no existen. Por eso GPT y otros modelos que contestan preguntas aprenden a predecir la palabra siguiente a partir de las anteriores. La [máscara causal](/glossary/causal-mask/) les oculta el resto.

Predecir la palabra siguiente tiene además una ventaja propia. En BERT solo el 15% de las palabras de un texto dan un ejercicio cada vez, y en GPT lo da cada palabra.

| | Palabras ocultas | Palabra siguiente |
|---|---|---|
| Qué ve | los dos lados del hueco | solo lo anterior |
| Ejercicios de un texto de 100 tokens | unos 15 | unos 99 |
| Para qué sirve | leer, buscar, clasificar | escribir |
| Ejemplo | BERT | GPT |

La palabra «máscara» significa aquí dos cosas distintas. En el modelado de lenguaje enmascarado se quita una palabra del texto, y la máscara causal prohíbe mirar hacia delante.

## Dónde se usa hoy

Los modelos entrenados así convierten textos en listas de números para la [búsqueda](/glossary/embedding/), clasifican correos y reseñas, encuentran nombres y fechas en documentos. Son pequeños, rápidos y funcionan bien cuando no hay que escribir nada. El método también se usa fuera del lenguaje. Los modelos ESM de Meta restituyen partes ocultas de proteínas, y eso ayuda a predecir sus propiedades.
