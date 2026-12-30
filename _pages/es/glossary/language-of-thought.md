---
layout: term
permalink: /es/glossary/language-of-thought/
term: language-of-thought
title: "Lenguaje del pensamiento"
aka: "Language of thought, mentalés"
seo_title: "Lenguaje del pensamiento, si pensamos con oraciones"
seo_description: "El lenguaje del pensamiento es la idea de Jerry Fodor de que los pensamientos se construyen como oraciones, con partes y reglas. Argumentos y un ejemplo."
answer: "El lenguaje del pensamiento es la idea de que los pensamientos se construyen como oraciones. Tienen partes pequeñas, por ejemplo Juan, María y «ama», y reglas para unirlas. El filósofo Jerry Fodor la expuso en 1975, y a ese lenguaje interior se lo suele llamar mentalés. No es español ni inglés, y podría tenerlo un animal o un bebé antes de conocer palabras. La idea explica por qué quien puede pensar que Juan ama a María puede pensar también que María ama a Juan."
draw:
  label: "Proporción de órdenes nuevas que unas redes neuronales cumplieron bien en la prueba SCAN. 99,8 por ciento si se parecían a las del entrenamiento, 1,2 por ciento si había que poner la palabra «salta» en combinaciones nuevas."
  rows:
    - { name: "parecidas", width: 99.8, text: "99,8%", rest: true }
    - { name: "combinación nueva", width: 1.2, text: "1,2%" }
  note: "En 2018 unas redes neuronales, programas que aprenden con ejemplos, aprendieron órdenes como «salta dos veces y camina a la izquierda». Con órdenes de una clase conocida casi no fallaban. Cuando había que poner en combinaciones nuevas la palabra «salta», que solo habían visto suelta, fallaban casi siempre."
lessons:
  - url: /blog/2025/minds-as-computers/
    why: "Una pequeña máquina lógica en código y la discusión sobre si la mente es una computadora"
sources:
  - "Fodor, J. A. (1975). [The language of thought](https://archive.org/details/languageofthough0000fodo). Harvard University Press."
  - "Fodor, J. A., & Pylyshyn, Z. W. (1988). [Connectionism and cognitive architecture: a critical analysis](https://doi.org/10.1016/0010-0277%2888%2990031-5). Cognition, 28(1–2), 3–71."
  - "Lake, B. M., & Baroni, M. (2018). [Generalization without systematicity: on the compositional skills of sequence-to-sequence recurrent networks](https://proceedings.mlr.press/v80/lake18a.html). ICML."
  - "Lake, B. M., & Baroni, M. (2023). [Human-like systematic generalization through a meta-learning neural network](https://doi.org/10.1038/s41586-023-06668-3). Nature, 623, 115–121."
near: [physical-symbol-system, symbol-grounding, marrs-levels, language-network]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-language-of-thought.png
og_image_alt: "Lenguaje del pensamiento, si pensamos con oraciones"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Dos argumentos a favor

**Un pensamiento se puede invertir.** Si alguien entiende «Juan ama a María», entenderá sin duda «María ama a Juan». Sería raro encontrar a una persona que solo hubiera aprendido la primera. Si un pensamiento está hecho de partes, esto se explica fácilmente, porque las partes son las mismas y solo cambiaron de lugar.

**Los pensamientos no se acaban.** Con pocas palabras y reglas se pueden construir tantas oraciones como se quiera, también las que nadie ha dicho nunca. Del mismo modo podemos pensar algo por primera vez en la vida.

## Razonar por la forma

A Fodor le interesaba además otra cosa. ¿Cómo puede un pensamiento causar otro si el cerebro está hecho de materia, y la materia no entiende significados? La respuesta la sugirió la lógica. Una regla puede mirar solo la forma de las frases y aun así llevar de una verdad a otra.

Comprobémoslo con palabras inventadas. Nadie sabe qué es un *blicket*, y eso no impide sacar una conclusión.

```python
from itertools import product

facts = {("every", "blicket", "dax"), ("is", "Rex", "blicket")}      # made-up words, so the meaning can't help
print("every blicket is a dax, Rex is a blicket")
for a, b in product(facts, facts):
    if a[0] == "every" and b[0] == "is" and b[2] == a[1]:              # the rule looks only at the shape
        print("so", b[1], "is a", a[2])

names, verbs = ["John", "Mary", "Anna"], ["loves", "fears"]
thoughts = [f"{a} {v} {b}" for a, v, b in product(names, verbs, names) if a != b]
print("\nthoughts from 5 words:", len(thoughts), "  for example", thoughts[0] + ", " + thoughts[4])
for depth in range(1, 4):
    thoughts = [f"{name} knows that {t}" for name in names for t in thoughts]
    print(f"with {depth} x 'knows that':", len(thoughts))
print("one of them:", thoughts[100])
```

<pre class="gl-out" markdown="0"><code>every blicket is a dax, Rex is a blicket
so Rex is a dax

thoughts from 5 words: 12   for example John loves Mary, Mary loves John
with 1 x 'knows that': 36
with 2 x 'knows that': 108
with 3 x 'knows that': 324
one of them: John knows that Anna knows that Anna knows that Mary loves John</code></pre>

Al programa se le dice que todo *blicket* es un *dax* y que Rex es un *blicket*. La regla mira solo el lugar de las palabras y obtiene que Rex es un *dax*. La segunda parte muestra cómo se multiplican los pensamientos. Con cinco palabras, tres nombres y los verbos «ama» (*loves*) y «teme» (*fears*), salen 12 (*thoughts from 5 words*). Si delante se añade «alguien sabe que» (*knows that*), tras hacerlo tres veces ya son 324. Uno de ellos (*one of them*) es «Juan sabe que Ana sabe que Ana sabe que María ama a Juan».

## La discusión con las redes neuronales

En 1988 Fodor y Zenon Pylyshyn usaron el primer argumento contra las redes neuronales, programas que aprenden con ejemplos. Una red recuerda qué cosas aparecían juntas en los ejemplos, decían, y nada en ella garantiza que entienda la frase invertida.

Sobre esto se discutió durante treinta años. En 2018 Brenden Lake y Marco Baroni dieron a unas redes órdenes sencillas como «salta dos veces y camina a la izquierda». Con órdenes nuevas de una clase conocida las redes acertaron en el 99,8% de los casos. Después, durante el entrenamiento, la palabra «salta» apareció siempre sola, y en la prueba había que ponerla en frases conocidas. El resultado bajó al 1,2%. Una persona lo haría enseguida.

En 2023 los mismos autores entrenaron una red con muchas tareas pequeñas de este tipo, cada una con sus reglas, y empezó a hacerlo tan bien como las personas. Así que una red puede aprender a unir partes, aunque no nazca con esa habilidad. Las frases mucho más largas todavía no le salían.

## Qué se dice en contra

- **No todo pensamiento se parece a una oración.** Para comparar dos figuras, las personas las giran en la mente como imágenes, y cuanto más hay que girarlas, más tardan.
- **No está claro de dónde salió ese lenguaje.** Fodor creía que la mayoría de los conceptos simples son innatos. Casi nadie acepta que una persona nazca con el concepto de carburador.
- **Nadie lo ha visto en el cerebro.** Hay datos de que el cerebro trata de forma distinta a quien actúa y a quien recibe la acción, pero de ahí a las oraciones de un lenguaje interior hay un largo camino.

Esta idea es cercana a la del [sistema físico de símbolos](/glossary/physical-symbol-system/), según el cual toda inteligencia consiste en manejar símbolos.
