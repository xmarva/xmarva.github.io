---
layout: term
permalink: /es/glossary/bleu/
term: bleu
title: "BLEU"
aka: "BLEU score, métrica BLEU"
seo_title: "BLEU, cómo se puntúa una traducción contando palabras"
seo_description: "BLEU compara una traducción automática con una humana por las cadenas de palabras que comparten. Cómo se calcula, qué significan los puntos y qué no ve."
answer: "BLEU es una puntuación de la traducción automática de 0 a 100. Un programa compara la traducción con la que hizo una persona y cuenta cuántas palabras y cadenas de dos, tres y cuatro palabras seguidas tienen en común. Cuantas más hay, más alta es la nota. BLEU se calcula rápido y da siempre el mismo resultado, por eso desde 2002 se comparan con ella los sistemas de traducción. No entiende el significado, así que una buena traducción con otras palabras recibe pocos puntos."
draw:
  label: "BLEU de tres traducciones de una frase. Las mismas palabras 100, lunes en lugar de viernes 81, otras palabras con el mismo sentido 0."
  rows:
    - { name: "iguales", width: 100, text: "100" }
    - { name: "otro día", width: 81, text: "81" }
    - { name: "sinónimos", width: 0, text: "0", rest: true }
  note: "La nota de tres traducciones de una frase sobre un médico. En la segunda el día de la semana está mal, y recibe 81 puntos. En la tercera el sentido es correcto, pero algunas palabras son otras, y recibe 0."
lessons:
  - url: /blog/2026/transformers-from-scratch-04-evaluation/
    why: "BLEU escrita desde cero y comparada con el programa estándar"
sources:
  - "Papineni, K., Roukos, S., Ward, T., & Zhu, W.-J. (2002). [BLEU: a method for automatic evaluation of machine translation](https://aclanthology.org/P02-1040/). ACL."
  - "Kocmi, T., Federmann, C., Grundkiewicz, R., et al. (2021). [To ship or not to ship: an extensive evaluation of automatic metrics for machine translation](https://aclanthology.org/2021.wmt-1.57/). WMT."
near: [chrf, comet, paired-bootstrap, perplexity]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-bleu.png
og_image_alt: "BLEU, cómo se puntúa una traducción contando palabras"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo se calcula BLEU

Hay dos textos, la traducción que revisamos y una referencia, es decir, una traducción hecha por una persona.

1. Se toman las palabras de la traducción una por una y se cuenta qué proporción está en la referencia. Una palabra repetida no cuenta más veces de las que aparece en la referencia.
2. Se hace lo mismo con cadenas de dos palabras que van juntas, después de tres y de cuatro.
3. Las cuatro proporciones se unen en un número.
4. Si la traducción es más corta que la referencia, se baja la nota. De otro modo convendría traducir solo las palabras fáciles.

$$\text{BLEU} = 100 \cdot B \cdot \sqrt[4]{p_1\, p_2\, p_3\, p_4}$$

Aquí $$p_1$$ es la proporción de palabras que coinciden, $$p_2$$, la de parejas, y así hasta cuatro. Las cuatro proporciones se multiplican, y la raíz cuarta devuelve el producto a la escala de una sola proporción. $$B$$ es la penalización por una traducción corta, y vale 1 cuando la longitud basta. Basta con que una de las proporciones sea cero para que esta fórmula dé cero en toda la nota. Con una sola oración, los programas ya hechos cambian el cero por un número pequeño, y por eso su nota es más alta. La tercera traducción del ejemplo de abajo recibiría unos 25.

## Cuatro traducciones de una frase

La referencia del ejemplo es *the doctor asked the patient to come back on friday morning*, «el médico pidió al paciente que volviera el viernes por la mañana».

```python
import math
from collections import Counter

def runs(words, n):                                       # all runs of n words
    return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))

def bleu(translation, reference):
    t, r = translation.lower().split(), reference.lower().split()
    shares = []
    for n in (1, 2, 3, 4):
        mine, theirs = runs(t, n), runs(r, n)
        shares.append(sum((mine & theirs).values()) / max(1, sum(mine.values())))
    short = min(1, math.exp(1 - len(r) / len(t)))         # a penalty if the translation is too short
    score = short * math.prod(shares) ** 0.25
    return 100 * score, " ".join(f"{s:4.0%}" for s in shares)

reference = "the doctor asked the patient to come back on friday morning"
for text in ("the doctor asked the patient to come back on friday morning",
             "the doctor asked the patient to come back on monday morning",
             "the physician told the patient to return on friday morning",
             "on friday morning the doctor asked the patient to come back"):
    score, shares = bleu(text, reference)
    print(f"BLEU {score:5.1f}   runs of 1–4: {shares}   {text}")
```

<pre class="gl-out gl-told" markdown="0"><code>BLEU 100.0   runs of 1–4: 100% 100% 100% 100%   the doctor asked the patient to come back on friday morning
BLEU  80.7   runs of 1–4:  91%  80%  78%  75%   the doctor asked the patient to come back on monday morning
BLEU   0.0   runs of 1–4:  70%  44%  25%   0%   the physician told the patient to return on friday morning
BLEU  81.3   runs of 1–4: 100%  90%  78%  62%   on friday morning the doctor asked the patient to come back</code></pre>

Los cuatro porcentajes de cada línea son las proporciones para cadenas de una, dos, tres y cuatro palabras (*runs of 1–4*).

El primer texto es igual a la referencia y recibe 100 puntos. En el segundo el viernes se convirtió en lunes (*monday*). El paciente irá el día equivocado, pero solo cambia una palabra de once, y por eso recibe 80,7 puntos.

En el tercero el sentido es casi el mismo, pero cambian tres expresiones. En lugar de *doctor* dice *physician*, que también es «médico», en lugar de *asked* («pidió») dice *told* («dijo»), y en lugar de *come back* dice *return*, «regresar». Por eso ninguna de sus cadenas de cuatro palabras está en la referencia. La última proporción es cero, y la nota también. El cuarto dice lo mismo y solo cambia el orden de las palabras («el viernes por la mañana el médico pidió…»), pero la nota es casi igual que la del error con el día, 81,3.

## Cómo leer los puntos de BLEU

BLEU se pensó para un conjunto entero de oraciones, cientos o miles a la vez. Primero se suman las coincidencias de todas, y después se calcula la nota. Con una sola oración dice poco, como mostró el ejemplo.

Dos sistemas solo se pueden comparar con los mismos textos, las mismas referencias y la misma manera de dividir el texto en palabras. Para eso existe un programa estándar, sacreBLEU. Un 35 en un artículo científico y un 35 en otro pueden significar calidades distintas.

Tampoco hay que esperar 100 puntos de una traducción perfecta. Ni siquiera un segundo traductor humano suele obtenerlos, porque una misma idea se puede decir de varias maneras.

## Qué métrica usar en cada caso

En 2021 Tom Kocmi y sus colegas compararon las métricas con las notas de personas en miles de pares de sistemas de traducción. BLEU fue la que peor coincidió con las personas, y los autores aconsejan dejar de usarla.

| Qué necesita | Qué usar |
|---|---|
| comparar sistemas por el sentido | [COMET](/glossary/comet/), una red neuronal que compara significados |
| evaluar una lengua con muchas terminaciones | [chrF](/glossary/chrf/), que cuenta letras |
| comparar con resultados de artículos científicos antiguos | BLEU calculada con sacreBLEU |
