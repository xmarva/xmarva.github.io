---
layout: term
permalink: /es/glossary/self-consistency/
term: self-consistency
title: "Autoconsistencia"
aka: "Self-consistency, voto por mayoría"
seo_title: "Autoconsistencia, cómo una votación mejora un modelo"
seo_description: "Con la autoconsistencia un problema se resuelve muchas veces y se toma la respuesta más frecuente. Cuándo ayuda la votación y cuándo perjudica, en Python."
answer: "La autoconsistencia, o self-consistency, es una forma de obtener una respuesta más fiable de un modelo de lenguaje. El mismo problema se resuelve muchas veces, cada vez de una manera algo distinta, y se toma la respuesta que más se repite. Funciona porque la respuesta correcta suele ser una sola, mientras que los errores salen distintos y rara vez coinciden. El modelo no cambia, solo se gasta más cálculo en la pregunta."
draw:
  label: "Con qué frecuencia la votación da la respuesta correcta si un intento acierta en el 40% de los casos y los errores son distintos. 1 intento 39%, 5 intentos 58%, 20 intentos 89%, 40 intentos 98%."
  rows:
    - { name: "1 intento", width: 39, text: "39%", rest: true }
    - { name: "5 intentos", width: 58, text: "58%" }
    - { name: "20 intentos", width: 89, text: "89%" }
    - { name: "40 intentos", width: 98, text: "98%" }
  note: "Con qué frecuencia una votación da la respuesta correcta cuando un solo intento acierta en el 40% de los casos y los errores se reparten entre cinco respuestas distintas. Es una simulación, con 5000 votaciones para cada número de intentos."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Un rompecabezas en el que votar entre 100 intentos dio solo un 9%, y qué ayudó más"
sources:
  - "Wang, X., Wei, J., Schuurmans, D., et al. (2022). [Self-consistency improves chain of thought reasoning in language models](https://arxiv.org/abs/2203.11171). ICLR 2023."
near: [test-time-compute, chain-of-thought, softmax, reward-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-self-consistency.png
og_image_alt: "Autoconsistencia, cómo una votación mejora un modelo"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## De dónde salen soluciones distintas

Un modelo de lenguaje elige cada palabra siguiente al azar, y las más probables salen más a menudo. Cuánto interviene el azar lo fija la [temperatura](/glossary/softmax/). Con cero el modelo toma siempre la palabra más probable, y todos los intentos salen iguales. Para una votación la temperatura se pone por encima de cero, y entonces las soluciones difieren.

Supongamos que un problema se resolvió cinco veces y las respuestas fueron 54, 54, 48, 54, 114. La votación da 54. Los razonamientos pueden ser distintos, solo se cuentan las respuestas finales.

## Cuándo ayuda la votación y cuándo perjudica

Veamos con una simulación qué aporta el número de intentos. No hace falta un modelo de lenguaje. Un intento da la respuesta correcta, 42, en el 40% de los casos.

En la primera variante los errores son distintos, y cada una de las cinco respuestas falsas sale en el 12% de los casos. En la segunda hay un error frecuente, la respuesta 24, que sale en el 50% de los casos, más que la correcta.

```python
import random
from collections import Counter

random.seed(0)

def solve(chances):  # one attempt, 42 is the right answer
    return random.choices(list(chances), weights=chances.values())[0]

def vote(chances, attempts):
    answers = Counter(solve(chances) for _ in range(attempts))
    return answers.most_common(1)[0][0]

scattered = {42: 40, 41: 12, 43: 12, 24: 12, 84: 12, 36: 12}   # different mistakes
trap = {42: 40, 24: 50, 41: 5, 43: 5}                          # one common mistake

print("forty attempts", Counter(solve(scattered) for _ in range(40)).most_common())
print("attempts               1    5   20   40")
for name, chances in (("scattered mistakes", scattered), ("a common mistake", trap)):
    shares = [sum(vote(chances, n) == 42 for _ in range(5000)) / 5000 for n in (1, 5, 20, 40)]
    print(f"{name:19}", " ".join(f"{share:4.0%}" for share in shares))
```

<pre class="gl-out" markdown="0"><code>forty attempts [(42, 9), (41, 8), (36, 7), (84, 6), (24, 6), (43, 4)]
attempts               1    5   20   40
scattered mistakes   39%  58%  89%  98%
a common mistake     40%  40%  32%  25%</code></pre>

En la primera línea están las respuestas de cuarenta intentos (*forty attempts*), y *(42, 9)* significa que 42 salió nueve veces. La respuesta 42 ganó, aunque solo la dieron nueve intentos de cuarenta. De media serían dieciséis, esta vez el azar estuvo en contra, y bastaron nueve.

En las líneas de abajo está la proporción de votaciones correctas con 1, 5, 20 y 40 intentos (*attempts*). Si los errores son distintos (*scattered mistakes*), cuarenta intentos convierten el 39% en el 98%. Con un intento salió un 39%, un poco menos del 40, porque cada intento depende del azar. La respuesta correcta no necesita más de la mitad de los votos, basta con que sea la más frecuente.

Si hay un error frecuente (*a common mistake*), la votación perjudica. Con un intento la respuesta es correcta en el 40% de los casos, y con cuarenta, en el 25%. Una votación refuerza aquello a lo que el modelo tiende, y si tiende a un error, refuerza el error.

## Qué aporta en modelos reales

Propusieron el método en 2022 Xuezhi Wang y sus colegas de Google. PaLM, un modelo de lenguaje con 540 000 millones de pesos, resolvía el 56,5% de los problemas de un conjunto escolar cuando escribía una solución paso a paso. Con una votación de cuarenta soluciones fue el 74,4%.

A esa solución paso a paso se la llama [cadena de pensamiento](/glossary/chain-of-thought/), y la votación suele usarse junto con ella.

## Cuánto cuesta

Cuarenta intentos cuestan cuarenta veces más que uno. Se pueden ejecutar a la vez, así que la espera casi no crece.

La ganancia disminuye con el número de intentos. En nuestra simulación los cuatro primeros intentos adicionales sumaron 19 puntos porcentuales, y los veinte últimos, solo 9.

La votación necesita respuestas que se puedan comparar, como un número, una palabra o una opción de una lista. Para una carta o un cuento no sirve, porque no hay dos iguales. Si la respuesta se puede comprobar, por ejemplo ejecutando un programa, la comprobación es mejor que la votación. Ambas se comparan en la página sobre el [cómputo en inferencia](/glossary/test-time-compute/).
