---
layout: term
permalink: /es/glossary/bayes-theorem/
term: bayes-theorem
title: "Teorema de Bayes"
aka: "Bayes’ theorem, regla de Bayes, actualización bayesiana"
seo_title: "Teorema de Bayes, o cómo cambiar de opinión con números"
seo_description: "El teorema de Bayes dice cuánto cambiar de opinión cuando llega un dato nuevo. La búsqueda de un avión perdido en Python, la fórmula paso a paso y la IA."
answer: "El teorema de Bayes dice cómo cambiar de opinión cuando llega un dato nuevo. Se toma lo probable que parecía algo antes, se multiplica por lo bien que explica lo que se acaba de ver y se compara con las otras explicaciones. En 2011 esta regla ayudó a encontrar un avión en el fondo del océano. En ella se basan los filtros de spam, la lectura de pruebas médicas y algunas teorías del cerebro."
lessons:
  - url: /blog/2026/cognitive-science-03-bayesian-brain/
    why: "Cómo podría el cerebro comparar una suposición con lo que ve"
sources:
  - "Stone, L. D., Keller, C. M., Kratzke, T. M., & Strumpfer, J. P. (2014). [Search for the wreckage of Air France Flight AF 447](https://arxiv.org/abs/1405.4720). Statistical Science, 29(1), 69–80."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [prior, conditional-probability, bayesian-brain, maximum-likelihood]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-bayes-theorem.png
og_image_alt: "Teorema de Bayes, o cómo cambiar de opinión con números"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/bayes-theorem.liquid %}

## Un avión en el fondo del océano

El 1 de junio de 2009 un avión de Air France desapareció sobre el Atlántico entre Río de Janeiro y París. Pronto se hallaron restos flotando, pero la parte principal estaba en algún lugar a unos cuatro kilómetros de profundidad. Las búsquedas duraron casi dos años y no dieron nada.

Entonces un grupo de estadísticos dibujó un mapa de probabilidades. Cada cuadrado de mar recibió un número que decía cuán probable era que el avión estuviera allí. Tuvieron en cuenta desde dónde había comunicado su posición por última vez, cómo suelen caer estos aviones y también dónde ya se había buscado en vano. Lo último es muy importante, porque una búsqueda vacía también es un dato. En abril de 2011 se planificó una nueva búsqueda con la ayuda de este mapa, y los restos aparecieron en una semana.

## Lo mismo con cuatro cuadrados

Dividamos el mar en cuatro cuadrados, y supongamos que al principio el más probable nos parece el A. El sonar detecta los restos en 9 de cada 10 casos.

```python
# where does the wreck lie? chances for four squares of the sea before the search
chance = {"A": 0.50, "B": 0.25, "C": 0.15, "D": 0.10}
finds = 0.9                               # the sonar notices a wreck in 9 cases out of 10

for searched in ("A", "B"):
    seen = {s: 1 - finds if s == searched else 1.0 for s in chance}     # how likely is it to find nothing
    total = sum(chance[s] * seen[s] for s in chance)
    chance = {s: chance[s] * seen[s] / total for s in chance}
    print(f"nothing in {searched}  ", "   ".join(f"{s} {c:.0%}" for s, c in chance.items()))
```

<pre class="gl-out" markdown="0"><code>nothing in A   A 9%   B 45%   C 27%   D 18%
nothing in B   A 15%   B 8%   C 46%   D 31%</code></pre>

*Nothing in A* significa que se buscó en A y no se halló nada. Si los restos estuvieran en A, ese resultado sería raro, 1 de cada 10. Si están en otro cuadrado, es seguro. Por eso la probabilidad de A se multiplica por 0,1 y las demás por 1. Después todos los números se dividen entre su suma, para que vuelvan a dar 100%.

A ha caído del 50% al 9%, y B, C y D han crecido, aunque nadie ha buscado allí todavía. Tras una búsqueda vacía en B le toca el turno a C.

## La fórmula

$$P(H \mid E) = \frac{P(E \mid H)\, P(H)}{P(E)}$$

Aquí $$H$$ es la suposición, «los restos están en A», y $$E$$ es el dato nuevo, «en A no se halló nada». $$P(H)$$ es lo probable que era la suposición antes, y se llama [probabilidad a priori](/glossary/prior/). $$P(E \mid H)$$ dice cuán probable es ese dato si la suposición es cierta. $$P(E)$$ es la suma entre la que dividimos.

La fórmula da la vuelta a una [probabilidad condicional](/glossary/conditional-probability/). Es fácil decir con qué frecuencia un sonar pasa por alto unos restos que están allí. El teorema lleva de eso a lo que queremos saber, dónde están los restos.

## Por qué importa el punto de partida

Lo raro sigue siendo poco probable incluso después de un indicio fuerte. Supongamos que una de cada mil personas tiene cierta enfermedad y que la prueba falla en el 5% de los casos. En mil personas habrá unas 50 falsas alarmas y una verdadera. Así que alguien con un resultado positivo está enfermo con una probabilidad de apenas un 2%.

## Dónde se usa

Los filtros de spam de principios de los 2000 comparaban con qué frecuencia aparece una palabra en el spam y en los correos normales. En la ciencia, la estadística bayesiana permite decir cuánta seguridad hay después de un experimento.

Algunos neurocientíficos piensan que la percepción funciona igual. El cerebro tiene expectativas, y los sentidos las corrigen. Esta idea se llama [cerebro bayesiano](/glossary/bayesian-brain/).
