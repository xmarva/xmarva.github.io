---
layout: term
permalink: /es/glossary/monte-carlo/
term: monte-carlo
title: "Método de Montecarlo"
aka: "Monte Carlo method, simulación de Montecarlo"
seo_title: "Método de Montecarlo, respuestas con pruebas al azar"
seo_description: "El método de Montecarlo cambia un cálculo difícil por muchas pruebas al azar. Dos ases vecinos en Python, lo rápido que baja el error y su uso en la IA."
answer: "El método de Montecarlo halla una respuesta probando muchas veces casos al azar y contando qué ocurre. Sirve cuando el cálculo exacto es demasiado difícil o imposible. Para conocer el área de un lago se pueden lanzar puntos al azar sobre un mapa y ver qué proporción cae en el agua. Así se estiman los riesgos del clima, los precios de las opciones en la bolsa y la fiabilidad de los puentes. En él se apoyaron también los programas que vencieron a los campeones de go."
lessons:
  - url: /blog/2026/ai-crypto-trading/
    why: "Cómo se compara una estrategia de inversión con el azar"
sources:
  - "Metropolis, N., & Ulam, S. (1949). [The Monte Carlo method](https://doi.org/10.1080/01621459.1949.10483310). Journal of the American Statistical Association, 44(247), 335–341."
  - "Eckhardt, R. (1987). [Stan Ulam, John von Neumann, and the Monte Carlo method](https://permalink.lanl.gov/object/tr?what=info:lanl-repo/lareport/LA-UR-88-9068). Los Alamos Science, 15, 131–137."
  - "Silver, D., Huang, A., Maddison, C. J., et al. (2016). [Mastering the game of Go with deep neural networks and tree search](https://doi.org/10.1038/nature16961). Nature, 529, 484–489."
near: [law-of-large-numbers, markov-chain, dropout, curse-of-dimensionality]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-monte-carlo.png
og_image_alt: "Método de Montecarlo, respuestas con pruebas al azar"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/monte-carlo.liquid %}

## Un solitario

En 1946 el matemático Stanislaw Ulam se recuperaba de una enfermedad y hacía solitarios. Se preguntó con qué frecuencia salen. Intentó calcularlo con fórmulas y se rindió. Entonces pensó que sería más sencillo repartir las cartas cien veces y contar los éxitos.

Las computadoras acababan de aparecer, y Ulam le contó la idea a John von Neumann. Junto con Nicholas Metropolis la usaron para calcular cómo se mueven los neutrones por la materia. El trabajo era secreto y necesitaba un nombre en clave. Lo llamaron Monte Carlo, por el casino donde le gustaba jugar al tío de Ulam.

## Dos ases juntos

Tomemos una pregunta parecida. Se ha barajado un mazo de 52 cartas. ¿Cuán probable es que en algún lugar haya dos ases juntos?

```python
import random

random.seed(0)

def neighbours():
    """Shuffle a deck and look whether two aces lie side by side."""
    deck = [1] * 4 + [0] * 48
    random.shuffle(deck)
    return any(a and b for a, b in zip(deck, deck[1:]))

hits = 0
for trial in range(1, 1_000_001):
    hits += neighbours()
    if trial in (100, 10_000, 1_000_000):
        print(f"decks {trial:>9,}   two aces together in {hits / trial:.2%}")

from math import comb
print(f"exact answer                             {1 - comb(49, 4) / comb(52, 4):.2%}")
```

<pre class="gl-out" markdown="0"><code>decks       100   two aces together in 22.00%
decks    10,000   two aces together in 21.50%
decks 1,000,000   two aces together in 21.73%
exact answer                             21.74%</code></pre>

*Decks* es la cantidad de mazos barajados, *two aces together*, la proporción de mazos con dos ases juntos, y *exact answer*, la respuesta exacta. Cien mazos dan 22%, diez mil, 21,5%, y un millón, 21,73%. La respuesta exacta es 21,74% y está en la última línea. Aquí existe una fórmula, pero todavía hay que encontrarla. A las pruebas al azar les bastaron unas pocas líneas de código.

## Cómo baja el error

Lo gobierna la [ley de los grandes números](/glossary/law-of-large-numbers/). El error baja como la raíz cuadrada de la cantidad de pruebas, así que cada cifra correcta más cuesta cien veces más pruebas.

Parece lento, pero hay una gran ventaja. La velocidad no depende de cuántas cantidades tenga el problema. Para calcular un volumen con una cuadrícula en 100 dimensiones harían falta más puntos que átomos hay en el universo, como muestra la página sobre la [maldición de la dimensionalidad](/glossary/curse-of-dimensionality/). Los puntos al azar funcionan allí igual de bien que en el mapa de un lago.

## Dónde se usa en la IA

**Los juegos.** AlphaGo venció a Lee Sedol en 2016 con la ayuda de una búsqueda. El programa juega muchas continuaciones de la partida hasta el final, elige las jugadas en parte al azar y mira más a menudo las prometedoras.

**Comprobar una estrategia.** Si un robot de inversión ganó un 10%, se dejan operar al azar mil robots con los mismos precios. Si cien de ellos lo hicieron mejor, no hay de qué presumir.

**La duda de una red.** Se deja encendido el [dropout](/glossary/dropout/), que apaga partes de la red al azar, y se hace la misma pregunta muchas veces. Si las respuestas se dispersan, la red no está segura.

**Aprender con azar dentro.** Cuando el gradiente exacto no se puede calcular, como en los [modelos de difusión](/glossary/diffusion-model/), se toman unos pocos casos al azar y se promedian.

## Con qué hay que tener cuidado

El resultado no es mejor que la idea del mundo de la que salen los casos al azar. Si es errónea, un millón de pruebas dará una respuesta equivocada muy exacta. También son peligrosos los sucesos raros. En mil años al azar puede no haber ninguna gran inundación, y parecerá que no existen.
