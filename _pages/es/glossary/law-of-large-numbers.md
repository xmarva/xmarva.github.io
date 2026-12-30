---
layout: term
permalink: /es/glossary/law-of-large-numbers/
term: law-of-large-numbers
title: "Ley de los grandes números"
aka: "Law of large numbers"
seo_title: "Ley de los grandes números, con un millón de monedas"
seo_description: "La ley de los grandes números dice que una media se asienta cuando hay muchos casos. Un millón de lanzamientos en Python y el error de quien apuesta."
answer: "La ley de los grandes números dice que la media de muchas pruebas independientes se acerca cada vez más al valor esperado. Tras diez lanzamientos de una moneda puede haber siete caras, y tras un millón la proporción es casi exactamente la mitad. En esto se apoyan los seguros, las encuestas y el entrenamiento de modelos. La ley no promete que la suerte se compense pronto, y no sabe nada del próximo lanzamiento."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Por qué unos pocos ejemplos al azar pueden representar todos los datos"
sources:
  - "Diaconis, P., & Skyrms, B. (2017). [Ten great ideas about chance](https://press.princeton.edu/books/hardcover/9780691174167/ten-great-ideas-about-chance). Princeton University Press."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [expected-value, central-limit-theorem, monte-carlo, stochastic-gradient-descent]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-law-of-large-numbers.png
og_image_alt: "Ley de los grandes números, con un millón de monedas"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/law-of-large-numbers.liquid %}

## Diez mil lanzamientos en cautiverio

En 1940 el matemático británico John Kerrich visitaba a unos parientes en Dinamarca cuando las tropas alemanas ocuparon el país. Lo internaron en un campo, y allí, con un compañero, lanzó una moneda 10 000 veces. Salió cara 5067 veces, el 50,67%.

Una computadora hace lo mismo en un instante.

```python
import random

random.seed(4)
heads = 0
for toss in range(1, 1_000_001):
    heads += random.random() < 0.5
    if toss in (10, 100, 10_000, 1_000_000):
        print(f"tosses {toss:>9,}   share of heads {heads / toss:.4f}   heads minus tails {2 * heads - toss:6}")
```

<pre class="gl-out" markdown="0"><code>tosses        10   share of heads 0.7000   heads minus tails      4
tosses       100   share of heads 0.5400   heads minus tails      8
tosses    10,000   share of heads 0.5051   heads minus tails    102
tosses 1,000,000   share of heads 0.5002   heads minus tails    486</code></pre>

*Tosses* son los lanzamientos, *share of heads*, la proporción de caras, y *heads minus tails*, cuántas caras hay más que cruces. Tras diez lanzamientos la proporción es del 70%, tras cien, del 54%, y tras un millón, del 50,02%. Cada lanzamiento sigue siendo del todo impredecible, y sin embargo su media se vuelve casi una certeza.

## Lo que la ley no dice

Mire la última columna. La diferencia entre caras y cruces no se reduce. Ha crecido de 4 a 486. La proporción se acerca a la mitad solo porque la diferencia crece mucho más despacio que la cantidad de lanzamientos.

Aquí es donde se equivoca quien apuesta. Después de cinco rojos seguidos en la ruleta parece que ya le toca al negro. Pero la ruleta no tiene memoria. La racha del principio no se corrige después, simplemente se disuelve entre una enorme cantidad de otros giros.

## Con qué rapidez ocurre

El error de la media baja como la raíz cuadrada de la cantidad de pruebas. Para que una estimación sea el doble de exacta hacen falta cuatro veces más pruebas, y para que lo sea diez veces, cien veces más. Por eso las encuestas suelen preguntar a unas mil personas. El error queda en unos 3 puntos porcentuales, y para llegar a 1 punto habría que preguntar a nueve veces más gente.

Jacob Bernoulli dio la primera demostración, para pruebas con dos resultados. Se publicó en 1713, después de su muerte. Para que la ley funcione, las pruebas deben ser independientes y la media debe existir. Si los valores raros son tan enormes que uno solo pesa más que todos los demás, la media puede no asentarse nunca.

## Dónde hace falta en el aprendizaje automático

**Los lotes.** El [gradiente](/glossary/gradient/) de unos cientos de ejemplos al azar se parece al de todos los datos, así que una red puede aprender con pasos rápidos.

**La evaluación de los modelos.** La proporción de aciertos en un examen de 100 preguntas puede desviarse 10 puntos por azar. Con 10 000 preguntas el error es diez veces menor.

**Los cálculos con el azar.** Los métodos de [Montecarlo](/glossary/monte-carlo/) hallan áreas, probabilidades y precios probando casos aleatorios y promediándolos.
