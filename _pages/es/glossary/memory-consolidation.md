---
layout: term
permalink: /es/glossary/memory-consolidation/
term: memory-consolidation
title: "Consolidación de la memoria"
aka: "Memory consolidation"
seo_title: "Consolidación de la memoria, por qué hay que dormir"
seo_description: "La consolidación vuelve duradero un recuerdo fresco. Cómo repite el cerebro el día mientras dormimos y por qué las redes neuronales olvidan sin repetición."
answer: "La consolidación de la memoria es el proceso por el que un recuerdo fresco y frágil se vuelve duradero. El hipocampo recuerda un suceso de inmediato y luego, sobre todo en el sueño profundo, se lo repite muchas veces a la corteza. La corteza aprende despacio, pero al final puede guardar el recuerdo sin el hipocampo."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "Por qué un cerebro y una red olvidan lo viejo cuando aprenden algo nuevo"
sources:
  - "Wilson, M. A., & McNaughton, B. L. (1994). [Reactivation of hippocampal ensemble memories during sleep](https://doi.org/10.1126/science.8036517). Science, 265(5172), 676–679."
  - "Lee, A. K., & Wilson, M. A. (2002). [Memory of sequential experience in the hippocampus during slow wave sleep](https://doi.org/10.1016/S0896-6273(02)01096-6). Neuron, 36(6), 1183–1194."
  - "McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C. (1995). [Why there are complementary learning systems in the hippocampus and neocortex: insights from the successes and failures of connectionist models of learning and memory](https://doi.org/10.1037/0033-295X.102.3.419). Psychological Review, 102(3), 419–457."
  - "Peigneux, P., Laureys, S., Fuchs, S., et al. (2004). [Are spatial memories strengthened in the human hippocampus during slow wave sleep?](https://doi.org/10.1016/j.neuron.2004.10.007). Neuron, 44(3), 535–545."
  - "Rasch, B., Büchel, C., Gais, S., & Born, J. (2007). [Odor cues during slow-wave sleep prompt declarative memory consolidation](https://doi.org/10.1126/science.1138581). Science, 315(5817), 1426–1429."
  - "Rasch, B., & Born, J. (2013). [About sleep's role in memory](https://doi.org/10.1152/physrev.00032.2012). Physiological Reviews, 93(2), 681–766."
near: [hippocampus, place-cells, rem-sleep, long-term-potentiation]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-memory-consolidation.png
og_image_alt: "Consolidación de la memoria, por qué hay que dormir"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/memory-consolidation.liquid %}

## La rata corre otra vez, dormida

Una rata corre por una pista, y sus [células de lugar](/glossary/place-cells/) responden una tras otra. En 1994 Matthew Wilson y Bruce McNaughton siguieron registrando las mismas células cuando la rata se durmió. Las que habían estado activas juntas en la pista volvieron a estarlo. Más tarde se vio que en el sueño se repiten rutas enteras en el mismo orden, solo que muchas veces más rápido.

En las personas ocurre algo parecido. Si de día alguien aprendió un camino en un videojuego, en el sueño profundo su hipocampo está más activo, y cuanto más activo, mejor encuentra el camino por la mañana.

## Para qué dos memorias

¿Por qué no escribirlo todo directamente en la corteza? En 1995 James McClelland, Bruce McNaughton y Randall O’Reilly respondieron con ayuda de las redes neuronales. Si una red aprende rápido algo nuevo, estropea lo que sabía antes.

Comprobémoslo. Una red pequeña aprende 15 pares, una imagen y su respuesta, y luego otros 15.

```python
import numpy as np

rng = np.random.default_rng(0)

def world(n):
    """Pairs that a small network has to remember: a picture of 40 random numbers and an answer of 5."""
    return rng.normal(size=(n, 40)), rng.normal(size=(n, 5))

def learn(w, x, y, steps=2000):
    for _ in range(steps):
        i = rng.integers(len(x))
        w += 0.01 * np.outer(x[i], y[i] - x[i] @ w)     # one example at a time
    return w

def recall(w, x, y):
    """How well the answers of the network agree with the right ones, 100% is perfect."""
    return np.corrcoef((x @ w).ravel(), y.ravel())[0, 1]

old, new = world(15), world(15)
w = learn(np.zeros((40, 5)), *old)
print(f"old things right after learning:  {recall(w, *old):4.0%} recalled")
plain = learn(w.copy(), *new)
print(f"after new ones, nothing repeated: {recall(plain, *old):4.0%} recalled")
both = [np.concatenate(p) for p in zip(old, new)]
mixed = learn(w.copy(), *both)
print(f"after new ones mixed with old:    {recall(mixed, *old):4.0%} recalled")
```

<pre class="gl-out" markdown="0"><code>old things right after learning:  100% recalled
after new ones, nothing repeated:  29% recalled
after new ones mixed with old:     98% recalled</code></pre>

*Old things right after learning* es lo viejo justo después de aprenderlo; *after new ones, nothing repeated*, después de lo nuevo, sin repetir; *mixed with old*, lo nuevo mezclado con lo viejo; *recalled*, cuánto coinciden las respuestas con las correctas. Tras los pares nuevos queda poco de los viejos. Si los viejos se mezclan con los nuevos, no se pierde casi nada. Parece que el cerebro hace lo mismo. El hipocampo toma un suceso nuevo de inmediato, y luego este pasa a la corteza en porciones pequeñas, mezclado con lo viejo.

## Qué aporta una noche

Por la tarde unas personas aprenden pares de palabras. Las que han dormido recuerdan más que las que pasaron despiertas el mismo tiempo. A las palabras y los sucesos les ayuda sobre todo la primera mitad de la noche, rica en sueño profundo.

Incluso se le puede dar una pista al cerebro. Si durante el estudio había un olor en la habitación y se lo devuelve en el sueño profundo, la gente recuerda mejor. En el [sueño REM](/glossary/rem-sleep/), la fase de los sueños vívidos, o en vigilia el olor no ayuda.

Esto no significa que se pueda aprender un idioma durmiendo con audífonos. El sueño refuerza lo que usted aprendió de día. Casi no añade nada nuevo.

## Lleva años

Las personas con el hipocampo dañado suelen perder los últimos años antes de la lesión, mientras que la infancia permanece. Así que el paso a la corteza dura muchísimo. Todavía se discute si los recuerdos vívidos llegan alguna vez a independizarse del todo del hipocampo.
