---
layout: term
permalink: /es/glossary/mutual-information/
term: mutual-information
title: "Información mutua"
aka: "Mutual information, MI"
seo_title: "Información mutua, cuánto dice una cosa de otra"
seo_description: "La información mutua dice cuántas preguntas sobre una cosa ahorra conocer otra. Cartas y dados en Python, y relaciones que la correlación no puede ver."
answer: "La información mutua dice cuánto aprendemos de una cosa cuando conocemos otra. Se cuenta en bits, es decir, en preguntas de sí o no que ya no hay que hacer. Si dos cosas no tienen ninguna relación, es cero. Nota una relación de cualquier forma, mientras que la correlación solo ve la línea recta. Con ella se eligen características útiles en los datos, se estudian neuronas y se entrenan redes sin etiquetas."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "Cómo una imagen y su texto aprenden a reconocerse"
sources:
  - "Cover, T. M., & Thomas, J. A. (2006). [Elements of information theory](https://doi.org/10.1002/047174882X) (2nd ed.). Wiley."
  - "van den Oord, A., Li, Y., & Vinyals, O. (2018). [Representation learning with contrastive predictive coding](https://arxiv.org/abs/1807.03748)."
near: [entropy, correlation, contrastive-learning, encoding-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-mutual-information.png
og_image_alt: "Información mutua, cuánto dice una cosa de otra"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/mutual-information.liquid %}

## Una carta y su palo

Alguien ha sacado una carta de una baraja de 52. Para averiguar cuál es con preguntas de sí o no hacen falta 5,7 en promedio. Ahora le dicen que es de corazones. Quedan 13 cartas, y eso necesita 3,7 preguntas. La pista ha ahorrado 2 preguntas, así que la carta y su palo comparten 2 bits de información.

```python
import math
from collections import Counter

def information(pairs):
    n = len(pairs)
    both, left, right = Counter(pairs), Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    return sum(c / n * math.log2(c * n / (left[a] * right[b])) for (a, b), c in both.items())

deck = [(suit + str(rank), suit) for suit in "SHDC" for rank in range(13)]
print("card and its suit    ", information(deck), "bits out of", round(math.log2(52), 2))

square = [(x, x * x) for x in range(-4, 5)]
print("number and its square", round(information(square), 2), "bits")

dice = [(a, b) for a in range(6) for b in range(6)]
print("two dice             ", round(information(dice), 2), "bits")
```

<pre class="gl-out" markdown="0"><code>card and its suit     2.0 bits out of 5.7
number and its square 2.28 bits
two dice              0.0 bits</code></pre>

*Card and its suit* es la carta y su palo, *number and its square*, un número y su cuadrado, y *two dice*, dos dados. La primera línea muestra justamente las cartas. En la tercera hay dos dados. Si usted sabe cómo cayó el primero, no ha aprendido nada del segundo, y la información mutua es cero.

## Una relación que la correlación no ve

La segunda línea toma los números de −4 a 4 y sus cuadrados. En la página sobre la [correlación](/glossary/correlation/) se ve que aquí la correlación es cero, aunque el cuadrado se calcula exactamente a partir del número. La información mutua no se deja engañar y da 2,28 bits. No busca una línea recta. Solo pregunta si una cosa ayuda a acertar la otra.

## La fórmula

$$I(X; Y) = H(X) - H(X \mid Y)$$

Aquí $$X$$ es una cosa, por ejemplo la carta, e $$Y$$ es la otra, por ejemplo su palo. $$H(X)$$ es la [entropía](/glossary/entropy/), la cantidad de preguntas sobre $$X$$ mientras no se sabe nada. $$H(X \mid Y)$$ es la cantidad de preguntas que quedan cuando ya se conoce $$Y$$. La diferencia es lo que nos ha dicho $$Y$$.

En los dos sentidos sale lo mismo. El palo dice de la carta exactamente tanto como la carta del palo. Al conocer la carta se conoce el palo, y para acertar un palo desde cero hacen falta justo 2 preguntas, es decir, otra vez 2 bits.

## Dónde se usa

**Elegir características.** Para predecir si un cliente se irá, se calcula cuánto dice de ello cada columna de la tabla. Las que casi no comparten nada con la respuesta se descartan.

**Las neuronas.** Quien investiga muestra imágenes a un animal y registra la actividad de una neurona. La información mutua entre las imágenes y los impulsos dice cuánto informa esa neurona de lo que ve el animal.

**Aprender sin etiquetas.** En el [aprendizaje contrastivo](/glossary/contrastive-learning/) una red tiene que hallar el texto correcto para una foto entre muchos equivocados. Para ello sus vectores deben conservar lo que la foto y el texto tienen en común. Está demostrado que, cuanto menos se equivoca la red, mayor es la información mutua que hay como mínimo entre los dos vectores.

## Por qué cuesta medirla

Con las cartas todo se puede contar a mano. Con fotos o sonidos habría que saber cuán probable es cada imagen posible, y eso no lo sabe nadie. Además, con pocos datos la estimación sale demasiado alta, porque las coincidencias parecen una relación. Por eso con datos reales se usan aproximaciones y se comparan con el resultado de parejas barajadas, donde ya no queda ninguna relación.
