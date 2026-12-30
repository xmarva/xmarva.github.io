---
layout: term
permalink: /es/glossary/probability-distribution/
term: probability-distribution
title: "Distribución de probabilidad"
aka: "Probability distribution, densidad de probabilidad"
seo_title: "Qué es una distribución de probabilidad, con dados"
seo_description: "Una distribución de probabilidad enumera todo lo que puede ocurrir y con qué frecuencia esperarlo. Dos dados en Python, densidades y modelos de lenguaje."
answer: "Una distribución de probabilidad es una lista de todo lo que puede ocurrir, con la probabilidad de cada resultado. Todas juntas suman 1. Para un dado la lista es corta, seis números igual de probables. Para la estatura de una persona es una curva suave. Un modelo de lenguaje da una lista así en cada paso, con una probabilidad para cada token, es decir, cada palabra o trozo de palabra que conoce, y de ella se saca la palabra siguiente."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Cómo saca un modelo la palabra siguiente de una distribución"
sources:
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [conditional-probability, normal-distribution, entropy, softmax]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-probability-distribution.png
og_image_alt: "Qué es una distribución de probabilidad, con dados"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/probability-distribution.liquid %}

## Dos dados

Lancemos dos dados y sumemos los puntos. Puede salir cualquier suma de 2 a 12, pero con frecuencias muy distintas. Para ver por qué, contemos de cuántas maneras se forma cada una.

```python
from collections import Counter
import random

ways = Counter(a + b for a in range(1, 7) for b in range(1, 7))      # two dice, 36 pairs
for total in (2, 4, 7, 12):
    print(f"sum {total:2}   ways {ways[total]}   chance {ways[total] / 36:.3f}")
print("all chances together", sum(ways.values()) / 36)

random.seed(0)
throws = Counter(random.randint(1, 6) + random.randint(1, 6) for _ in range(100_000))
print("share of sevens in 100,000 throws", throws[7] / 100_000)
```

<pre class="gl-out" markdown="0"><code>sum  2   ways 1   chance 0.028
sum  4   ways 3   chance 0.083
sum  7   ways 6   chance 0.167
sum 12   ways 1   chance 0.028
all chances together 1.0
share of sevens in 100,000 throws 0.17036</code></pre>

*Sum* es la suma, *ways*, las maneras de formarla, *chance*, la probabilidad, y *share of sevens*, la proporción de sietes. Para el 2 hace falta un uno en los dos dados, y hay una sola manera. El 7 sale de seis maneras: 1 y 6, 2 y 5, 3 y 4, y las mismas tres al revés. En total hay 36 parejas, así que la probabilidad del siete es 6 de 36, es decir, 0,167.

La última línea es una comprobación. En 100 000 lanzamientos hubo un 17% de sietes, casi lo que prometía la cuenta.

Con toda la lista se puede responder cualquier pregunta sobre estos dados. ¿Con qué frecuencia saldrá más de 9? Se suman las probabilidades de 10, 11 y 12, y da un sexto.

## Cuando hay demasiados resultados para una lista

La estatura de una persona puede ser 171,3 cm, o 171,34, o 171,342. La probabilidad de un valor exacto hasta la última cifra es cero. Por eso en estas cantidades se habla de un tramo, por ejemplo de 170 a 172 cm, y se dibuja una curva llamada densidad. La probabilidad es el área bajo la curva encima de ese tramo. El área bajo toda la curva es 1.

La densidad más conocida tiene forma de campana y se llama [distribución normal](/glossary/normal-distribution/).

## Qué hace con ella un modelo de lenguaje

Después de cada token, un modelo de lenguaje calcula un número para cada entrada de su vocabulario, y [softmax](/glossary/softmax/) convierte esos números en una distribución. «El gato duerme en el» puede darle un 40% a «sofá», un 12% a «suelo» y una probabilidad diminuta a miles de otras palabras.

Luego hay que elegir una. Se puede tomar siempre la más probable, y eso es la [decodificación voraz](/glossary/greedy-decoding/). O se puede lanzar un dado trucado, en el que la cara de cada palabra es tan grande como su probabilidad. Esto se llama muestreo, y por eso la misma pregunta recibe respuestas distintas.

Los generadores de imágenes también trabajan con una distribución, aunque nadie puede escribirla. Aprenden a sacar, de la enorme distribución de todas las imágenes posibles, las que parecen fotos reales.

## Cómo comparar dos distribuciones

La [entropía](/glossary/entropy/) de una distribución dice cuán impredecible es. La [divergencia KL](/glossary/kl-divergence/) dice cuán lejos está una distribución de otra. En esto se basa el entrenamiento de los modelos de lenguaje: la distribución del modelo se acerca cada vez más a la que se encuentra en los textos reales.
