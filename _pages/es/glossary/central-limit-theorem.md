---
layout: term
permalink: /es/glossary/central-limit-theorem/
term: central-limit-theorem
title: "Teorema del límite central"
aka: "Central limit theorem, TLC"
seo_title: "Teorema del límite central, de dónde sale la campana"
seo_description: "El teorema del límite central dice que las medias de muestras grandes forman una campana, sean como sean los datos. Llamadas en Python y cuándo falla."
answer: "El teorema del límite central dice que la suma o la media de muchas cantidades independientes se distribuye en forma de campana, aunque las propias cantidades se distribuyan de otra manera. Cuantas más hay, más se parece a la campana. Gracias a esto se puede decir cuán exacta es una estimación sin saber casi nada de los datos. También explica por qué la distribución normal aparece tan a menudo."
lessons:
  - url: /blog/2026/transformers-from-scratch-04-evaluation/
    why: "Cómo se estima el error de un resultado en una prueba"
sources:
  - "Fischer, H. (2011). [A history of the central limit theorem](https://doi.org/10.1007/978-0-387-87857-7). Springer."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [normal-distribution, confidence-interval, law-of-large-numbers, paired-bootstrap]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-central-limit-theorem.png
og_image_alt: "Teorema del límite central, de dónde sale la campana"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/central-limit-theorem.liquid %}

## Llamadas telefónicas

Tomemos la duración de las llamadas telefónicas. La mayoría termina en pocos minutos, y unas pocas se alargan más de media hora. Aquí no hay ninguna campana, la curva cae desde el borde izquierdo. La media es de 5 minutos, y la desviación estándar, también de 5.

Ahora elijamos 30 llamadas al azar y anotemos su media. Luego otras 30 y otra media, y así cien mil veces. ¿Qué forma tendrán esas medias?

```python
import numpy as np

rng = np.random.default_rng(0)
# minutes of a phone call: most are short, a few are very long
for calls in (1, 5, 30, 100):
    means = rng.exponential(5, (100_000, calls)).mean(1)
    lean = ((means - means.mean()) ** 3).mean() / means.std() ** 3
    inside = (abs(means - means.mean()) < means.std()).mean()
    print(f"calls {calls:3}   deviation of the mean {means.std():.2f}   lean {lean:.2f}   within one deviation {inside:.0%}")
```

<pre class="gl-out gl-told" markdown="0"><code>calls   1   deviation of the mean 5.01   lean 2.01   within one deviation 86%
calls   5   deviation of the mean 2.24   lean 0.89   within one deviation 70%
calls  30   deviation of the mean 0.91   lean 0.36   within one deviation 69%
calls 100   deviation of the mean 0.50   lean 0.20   within one deviation 68%</code></pre>

*Calls* es la cantidad de llamadas promediadas, *deviation of the mean*, la desviación de la media, y *within one deviation*, la proporción de medias a menos de una desviación. *Lean* («inclinación») dice cuán asimétrica es la forma, y en una campana es cero. Para las llamadas sueltas es 2. Para las medias de 5 llamadas, 0,89; de 30, 0,36; de 100, 0,20. A menos de una desviación, en una campana debe estar el 68%, y con cien llamadas es así.

Es decir, salió una campana de algo que no se parecía en nada a una campana.

## Por qué ocurre

Para que la media de 100 llamadas sea muy grande, casi todas tienen que ser largas a la vez. Es una coincidencia rara. En cambio, una mezcla común de cortas y largas se puede formar de una enorme cantidad de maneras, así que las medias se reúnen en el centro. Es lo mismo que con dos dados, donde el siete es lo más frecuente, solo que aquí los dados son cien.

## La campana se estrecha

La otra columna, la desviación de la media, no es menos útil. Con 100 llamadas es 0,50, diez veces menor que en las llamadas sueltas. En general se divide entre la raíz cuadrada de la cantidad de casos.

$$\text{desviación de la media} = \frac{\sigma}{\sqrt{n}}$$

Aquí $$\sigma$$ es la desviación de un solo caso y $$n$$, cuántos se han tomado. Con esta fórmula se calcula un [intervalo de confianza](/glossary/confidence-interval/). En la prueba de un modelo con 1000 preguntas, en una encuesta o en el ensayo de un medicamento el error se estima así.

## Cuándo no se puede confiar en él

Los manuales suelen decir que bastan 30 casos. Para las llamadas es casi cierto, pero con una asimetría más fuerte ya no lo es. Si uno de cada mil clientes trae la mitad de los ingresos, no habrá campana ni con miles de casos.

Además, las cantidades deben ser independientes. Si todas las llamadas se hicieron el día de una avería, son largas por una misma razón, y su media dice poco de los días normales.

Abraham de Moivre notó el primer caso de este teorema en 1733, cuando estudiaba lanzamientos de monedas. Más tarde lo amplió Pierre-Simon Laplace.
