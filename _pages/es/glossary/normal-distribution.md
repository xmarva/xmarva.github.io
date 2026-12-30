---
layout: term
permalink: /es/glossary/normal-distribution/
term: normal-distribution
title: "Distribución normal"
aka: "Normal distribution, distribución gaussiana, campana de Gauss"
seo_title: "Distribución normal, la campana de Gauss y sus límites"
seo_description: "La distribución normal es una campana que fijan la media y la desviación. Un millón de estaturas en Python, la regla 68–95–99,7 y dónde deja de servir."
answer: "La distribución normal es una curva en forma de campana. La mayoría de los valores se reúne cerca del centro, y cuanto más lejos, más raros son. Para dibujarla bastan dos números, la media y la desviación estándar. Aparece donde se suman muchas causas pequeñas e independientes, por ejemplo en la estatura de las personas o en los errores de medición. De ella salen los pesos iniciales de los modelos, y con su ruido empiezan los generadores de imágenes."
lessons:
  - url: /blog/2026/cognitive-science-03-bayesian-brain/
    why: "Cómo el cerebro puede unir dos señales inciertas"
sources:
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
  - "Ho, J., Jain, A., & Abbeel, P. (2020). [Denoising diffusion probabilistic models](https://arxiv.org/abs/2006.11239). NeurIPS."
near: [central-limit-theorem, variance, diffusion-model, mean-squared-error]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-normal-distribution.png
og_image_alt: "Distribución normal, la campana de Gauss y sus límites"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/normal-distribution.liquid %}

## Un millón de personas por estatura

Imaginemos un millón de personas con una estatura media de 171 centímetros y una desviación estándar de 7. La desviación dice, a grandes rasgos, cuánto se aleja de la media una persona típica. Contemos cuántas están cerca del centro.

```python
import numpy as np

rng = np.random.default_rng(0)
heights = rng.normal(171, 7, 1_000_000)            # a million people, mean 171 cm, deviation 7
away = np.abs(heights - 171) / 7
for k in (1, 2, 3):
    print(f"within {k} deviations, from {171 - 7 * k} to {171 + 7 * k}   {(away < k).mean():.1%}")

for k in (4, 5, 6):
    from math import erfc, sqrt
    print(f"further than {k}: one person in {1 / erfc(k / sqrt(2)):,.0f}")
```

<pre class="gl-out" markdown="0"><code>within 1 deviations, from 164 to 178   68.2%
within 2 deviations, from 157 to 185   95.4%
within 3 deviations, from 150 to 192   99.7%
further than 4: one person in 15,787
further than 5: one person in 1,744,278
further than 6: one person in 506,797,346</code></pre>

*Within* significa «a menos de», *deviations*, desviaciones, *further than*, «más allá de», y *one person in*, «una persona de cada». A menos de una desviación, de 164 a 178 centímetros, está el 68% de la gente. A menos de dos, el 95%, y a menos de tres, el 99,7%. Estas tres proporciones son iguales en cualquier distribución normal, sean estaturas, el ruido de una foto o los errores de una balanza. Vale la pena recordarlas. Si alguien dice «la media es 50 y la desviación, 5», usted sabe enseguida que los valores mayores de 65 son muy raros.

La curva se describe con esta fórmula.

$$p(x) = \frac{1}{\sigma \sqrt{2\pi}}\; e^{-\frac{(x - \mu)^2}{2 \sigma^2}}$$

Aquí $$x$$ es un valor, por ejemplo una estatura, $$p(x)$$ es la altura de la curva sobre él, $$\mu$$ (mu) es la media y $$\sigma$$ (sigma) es la desviación estándar. Lo importante es el cuadrado de la distancia en el exponente. Por él, la curva cae cada vez más rápido hacia los bordes.

## Por qué aparece tan a menudo

La estatura de una persona depende de miles de genes, de la comida, del sueño y de las enfermedades. Cada causa añade o quita un poco. Cuando se suman muchas pequeñeces independientes sale una campana, sean como sean esas pequeñeces. Es el [teorema del límite central](/glossary/central-limit-theorem/).

Francis Galton construyó una máquina para mostrarlo. Unas bolitas caen entre filas de clavos y en cada clavo rebotan al azar a la izquierda o a la derecha. Abajo siempre se amontonan en forma de campana.

## Dónde deja de servir

Las últimas líneas de la salida muestran lo rápido que caen los bordes. Más allá de cuatro desviaciones hay una persona de cada 16 000, y más allá de seis, una de cada 500 millones. Ahora tomemos a Sultan Kösen, que mide 251 centímetros. Son más de 11 desviaciones desde la media, y según la fórmula una persona así nunca debería haber existido. Su estatura tiene una causa propia, un tumor que afectó a la hipófisis, y la suma de pequeñeces no tiene nada que ver con ella.

Los ingresos, los tamaños de las ciudades y las caídas de la bolsa tampoco siguen esta campana. Allí los valores enormes son mucho más frecuentes de lo que ella promete. Quienes calcularon riesgos con la campana han perdido más de una vez muchísimo dinero.

## Dónde se usa en el aprendizaje automático

**Los pesos iniciales** suelen tomarse de una distribución normal estrecha.

**Los [modelos de difusión](/glossary/diffusion-model/)** empiezan con puro ruido normal y lo convierten paso a paso en una imagen.

**La [normalización](/glossary/layernorm/)** lleva los números de una capa a una media de 0 y una desviación de 1, como en la distribución normal más simple, aunque la forma puede ser otra.

**El [error cuadrático medio](/glossary/mean-squared-error/)** es la elección correcta justamente cuando los errores son normales.
