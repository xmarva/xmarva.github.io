---
layout: term
permalink: /es/glossary/correlation/
term: correlation
title: "Correlación"
aka: "Correlation, coeficiente de correlación de Pearson"
seo_title: "Correlación, y por qué las cigüeñas no traen bebés"
seo_description: "La correlación dice cuánto se mueven juntas dos cantidades, de −1 a 1. Cigüeñas y nacimientos de 17 países en Python, una causa oculta y lo que no ve."
answer: "La correlación es un número de −1 a 1 que dice con cuánta coordinación cambian dos cantidades. En 1 los puntos están justo sobre una recta que sube, en −1 sobre una que baja, y en 0 no se ve ninguna recta. Muestra que hay una relación, pero no dice de dónde viene. Una cantidad puede influir en la otra, o una tercera puede mover a las dos."
lessons:
  - url: /blog/2026/cognitive-science-01-fmri-encoding/
    why: "Cómo se juzga con la correlación un modelo del cerebro"
sources:
  - "Matthews, R. (2000). [Storks deliver babies (p = 0.008)](https://doi.org/10.1111/1467-9639.00013). Teaching Statistics, 22(2), 36–38."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [mutual-information, cosine-similarity, linear-regression, encoding-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-correlation.png
og_image_alt: "Correlación, y por qué las cigüeñas no traen bebés"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/correlation.liquid %}

## Cigüeñas y bebés

En 2000 Robert Matthews tomó 17 países europeos y comparó la cantidad de parejas de cigüeñas con la de nacimientos en un año. Repitamos su cálculo.

```python
import numpy as np

# pairs of storks and thousands of births a year in 17 countries (Matthews, 2000)
storks = [100, 300, 1, 5000, 9, 140, 3300, 2500, 4, 5000, 5, 30000, 1500, 5000, 8000, 150, 25000]
births = [83, 87, 118, 117, 59, 774, 901, 106, 188, 124, 551, 610, 120, 367, 439, 82, 1576]
area = [28750, 83860, 30520, 111000, 43100, 544000, 357000, 132000, 41900, 93000, 301280,
        312680, 92390, 237500, 504750, 41290, 779450]
r = lambda a, b: np.corrcoef(a, b)[0, 1]
print(f"storks and births  {r(storks, births):.2f}")
print(f"area and storks    {r(area, storks):.2f}")
print(f"area and births    {r(area, births):.2f}")

x = np.linspace(-1, 1, 201)
print(f"x and x squared    {abs(r(x, x ** 2)):.2f}")
```

<pre class="gl-out" markdown="0"><code>storks and births  0.62
area and storks    0.58
area and births    0.92
x and x squared    0.00</code></pre>

*Storks* son las cigüeñas, *births*, los nacimientos, *area*, la superficie del país, y *x squared*, el cuadrado de un número. La correlación es 0,62. La probabilidad de obtener por puro azar un número tan grande es 0,008, más o menos una de cada 125. Según las reglas habituales es un resultado serio, y se podría escribir que las cigüeñas traen a los bebés.

Las dos líneas siguientes, la superficie con las cigüeñas y la superficie con los nacimientos, muestran qué pasa. En un país grande hay más sitio para las cigüeñas y también más gente. La superficie mueve los dos números, y por ella parece que están relacionados entre sí. A una tercera cantidad oculta como esta se la llama factor de confusión.

## Cómo se calcula

Se toman dos columnas de números. En cada una se resta la media y se divide entre la desviación estándar, para que desaparezcan las unidades. Luego se multiplican los números por parejas y se promedian los productos.

$$r = \frac{1}{n} \sum_{i=1}^{n} \frac{x_i - \bar{x}}{\sigma_x} \cdot \frac{y_i - \bar{y}}{\sigma_y}$$

Aquí $$x_i$$ e $$y_i$$ son los números de las dos columnas, $$n$$ es cuántas parejas hay, $$\bar{x}$$ y $$\bar{y}$$ son las medias, y $$\sigma_x$$ y $$\sigma_y$$, las desviaciones estándar.

Si los dos números están por encima de su media, o los dos por debajo, el producto es positivo. Si suelen ir en sentidos opuestos, es negativo. Si no hay ningún orden, los productos se anulan.

Es lo mismo que la [similitud del coseno](/glossary/cosine-similarity/) de dos columnas a las que se les ha restado la media.

## Lo que no ve

La última línea de la salida es un número y su cuadrado. Uno se calcula exactamente a partir del otro, no puede haber relación más estrecha, y sin embargo la correlación es cero. Para los números positivos el cuadrado crece, para los negativos baja, y las dos mitades se anulan. La correlación solo nota líneas rectas. Por eso conviene dibujar los puntos antes de confiar en el número. Para una dependencia curva está la [información mutua](/glossary/mutual-information/).

También es sensible a un solo punto extraño. Un valor muy grande puede crear una correlación alta donde no la hay.

## Cómo hallar la causa

Lo mejor es un experimento. Quien investiga cambia una cantidad y mira si la otra se mueve, y reparte a las personas en grupos por sorteo. Si no es posible, como con las cigüeñas, la tercera cantidad sospechosa se tiene en cuenta en el cálculo.

En el aprendizaje automático esto importa porque los modelos aprenden de correlaciones. Si en todas las fotos las vacas están sobre hierba, un modelo puede aprender a reconocer la hierba. Se equivocará cuando encuentre una vaca en una playa.
