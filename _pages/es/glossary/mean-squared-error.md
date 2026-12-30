---
layout: term
permalink: /es/glossary/mean-squared-error/
term: mean-squared-error
title: "Error cuadrático medio"
aka: "MSE, mean squared error, mínimos cuadrados"
seo_title: "Error cuadrático medio y el peso de un valor atípico"
seo_description: "El error cuadrático medio eleva cada fallo al cuadrado y toma la media. Cinco apartamentos y un penthouse en Python muestran sus ventajas y su punto débil."
answer: "El error cuadrático medio es la media de los cuadrados de todos los fallos. Un fallo de 1 suma 1, y un fallo de 10 suma 100. Por eso se ocupa sobre todo de los errores grandes y a cambio acepta muchos pequeños. Es fácil de calcular y de derivar. Su punto débil es que un solo valor extraño en los datos puede arrastrar hacia sí toda la respuesta."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Dónde se usan los errores al cuadrado al entrenar un modelo"
sources:
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
  - "Stigler, S. M. (1981). [Gauss and the invention of least squares](https://doi.org/10.1214/aos/1176345451). The Annals of Statistics, 9(3), 465–474."
near: [loss-function, linear-regression, normal-distribution, variance]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-mean-squared-error.png
og_image_alt: "Error cuadrático medio y el peso de un valor atípico"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/mean-squared-error.liquid %}

## Un solo número para el alquiler

En un edificio hay cinco apartamentos. Cuatro se alquilan por entre 700 y 850 al mes, y el quinto es un penthouse de 4000. Le piden un número que esté lo más cerca posible de los cinco alquileres. ¿Cuál diría?

```python
import numpy as np

rents = np.array([700, 750, 800, 850, 4000])     # five flats, one of them a penthouse

guesses = np.arange(600, 4001)
squares = [((rents - guess) ** 2).mean() for guess in guesses]
absolute = [np.abs(rents - guess).mean() for guess in guesses]
print("one number with the smallest squared error ", guesses[np.argmin(squares)], "  mean  ", rents.mean())
print("one number with the smallest absolute error", guesses[np.argmin(absolute)], "  median", np.median(rents))

miss = rents - rents.mean()
print("share of the penthouse in the squared error", round((miss ** 2)[-1] / (miss ** 2).sum(), 2))
```

<pre class="gl-out" markdown="0"><code>one number with the smallest squared error  1420   mean   1420.0
one number with the smallest absolute error 800   median 800.0
share of the penthouse in the squared error 0.8</code></pre>

*Rents* son los alquileres, *one number with the smallest squared error*, el número con el menor error cuadrático, y *absolute error*, el error sin cuadrados, la simple distancia.

Depende de cómo se mida la cercanía. Si contamos cuadrados, el mejor número es 1420, y es la media. Si contamos las distancias, el mejor número es 800, y es la mediana, el que queda en el centro de los cinco.

La última línea muestra por qué las respuestas están tan lejos. El penthouse por sí solo aporta el 80% de todo el error cuadrático. Para reducir esa parte, la respuesta se mueve hacia él y abandona los cuatro apartamentos comunes.

$$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

Aquí $$y_i$$ es el valor real, $$\hat{y}_i$$ es la predicción y $$n$$ es la cantidad de ejemplos.

## Por qué cuadrados

Primero, desaparece el signo. Un fallo de 5 hacia cualquier lado da 25, y los fallos no pueden anularse entre sí.

Segundo, la curva es suave. La [derivada](/glossary/derivative/) de un cuadrado es el doble del fallo, así que lejos de la meta el empujón es fuerte y cerca es leve. En la distancia simple el empujón es igual en todas partes, y en cero salta de un lado al otro.

Tercero, hay una razón que viene de la probabilidad. Si los errores de los datos siguen la [distribución normal](/glossary/normal-distribution/), la respuesta con el menor error cuadrático es también la más verosímil.

El método tiene más de doscientos años. Adrien-Marie Legendre lo publicó en 1805 para calcular las órbitas de los cometas, y Carl Friedrich Gauss escribió que lo usaba desde 1795. Discutieron sobre quién había sido el primero.

## Cuándo elegir otra cosa

Si en los datos puede haber valores extraños, como un sensor averiado o un precio con un cero de más, se toma la distancia sin cuadrado o la pérdida de Huber. Esta cuenta cuadrados en los fallos pequeños y la distancia simple en los grandes.

Los cuadrados también hacen que las imágenes salgan borrosas. Si un modelo no puede decidirse entre dos posiciones de un borde, el menor error cuadrático lo da algo intermedio, y eso se ve borroso. Los [modelos de difusión](/glossary/diffusion-model/) también se entrenan con el error cuadrático, pero predicen el ruido que se mezcló con la imagen y lo quitan en muchos pasos pequeños.
