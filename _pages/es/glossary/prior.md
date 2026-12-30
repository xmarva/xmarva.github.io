---
layout: term
permalink: /es/glossary/prior/
term: prior
title: "Expectativa previa"
aka: "Prior, probabilidad a priori, tasa base"
seo_title: "Expectativa previa, lo que creía antes de mirar"
seo_description: "La expectativa previa es lo que usted creía antes de los nuevos datos. Por qué el mismo ruido en un parque y en un bosque significa cosas distintas. Con código."
answer: "La expectativa previa, o probabilidad a priori, es lo probable que usted consideraba algo antes de recibir datos nuevos. Los datos nuevos cambian esa expectativa, pero no la borran. Por eso una misma señal puede llevar a conclusiones distintas. Un ruido entre los arbustos de un parque es casi con seguridad el viento, y en un bosque donde viven osos conviene tener cuidado. La palabra se usa en estadística, en medicina y en el estudio de la percepción, y la regla de Bayes dice cuánto cambiar de opinión."
draw:
  label: "Probabilidad de que haya un oso tras un ruido entre los arbustos. En un parque 0,02 por ciento, en un bosque 14, junto a la guarida de un oso 94."
  rows:
    - { name: "parque", width: 0.5, text: "0,02%", rest: true }
    - { name: "bosque", width: 14, text: "14%" }
    - { name: "junto a la guarida", width: 94, text: "94%" }
  note: "Qué probable es que haya un oso entre los arbustos tras un mismo ruido en tres lugares distintos. Los datos de partida son inventados, y el resultado se calculó con la regla de Bayes."
lessons:
  - url: /blog/2026/cognitive-science-03-bayesian-brain/
    why: "Experimentos en los que lo esperado cambia lo que las personas ven"
sources:
  - "Knill, D. C., & Pouget, A. (2004). [The Bayesian brain: the role of uncertainty in neural coding and computation](https://doi.org/10.1016/j.tins.2004.10.007). Trends in Neurosciences, 27(12), 712–719."
near: [bayesian-brain, predictive-coding, calibration, surprisal]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-prior.png
og_image_alt: "Expectativa previa, lo que creía antes de mirar"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Un mismo ruido en tres lugares

Supongamos que un oso, si lo hay, hace ruido en el 80% de los casos, y que, si no hay oso, el viento mueve los arbustos en el 5%. Así que el ruido es 16 veces más probable con un oso que sin él. ¿Qué pensar al oírlo?

Depende de lo frecuentes que sean allí los osos. En la fórmula, P significa «probabilidad», y la barra vertical se lee «si se sabe que hay».

$$P(\text{oso} \mid \text{ruido}) = \frac{P(\text{ruido} \mid \text{oso}) \cdot P(\text{oso})}{P(\text{ruido})}$$

$$P(\text{oso})$$ es la expectativa previa, lo probable que era un oso antes del sonido. $$P(\text{ruido} \mid \text{oso})$$ es con qué frecuencia hace ruido un oso, y $$P(\text{ruido})$$, con qué frecuencia se oye el ruido, venga del oso o del viento. A la izquierda está lo que queremos saber, lo probable que es un oso ahora que los arbustos han sonado.

```python
rustle_if_bear, rustle_if_wind = 0.80, 0.05             # how often the bushes rustle in each case

print("place          before    after")
for place, bears in (("city park", 1 / 100_000), ("forest", 1 / 100), ("next to a den", 1 / 2)):
    bear = bears * rustle_if_bear                       # there is a bear and it rustles
    wind = (1 - bears) * rustle_if_wind                 # there is no bear, but the bushes rustle anyway
    print(f"{place:13} {bears:7.3%}  {bear / (bear + wind):7.2%}")

belief = 1 / 100                                        # in the forest the bushes rustle again and again
for sound in range(1, 4):
    belief = belief * rustle_if_bear / (belief * rustle_if_bear + (1 - belief) * rustle_if_wind)
    print(f"forest, after sound {sound}: {belief:.0%}")
```

<pre class="gl-out" markdown="0"><code>place          before    after
city park      0.001%    0.02%
forest         1.000%   13.91%
next to a den 50.000%   94.12%
forest, after sound 1: 14%
forest, after sound 2: 72%
forest, after sound 3: 98%</code></pre>

En las columnas está la probabilidad de un oso antes del sonido (*before*) y después (*after*). En el parque (*city park*) había una posibilidad entre cien mil, y ahora es el 0,02%, así que casi seguro que allí no hay ningún oso. En el bosque (*forest*) era el 1%, y ahora es el 14%. Junto a la guarida de un oso (*next to a den*) era el 50%, y ahora es el 94%.

Las últimas líneas muestran que los datos se acumulan. En el bosque, tras el tercer ruido seguido (*after sound 3*), la seguridad sube del 1% al 98%. Si hay muchos datos, pesan más que casi cualquier expectativa.

Este cálculo tiene un punto débil. Trata los sonidos como independientes entre sí. Pero si se ha levantado viento, los arbustos también sonarán tres veces seguidas, y entonces el tercer sonido no añade casi nada.

## Dónde se equivoca la gente

El error más frecuente es olvidar la probabilidad a priori. Imagine una prueba para una enfermedad rara que tiene una persona de cada mil. La prueba detecta a todos los enfermos y se equivoca en el 5% de los sanos. La prueba sale positiva. ¿Qué probabilidad hay de que la persona esté enferma?

Muchos contestan que el 95%. En realidad es de un 2%. Entre mil personas hay una enferma y unas cincuenta sanas con las que la prueba se equivocó. Por eso, tras un resultado positivo en una enfermedad rara, se suele hacer otro análisis.

## Expectativas en la percepción

Cuando miramos un círculo que pasa poco a poco de claro a oscuro, vemos un bulto si es más claro por arriba y un hueco si es más claro por abajo. El cerebro cuenta con que la luz suele venir de arriba. También es una expectativa previa, solo que nadie la eligió de forma consciente. Según la idea del [cerebro bayesiano](/glossary/bayesian-brain/), hay muchas así, y cuanto peor es la imagen, más influyen.

## De dónde salen

- **De la estadística**, por ejemplo cuántas personas del país tienen la enfermedad.
- **De la experiencia anterior.** La conclusión de ayer es la expectativa de hoy.
- **De un acuerdo.** Si no se sabe nada, se pueden considerar todas las posibilidades igual de probables. También es una elección, y es mejor decirlo abiertamente.

Un valor es peligroso. Si la expectativa es exactamente cero, ningún dato la cambiará, porque cero multiplicado por cualquier número es cero.
