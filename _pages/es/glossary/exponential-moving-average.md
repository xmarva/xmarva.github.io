---
layout: term
permalink: /es/glossary/exponential-moving-average/
term: exponential-moving-average
title: "Media móvil exponencial"
aka: "EMA, exponential moving average, suavizado exponencial"
seo_title: "Media móvil exponencial, una media que olvida despacio"
seo_description: "La media móvil exponencial suaviza una serie que salta y solo guarda un número. Vea en Python cómo calma una curva de entrenamiento y dónde la usa Adam."
answer: "Una media móvil exponencial es una media en la que los valores nuevos cuentan más y los viejos se olvidan poco a poco. Para actualizarla se toma la mayor parte de la media anterior y se añade una pequeña parte del valor nuevo. No hace falta guardar la historia, basta un número. Así se suavizan las curvas de entrenamiento que saltan. La misma media trabaja dentro de Adam, el método más común para entrenar redes, y ayuda a los generadores de imágenes a dar resultados más limpios."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Cómo trabaja una media móvil dentro de un optimizador"
sources:
  - "Kingma, D. P., & Ba, J. (2014). [Adam: a method for stochastic optimization](https://arxiv.org/abs/1412.6980). ICLR 2015."
  - "Ho, J., Jain, A., & Abbeel, P. (2020). [Denoising diffusion probabilistic models](https://arxiv.org/abs/2006.11239). NeurIPS."
near: [adam, momentum, rmsnorm, diffusion-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-exponential-moving-average.png
og_image_alt: "Media móvil exponencial, una media que olvida despacio"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/exponential-moving-average.liquid %}

## Una media que olvida

Usted quiere saber cuánto tarda el camino al trabajo. La media de diez años sirve de poco, porque desde entonces se ha mudado. El viaje de ayer por sí solo tampoco sirve, quizá hubo un accidente. Hace falta una media que recuerde bien los últimos días y casi nada del pasado lejano.

La media móvil exponencial lo hace en una línea.

$$m \leftarrow \beta\, m + (1 - \beta)\, x$$

La flecha significa que la media anterior se sustituye por la nueva. Aquí $$m$$ es la media, $$x$$ es el valor nuevo y $$\beta$$ es la parte de la media anterior que se conserva. Con $$\beta = 0{,}9$$ el último valor pesa 0,1, el penúltimo 0,09, luego 0,081 y así sucesivamente. Cada peso es una décima parte menor que el anterior.

A grandes rasgos, una media así mira hacia atrás $$1 / (1 - \beta)$$ valores. Para 0,9 son diez valores, y para 0,98, cincuenta.

## Suavizar la curva del entrenamiento

El error de un modelo salta de un paso a otro porque cada [lote](/glossary/stochastic-gradient-descent/) es distinto. Tomemos una serie así que en 200 pasos baja de 4 a 2.

```python
import numpy as np

rng = np.random.default_rng(3)
noisy = np.linspace(4, 2, 200) + rng.normal(0, 0.5, 200)     # the error during training

for keep in (0.0, 0.9, 0.98):
    average, line = 0.0, []
    for step, value in enumerate(noisy, start=1):
        average = keep * average + (1 - keep) * value
        line.append(average / (1 - keep ** step))            # the correction for the start
    line = np.array(line)
    jump = np.abs(np.diff(line[20:])).mean()
    print(f"keep {keep:<4}   mean jump {jump:.3f}   at the end {line[-1]:.2f}   first {line[0]:.2f}")
```

<pre class="gl-out" markdown="0"><code>keep 0.0    mean jump 0.573   at the end 2.31   first 5.02
keep 0.9    mean jump 0.043   at the end 2.17   first 5.02
keep 0.98   mean jump 0.012   at the end 2.53   first 5.02</code></pre>

*Keep* es $$\beta$$, *mean jump*, el salto medio entre valores vecinos, *at the end*, el último valor, y *first*, el primero. Sin suavizar, los valores vecinos difieren en 0,57 de media. Con $$\beta = 0{,}9$$ el salto baja a 0,043, y con 0,98, a 0,012. Pero la suavidad tiene un precio. La tercera línea termina en 2,53, aunque la serie ya ha bajado hasta 2 más o menos. Cuanto más recuerda una media, más tarde nota un cambio.

## El problema del comienzo

Al principio la media es cero y necesita tiempo para subir hasta los valores reales. Tras el primer paso, con $$\beta = 0{,}98$$, contiene solo el 2% del valor. Por eso el programa divide la media entre $$1 - \beta^t$$, donde $$t$$ es el número del paso. En el primero divide entre 0,02 y obtiene exactamente el primer valor, el 5,02 de la última columna. Después de unos cientos de pasos esta corrección ya no cambia nada.

## Dónde se usa

El optimizador [Adam](/glossary/adam/) guarda para cada peso dos medias de este tipo, una de los gradientes y otra de sus cuadrados. De ahí viene también la corrección del comienzo.

En los generadores de imágenes se promedian los propios pesos. Durante el entrenamiento se guarda una segunda copia del modelo que sigue despacio a la primera, a menudo con $$\beta = 0{,}9999$$. La primera copia tiembla de lote en lote y la segunda está tranquila, así que las imágenes se hacen con la segunda.
