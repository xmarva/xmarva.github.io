---
layout: term
permalink: /es/glossary/brier-score/
term: brier-score
title: Puntuación de Brier
aka: Brier score
seo_title: Puntuación de Brier, cómo medir un pronóstico
seo_description: "Qué es el Brier score, por qué eleva el fallo al cuadrado y por qué supera a contar aciertos. La fórmula, código en Python y seis afirmaciones para probarse."
answer: La puntuación de Brier es el promedio de los fallos al cuadrado en un pronóstico dado como probabilidad. Quien acierta con total seguridad saca cero, quien se equivoca con total seguridad saca uno, y el eterno «mitad y mitad» cuesta 0,25.
play:
  claims:
    - { right: true, text: El cerebro humano gasta unos veinte vatios., why: "Como un foco tenue. Pesa el 2% del cuerpo y gasta el 20% de su energía." }
    - { right: false, text: El dilema del prisionero lo inventó John Nash., why: "Lo inventaron Merrill Flood y Melvin Dresher, y Albert Tucker agregó a los prisioneros." }
    - { right: false, text: "Ante una grabación en silencio total, Whisper, un modelo que transcribe el habla, no escribe nada.", why: "Escribe «Thank you.», créditos de subtítulos o algo sobre música." }
    - { right: true, text: "La estrategia «toma y daca» ganó un torneo del dilema del prisionero sin superar nunca a un rival.", why: "En una partida no puede sacar más que su compañero, pero se lleva bien con todos." }
    - { right: false, text: El primer modelo de una neurona que calcula es de los años ochenta., why: "Warren McCulloch y Walter Pitts lo describieron en 1943." }
    - { right: true, text: "La mayoría de los filósofos encuestados cree que explicar por qué el trabajo del cerebro se siente por dentro es un problema real.", why: "Lo dijo el 62%, y el 30% no está de acuerdo." }
  start: "Mueva el control. 100% significa «seguro que es verdad», 0% significa «seguro que es mentira»."
  sure: "Lo creo al"
  round: "{n} de {all}"
  answer: Comprobar
  next: Siguiente
  again: Empezar de nuevo
  right: Verdadero.
  wrong: Falso.
  score: Su puntuación
  better: Le ganó a quien siempre dice 50%, que habría sacado 0,25.
  worse: Quien siempre dice 50% no lo habría hecho peor, con 0,25.
  note: El lado del cuadrado rojo es su fallo, y su área entra en la puntuación. Las seis afirmaciones salen de artículos del blog.
lessons:
  - url: /blog/2026/polymarket-accuracy/
    why: "¿Se puede confiar en los precios de Polymarket? Una prueba con miles de mercados"
sources:
  - "Brier, G. W. (1950). [Verification of forecasts expressed in terms of probability](https://journals.ametsoc.org/view/journals/mwre/78/1/1520-0493_1950_078_0001_vofeit_2_0_co_2.xml). *Monthly Weather Review*, 78(1), 1–3."
  - "Murphy, A. H. (1973). [A new vector partition of the probability score](https://doi.org/10.1175/1520-0450%281973%29012%3C0595%3AANVPOT%3E2.0.CO%3B2). *Journal of Applied Meteorology*, 12(4), 595–600."
near: [calibration, prediction-market, longshot-bias, cross-entropy]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-brier-score.png
og_image_alt: Puntuación de Brier, cómo medir un pronóstico
last_modified_at: 2026-12-29
---

{% include glossary/brier-score.liquid %}

## La fórmula

$$\text{BS} = \frac{1}{N} \sum_{i=1}^{N} (p_i - y_i)^2$$

Aquí $$N$$ es el número de pronósticos, $$p_i$$ es la probabilidad que usted dijo en el pronóstico número $$i$$, y $$y_i$$ vale uno si el suceso ocurrió y cero si no. ¿Prometió lluvia con un 70% y llovió? Falló por 0,3, y a la puntuación van 0,09. ¿No llovió? Falló por 0,7, y van 0,49.

```python
def brier(forecasts, happened):
    return sum((p - y) ** 2 for p, y in zip(forecasts, happened)) / len(forecasts)

rain = [1, 0, 0, 1, 1]                                # five days, 1 is rain
print(f"{brier([0.9, 0.2, 0.1, 0.8, 0.6], rain):.3f}")  # a careful forecaster
print(f"{brier([1.0, 0.0, 1.0, 1.0, 1.0], rain):.3f}")  # a bold one, wrong once
print(f"{brier([0.5] * 5, rain):.3f}")                 # a coin
```

<pre class="gl-out" markdown="0"><code>0.052
0.200
0.250</code></pre>

Quien pronosticó con cautela sacó 0,052. Quien solo decía «seguro que sí» y «seguro que no» y falló una vez sacó 0,2. Quien dijo 50% todos los días sacó 0,25.

## Por qué el fallo va al cuadrado

Porque así no conviene fingir. Supongamos que de verdad llueve siete días de cada diez. Esto es lo que saca en promedio quien dice todos los días el mismo número.

| Dijo | Sacó en promedio |
|---|---|
| 50% | 0,25 |
| 70% | 0,21 |
| 90% | 0,25 |
| 100% | 0,30 |

La mejor puntuación es para quien dijo la probabilidad verdadera. Sin el cuadrado, contando solo el tamaño del fallo, ganaría quien siempre dice 100%.

## De qué se compone

En 1973 Allan Murphy mostró que la puntuación consta de tres partes. La calibración pregunta si se cumplen siete de cada diez pronósticos del 70%. La resolución pregunta si el pronosticador se atreve a alejarse de la frecuencia media, por ejemplo a decir 90% donde suele llover la mitad de los días. La tercera parte depende de las preguntas mismas, porque en un desierto el tiempo es más fácil de predecir.

## Quién fue Brier

Glenn Brier trabajaba en el servicio meteorológico de Estados Unidos y en 1950 buscaba una forma de evaluar a los meteorólogos que anuncian la lluvia en porcentajes. Contaba el error dos veces, una para la lluvia y otra para el tiempo seco, y las sumaba, así que su número es el doble del nuestro y llega hasta dos. Hoy su medida sirve para poner a prueba los mercados de predicción, donde la gente apuesta dinero a hechos futuros y el precio de la apuesta se lee como una probabilidad. En uno de ellos, [Polymarket](/blog/2026/polymarket-accuracy/), los precios de una semana antes del desenlace obtienen 0,079.
