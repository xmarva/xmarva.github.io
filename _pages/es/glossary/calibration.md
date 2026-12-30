---
layout: term
permalink: /es/glossary/calibration/
term: calibration
title: "Calibración"
aka: "Calibration, fiabilidad de los pronósticos"
seo_title: "Calibración, cuando un 70% es de verdad un 70%"
seo_description: "Un pronóstico está calibrado si lo que anuncia con un 70% ocurre cerca del 70% de las veces. Cómo comprobarlo, un ejemplo en Python y el exceso de confianza."
answer: "La calibración es la correspondencia entre lo segura que está una persona de sus pronósticos y la frecuencia con que acierta. Si se toman todos los días para los que el servicio meteorológico anunció lluvia con una probabilidad del 70%, debería llover en cerca del 70% de ellos. Si llueve en el 50%, el pronóstico peca de exceso de confianza. Si llueve en el 90%, de exceso de prudencia. La calibración no se puede comprobar con un solo pronóstico, hacen falta decenas o cientos. Así se evalúa a personas, mercados de predicción y redes neuronales."
draw:
  label: "Dos meteorólogos dicen 90 por ciento. Cuando lo dice el cuidadoso, llueve en el 90 por ciento de los casos, y cuando lo dice el demasiado seguro, en el 70."
  rows:
    - { name: "cuidadoso", width: 90, text: "90%" }
    - { name: "muy seguro", width: 70, text: "70%", rest: true }
  note: "Los dos meteorólogos dicen «90%». Las barras muestran con qué frecuencia llovió en esos días. Al cuidadoso se le puede creer, y el 90% del otro significa en realidad un 70%. Los números son del programa de abajo."
lessons:
  - url: /blog/2026/polymarket-accuracy/
    why: "Cómo se midió la calibración de Polymarket con miles de mercados"
sources:
  - "Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). [On calibration of modern neural networks](https://proceedings.mlr.press/v70/guo17a.html). ICML."
  - "Murphy, A. H. (1973). [A new vector partition of the probability score](https://doi.org/10.1175/1520-0450%281973%29012%3C0595%3AANVPOT%3E2.0.CO%3B2). Journal of Applied Meteorology, 12(4), 595–600."
near: [brier-score, prediction-market, longshot-bias, softmax]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-calibration.png
og_image_alt: "Calibración, cuando un 70% es de verdad un 70%"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo se comprueba

Hace falta una lista de pronósticos y de lo que ocurrió. Junte en un montón todos los pronósticos con el mismo número, cuente en cada montón con qué frecuencia se cumplió el suceso y compare.

En el programa de abajo hay 20 000 días, y cada uno tiene su probabilidad de lluvia. Tres meteorólogos anuncian para cada día una probabilidad de lluvia.

```python
import random

random.seed(1)
days = [random.choice([0.1, 0.3, 0.5, 0.7, 0.9]) for _ in range(20000)]   # the real chance of rain on each day
rain = [random.random() < chance for chance in days]

def bold(chance):                                            # knows the same but is too sure of itself
    return {0.1: 0.01, 0.3: 0.1, 0.5: 0.5, 0.7: 0.9, 0.9: 0.99}[chance]

def table(name, forecasts):
    print(name)
    for said in sorted(set(forecasts)):
        cases = [r for f, r in zip(forecasts, rain) if f == said]
        print(f"  said {said:4.0%}  it rained {sum(cases) / len(cases):4.0%}")

table("careful", days)
table("too sure", [bold(d) for d in days])
table("always the same", [0.5] * len(days))
```

<pre class="gl-out" markdown="0"><code>careful
  said  10%  it rained  10%
  said  30%  it rained  29%
  said  50%  it rained  48%
  said  70%  it rained  70%
  said  90%  it rained  90%
too sure
  said   1%  it rained  10%
  said  10%  it rained  29%
  said  50%  it rained  48%
  said  90%  it rained  70%
  said  99%  it rained  90%
always the same
  said  50%  it rained  49%</code></pre>

Cada línea dice qué probabilidad se anunció (*said*) y en qué proporción de esos días llovió (*it rained*).

- **El cuidadoso** (*careful*) dice la probabilidad verdadera. Las dos columnas casi coinciden.
- **El demasiado seguro** (*too sure*) sabe lo mismo, pero exagera. En lugar de un 70% dice un 90%, y en lugar de un 10%, un 1%. Cuando anunció lluvia casi segura, un 99%, no llovió en uno de cada diez de esos días.
- **El tercero dice siempre lo mismo** (*always the same*), un 50%, y más o menos con esa frecuencia llueve.

## Por qué no basta con la calibración

Mire al tercer meteorólogo. Su calibración es excelente, y su pronóstico es inútil, porque no ayuda a elegir un día para pasear. Quien pronostica bien también debe distinguir los días, es decir, dar números altos antes de la lluvia y bajos antes del tiempo seco.

La [puntuación de Brier](/glossary/brier-score/), una nota que mide cuánto se alejan los pronósticos de lo que ocurrió, tiene en cuenta las dos cualidades. Empeora si alguien está demasiado seguro y también si dice siempre un 50% para no arriesgarse.

## La calibración de las personas

Los meteorólogos están entre los mejor calibrados, porque cada día saben si acertaron. Donde la respuesta llega tarde o no llega, las personas suelen confiar demasiado en sí mismas. Cuando en los experimentos dicen estar «seguras al 99%» de la respuesta a una pregunta difícil, se equivocan mucho más que una vez de cada cien.

Esto se puede practicar. Anote sus pronósticos con un número, por ejemplo «el paquete llegará antes del viernes, 80%», y al cabo de unos meses mire cuántos se cumplieron de los que tenían un 80%, y lo mismo con cada número.

## La calibración de las redes neuronales

Una red neuronal que reconoce imágenes da una probabilidad junto con la respuesta, «gato, 97%». En 2017 unos investigadores mostraron que las redes modernas suelen estar demasiado seguras. De cada 100 respuestas que dan con una seguridad del 97%, pueden acertar bastantes menos de 97.

Es peligroso cuando una decisión depende de ese número, por ejemplo si mostrar o no una radiografía a un médico. Hay un remedio sencillo que se llama *escalado de temperatura* (temperature scaling). La red da primero una puntuación a cada respuesta posible y después convierte las puntuaciones en probabilidades. Si antes de ese paso todas se dividen entre un mismo número mayor que uno, la respuesta elegida sigue siendo la misma y la seguridad baja. Cómo funciona se ve en la página sobre [softmax](/glossary/softmax/).

Con los modelos de lenguaje es más difícil. Estos modelos escriben un texto calculando qué palabra puede venir después. La probabilidad de esa palabra es un número muy distinto de la probabilidad de que una afirmación sea cierta, y las palabras «estoy completamente seguro» en una respuesta pueden no significar nada.
