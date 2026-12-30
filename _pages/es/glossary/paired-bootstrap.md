---
layout: term
permalink: /es/glossary/paired-bootstrap/
term: paired-bootstrap
title: "Bootstrap pareado"
aka: "Paired bootstrap, remuestreo bootstrap"
seo_title: "Bootstrap pareado, cómo saber si un modelo es mejor"
seo_description: "El bootstrap pareado comprueba si la diferencia entre dos modelos puede deberse al azar. Cómo funciona, cómo leer el intervalo de confianza y un ejemplo."
answer: "El bootstrap pareado es una forma de comprobar si un modelo es de verdad mejor que otro o si solo tuvo suerte con las preguntas de la prueba. A partir de la prueba que hay, una computadora forma miles de pruebas nuevas sacando preguntas al azar, de modo que unas salen dos veces y otras ninguna. En cada una se comparan los dos modelos. Si el primero gana casi siempre, se puede confiar en la diferencia. Si unas veces gana y otras pierde, los modelos son casi iguales o hay muy pocas preguntas."
draw:
  label: "En qué proporción de las pruebas nuevas el modelo A fue mejor que el B. Con 100 preguntas 64%, con 1000 y con 10 000 preguntas 100%."
  rows:
    - { name: "100", width: 64, text: "64%", rest: true }
    - { name: "1000", width: 100, text: "100%" }
    - { name: "10 000", width: 100, text: "100%" }
  note: "Con qué frecuencia el modelo A resultó mejor que el B en 2000 pruebas nuevas, hechas con preguntas sacadas al azar de la original, según el número de preguntas. Con cien no se puede decir nada seguro, aunque A lleva dos puntos de ventaja."
lessons:
  - url: /blog/2026/transformers-from-scratch-04-evaluation/
    why: "El bootstrap con tres métricas y tres sistemas de traducción"
sources:
  - "Efron, B. (1979). [Bootstrap methods: another look at the jackknife](https://doi.org/10.1214/aos/1176344552). The Annals of Statistics, 7(1), 1–26."
  - "Koehn, P. (2004). [Statistical significance tests for machine translation evaluation](https://aclanthology.org/W04-3250/). EMNLP."
near: [bleu, comet, ablation, data-leakage]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-paired-bootstrap.png
og_image_alt: "Bootstrap pareado, cómo saber si un modelo es mejor"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Por qué no basta con comparar dos resultados

A dos modelos se les hicieron las mismas cien preguntas. Uno contestó bien 72, y el otro, 70. ¿Es mejor el primero? Con otras cien preguntas los números serían un poco distintos, y el segundo podría quedar por delante.

Se podrían reunir pruebas nuevas muchas veces y ver con qué frecuencia gana el primero. Pero una buena prueba es cara, y por lo general solo hay una.

## Cómo ayuda el bootstrap

En 1979 el estadístico Bradley Efron propuso sacar pruebas nuevas de la que ya existe.

1. Escriba cada pregunta de la prueba en una tarjeta.
2. Saque una tarjeta al azar, anote la pregunta y devuélvala. Repítalo tantas veces como preguntas haya. La prueba nueva tendrá el mismo tamaño, pero unas preguntas saldrán dos o tres veces y otras no saldrán.
3. Calcule en la prueba nueva el resultado de los dos modelos y anote la diferencia.
4. Repita mil veces o más los pasos 2 y 3.

La palabra «pareado» quiere decir que los dos modelos se comparan con las mismas preguntas. Si en una prueba salieron muchas preguntas difíciles, los dos modelos obtienen peor resultado, y eso apenas cambia la diferencia entre ellos.

## Cuántas preguntas bastan

Inventemos dos modelos. Entre todas las preguntas posibles el primero contesta bien el 74%, y el segundo, cerca del 70%. Veamos qué se nota con pruebas de distinto tamaño.

```python
import numpy as np

rng = np.random.default_rng(0)

def answers(n):                            # which of the n test questions each model answered correctly
    hard = rng.normal(size=n)              # some questions are harder for both
    a = hard + rng.normal(0, 0.5, n) < 0.72
    b = hard + rng.normal(0, 0.5, n) < 0.60
    return a, b

for n in (100, 1000, 10_000):
    a, b = answers(n)
    draws = rng.integers(0, n, (2000, n))                  # 2,000 new tests made of the same questions
    gains = a[draws].mean(1) - b[draws].mean(1)
    low, high = np.percentile(gains, [2.5, 97.5])
    print(f"{n:6} questions   A {a.mean():.1%}   B {b.mean():.1%}   difference from {low:+.1%} to {high:+.1%}   A wins in {(gains > 0).mean():.0%}")
```

<pre class="gl-out gl-told" markdown="0"><code>   100 questions   A 72.0%   B 70.0%   difference from -6.0% to +10.0%   A wins in 64%
  1000 questions   A 73.0%   B 68.7%   difference from +1.9% to +6.7%   A wins in 100%
 10000 questions   A 74.6%   B 70.6%   difference from +3.2% to +4.8%   A wins in 100%</code></pre>

Después de los resultados de los dos modelos se indica entre qué límites (*from … to …*) estuvo la diferencia (*difference*) en el 95% de las pruebas nuevas. Eso se llama intervalo de confianza. Al final de la línea está la proporción de pruebas en que ganó A (*A wins in*).

Con 100 preguntas (*questions*) la diferencia va de −6 a +10 puntos. El cero está dentro, es decir, los modelos bien pueden ser iguales. Con 1000 preguntas va de 1,9 a 6,7 puntos, y A ganó en todas las pruebas nuevas. Con 10 000 preguntas los límites se estrecharon y van de 3,2 a 4,8 puntos.

## Cómo leer el intervalo de confianza

- **El cero no está en el intervalo.** Es difícil que la diferencia se deba al azar.
- **El cero está en el intervalo.** Con esta prueba no se puede decir qué modelo es mejor. Eso no quiere decir que sean iguales.
- **El cero queda fuera, pero la diferencia es diminuta, por ejemplo de 0,1 a 0,2 puntos.** Probablemente es real, pero decida si una diferencia tan pequeña le importa.

El bootstrap solo comprueba la suerte con las preguntas. Si la prueba misma es mala, por ejemplo porque sus preguntas entraron en los datos de entrenamiento, ninguna cantidad de pruebas nuevas lo arregla. Ese error se llama [fuga de datos](/glossary/data-leakage/).

En 2004 Philipp Koehn aplicó este método a la traducción automática, y desde entonces se comparan así las notas de los sistemas de traducción, tanto las de [BLEU](/glossary/bleu/), que cuenta palabras iguales, como las de otras métricas.
