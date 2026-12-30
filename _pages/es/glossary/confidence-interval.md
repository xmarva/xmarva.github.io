---
layout: term
permalink: /es/glossary/confidence-interval/
term: confidence-interval
title: "Intervalo de confianza"
aka: "Confidence interval, margen de error"
seo_title: "Intervalo de confianza, cuán exacta es una nota"
seo_description: "Un intervalo de confianza da un rango donde probablemente está el valor real. Un 84% con 100, 1000 y 10 000 preguntas en Python, y qué significa el 95%."
answer: "Un intervalo de confianza es un rango de valores que se da en lugar de un solo número. Muestra cuánto puede alejarse una estimación de la verdad porque solo hemos visto una parte de los casos. La frase «84%, más o menos 7» describe un intervalo así. Cuantos más casos, más estrecho es. Un intervalo del 95% se construye con un método que cubre el valor real en 95 de cada 100 casos si la prueba se repite."
lessons:
  - url: /blog/2026/transformers-from-scratch-04-evaluation/
    why: "Cómo distinguir una mejora real de la suerte"
sources:
  - "Neyman, J. (1937). [Outline of a theory of statistical estimation based on the classical theory of probability](https://doi.org/10.1098/rsta.1937.0005). Philosophical Transactions of the Royal Society A, 236(767), 333–380."
  - "Brown, L. D., Cai, T. T., & DasGupta, A. (2001). [Interval estimation for a binomial proportion](https://doi.org/10.1214/ss/1009213286). Statistical Science, 16(2), 101–133."
near: [paired-bootstrap, central-limit-theorem, variance, data-leakage]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-confidence-interval.png
og_image_alt: "Intervalo de confianza, cuán exacta es una nota"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/confidence-interval.liquid %}

## El mismo 84%

Dos equipos dicen que sus modelos responden bien el 84% de las preguntas. Uno usó 100 preguntas, y el otro, 10 000. ¿Significan lo mismo estos números?

```python
import math, random

def interval(right, questions):
    share = right / questions
    half = 1.96 * math.sqrt(share * (1 - share) / questions)
    return share - half, share + half

for right, questions in ((84, 100), (840, 1000), (8400, 10000)):
    low, high = interval(right, questions)
    print(f"{right:4} of {questions:5}   from {low:.1%} to {high:.1%}")

random.seed(0)
caught = 0
for _ in range(10_000):                               # a model whose real score is 84%
    right = sum(random.random() < 0.84 for _ in range(200))
    low, high = interval(right, 200)
    caught += low < 0.84 < high
print("intervals that contain the real score", caught / 10_000)
```

<pre class="gl-out" markdown="0"><code>  84 of   100   from 76.8% to 91.2%
 840 of  1000   from 81.7% to 86.3%
8400 of 10000   from 83.3% to 84.7%
intervals that contain the real score 0.9383</code></pre>

Las líneas se leen así: `84 of 100` son 84 aciertos de 100, y `from … to …`, desde y hasta. En el primer caso el nivel real del modelo puede ser cualquiera entre el 77% y el 91%. En el segundo es casi exactamente el 84%. Así que un modelo con un 87% en cien preguntas bien puede no ser mejor que otro con un 84%.

## De dónde sale la fórmula

La proporción de aciertos es una media de ceros y unos. Según el [teorema del límite central](/glossary/central-limit-theorem/), esas medias se distribuyen en forma de campana, y en una campana el 95% de los valores está a menos de 1,96 desviaciones estándar del centro. De ahí viene el número 1,96.

$$p \pm 1{,}96 \sqrt{\frac{p(1-p)}{n}}$$

Aquí $$p$$ es la proporción de aciertos y $$n$$, la cantidad de preguntas. Como $$n$$ está bajo una raíz, un intervalo la mitad de ancho necesita cuatro veces más preguntas.

## Qué significa el 95%

Dan ganas de decir que el valor real está en este intervalo con una probabilidad del 95%. En rigor, la promesa se refiere al método. Si se hace una prueba tras otra y cada vez se construye un intervalo, unos 95 de cada 100 cubrirán la verdad. De uno en particular no sabemos si tuvo suerte o no.

La última línea de la salida comprueba la promesa. El programa inventó un modelo cuyo nivel real es el 84%, lo probó 10 000 veces con 200 preguntas y contó cuántas veces acertó el intervalo. Salió el 93,8%, un poco menos de lo prometido, porque nuestra fórmula es aproximada. Con pocas preguntas o con proporciones cercanas al 0% o al 100% conviene usar una más exacta, por ejemplo la de Wilson.

## Cuando se comparan modelos

A los dos modelos se les suelen dar las mismas preguntas. Entonces es mejor mirar la diferencia en cada pregunta que comparar dos intervalos separados. Si los dos fallan en las mismas preguntas difíciles, su diferencia se conoce con mucha más exactitud que cada nota. Así lo hace el [bootstrap pareado](/glossary/paired-bootstrap/), que no necesita ninguna fórmula.

Y una cosa más. El intervalo habla solo de la suerte al elegir las preguntas. Si las preguntas se filtraron en los datos de entrenamiento o se parecen poco a la vida real, será estrecho y aun así inútil. De eso trata la página sobre la [fuga de datos](/glossary/data-leakage/).
