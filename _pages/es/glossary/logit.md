---
layout: term
permalink: /es/glossary/logit/
term: logit
title: "Logit"
aka: "Logits, logaritmo de la razón de probabilidades, puntuaciones brutas"
seo_title: "Qué son los logits y qué hace un modelo con ellos"
seo_description: "Los logits son las puntuaciones brutas de un modelo antes de volverse probabilidades. De dónde viene la palabra, un ejemplo en Python y por qué se usan."
answer: "Los logits son las puntuaciones brutas que un modelo le da a cada respuesta posible antes de convertirlas en probabilidades. Pueden ser cualquier número, también negativo. Cuanto mayor es el logit, más probable es la respuesta. Un modelo de lenguaje le da un logit a cada token de su vocabulario, es decir, a cada palabra o trozo de palabra, y luego softmax los convierte en probabilidades. En estadística un logit es el logaritmo de una razón entre dos probabilidades, y de ahí viene la palabra."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Qué hace un modelo con sus puntuaciones brutas al elegir una palabra"
sources:
  - "Berkson, J. (1944). [Application of the logistic function to bio-assay](https://doi.org/10.2307/2280041). Journal of the American Statistical Association, 39(227), 357–365."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [softmax, logit-lens, sigmoid, nucleus-sampling]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-logit.png
og_image_alt: "Qué son los logits y qué hace un modelo con ellos"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/logit.liquid %}

## Puntuaciones antes de las probabilidades

Un modelo de lenguaje ha leído «La capital de Francia es». Para cada token que conoce, y a menudo son más de cien mil, calcula un número. «París» recibe 9,1, «Lyon» 5,0, «Londres» 4,4. Son los logits. Su suma no significa nada, y un logit por sí solo tampoco. Solo importan las diferencias entre ellos.

[Softmax](/glossary/softmax/) los convierte en probabilidades. Si se les suma el mismo número a todos los logits, las probabilidades no cambian.

## La razón de probabilidades y su logaritmo

La palabra la inventó el estadístico Joseph Berkson en 1944, a partir de *logistic unit*, «unidad logística». En estadística un logit es otra manera de escribir una probabilidad.

Primero se calcula cuántas veces más a menudo ocurre algo de lo que no ocurre. En inglés se llama *odds*. Una probabilidad del 90% significa 9 casos a favor y 1 en contra, así que esa razón es 9. Luego se toma el [logaritmo](/glossary/logarithm/) natural.

$$\text{logit}(p) = \ln \frac{p}{1 - p}$$

```python
import math

def logit(chance):
    return math.log(chance / (1 - chance))

for chance in (0.01, 0.1, 0.5, 0.9, 0.99, 0.999):
    print(f"chance {chance:<5}   odds {chance / (1 - chance):8.2f}   logit {logit(chance):5.2f}")

scores = {"Paris": 9.1, "Lyon": 5.0, "London": 4.4}
powers = {word: math.exp(score) for word, score in scores.items()}
total = sum(powers.values())
print({word: round(power / total, 3) for word, power in powers.items()})
```

<pre class="gl-out" markdown="0"><code>chance 0.01    odds     0.01   logit -4.60
chance 0.1     odds     0.11   logit -2.20
chance 0.5     odds     1.00   logit  0.00
chance 0.9     odds     9.00   logit  2.20
chance 0.99    odds    99.00   logit  4.60
chance 0.999   odds   999.00   logit  6.91
{'Paris': 0.975, 'Lyon': 0.016, 'London': 0.009}</code></pre>

*Chance* es la probabilidad, y *odds*, la razón entre los casos a favor y en contra. Para la mitad, el logit es cero. Para el 10% y el 90% es −2,2 y 2,2, de modo que la escala es simétrica. Además no tiene extremos. Una probabilidad no puede pasar de 1, pero el logit del 99,9% es 6,9, y ese no es el límite.

La función que vuelve del logit a la probabilidad es la [sigmoide](/glossary/sigmoid/).

La última línea de la salida muestra softmax para tres ciudades, París, Lyon y Londres. La diferencia entre París y Lyon es 4,1, y eso hace a París unas 60 veces más probable.

## Por qué trabajar con logits

**Se suman.** Si una pista triplica la razón a favor y otra la duplica, juntas la multiplican por seis, y en logits los dos números simplemente se suman. Un modelo reúne del mismo modo, capa por capa, los argumentos a favor de cada palabra.

**Son exactos.** La computadora redondea las probabilidades cercanas a 0 y a 1, y la diferencia se pierde. Por eso los programas calculan la [entropía cruzada](/glossary/cross-entropy/) directamente a partir de los logits.

**Son fáciles de dirigir.** Antes de elegir una palabra, los logits se dividen entre la temperatura, y las respuestas se vuelven más atrevidas o más prudentes. Si una palabra no debe aparecer, su logit se sustituye por menos infinito, y su probabilidad pasa a ser exactamente cero. Así trabaja la [salida estructurada](/glossary/structured-output/), que prohíbe todo lo que rompería el formato.

También hay una manera de mirar los logits a mitad del modelo, antes de que haya terminado. Se llama [lente de logits](/glossary/logit-lens/) y muestra cómo madura la respuesta de capa en capa.
