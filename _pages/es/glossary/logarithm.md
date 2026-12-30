---
layout: term
permalink: /es/glossary/logarithm/
term: logarithm
title: "Logaritmo"
aka: "Logarithm, escala logarítmica, logaritmo natural"
seo_title: "Qué es un logaritmo y por qué lo necesita la IA"
seo_description: "Un logaritmo dice cuántas veces hay que multiplicar para llegar a un número. Convierte productos en sumas y salva a los modelos de lenguaje de los ceros."
answer: "Un logaritmo responde a la pregunta de cuántos dieces hay que multiplicar para llegar a un número dado. Para 1000 la respuesta es 3. Lo principal es que convierte la multiplicación en suma y los números enormes en pequeños. Para evaluar un texto, un modelo de lenguaje tiene que multiplicar miles de probabilidades pequeñas, y sin logaritmos una computadora obtendría pronto un simple cero. Por eso el error de estos modelos se mide en logaritmos."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Por qué el error de un modelo de lenguaje es un logaritmo"
sources:
  - "Kaplan, J., McCandlish, S., Henighan, T., et al. (2020). [Scaling laws for neural language models](https://arxiv.org/abs/2001.08361)."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [cross-entropy, logit, surprisal, perplexity]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-logarithm.png
og_image_alt: "Qué es un logaritmo y por qué lo necesita la IA"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/logarithm.liquid %}

## La cantidad de ceros

100 es 10 · 10, así que su logaritmo es 2. Para 1000 es 3, y para un millón, 6. En números redondos como estos el logaritmo simplemente cuenta los ceros. Los números intermedios reciben una fracción, por ejemplo, el logaritmo de 40 es aproximadamente 1,6. Los números menores que 1 tienen un logaritmo negativo. El de 0,1 es −1, porque 0,1 es 1 dividido una vez entre 10.

En lugar de 10 se puede tomar otro número, que se llama base. En informática suele ser 2, y entonces la respuesta se mide en bits. En el aprendizaje automático la base suele ser el número $$e$$, cerca de 2,718, porque con él las fórmulas de las [derivadas](/glossary/derivative/) son las más sencillas. Es el logaritmo natural.

## La multiplicación se vuelve suma

Si usted pone 3 ceros después de un 1 y luego otros 2, obtiene 5 ceros. Es decir, el logaritmo de un producto es la suma de los logaritmos.

$$\log(a \cdot b) = \log a + \log b$$

John Napier publicó esta idea en 1614, y durante más de trescientos años se usó para calcular. Se buscaban dos logaritmos en una tabla, se sumaban y, leyendo la misma tabla al revés, se hallaba el producto. Astrónomos y marinos se ahorraban meses de trabajo.

```python
import math

for number in (1, 10, 1000, 1000000):
    print(f"{number:>8}   logarithm {math.log10(number):.0f}")
print("log 8 + log 5 =", round(math.log10(8) + math.log10(5), 4), "  log 40 =", round(math.log10(40), 4))

chances = [0.1] * 400          # a text of 400 words, each with a chance of 10%
product = 1
for chance in chances:
    product *= chance
print("product of the chances", product)
print("sum of the logarithms ", round(sum(math.log(chance) for chance in chances), 1))
```

<pre class="gl-out" markdown="0"><code>       1   logarithm 0
      10   logarithm 1
    1000   logarithm 3
 1000000   logarithm 6
log 8 + log 5 = 1.6021   log 40 = 1.6021
product of the chances 0.0
sum of the logarithms  -921.0</code></pre>

Las cuatro primeras líneas muestran los logaritmos de números redondos. Después viene una comprobación, 8 por 5 son 40, y los logaritmos de 8 y 5 suman el logaritmo de 40.

## Por qué los modelos de lenguaje no pueden prescindir de él

Las dos últimas líneas explican por qué esta palabra aparece en todos los artículos sobre modelos de lenguaje. Supongamos que un modelo lee un texto de 400 palabras y le da a cada una una probabilidad del 10%. La probabilidad del texto entero (*product of the chances*, producto de las probabilidades) es 0,1 multiplicado por sí mismo 400 veces. Una computadora no puede guardar un número tan pequeño. Muestra 0, y el resultado se pierde.

La suma de los logaritmos, esta vez naturales (*sum of the logarithms*), es −921, un número común con el que es fácil trabajar. Por eso un modelo nunca multiplica las probabilidades. Suma sus logaritmos. La [entropía cruzada](/glossary/cross-entropy/), el error habitual de los modelos de lenguaje, es la media de esos logaritmos con el signo contrario.

Hay otra ventaja. El logaritmo penaliza los fallos cometidos con seguridad. Si la palabra correcta recibió una probabilidad del 90%, el error es 0,1. Si recibió el 1%, el error es 4,6, y con el 0,01% ya es 9,2.

## Escalas logarítmicas

Muchas gráficas tienen marcas de 1, 10, 100, 1000 a distancias iguales. Es una escala logarítmica. En ella caben un modelo de cien millones de pesos y otro de cien mil millones, y se ven los dos.

En una gráfica así el error de los modelos de lenguaje baja casi en línea recta a medida que crecen el modelo, los datos y el tiempo de entrenamiento. En 2020 lo describieron Jared Kaplan y sus colegas de OpenAI, y desde entonces se puede predecir aproximadamente qué tan bueno será un modelo más grande antes de entrenarlo.
