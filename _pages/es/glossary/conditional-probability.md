---
layout: term
permalink: /es/glossary/conditional-probability/
term: conditional-probability
title: "Probabilidad condicional"
aka: "Conditional probability, probabilidad condicionada"
seo_title: "Probabilidad condicional, cuando un dato cambia todo"
seo_description: "La probabilidad condicional es la de un suceso cuando ya se sabe algo más. Los pasajeros del Titanic en Python, una confusión común y los modelos de lenguaje."
answer: "La probabilidad condicional es la probabilidad de un suceso cuando ya se sabe algo más. Entre todos los pasajeros del Titanic de un conocido conjunto de datos sobrevivió el 38%, y entre las mujeres, el 74%. La pregunta es la misma, pero el dato «es una mujer» cambia la respuesta. Los modelos de lenguaje se basan en esta idea. Dan la probabilidad de la palabra siguiente cuando se conocen todas las anteriores."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Cómo halla un modelo la probabilidad de una palabra según el texto anterior"
sources:
  - "Kaggle. [Titanic: machine learning from disaster](https://www.kaggle.com/c/titanic). The training data, 891 passengers."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [bayes-theorem, probability-distribution, perplexity, prior]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-conditional-probability.png
og_image_alt: "Probabilidad condicional, cuando un dato cambia todo"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/conditional-probability.liquid %}

## La misma pregunta sobre un grupo menor

Para hallar una probabilidad condicional, descarte a todos los que no cumplen la condición y cuente de nuevo entre los que quedan.

```python
# passengers of the Titanic from the well-known data set of 891 people
saved = {"women": 233, "men": 109}
lost = {"women": 81, "men": 468}

everyone = sum(saved.values()) + sum(lost.values())
print(f"saved                {sum(saved.values()) / everyone:.0%}")
print(f"saved, given a woman {saved['women'] / (saved['women'] + lost['women']):.0%}")
print(f"saved, given a man   {saved['men'] / (saved['men'] + lost['men']):.0%}")
print(f"a woman, given saved {saved['women'] / sum(saved.values()):.0%}")
```

<pre class="gl-out" markdown="0"><code>saved                38%
saved, given a woman 74%
saved, given a man   19%
a woman, given saved 68%</code></pre>

*Saved* son los sobrevivientes, *given a woman* significa «dado que es una mujer», y *given saved*, «dado que sobrevivió». En los datos hay 891 pasajeros y sobrevivieron 342, el 38%. Si sabemos que era una mujer, quedan 314 personas, y 233 de ellas sobrevivieron. La respuesta es 74%. Para los hombres es 19%.

Se escribe con una línea vertical que se lee «dado que».

$$P(\text{sobrevivió} \mid \text{mujer}) = \frac{P(\text{sobrevivió y es mujer})}{P(\text{mujer})}$$

## Una confusión frecuente

Mire la última línea de la salida. La probabilidad de que una mujer sobreviviera es del 74%, y la de que un sobreviviente fuera mujer, del 68%. Son respuestas a preguntas distintas, aunque las palabras sean casi las mismas.

Aquí los números están cerca, pero también pueden estar muy lejos. Casi todos los basquetbolistas profesionales son altos, y sin embargo casi ninguna persona alta juega al básquetbol como profesional. En los juicios, en la medicina y en las noticias se confunden estas dos direcciones todo el tiempo. Para pasar correctamente de una a otra se usa el [teorema de Bayes](/glossary/bayes-theorem/).

## Sucesos independientes

A veces una condición no cambia nada. Si una moneda acaba de caer cara, la probabilidad de cara en el próximo lanzamiento sigue siendo la mitad. Entonces los sucesos se llaman independientes.

## Todo un modelo de lenguaje en una fórmula

Un modelo de lenguaje calcula una probabilidad condicional tras otra, una para cada token, es decir, para cada palabra o trozo de palabra.

$$P(\text{token siguiente} \mid \text{todos los tokens anteriores})$$

Después de «Ella abrió la» da una probabilidad alta a «puerta» y a «ventana». Después de «Ella abrió la botella y sirvió el» las probabilidades son muy distintas, porque se sabe más.

La probabilidad de un texto entero se halla multiplicando la probabilidad de la primera palabra por la de la segunda dada la primera, luego por la de la tercera dadas las dos primeras y así sucesivamente. De ese producto sale la [perplejidad](/glossary/perplexity/), el número con el que se comparan los modelos de lenguaje.

En los generadores de imágenes la condición es la descripción que usted escribe. El modelo saca una imagen de la distribución de imágenes dado ese texto, y la [guía sin clasificador](/glossary/classifier-free-guidance/) hace que la condición pese más.
