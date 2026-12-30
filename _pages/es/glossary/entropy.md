---
layout: term
permalink: /es/glossary/entropy/
term: entropy
title: "Entropía"
aka: "Entropy, entropía de la información, entropía de Shannon"
seo_title: "Entropía en teoría de la información, en preguntas"
seo_description: "La entropía dice cuánta incertidumbre hay en una respuesta, en preguntas de sí o no. Pedidos de un café y una moneda trucada en Python, y la fórmula de Shannon."
answer: "La entropía mide cuánta incertidumbre hay antes de conocer la respuesta. Se cuenta en bits, y un bit es una pregunta que se responde con sí o no. Si el resultado se conoce de antemano, la entropía es cero. Si todos los resultados son igual de probables, es la máxima. La entropía dice cuánto se puede comprimir un texto o un archivo, y con ella se ve si un modelo de lenguaje está seguro de la palabra siguiente."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Cómo se mide la duda de un modelo sobre la palabra siguiente"
sources:
  - "Shannon, C. E. (1948). [A mathematical theory of communication](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x). Bell System Technical Journal, 27(3), 379–423."
  - "MacKay, D. J. C. (2003). [Information theory, inference, and learning algorithms](https://www.inference.org.uk/mackay/itila/). Cambridge University Press."
near: [surprisal, cross-entropy, kl-divergence, probability-distribution]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-entropy.png
og_image_alt: "Entropía en teoría de la información, en preguntas"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/entropy.liquid %}

## Cuántas preguntas hacen falta

Alguien ha pedido una de cuatro bebidas en un café. Usted no oyó cuál y solo puede hacer preguntas de sí o no. Si todas las bebidas se piden con la misma frecuencia, hacen falta dos preguntas. La primera divide las cuatro bebidas en dos parejas, y la segunda elige dentro de una pareja.

Pero supongamos que la mitad de la gente toma café, una cuarta parte, té, y el jugo y el agua se quedan con un octavo cada uno. Entonces conviene preguntar enseguida si es café. En la mitad de los casos basta una pregunta. El té necesita dos; el jugo y el agua, tres. En promedio sale

$$\tfrac{1}{2} \cdot 1 + \tfrac{1}{4} \cdot 2 + \tfrac{1}{8} \cdot 3 + \tfrac{1}{8} \cdot 3 = 1{,}75.$$

Este promedio es la entropía. Las respuestas frecuentes se encuentran rápido, así que hacen falta menos de dos preguntas.

## La fórmula

Un resultado con probabilidad $$p$$ necesita $$-\log_2 p$$ preguntas. Este número dice cuántas veces seguidas hay que dividir 1 por la mitad para obtener $$p$$. Para 1/2 es 1, para 1/4 es 2, para 1/8 es 3. A este número se lo llama [sorpresa](/glossary/surprisal/). La entropía $$H$$ es la sorpresa media, y $$p_i$$ es la probabilidad de cada resultado.

$$H = -\sum_{i} p_i \log_2 p_i$$

```python
import math

def entropy(chances):
    return -sum(p * math.log2(p) for p in chances if p > 0)

print("four equal answers      ", entropy([1/4, 1/4, 1/4, 1/4]))
print("one answer is frequent  ", entropy([1/2, 1/4, 1/8, 1/8]))
print("the answer is known     ", abs(entropy([1.0])))
print("a fair coin             ", entropy([0.5, 0.5]))
print("a coin that likes heads ", round(entropy([0.9, 0.1]), 2))

text = "the more letters repeat the easier it is to guess the next one"
shares = [text.count(c) / len(text) for c in set(text)]
print("a letter of this line   ", round(entropy(shares), 2))
```

<pre class="gl-out" markdown="0"><code>four equal answers       2.0
one answer is frequent   1.75
the answer is known      0.0
a fair coin              1.0
a coin that likes heads  0.47
a letter of this line    3.41</code></pre>

En la salida están, por orden, cuatro respuestas igual de frecuentes, una más frecuente que las demás, la respuesta ya conocida, una moneda justa, una moneda que cae más veces en cara y una letra de la frase del programa.

Una moneda justa da exactamente un bit. Una moneda que cae cara nueve veces de cada diez da solo 0,47, porque casi siempre conocemos ya la respuesta.

En la última línea están las letras de una frase común en inglés. Si las 26 letras y el espacio fueran igual de frecuentes, cada letra necesitaría 4,75 bits. En esta frase necesita 3,41, ya que la *e* y la *t* aparecen mucho más que la *m*. Por eso se pueden comprimir los textos. Un compresor da códigos cortos a lo frecuente y largos a lo raro, y, si codifica las letras una por una, no puede bajar de la entropía.

## De dónde viene la palabra

Claude Shannon introdujo esta cantidad en 1948, cuando trabajaba en la comunicación telefónica. La palabra la tomó de la física, donde la entropía describe de cuántas maneras pueden colocarse las partículas de un gas. Las fórmulas son iguales, pero aquí se habla de conocimiento, y el calor no interviene.

## La entropía en los modelos de lenguaje

Un modelo da una probabilidad a cada palabra siguiente posible. Después de «La capital de Francia es» casi toda la probabilidad va a una palabra, y la entropía es casi cero. Después de «Mi comida favorita es» hay muchas buenas continuaciones, y la entropía es alta. Con ella se ve dónde duda el modelo. Una entropía alta suele ir junto a las [alucinaciones](/glossary/hallucination/), aunque un modelo también puede equivocarse con total seguridad.

La temperatura, el ajuste de la aleatoriedad en los chatbots, controla lo mismo a mano. Cuanto más alta es, más parejas son las probabilidades y mayor es la entropía.

Y si las preguntas se preparan para unas probabilidades y las respuestas siguen otras, la cantidad media de preguntas se llama [entropía cruzada](/glossary/cross-entropy/). Es lo que un modelo de lenguaje reduce mientras aprende.
