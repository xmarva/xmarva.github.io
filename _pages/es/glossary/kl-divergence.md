---
layout: term
permalink: /es/glossary/kl-divergence/
term: kl-divergence
title: "Divergencia de Kullback-Leibler"
aka: "KL divergence, divergencia KL, entropía relativa"
seo_title: "Divergencia KL, el precio de una expectativa errónea"
seo_description: "La divergencia KL dice cuánto difiere una distribución de otra, en preguntas de más. Dos cafeterías en Python, por qué importa la dirección y su uso en la IA."
answer: "La divergencia de Kullback-Leibler, o KL, muestra cuánto difiere una distribución de probabilidad de otra. Se puede entender como un precio. Usted esperaba una cosa, el mundo funciona de otra manera, y la divergencia dice cuántas preguntas de más, de sí o no, cuesta en promedio ese error. Es cero cuando las distribuciones son iguales. No es una distancia común, porque de A a B es un número y de B a A, otro."
lessons:
  - url: /blog/2026/free-energy-principle/
    why: "Cómo usa este número el principio de energía libre"
sources:
  - "Kullback, S., & Leibler, R. A. (1951). [On information and sufficiency](https://doi.org/10.1214/aoms/1177729694). Annals of Mathematical Statistics, 22(1), 79–86."
  - "Ouyang, L., Wu, J., Jiang, X., et al. (2022). [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155). NeurIPS."
near: [cross-entropy, entropy, knowledge-distillation, rlhf]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-kl-divergence.png
og_image_alt: "Divergencia KL, el precio de una expectativa errónea"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/kl-divergence.liquid %}

## Las reglas de otro lugar

Hay dos cafeterías. En la del norte la mitad de la gente toma café, y el agua se pide poco. En la del sur es al revés. Como en la página sobre la [entropía](/glossary/entropy/), hay que averiguar cada pedido con preguntas de sí o no.

Un mesero del sur ha venido a trabajar al norte y conserva sus costumbres. Primero pregunta si es agua, porque en su tierra era la respuesta más frecuente. En el norte esa pregunta casi siempre se desperdicia.

```python
import math

def kl(p, q):
    return sum(a * math.log2(a / b) for a, b in zip(p, q) if a > 0)

# what people order in two cafes: coffee, tea, juice, water
north = [1/2, 1/4, 1/8, 1/8]
south = [1/8, 1/8, 1/4, 1/2]
print("north, asked by north's rules", kl(north, north))
print("north, asked by south's rules", kl(north, south), "extra questions")

sure = [0.98, 0.01, 0.005, 0.005]
even = [0.25, 0.25, 0.25, 0.25]
print("sure from even", round(kl(sure, even), 2))
print("even from sure", round(kl(even, sure), 2))
```

<pre class="gl-out" markdown="0"><code>north, asked by north's rules 0.0
north, asked by south's rules 0.875 extra questions
sure from even 1.83
even from sure 3.49</code></pre>

*By north's rules* significa «con las reglas del norte», *extra questions*, preguntas de más, *sure*, la distribución segura, y *even*, la pareja. Con las reglas del norte un pedido del norte necesita 1,75 preguntas en promedio. Ninguna está de más, y por eso en la primera línea hay un cero. Con las reglas del sur hacen falta 0,875 más. Ese exceso es la divergencia KL.

## La fórmula

$$D_{\text{KL}}(P \parallel Q) = \sum_{i} p_i \log_2 \frac{p_i}{q_i}$$

$$P$$ es cómo son las cosas en realidad y $$Q$$, lo que se esperaba, y $$p_i$$ y $$q_i$$ son las probabilidades del mismo resultado en una y en otra. Para cada resultado se mira cuántas veces mayor es la probabilidad real que la esperada, se toma el logaritmo y se promedia con las probabilidades reales. Un resultado que de verdad ocurre a menudo pesa más.

Si algo se creía imposible y al final ocurrió, $$q_i$$ es cero y la divergencia es infinita. Ninguna cantidad de preguntas lleva a una respuesta que no está en la lista.

Está muy unida a la [entropía cruzada](/glossary/cross-entropy/). La entropía cruzada son todas las preguntas que se hicieron, la entropía es la parte inevitable, y la divergencia KL es la diferencia entre las dos.

## Por qué importa la dirección

Las dos últimas líneas de la salida comparan una distribución segura, que da el 98% a una sola respuesta, con una pareja, que da lo mismo a las cuatro. En una dirección sale 1,83 y en la otra, 3,49. Así que hay que elegir el orden, y el orden cambia el resultado.

Supongamos que ajustamos una campana simple a unos datos con dos colinas, como en el dibujo. Si la divergencia se cuenta de los datos a la campana, lo grave es dejar una colina sin cubrir, así que la campana se estira sobre las dos. Si se cuenta de la campana a los datos, lo grave es estar en un lugar vacío, así que la campana se esconde bajo una colina y olvida la otra.

## Dónde aparece

**El entrenamiento de asistentes.** En el [RLHF](/glossary/rlhf/) se premia a un modelo por las buenas respuestas y a la vez se lo penaliza por la divergencia KL con su versión anterior. Sin esa penalización encuentra enseguida textos extraños que obtienen buena nota y no le sirven a nadie.

**La [destilación](/glossary/knowledge-distillation/).** Un modelo pequeño aprende a dar las mismas probabilidades que uno grande, y la divergencia KL dice cuánto le falta.

**Los [autocodificadores variacionales](/glossary/latent-diffusion/).** Estas redes comprimen una imagen en un código corto. La divergencia mantiene esos códigos cerca de una campana simple, para poder sacar de ella imágenes nuevas.

**Las teorías del cerebro.** En el [principio de energía libre](/glossary/free-energy-principle/) la divergencia KL mide cuán lejos están las creencias del cerebro de las mejores posibles.

Solomon Kullback y Richard Leibler la describieron en 1951.
