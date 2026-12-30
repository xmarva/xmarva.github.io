---
layout: term
permalink: /es/glossary/cross-entropy/
term: cross-entropy
title: "Entropía cruzada"
aka: "Cross-entropy, pérdida logarítmica"
seo_title: "Entropía cruzada, cómo se mide el error de un modelo"
seo_description: "La entropía cruzada mide cuánto se equivocó un modelo por la probabilidad que dio a la respuesta correcta. La fórmula explicada, con GPT-2 y Python."
answer: "La entropía cruzada es un número que muestra cuánto se equivocó un modelo. El modelo da una probabilidad a cada respuesta posible, y la entropía cruzada mira la que recibió la correcta. Si fue casi del 100%, el error es casi cero. Cuanto menor fue, mayor es el error. Los modelos de lenguaje y la mayoría de los programas que eligen una respuesta entre varias se entrenan para reducir este número."
draw:
  label: "El error según la probabilidad de la respuesta correcta. 0,01 con el 99%, 0,11 con el 90%, 0,69 con el 50%, 2,30 con el 10%, 4,61 con el 1%."
  rows:
    - { name: "le dio el 99%", width: 1, text: "0,01", rest: true }
    - { name: "le dio el 90%", width: 2, text: "0,11", rest: true }
    - { name: "le dio el 50%", width: 15, text: "0,69", rest: true }
    - { name: "le dio el 10%", width: 50, text: "2,30" }
    - { name: "le dio el 1%", width: 100, text: "4,61" }
  note: "A la izquierda está la probabilidad que el modelo dio a la respuesta correcta, y a la derecha, su error. Si el modelo casi no creía en la respuesta correcta, el error es mucho mayor."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "La entropía cruzada en el entrenamiento de un traductor"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "De dónde sale este error en un modelo de lenguaje"
sources:
  - "Shannon, C. E. (1948). [A mathematical theory of communication](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x). Bell System Technical Journal, 27(3), 379–423."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning, chapter 6](https://www.deeplearningbook.org/contents/mlp.html). MIT Press."
near: [perplexity, label-smoothing, softmax, knowledge-distillation]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-cross-entropy.png
og_image_alt: "Entropía cruzada, cómo se mide el error de un modelo"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## La fórmula

$$L = -\ln p$$

Aquí $$p$$ es la probabilidad que el modelo dio a la respuesta correcta y $$L$$ es el error. El logaritmo natural $$\ln p$$ es la potencia a la que hay que elevar el número $$e \approx 2{,}718$$ para obtener $$p$$. Para los números menores que 1 es negativo, y por eso lleva delante un signo menos. En aprendizaje automático se lo suele llamar pérdida, en inglés *loss*.

```python
import math

for chance in (0.99, 0.9, 0.5, 0.1, 0.01, 0.001):
    print(f"chance of the right answer {chance:<5}   error {-math.log(chance):.2f}")
```

<pre class="gl-out" markdown="0"><code>chance of the right answer 0.99    error 0.01
chance of the right answer 0.9     error 0.11
chance of the right answer 0.5     error 0.69
chance of the right answer 0.1     error 2.30
chance of the right answer 0.01    error 4.61
chance of the right answer 0.001   error 6.91</code></pre>

En cada línea están la probabilidad de la respuesta correcta (*chance of the right answer*) y el error (*error*). Entre 0,99 y 0,9 el error casi no cambia, pero entre 0,01 y 0,001 crece en 2,3. Lo que más se castiga es estar casi seguro de que la respuesta correcta era imposible.

En la fórmula solo entra la probabilidad de la respuesta correcta. Cómo repartió el modelo el resto entre las incorrectas no influye en el error.

## GPT-2, palabra por palabra

Un modelo de lenguaje se entrena con textos. En cada lugar da probabilidades a todas las continuaciones posibles, y después se le muestra qué venía en realidad. El texto se corta en [tokens](/glossary/token/), es decir, palabras, trozos de palabras y signos de puntuación, y el error se calcula para cada uno.

Veamos los errores de GPT-2, un modelo de lenguaje pequeño que OpenAI publicó en 2019, en la frase *The capital of France is Paris, and the capital of Japan is Tokyo*, «La capital de Francia es París, y la capital de Japón es Tokio».

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def errors(text):
    ids = tokenizer(text, return_tensors="pt").input_ids
    with torch.no_grad():
        chances = gpt2(ids).logits[0, :-1].softmax(dim=-1)
    right = ids[0, 1:]  # the token that really came next
    p = chances[torch.arange(len(right)), right]
    return right, p, -torch.log(p)

text = "The capital of France is Paris, and the capital of Japan is Tokyo"
for token, p, error in zip(*errors(text)):
    print(f"{tokenizer.decode(token):9} chance {p:6.1%}   error {error:.2f}")
print(f"mean error {errors(text)[2].mean():.2f}")
```

<pre class="gl-out" markdown="0"><code> capital  chance   0.0%   error 9.07
 of       chance  16.4%   error 1.81
 France   chance   0.7%   error 5.03
 is       chance  12.2%   error 2.11
 Paris    chance   3.2%   error 3.43
,         chance  45.0%   error 0.80
 and      chance  19.4%   error 1.64
 the      chance  16.2%   error 1.82
 capital  chance  20.9%   error 1.57
 of       chance  64.0%   error 0.45
 Japan    chance   0.1%   error 7.33
 is       chance  68.4%   error 0.38
 Tokyo    chance  67.1%   error 0.40
mean error 2.76</code></pre>

Cada línea contiene un token, la probabilidad que le dio GPT-2 (*chance*) y el error (*error*). La primera palabra, *The*, no aparece, porque no hay nada antes de ella.

Después de *The* puede venir casi cualquier cosa, así que *capital* recibió cerca del 0,01%, que el programa muestra como 0,0%, y el error es 9,07. Lo más interesante son las dos ciudades. *Paris* recibió un 3,2%, y *Tokyo*, un 67,1%. Después del primer *is* podían venir muchas cosas, por ejemplo *a* o *the*. Al llegar al segundo *is*, la frase ya tenía un patrón, un país y luego su capital, y el modelo estaba bastante seguro de que seguiría una ciudad.

El error medio (*mean error*) es 2,76. A un número así se refiere la gente cuando dice que la pérdida de un modelo de lenguaje ha bajado. Si se eleva $$e$$ a esa potencia, salen unos 16. En promedio, el modelo dudaba como si eligiera entre 16 tokens igual de probables. Este segundo número se llama [perplejidad](/glossary/perplexity/).

## Para qué sirve el logaritmo

Supongamos que un modelo lee una frase de tres palabras y les da las probabilidades 0,5, 0,2 y 0,1. La probabilidad de la frase entera es su producto, 0,01. En un texto largo ese producto es tan pequeño que una computadora lo redondea a cero.

El logaritmo convierte la multiplicación en suma. Los errores de las tres palabras, 0,69, 1,61 y 2,30, suman 4,60. El error para 0,01 es el mismo, y el programa de arriba mostró 4,61 solo porque estos tres números están redondeados. Por eso, cuando un modelo reduce la suma de los errores, el texto entero se vuelve más probable para él.

## Por qué se llama así

La fórmula completa compara dos listas de probabilidades, la correcta $$q$$ y la del modelo $$p$$.

$$H(q, p) = -\sum_i q_i \ln p_i$$

Aquí $$i$$ recorre todas las respuestas posibles, el signo $$\sum$$ indica que se suma todo, y $$H$$ es la entropía cruzada.

La palabra «entropía» viene de la teoría de la información de Claude Shannon, de 1948. Cuanto más raro es un hecho, mayor es $$-\ln$$ de su probabilidad, y la entropía es el promedio de esos números. «Cruzada» quiere decir que intervienen dos listas. Los hechos ocurren con las probabilidades $$q$$, y los números para ellos se calculan con las probabilidades $$p$$.

En el entrenamiento suele haber una sola respuesta correcta. Su $$q$$ es 1, las demás tienen 0, y de la suma solo queda $$-\ln p$$ de la respuesta correcta. Si se sustituye ese 1 por un número un poco menor y se reparte el resto entre las demás respuestas, se obtiene el [suavizado de etiquetas](/glossary/label-smoothing/).
