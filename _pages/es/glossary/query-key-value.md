---
layout: term
permalink: /es/glossary/query-key-value/
term: query-key-value
title: "Consulta, clave y valor"
aka: "Query, key, value, QKV"
seo_title: "Query, key y value en un transformer, con un ejemplo"
seo_description: "Qué son la consulta, la clave y el valor en la atención. Un ejemplo con un menú y sus precios, los vectores de GPT-2 y código en Python con su salida."
answer: "La consulta, la clave y el valor son tres vectores, es decir, tres conjuntos de números que un modelo de lenguaje calcula para cada palabra. La consulta dice qué busca la palabra, la clave dice cómo pueden encontrarla las demás, y el valor es lo que les transmite."
draw:
  label: "Cómo se reparte la pregunta “espresso” entre los platos del menú. El café recibe el 96%, la pizza el 3%, la sopa y la torta el 1% cada una."
  rows:
    - { name: "café", width: 96, text: "96%" }
    - { name: "pizza", width: 3, text: "3%" }
    - { name: "sopa", width: 1, text: "1%" }
    - { name: "torta", width: 1, text: "1%" }
  note: "En el menú no hay espresso. Las barras muestran qué parte de la atención recibe cada línea del menú cuando se pregunta por “espresso”. Las partes están redondeadas, y por eso suman 101%. Casi todo va al café. Las proporciones salen de los vectores de palabras de GPT-2; el código está más abajo."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "La atención paso a paso en Python, hasta llegar a un pequeño traductor"
  - url: /blog/2026/cognitive-science-05-attention-binding/
    why: "En qué se parece la atención de un modelo a la de una persona"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Miller, A., Fisch, A., Dodge, J., Karimi, A.-H., Bordes, A., & Weston, J. (2016). [Key-value memory networks for directly reading documents](https://arxiv.org/abs/1606.03126). EMNLP."
  - "Bahdanau, D., Cho, K., & Bengio, Y. (2015). [Neural machine translation by jointly learning to align and translate](https://arxiv.org/abs/1409.0473). ICLR."
  - "Daniluk, M., Rocktäschel, T., Welbl, J., & Riedel, S. (2017). [Frustratingly short attention spans in neural language modeling](https://arxiv.org/abs/1702.04521). ICLR."
near: [self-attention, scaled-dot-product, multi-head-attention, kv-cache]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-query-key-value.png
og_image_alt: "Query, key y value en un transformer, con un ejemplo"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Un diccionario que entiende el significado

Supongamos que un menú está escrito en un diccionario de Python. La sopa cuesta 7, la pizza 12, la torta 6 y el café 3. Si se le pide sopa, el diccionario responde 7. Si se le pide caldo, no encuentra nada. Un diccionario compara letras, y no hay ninguna entrada con exactamente esa palabra.

La [atención](/glossary/self-attention/) es la parte de un modelo de lenguaje con la que cada palabra reúne información sobre las demás. Compara significados. En el modelo las palabras se escriben como vectores, es decir, [filas de números](/glossary/embedding/), y las palabras de significado parecido tienen números parecidos.

La palabra por la que preguntamos es la consulta, los nombres de los platos son las claves y los precios son los valores. La atención mide cuánto se parece la consulta a cada clave y convierte ese parecido en proporciones que suman uno. La respuesta es una mezcla de todos los precios en esas proporciones.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
table = AutoModelForCausalLM.from_pretrained("gpt2").transformer.wte.weight.detach()
table = table - table.mean(0)                                # GPT-2's vectors of words

def vector(word):
    v = table[tokenizer.encode(" " + word)].mean(0)
    return v / v.norm()

menu = {"soup": 7, "pizza": 12, "cake": 6, "coffee": 3}
keys = torch.stack([vector(dish) for dish in menu])
values = torch.tensor([7.0, 12.0, 6.0, 3.0])

for query in ("soup", "broth", "espresso"):
    weights = (12 * keys @ vector(query)).softmax(0)
    shares = {dish: round(w, 2) for dish, w in zip(menu, weights.tolist())}
    print(query, menu.get(query), shares, round((weights @ values).item(), 1))
```

<pre class="gl-out gl-told" markdown="0"><code>soup 7 {'soup': 1.0, 'pizza': 0.0, 'cake': 0.0, 'coffee': 0.0} 7.0
broth None {'soup': 0.94, 'pizza': 0.01, 'cake': 0.02, 'coffee': 0.03} 6.9
espresso None {'soup': 0.01, 'pizza': 0.03, 'cake': 0.01, 'coffee': 0.96} 3.3</code></pre>

Cada línea muestra la consulta, la respuesta del diccionario, la proporción de cada plato y la respuesta de la atención. El diccionario no sabe nada del caldo (broth) ni del espresso, y por eso aparece `None`. Pero en GPT-2 el vector del caldo está cerca del vector de la sopa, y el del espresso cerca del vector del café. Por eso la atención responde 6,9 para el caldo y 3,3 para el espresso, casi el precio del plato más parecido.

El número 12 del código indica cuán estricta es la búsqueda. Cuanto mayor es, más recibe la clave más cercana. En un [transformer](/glossary/transformer/) real, la red neuronal en la que se basan los modelos de lenguaje, el rigor de la búsqueda depende de lo grandes que sean los números de los vectores y de [la división entre √d](/glossary/scaled-dot-product/).

## De dónde salen los tres vectores

En un transformer, el lugar del menú lo ocupan las propias palabras del texto. El vector $$x$$ de cada palabra se multiplica por tres matrices, y así se obtienen su consulta, su clave y su valor.

$$q = xW^Q \qquad k = xW^K \qquad v = xW^V$$

Los números de las matrices se ajustan durante el entrenamiento. Tomemos la frase “Las llaves del viejo armario están oxidadas” y la palabra *están*. Para elegir entre *está* y *están*, el modelo tiene que encontrar el sujeto.

| Vector | Qué indica | En el ejemplo |
|---|---|---|
| Consulta | qué busca la palabra | *están* busca un sujeto |
| Clave | cómo se puede encontrar la palabra | *llaves* indica que es un sustantivo en plural |
| Valor | qué transmite la palabra | *llaves* transmite su significado |

Las descripciones de la última columna son nuestras y sirven para aclarar la idea. El modelo trabaja solo con números y no les pone nombre.

## Por qué no basta un vector

Supongamos que un mismo vector sirviera de consulta y de clave. La fuerza con que una palabra mira a otra es el producto de la consulta de la primera por la clave de la segunda. Entonces las dos se mirarían con la misma fuerza, porque el orden de los factores no altera el producto. Comprobémoslo con números aleatorios.

```python
import torch

torch.manual_seed(1)
x = torch.randn(3, 8)                          # three words, eight numbers each
W_q, W_k = torch.randn(8, 4), torch.randn(8, 4)

one = (x @ W_q) @ (x @ W_q).T                  # the same matrix for queries and keys
two = (x @ W_q) @ (x @ W_k).T                  # a matrix for each
for name, scores in (("one matrix", one), ("two matrices", two)):
    print(f"{name}: {scores[0, 1]:.1f} and {scores[1, 0]:.1f}")
```

<pre class="gl-out" markdown="0"><code>one matrix: 5.8 and 5.8
two matrices: -13.2 and 40.8</code></pre>

Cada línea muestra con qué fuerza mira la primera palabra a la segunda y con qué fuerza mira la segunda a la primera. Con una sola matriz (one matrix) los dos números son siempre iguales. Con dos (two matrices) pueden ser muy distintos.

El lenguaje lo necesita. En “llaves oxidadas”, la palabra *oxidadas* tiene que averiguar qué se oxidó, mientras que *llaves* se entiende sola.

El valor va aparte por otra razón. Aquello por lo que se encuentra una palabra y aquello que transmite pueden ser cosas distintas. En nuestro ejemplo, el verbo encuentra el sujeto por el plural y recibe de él su significado. Con un libro pasa lo mismo: se encuentra por el título del lomo, y lo que se lee está adentro.

## De dónde viene la idea

En 2014 Dzmitry Bahdanau y sus colegas añadieron la atención a un programa de traducción, y allí un mismo vector servía de clave y de valor. En 2016 Alexander Miller y sus colegas los separaron. Su programa buscaba el dato adecuado en un texto y tomaba la respuesta de otro. En 2017 el transformer dio a cada palabra su propia consulta, su propia clave y su propio valor.

## Qué se guarda en la memoria

El modelo escribe una palabra por vez. La consulta de cada palabra se usa una sola vez, cuando se elige la palabra siguiente. Las claves y los valores de todas las palabras anteriores se necesitan de nuevo en cada paso, y por eso se guardan. Ese almacén se llama [caché KV](/glossary/kv-cache/), por las iniciales de *key* (clave) y *value* (valor).
