---
layout: term
permalink: /es/glossary/self-attention/
term: self-attention
title: Autoatención
aka: Self-attention, consulta, clave y valor, query, key y value
seo_title: "Autoatención, qué son la consulta, la clave y el valor"
seo_description: "Cómo funciona la autoatención, qué son query, key y value y cómo un modelo sabe a qué se refiere “it”. Los pesos de un modelo traductor real, fórmula y código."
answer: La autoatención es la manera en que cada palabra de un texto decide a cuáles de sus vecinas mirar y toma de ellas lo que necesita. Así el pronombre encuentra su sustantivo, y una palabra con dos sentidos se queda con uno.
play:
  press: Presione cualquier palabra para ver adónde mira
  says:
    - "Los animales se cansan, así que “it” mira a “animal” y casi no se fija en la calle."
    - "Las calles son anchas. Cambió una sola palabra, la última, y “it” volteó hacia “street”."
    - "Los gatos tienen sueño, y “it” mira más al gato que a la leche."
    - "Fría suele estar la leche, y ahora “it” la mira casi el doble que al gato."
  other: "Hacia aquí mira “{word}”."
  note: Son los pesos de atención de un modelo real, opus-mt, que traduce del inglés al ruso. La atención la calculan en él 48 mecanismos separados, llamados cabezas. Se muestran aquellos en los que mejor se ve adónde mira el pronombre. Lo que falta para llegar al 100% se repartió entre otras palabras.
draw:
  label: "La palabra it compara su consulta con las claves de cat, milk e it. Milk recibe la mayor parte, y su valor forma casi todo el vector nuevo."
  query: "consulta"
  keys: "claves"
  shares: "partes"
  values: "valores"
  result: "nuevo it"
  note: "La palabra <em lang=en>it</em> en la frase sobre la leche fría. El grosor de la línea muestra cuánto tomó de cada una. Los números salen del ejemplo de más abajo."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "La atención desde cero, del producto escalar a las ocho cabezas"
  - url: /blog/2026/cognitive-science-05-attention-binding/
    why: "Qué tienen en común la atención de una máquina y la de una persona"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Uszkoreit, J. (2017). [Transformer: a novel neural network architecture for language understanding](https://research.google/blog/transformer-a-novel-neural-network-architecture-for-language-understanding/). Google Research."
  - "Cheng, J., Dong, L., & Lapata, M. (2016). [Long short-term memory-networks for machine reading](https://arxiv.org/abs/1601.06733). EMNLP."
  - "Jain, S., & Wallace, B. C. (2019). [Attention is not explanation](https://arxiv.org/abs/1902.10186). NAACL."
near: [multi-head-attention, causal-mask, cross-attention, flash-attention, transformer]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-self-attention.png
og_image_alt: "Autoatención, qué son la consulta, la clave y el valor"
last_modified_at: 2026-12-29
---

{% include glossary/self-attention.liquid %}

## Qué les pregunta una palabra a sus vecinas

Intente traducir “The cat didn’t drink the milk because it was too cold”. Para saber si lo frío era el gato o la leche, la gramática no sirve. Hay que mirar *cold*, luego *milk*, y atar cabos.

La autoatención hace esta comparación para cada palabra. En el modelo, una palabra se escribe como un vector, es decir, una [fila de números](/glossary/embedding/). De él salen tres vectores nuevos.

- **La consulta** dice qué busca la palabra. *It* busca a quién representar.
- **La clave** dice para qué puede servir la palabra. *Milk* avisa que es una cosa, un líquido, y que puede estar fría.
- **El valor** es lo que la palabra entrega si la eligen.

La consulta de una palabra se compara con las claves de todas. Cuanto mejor encaja una clave, más se toma del valor de esa palabra.

{% include glossary/self-attention-ask.liquid %}

## La fórmula y un ejemplo diminuto

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

$$Q$$, $$K$$ y $$V$$ son las consultas, las claves y los valores de todas las palabras, una fila por palabra. $$QK^\top$$ son las puntuaciones, qué tan bien encaja cada consulta con cada clave. El signo ⊤ significa que las filas de la tabla se convirtieron en columnas. [Softmax](/glossary/softmax/) las convierte en proporciones. Las puntuaciones se dividen entre $$\sqrt{d_k}$$, donde $$d_k$$ es la cantidad de números de una clave. Cuantos más números, mayores las puntuaciones, y sin la división una sola palabra se llevaría casi toda la atención. Hay [una página sobre esta división](/glossary/scaled-dot-product/).

Reduzcamos los vectores a dos números. El primero significará “vivo” y el segundo “se bebe”.

```python
import numpy as np

words = ["cat", "milk", "it"]
#                 animate  drinkable
key   = np.array([[3.0,    0.0],      # cat
                  [0.0,    3.0],      # milk
                  [0.5,    0.5]])     # it
value = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1.0]])

def look(query):
    scores = key @ query / np.sqrt(2)     # how well each word fits
    weights = np.exp(scores) / np.exp(scores).sum()       # softmax
    return weights, weights @ value

for ending, query in (("sleepy", [2.0, 0.0]), ("cold", [0.5, 1.5])):
    weights, _ = look(np.array(query))
    print(ending, dict(zip(words, weights.round(2).tolist())))
```

<pre class="gl-out" markdown="0"><code>sleepy {'cat': 0.96, 'milk': 0.01, 'it': 0.03}
cold {'cat': 0.1, 'milk': 0.83, 'it': 0.07}</code></pre>

En la primera línea *it* pregunta por algo vivo y da el 96% de su atención al gato. En la segunda pregunta por algo que se bebe, y el 83% va a la leche. En un modelo real cada consulta y cada clave tienen 64 números, y nadie ha anotado qué significan. Las matrices que producen consultas, claves y valores las encuentra el propio modelo mientras aprende.

## Entiende de verdad

Mire lo que hizo con el gato dormilón el modelo de la imagen de arriba. Puesto en español, le salió que el gato no se tomó la leche porque la leche tenía demasiado sueño. El pronombre miró al gato, y aun así la leche soñolienta llegó a la traducción.

La atención la calculan en este modelo 48 [cabezas](/glossary/multi-head-attention/), y la imagen muestra solo algunas. La traducción la escribe otra parte del modelo, el decodificador, que se apoya en todas las cabezas a la vez. Por eso los pesos de atención muestran de dónde sacó la información una palabra, pero no demuestran que se haya sacado de ella la conclusión correcta. Sarthak Jain y Byron Wallace lo pusieron en el título de su artículo: “La atención no es una explicación”.

## Cuánto cuesta

Cada palabra mira a todas, así que el trabajo crece como el cuadrado de la longitud.

| Longitud del texto, tokens | Pares de palabras que compara una cabeza |
|---|---|
| 100 | 10 mil |
| 1000 | 1 millón |
| 128 000 | 16 mil millones |

Por eso hay muchas maneras de abaratar la atención. [FlashAttention](/glossary/flash-attention/) calcula lo mismo por partes y con menos memoria, la [ventana deslizante](/glossary/sliding-window-attention/) solo deja mirar a las cercanas, y la [caché KV](/glossary/kv-cache/) evita calcular dos veces lo mismo.

## De dónde salió

La atención se inventó para traducir, y miraba [de la traducción al original](/glossary/cross-attention/). En 2016 Jianpeng Cheng y sus colegas de Edimburgo hicieron que una red mirara su propio texto. Un año después, los autores del [transformer](/glossary/transformer/) renunciaron a la red recurrente, que lee el texto palabra por palabra, y le confiaron el texto entero a la atención. La frase sobre el animal y la calle, en la imagen del comienzo, viene de su propio relato sobre la nueva arquitectura.
