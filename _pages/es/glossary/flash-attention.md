---
layout: term
permalink: /es/glossary/flash-attention/
term: flash-attention
title: "FlashAttention"
aka: "flash_attention_2, atención que ahorra memoria"
seo_title: "FlashAttention, cómo funciona y cómo activarlo"
seo_description: "Cómo calcula FlashAttention la atención por partes sin guardar toda la tabla, por qué es más rápido y cómo activarlo en PyTorch y transformers."
answer: "FlashAttention es una forma de calcular la atención común más rápido y con menos memoria. Recorre la tabla de puntuaciones de la atención en partes pequeñas y nunca la guarda entera. El resultado es el mismo que con el cálculo habitual."
draw:
  label: "La tabla de puntuaciones de la atención dividida en partes. Las diez partes de la diagonal y de debajo se calculan una tras otra; las seis de arriba se omiten."
  cells:
    - { cells: ["+1", "-", "-", "-"] }
    - { cells: ["+2", "+3", "-", "-"] }
    - { cells: ["+4", "+5", "+6", "-"] }
    - { cells: ["+7", "+8", "+9", "+10"] }
  note: "La tabla de puntuaciones de la atención, dividida en partes. Los números indican el orden de cálculo, y en la memoria hay solo una parte a la vez. Las partes vacías corresponden a palabras que vienen después en el texto. Cuando el modelo escribe, esas palabras todavía no existen, así que esas partes se omiten."
lessons:
  - url: /blog/2026/transformer-architectures-09-long/
    why: "El cálculo de la atención por partes en PyTorch, con comprobación"
  - url: /blog/2025/inference-optimization/
    why: "En qué se van el tiempo y la memoria cuando responde un modelo"
sources:
  - "Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). [FlashAttention: fast and memory-efficient exact attention with IO-awareness](https://arxiv.org/abs/2205.14135). NeurIPS."
  - "Dao, T. (2023). [FlashAttention-2: faster attention with better parallelism and work partitioning](https://arxiv.org/abs/2307.08691). arXiv."
  - "Shah, J., Bikshandi, G., Zhang, Y., Thakkar, V., Ramani, P., & Dao, T. (2024). [FlashAttention-3: fast and accurate attention with asynchrony and low-precision](https://arxiv.org/abs/2407.08608). NeurIPS."
  - "Zadouri, T., Hoehnerbach, M., Shah, J., Liu, T., Thakkar, V., & Dao, T. (2026). [FlashAttention-4: algorithm and kernel pipelining co-design for asymmetric hardware scaling](https://arxiv.org/abs/2603.05451). arXiv."
  - "Rabe, M. N., & Staats, C. (2021). [Self-attention does not need O(n²) memory](https://arxiv.org/abs/2112.05682). arXiv."
near: [scaled-dot-product, linear-attention, kv-cache, memory-wall]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-flash-attention.png
og_image_alt: "FlashAttention, cómo funciona y cómo activarlo"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Una tabla que no cabe en la memoria

Para cada token el modelo calcula una [consulta, una clave y un valor](/glossary/query-key-value/). La atención compara la consulta de cada token con las claves de todos los demás y da una puntuación a cada par. El resultado es una tabla grande. Con el doble de tokens, la tabla es cuatro veces mayor.

La atención de una capa tiene varias [cabezas](/glossary/multi-head-attention/), cada una con su propia tabla. Calculemos el tamaño de todas las tablas de una capa de 32 cabezas.

```python
for tokens in (2_048, 8_192, 32_768, 131_072):
    scores = tokens ** 2 * 2 * 32 / 1e9        # two bytes a number, 32 heads, one layer
    result = tokens * 4096 * 2 / 1e9           # what the layer hands on
    print(f"{tokens:,} tokens: {scores:,.1f} GB of scores, {result:.2f} GB of result")
```

<pre class="gl-out" markdown="0"><code>2,048 tokens: 0.3 GB of scores, 0.02 GB of result
8,192 tokens: 4.3 GB of scores, 0.07 GB of result
32,768 tokens: 68.7 GB of scores, 0.27 GB of result
131,072 tokens: 1,099.5 GB of scores, 1.07 GB of result</code></pre>

Cada línea indica la longitud del texto, el tamaño de todas las puntuaciones (scores) y el tamaño del resultado que la capa pasa a la siguiente (result). Con 131 072 tokens, las puntuaciones ocuparían más de mil gigabytes, y el resultado ocupa alrededor de uno. Sin embargo, cada puntuación se necesita solo un instante. Se convierte en una proporción, el valor del token se multiplica por ella y no vuelve a usarse.

## Por qué es más rápido por partes

Una tarjeta gráfica tiene dos tipos de memoria. La grande contiene decenas de gigabytes, pero es lenta, y la tarjeta a menudo tiene que esperarla. La pequeña está en el propio chip. Es unas diez veces más rápida, pero en ella cabe muy poco.

FlashAttention divide la tabla en partes que caben en la memoria rápida. Carga unas pocas consultas y claves, calcula una parte de la tabla, suma lo obtenido al resultado y pasa a la parte siguiente. Las operaciones son las mismas que antes, pero hay que traer y llevar muchos menos datos de la memoria lenta.

## Cómo calcular softmax por partes

Las puntuaciones deben convertirse en proporciones, y de eso se encarga [softmax](/glossary/softmax/). Eleva el número *e* a cada puntuación y divide el resultado entre la suma de esas potencias en toda la fila. Para que las potencias no sean demasiado grandes, antes se resta de todas las puntuaciones la mayor. Por eso hacen falta la puntuación mayor de la fila y la suma de toda la fila.

Cuando la tabla se calcula por partes, en cada momento solo hay un trozo de la fila. Por eso FlashAttention recuerda la puntuación mayor y la suma de lo que ya recorrió. Si en la parte siguiente aparece una puntuación mayor, corrige la suma y continúa.

```python
import math

def one_pass(scores, values):
    top, total, answer = -math.inf, 0.0, 0.0
    for score, value in zip(scores, values):
        new = max(top, score)
        shrink, weight = math.exp(top - new), math.exp(score - new)   # a new maximum rescales the past
        total = total * shrink + weight
        answer = answer * shrink + weight * value
        top = new
    return round(answer / total, 4)

def three_passes(scores, values):
    top = max(scores)
    total = sum(math.exp(score - top) for score in scores)
    return round(sum(math.exp(score - top) * value for score, value in zip(scores, values)) / total, 4)

scores = [3.0, 1.0, 4.0, 1.0, 5.0]
values = [10.0, 20.0, 30.0, 40.0, 50.0]
print(one_pass(scores, values))
print(three_passes(scores, values))
```

<pre class="gl-out" markdown="0"><code>41.2305
41.2305</code></pre>

Las dos funciones reciben las puntuaciones de cinco tokens y sus valores, y suman los valores en las proporciones necesarias. La función `one_pass` recorre los tokens una vez y corrige por el camino lo acumulado. La función `three_passes` busca primero la puntuación mayor, después la suma y después la respuesta, así que los recorre tres veces. Las respuestas son iguales.

## Cuánto tiempo ahorra

La diferencia se nota incluso en una computadora portátil sin tarjeta gráfica. En este ejemplo hay 8000 tokens y cuatro cabezas.

```python
import time
import torch
import torch.nn.functional as F

torch.manual_seed(0)
q, k, v = (torch.randn(1, 4, 8000, 64) for _ in range(3))        # four heads, 8,000 tokens

start = time.time()
scores = q @ k.transpose(-1, -2) / 64 ** 0.5
scores.masked_fill_(torch.ones(8000, 8000, dtype=torch.bool).triu(1), float("-inf"))
by_hand = scores.softmax(-1) @ v                                 # the whole matrix in memory
middle = time.time()
by_tiles = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print(f"{middle - start:.1f} s by the formula, {time.time() - middle:.1f} s by tiles")
print("same answer:", torch.allclose(by_hand, by_tiles, atol=1e-5))
```

<pre class="gl-out" markdown="0"><code>1.4 s by the formula, 0.1 s by tiles
same answer: True</code></pre>

El primer número es cuántos segundos tardó el cálculo con la fórmula (by the formula), con toda la tabla en la memoria. El segundo es el tiempo de la función de PyTorch, que trabaja por partes (by tiles). Las respuestas coinciden, y la segunda forma tardó unas diez veces menos.

## Cómo activarlo

Lo más probable es que ya le esté funcionando. En PyTorch lo elige la función `F.scaled_dot_product_attention`, si la tarjeta gráfica y el formato de los números lo permiten. La biblioteca `transformers` llama a esa función de forma predeterminada. Las versiones más recientes se publican como una biblioteca aparte, `flash-attn`. Para usarla, instálela y cargue el modelo con `attn_implementation="flash_attention_2"`.

Hay un inconveniente. Como la tabla no se guarda, no se puede ver. Si quiere saber a qué palabras atiende el modelo, cárguelo con `attn_implementation="eager"` y pase `output_attentions=True` al llamarlo. Funcionará más despacio, pero devolverá las proporciones de atención.

## Las versiones

| Versión | Año | Qué hay de nuevo |
|---|---|---|
| 1 | 2022 | cálculo por partes, en GPT-2 hasta 7,6 veces más rápido que la atención de PyTorch de entonces |
| 2 | 2023 | el trabajo se reparte mejor entre las partes del chip; alrededor del doble de rápida que la primera |
| 3 | 2024 | hecha para las tarjetas H100 de NVIDIA; entre 1,5 y 2 veces más rápida que la segunda |
| 4 | 2026 | hecha para las tarjetas de NVIDIA de la generación Blackwell |

FlashAttention no reduce la cantidad de operaciones. Un texto el doble de largo sigue exigiendo cuatro veces más. Si el problema es ese, pueden ayudar [la atención lineal](/glossary/linear-attention/) o [la ventana deslizante](/glossary/sliding-window-attention/).
