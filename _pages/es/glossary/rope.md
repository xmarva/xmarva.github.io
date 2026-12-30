---
layout: term
permalink: /es/glossary/rope/
term: rope
title: "RoPE"
aka: "Rotary position embedding, posiciones rotatorias"
seo_title: "RoPE, cómo funcionan las posiciones rotatorias"
seo_description: "Cómo indica RoPE el orden de las palabras a un modelo girando vectores. Manecillas que usted puede mover, la fórmula en palabras sencillas, código en PyTorch."
answer: "RoPE le indica a un modelo de lenguaje en qué lugar del texto está cada palabra. Antes de comparar dos palabras, el modelo forma una lista de números para cada una. RoPE toma esos números de dos en dos, trata cada par como la manecilla de un reloj y la gira. Cuanto más lejos del comienzo del texto está la palabra, más giradas están sus manecillas. Así, el resultado de la comparación depende de las propias palabras y de la distancia entre ellas. El nombre abrevia rotary position embedding."
play:
  fast: "Par rápido"
  middle: "Par medio"
  slow: "Par lento"
  between: "entre las manecillas"
  place: "Lugar de la primera palabra"
  apart: "Distancia a la segunda"
  label: "Tres esferas de reloj con dos manecillas cada una. Una manecilla es de la primera palabra y la otra, de la segunda."
  note: "Tres pares de números de dos palabras, dibujados como manecillas de reloj. La manecilla de color es de la primera palabra y la gris, de la segunda. Mueva la primera palabra por el texto. Las dos manecillas giran y el ángulo entre ellas no cambia. Luego cambie la distancia, y el ángulo también cambiará."
lessons:
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "RoPE en código, comprobado con la fórmula de Llama"
  - url: /blog/2026/transformer-architectures-09-long/
    why: "Qué les pasa a los ángulos en un texto demasiado largo"
sources:
  - "Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). [RoFormer: enhanced transformer with rotary position embedding](https://arxiv.org/abs/2104.09864). arXiv."
  - "Touvron, H., Lavril, T., Izacard, G., et al. (2023). [LLaMA: open and efficient foundation language models](https://arxiv.org/abs/2302.13971). arXiv."
  - "Wang, P., Bai, S., Tan, S., et al. (2024). [Qwen2-VL: enhancing vision-language model’s perception of the world at any resolution](https://arxiv.org/abs/2409.12191). arXiv."
near: [positional-encoding, yarn, query-key-value, context-window]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-rope.png
og_image_alt: "RoPE, cómo funcionan las posiciones rotatorias"
last_modified_at: 2026-12-29
---

{% include glossary/rope.liquid %}

## Por qué hay que indicar el orden

En un modelo de lenguaje las palabras reciben información unas de otras gracias a la [atención](/glossary/self-attention/). Es un paso en el que cada palabra se compara con las demás y toma información de las que mejor le convienen. La atención por sí sola no nota el orden de las palabras. Para ella, *el perro mordió al cartero* y *el cartero mordió al perro* son el mismo conjunto de palabras.

En los primeros [transformers](/glossary/transformer/), las redes en que se basan los modelos de lenguaje, el lugar de la palabra [se sumaba a su vector](/glossary/positional-encoding/), la lista de números que la describe. RoPE no toca ese vector. Hace falta más tarde, en el momento de comparar dos palabras.

Para la comparación, el modelo calcula a partir del vector de cada palabra otras dos listas de números, [una consulta y una clave](/glossary/query-key-value/). La consulta dice qué busca la palabra, y la clave, por qué rasgo pueden encontrarla las demás. RoPE gira ambas.

## Cómo se pueden girar unos números

Supongamos que una consulta tiene 64 números. Los dividimos en 32 pares. Dos números son las coordenadas de un punto en un plano, así que cada par se puede dibujar como una manecilla. Para la palabra que está en el lugar $$m$$, la manecilla número $$i$$ gira el ángulo

$$m \cdot \theta_i, \qquad \theta_i = b^{-2i/d}.$$

Aquí $$\theta_i$$ es la velocidad de la manecilla, es decir, el ángulo que avanza con cada palabra. Depende del número del par $$i$$, que se cuenta desde cero, de la longitud de la lista $$d$$ y del número $$b$$, llamado base. La base se elige una sola vez para todo el modelo, y a menudo es 10 000.

La fórmula da el ángulo en radianes, y un radián son unos 57 grados. En la primera manecilla $$i$$ es cero y la velocidad es uno, así que avanza 57 grados con cada palabra. La última, con el número 31, avanza menos de una centésima de grado.

## Por qué solo importa la distancia

Para comparar una consulta con una clave, el modelo multiplica el primer número de una por el primero de la otra, el segundo por el segundo, y así sucesivamente, y suma los productos. En un par, el resultado depende de la longitud de las dos manecillas y del ángulo entre ellas. Si las dos palabras se mueven cien lugares hacia adelante, las dos manecillas giran el mismo ángulo adicional, y el ángulo entre ellas queda como estaba.

```python
import torch

def rope(vector, place, base=10_000):
    d = len(vector)
    # one angle for each pair of numbers
    angle = place * base ** (-torch.arange(0, d, 2) / d)
    x, y = vector[0::2], vector[1::2]
    turned = (x * angle.cos() - y * angle.sin(),
              x * angle.sin() + y * angle.cos())
    return torch.stack(turned, -1).flatten()

torch.manual_seed(0)
query, key = torch.randn(64), torch.randn(64)
for i, j in [(5, 2), (105, 102), (1005, 1002), (5, 4)]:
    print(f"places {i} and {j}, score {rope(query, i) @ rope(key, j):.3f}")
```

<pre class="gl-out" markdown="0"><code>places 5 and 2, score -8.281
places 105 and 102, score -8.281
places 1005 and 1002, score -8.281
places 5 and 4, score -11.456</code></pre>

La consulta y la clave son aleatorias, y *score* es el resultado de compararlas. En las tres primeras líneas las palabras están a tres lugares de distancia, y el resultado es el mismo al comienzo del texto y mil palabras después. En la última línea las palabras son vecinas, y el resultado es otro.

Por eso al modelo le basta con aprender una vez qué significa «la palabra anterior» o «tres palabras atrás», y le servirá en cualquier parte del texto.

## Por qué las manecillas tienen velocidades distintas

La primera manecilla da una vuelta en unas seis palabras. Distingue muy bien las palabras vecinas, pero después de seis palabras vuelve casi al mismo punto, y dos palabras a esa distancia le parecen casi iguales. La última manecilla de nuestro ejemplo necesita 47 117 palabras para dar una vuelta. Apenas nota a las vecinas, pero distingue el comienzo de un capítulo de su final. En un reloj, el segundero y la manecilla de las horas se reparten el trabajo de la misma manera.

La base decide qué tan lenta será la manecilla más lenta. Cuanto más largos son los textos, mayor es la base que se suele elegir. En la tabla, la longitud de los textos se mide en tokens, es decir, en palabras y trozos de palabras. En los tres modelos una consulta tiene 128 números, el doble que en nuestro ejemplo, y por eso, con la misma base de 10 000, la manecilla más lenta de Llama 2 es un poco más lenta que la nuestra.

| Modelo | Longitud de los textos en el entrenamiento | Base | Una vuelta de la manecilla más lenta |
|---|---|---|---|
| Llama 2 7B | 4096 tokens | 10 000 | 54 mil tokens |
| Llama 3 8B | 8192 tokens | 500 000 | 2,6 millones de tokens |
| Qwen3 8B | 32 768 tokens | 1 000 000 | 5,1 millones de tokens |

## Qué queda sin girar

Cada palabra tiene además una tercera lista de números, el valor. Contiene lo que la palabra comunica a las demás cuando la comparación ha mostrado que les conviene. RoPE no toca esta lista, porque el lugar de la palabra solo hace falta para la comparación.

RoPE tampoco se usa cuando las palabras de un texto se comparan con las de otro, como en un traductor que relaciona una frase rusa con una inglesa. La distancia entre la quinta palabra de una y la tercera de la otra no significa nada.

## Un error al pasar un modelo a otro programa

Hay dos maneras de formar los pares. En nuestro código forman un par los vecinos, el primer número con el segundo y el tercero con el cuarto. La biblioteca de Hugging Face, con la que se suelen ejecutar los modelos abiertos, une la primera mitad de la lista con la segunda, así que en una lista de 64 números el primero va con el trigésimo tercero.

Las dos maneras funcionan igual de bien si el modelo se entrena y se ejecuta con la misma. Pero puede ocurrir que los pesos del modelo, es decir, los números que aprendió, vengan de un programa y el código, de otro. Entonces no habrá ningún mensaje de error, y las respuestas serán mucho peores.

Lo probamos con el pequeño modelo de lenguaje Pythia-160m. Su error al predecir el token siguiente subió de 2,54 a 5,38. El primer número significa que el modelo duda como si eligiera entre trece tokens igual de probables, y el segundo, como si eligiera entre doscientos. Por eso el script que convierte los pesos de Llama al formato de Hugging Face también cambia de orden los números.

## Dónde se usa

RoPE lo propusieron en 2021 Jianlin Su y sus colegas. Hoy se usa en Llama, Mistral, Qwen, DeepSeek y gpt-oss.

También sirve para imágenes. Para el modelo, una imagen se corta en pequeños cuadrados, y cada uno tiene una fila y una columna. Por eso en el modelo Qwen2-VL una parte de las manecillas gira según la fila, otra según la columna y una tercera según el momento, si se trata de un video. Lo construimos en la [lección sobre modelos que ven](/blog/2026/transformer-architectures-13-vlm/).

Con todo, RoPE no permite leer textos de cualquier longitud. En un texto mucho más largo que los del entrenamiento, las manecillas lentas llegan a ángulos que el modelo nunca ha visto, y predice mucho peor la palabra siguiente. Cómo se corrige esto se cuenta en la página sobre [YaRN](/glossary/yarn/).
