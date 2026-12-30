---
layout: term
permalink: /es/glossary/paged-attention/
term: paged-attention
title: "PagedAttention"
aka: "Paged attention, caché KV paginada"
seo_title: "PagedAttention, cómo caben más respuestas en memoria"
seo_description: "PagedAttention reparte la memoria de un modelo de lenguaje en páginas pequeñas a medida que crece la respuesta. Por qué cabe más gente, simulado en Python."
answer: "PagedAttention es una forma de guardar lo que un modelo de lenguaje recuerda de los textos que escribe. Para cada texto tiene una caché, tablas de números que crecen con cada palabra. Antes se reservaba de una vez espacio para el texto más largo posible, y casi todo quedaba vacío. PagedAttention corta la memoria en páginas pequeñas y las entrega una a una a medida que el texto crece. Así caben varias veces más respuestas en la misma memoria."
draw:
  label: "Cuántos textos caben a la vez en la misma memoria. 19 si se reserva espacio para el más largo, 88 con páginas de 16 tokens."
  rows:
    - { name: "para el más largo", width: 22, text: "19", rest: true }
    - { name: "páginas", width: 100, text: "88" }
  note: "Cuántos textos de 50 a 800 tokens, es decir, palabras y trozos de palabras, caben en una memoria para 40 000. Primero se reservaban 2048 para cada texto, y después se entregaban páginas de 16 según hacían falta."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Cómo se corta la caché en páginas y qué se puede calcular con eso"
sources:
  - "Kwon, W., Li, Z., Zhuang, S., et al. (2023). [Efficient memory management for large language model serving with PagedAttention](https://arxiv.org/abs/2309.06180). SOSP."
near: [kv-cache, vllm, continuous-batching, prompt-caching]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-paged-attention.png
og_image_alt: "PagedAttention, cómo caben más respuestas en memoria"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Adónde va la memoria

Cuando un modelo de lenguaje continúa un texto, necesita los números que calculó para todas las palabras anteriores. Los guarda en la [caché KV](/glossary/kv-cache/). En el modelo de lenguaje Llama 3.1 con 8000 millones de pesos, los números que aprendió, son 128 kilobytes por cada [token](/glossary/token/), una palabra o un trozo de palabra. Una respuesta de mil tokens necesita 128 megabytes.

El servidor no sabe de antemano qué longitud tendrá una respuesta. Antes reservaba espacio para la más larga, por ejemplo 2048 tokens. Si la respuesta tenía 300, el resto del espacio quedaba vacío hasta el final, y nadie más podía usarlo.

## Cómo ayudan las páginas

Los sistemas operativos resolvieron el mismo problema con la memoria de las computadoras en los años sesenta. Un programa ve un solo trozo continuo de memoria, pero en realidad está repartido en páginas pequeñas en distintos lugares, y una tabla dice dónde está cada una.

PagedAttention hace lo mismo con la caché. La memoria se corta en páginas de 16 tokens. Cuando un texto ha llenado una página, recibe otra libre, esté donde esté. Cuando la respuesta termina, todas sus páginas quedan libres a la vez. La tabla de páginas le indica al modelo dónde buscar los números.

## Cuánto más cabe

Hagamos la cuenta. Hay una memoria para 40 000 tokens y muchos textos de 50 a 800 tokens. Los colocamos uno tras otro mientras haya espacio.

```python
import math
import random

random.seed(0)
memory = 40_000                         # tokens for which the cache has room
limit, page = 2048, 16                  # the longest answer allowed and the size of a page
lengths = [random.randint(50, 800) for _ in range(1000)]    # how long the texts really are

def fits(place):                        # how many texts go into the memory
    used = count = tokens = 0
    for n in lengths:
        if used + place(n) > memory:
            break
        used, count, tokens = used + place(n), count + 1, tokens + n
    return count, tokens / memory

for name, place in (("room for the longest", lambda n: limit),
                    ("pages of 16 tokens", lambda n: math.ceil(n / page) * page)):
    count, share = fits(place)
    print(f"{name:21} {count:3} texts at once   {share:4.0%} of the memory holds something")
```

<pre class="gl-out" markdown="0"><code>room for the longest   19 texts at once    19% of the memory holds something
pages of 16 tokens     88 texts at once    98% of the memory holds something</code></pre>

*Room for the longest* es el espacio para el texto más largo, y *pages of 16 tokens*, las páginas de 16 tokens. Después aparecen cuántos textos cupieron a la vez (*texts at once*) y qué parte de la memoria guarda algo.

Si se reservan 2048 tokens para cada uno, caben 19 textos, y solo el 19% de la memoria guarda algo. Con páginas son 88 textos, y está en uso el 98%. Solo la última página de cada texto puede quedar en parte vacía, no más de 15 tokens.

En los sistemas reales era parecido. Los autores del artículo sobre PagedAttention midieron los servidores anteriores y vieron que solo entre el 20,4% y el 38,2% de la memoria de la caché contenía algo útil.

## Una página para varios textos

Las páginas tienen otra ventaja. Si cien personas hablan con un bot que tiene al principio la misma instrucción, los números de esa instrucción son iguales. Las páginas se pueden guardar una sola vez, y todas las tablas apuntarán a ellas. Cuando un texto quiere cambiar una página compartida, se hace una copia para él.

Lo mismo ayuda cuando un modelo escribe varias respuestas a una pregunta. Todo lo anterior a la primera diferencia se guarda una vez.

## Dónde se usa

Woosuk Kwon y sus colegas de la Universidad de California en Berkeley describieron el método en 2023 y construyeron sobre él el servidor [vLLM](/glossary/vllm/). Con el mismo tiempo de espera atendía entre 2 y 4 veces más peticiones que los mejores sistemas de entonces. Junto con los [lotes continuos](/glossary/continuous-batching/) se usa hoy en los servidores más populares para modelos de lenguaje.

Si aun así la memoria se acaba, el servidor aplaza una de las respuestas y da sus páginas a las demás. Los números perdidos se pueden calcular de nuevo más tarde a partir del propio texto.
