---
layout: term
permalink: /es/glossary/grouped-query-attention/
term: grouped-query-attention
title: "Atención de consultas agrupadas"
aka: "Grouped-query attention, GQA, y su caso extremo, multi-query attention (MQA)"
seo_title: "Grouped-query attention (GQA) y cuánta memoria ahorra"
seo_description: "Cómo varias cabezas de atención comparten claves y valores, cuántos gigabytes ahorra eso en Llama 3.1 y por qué no basta con convertir un modelo ya entrenado."
answer: "La atención de un modelo de lenguaje tiene varias cabezas, y normalmente cada una tiene sus propias claves y valores. En la atención de consultas agrupadas, varias cabezas comparten un mismo juego. Así el modelo necesita varias veces menos memoria mientras escribe, y la calidad casi no cambia."
draw:
  label: "La caché KV de Llama 3.1 70B para 128 000 tokens. 336 GB con un juego por cabeza, 42 GB con ocho juegos, como en el modelo real, y 5 GB con uno solo."
  rows:
    - { name: "64 juegos", width: 100, text: "336 GB" }
    - { name: "8 juegos", width: 12.5, text: "42 GB" }
    - { name: "1 juego", width: 1.6, text: "5 GB" }
  note: "El modelo guarda las claves y los valores de todo lo leído en una memoria llamada caché KV. Las barras muestran cuánta necesita Llama 3.1 70B para una conversación de 128 000 tokens. El modelo real tiene 64 cabezas y ocho juegos de claves y valores. Las otras dos barras muestran cuánta haría falta con un juego por cabeza y con uno solo para todas."
lessons:
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "La atención de consultas agrupadas en código, y qué usan diez modelos modernos"
  - url: /blog/2026/transformer-architectures-08-kv/
    why: "Cuánta memoria ocupa la caché KV y cómo se reduce"
sources:
  - "Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). [GQA: training generalized multi-query transformer models from multi-head checkpoints](https://arxiv.org/abs/2305.13245). EMNLP."
  - "Shazeer, N. (2019). [Fast transformer decoding: one write-head is all you need](https://arxiv.org/abs/1911.02150). arXiv."
  - "Grattafiori, A., Dubey, A., Jauhri, A., et al. (2024). [The Llama 3 herd of models](https://arxiv.org/abs/2407.21783). arXiv."
near: [kv-cache, latent-attention, multi-head-attention, sliding-window-attention]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-grouped-query-attention.png
og_image_alt: "Grouped-query attention (GQA) y cuánta memoria ahorra"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Un archivo con demasiados catálogos

Imagine un archivo donde trabajan 64 investigadores y cada uno tiene su propio catálogo de las mismas cajas. Los catálogos ocupan más lugar que las cajas. Si cada ocho personas comparten un catálogo, hace falta ocho veces menos lugar, y cada una puede seguir haciendo sus propias preguntas.

Los investigadores son las [cabezas de atención](/glossary/multi-head-attention/), el catálogo son las [claves y valores](/glossary/query-key-value/), y las preguntas son las consultas. Cada cabeza sigue teniendo sus propias consultas. Las consultas de las cabezas que usan un mismo juego de claves y valores forman un grupo, y de ahí viene el nombre.

Esta es la memoria que se ahorra en modelos reales.

```python
import json
from huggingface_hub import hf_hub_download

def gigabytes(model, tokens=128_000):
    c = json.load(open(hf_hub_download(model, "config.json")))
    heads, shared = c["num_attention_heads"], c.get("num_key_value_heads", c["num_attention_heads"])
    size = c.get("head_dim") or c["hidden_size"] // heads
    cache = lambda kv: 2 * c["num_hidden_layers"] * kv * size * 2 * tokens / 1e9   # 2 bytes a number
    return heads, shared, round(cache(shared), 1), round(cache(heads), 1)

for model in ("unsloth/Meta-Llama-3.1-8B", "unsloth/Meta-Llama-3.1-70B", "Qwen/Qwen3-0.6B"):
    print(model.split("/")[1], *gigabytes(model))
```

<pre class="gl-out" markdown="0"><code>Meta-Llama-3.1-8B 32 8 16.8 67.1
Meta-Llama-3.1-70B 64 8 41.9 335.5
Qwen3-0.6B 16 8 14.7 29.4</code></pre>

Cada línea indica el modelo, el número de cabezas, el número de juegos de claves y valores, el tamaño de la caché para 128 000 tokens en gigabytes y el tamaño que tendría con un juego por cabeza. En el modelo de 70 000 millones de parámetros son 42 GB en lugar de 336. Y esa es la memoria de una sola conversación.

## Por qué el modelo también escribe más rápido

Para cada token nuevo, el modelo vuelve a leer toda la [caché KV](/glossary/kv-cache/). En ese momento hay poco que calcular, y la tarjeta gráfica pasa la mayor parte del tiempo esperando a que lleguen los datos de la memoria. Cuanto más pequeña es la caché, más corta es la espera y más rápido escribe el modelo.

## En PyTorch

```python
import torch
import torch.nn.functional as F

q = torch.randn(1, 8, 5, 16)              # eight heads with questions
k = torch.randn(1, 2, 5, 16)              # two sets of keys for all of them
v = torch.randn(1, 2, 5, 16)

group = q.shape[1] // k.shape[1]          # four heads read one set
ours = F.scaled_dot_product_attention(q, k.repeat_interleave(group, dim=1),
                                      v.repeat_interleave(group, dim=1), is_causal=True)
theirs = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
print(ours.shape, torch.allclose(ours, theirs, atol=1e-6))
```

<pre class="gl-out" markdown="0"><code>torch.Size([1, 8, 5, 16]) True</code></pre>

Aquí hay ocho cabezas y dos juegos de claves y valores. En el primer cálculo, cada juego se copia para las cuatro cabezas que lo comparten. El segundo, con `enable_gqa=True`, no necesita copias. La salida empieza con el tamaño del resultado, un texto, ocho cabezas, cinco tokens y dieciséis números para cada uno. El `True` del final significa que los resultados coinciden.

## Por qué no un solo juego para todas

Así empezó todo. En 2019 Noam Shazeer dejó un único juego para todas las cabezas y lo llamó multi-query attention, o MQA. La caché quedó lo más pequeña posible, pero la calidad bajó un poco. En 2023 Joshua Ainslie y sus colegas de Google compararon tres versiones del modelo de lenguaje T5.

| Juegos de claves y valores | Puntuación media | Segundos por ejemplo |
|---|---|---|
| uno por cabeza | 47,2 | 1,51 |
| ocho | 47,1 | 0,28 |
| uno para todas | 46,6 | 0,24 |

La puntuación es un promedio de varias tareas, como resumir, traducir y responder preguntas; cuanto más alta, mejor. Con ocho juegos el modelo es casi tan rápido como con uno y casi tan bueno como con un juego por cabeza. Por eso la mayoría de los modelos de lenguaje abiertos elige hoy un punto intermedio.

## Se puede convertir un modelo ya entrenado

En la [lección sobre los modelos de lenguaje modernos](/blog/2026/transformer-architectures-06-modern/) tomamos GPT-2 ya entrenado, agrupamos sus cabezas de dos en dos y reemplazamos las claves y los valores de cada par por su promedio. El modelo casi dejó de entender el texto. Su [perplejidad](/glossary/perplexity/), que mide cuán mal predice un texto, subió de 33 a 728. Las dos cabezas de un par buscan cosas distintas, y el promedio de sus claves no le sirve a ninguna.

Ainslie y sus colegas también partieron de un promedio, pero después siguieron entrenando el modelo con un 5% adicional del cómputo original, y la calidad volvió. Los creadores de Llama 3, Mistral y Qwen lo hacen de un modo más simple y entrenan sus modelos con grupos desde el principio.
