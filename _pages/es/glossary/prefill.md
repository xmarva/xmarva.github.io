---
layout: term
permalink: /es/glossary/prefill/
term: prefill
title: "Prefill"
aka: "Procesamiento del prompt, fase de prefill"
seo_title: "Prefill, qué hace un modelo antes de la primera palabra"
seo_description: "El prefill es la etapa en la que un modelo de lenguaje lee toda la petición antes de escribir. Por qué es rápida y por qué hay que esperar, medido en Python."
answer: "El prefill es la primera etapa del trabajo de un modelo de lenguaje con una petición. El modelo lee todo el prompt, el texto de la petición, y guarda los números que necesitará para la respuesta. Solo después aparece la primera palabra. Todas las palabras del prompt se procesan a la vez, así que leer es mucho más rápido que escribir. Pero cuanto más largo es el prompt, más se espera la primera palabra."
draw:
  label: "Tiempo de lectura de 400 tokens. Todos juntos 0,20 segundos, uno por uno 7,23 segundos."
  rows:
    - { name: "todos juntos", width: 3, text: "0,20 s" }
    - { name: "uno por uno", width: 100, text: "7,23 s", rest: true }
  note: "Cuánto tardó GPT-2, un modelo de lenguaje pequeño, en leer en una computadora normal un texto de 400 tokens, es decir, palabras y trozos de palabras. Primero todos a la vez y después uno tras otro."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Dos etapas de una petición y por qué el servidor las trata distinto"
sources:
  - "Pope, R., Douglas, S., Chowdhery, A., et al. (2022). [Efficiently scaling transformer inference](https://arxiv.org/abs/2211.05102). MLSys 2023."
  - "Zhong, Y., Liu, S., Chen, J., et al. (2024). [DistServe: disaggregating prefill and decoding for goodput-optimized large language model serving](https://arxiv.org/abs/2401.09670). OSDI."
near: [kv-cache, time-to-first-token, speculative-decoding, context-window]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-prefill.png
og_image_alt: "Prefill, qué hace un modelo antes de la primera palabra"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Dos etapas de una respuesta

Usted ha enviado a un modelo de lenguaje un documento largo y ha pedido un resumen. Al principio no pasa nada durante un momento, y luego las palabras aparecen una tras otra. Son dos etapas distintas.

En la primera, el prefill, el modelo lee el documento. En la segunda, que se llama decodificación, escribe la respuesta [token](/glossary/token/) a token. Un token es una palabra o un trozo de palabra.

En la segunda etapa los tokens no se pueden procesar juntos. Cada uno depende del anterior, y ese no se conoce hasta que se escribe. En la primera etapa todo el texto ya está ahí, así que no hay nada que esperar.

## Cuánto tiempo ahorra

Midámoslo. GPT-2, un modelo de lenguaje pequeño de 2019, lee un trozo del manual de Python, primero de una vez y después token a token, como hace al escribir.

```python
import time
import torch
from pydoc_data.topics import topics  # the manual that comes with Python
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
text = tokenizer("\n".join(topics.values())[:20000], return_tensors="pt").input_ids

def seconds(work):  # the best of two tries
    times = []
    for _ in range(2):
        start = time.perf_counter()
        work()
        times.append(time.perf_counter() - start)
    return min(times)

@torch.no_grad()
def together(ids):
    gpt2(ids, use_cache=True)

@torch.no_grad()
def one_by_one(ids):
    cache = None
    for i in range(ids.shape[1]):
        cache = gpt2(ids[:, i:i + 1], past_key_values=cache, use_cache=True).past_key_values

together(text[:, :50])  # to warm up
for length in (50, 150, 400):
    ids = text[:, :length]
    a, b = seconds(lambda: together(ids)), seconds(lambda: one_by_one(ids))
    print(f"{length:3} tokens   all together {a:5.2f} s   one by one {b:5.2f} s")
```

<pre class="gl-out" markdown="0"><code> 50 tokens   all together  0.06 s   one by one  0.85 s
150 tokens   all together  0.09 s   one by one  2.62 s
400 tokens   all together  0.20 s   one by one  7.23 s</code></pre>

En cada línea están la longitud del texto (*tokens*), el tiempo de lectura de una vez (*all together*) y uno por uno (*one by one*), en segundos. Con 400 tokens la diferencia es de 36 veces. Los cálculos son los mismos en ambos casos. Pero con muchas porciones pequeñas el procesador pasa más tiempo parado que con una grande, y una tarjeta gráfica está hecha justo para las grandes, así que allí la diferencia suele ser aún mayor.

También se ve que leer 400 tokens lleva más tiempo que leer 50. Con una petición del tamaño de un libro ya son segundos.

## Qué queda después del prefill

Para cada token del prompt el modelo guarda dos listas de números en cada una de sus [capas](/glossary/feed-forward/), es decir, etapas de procesamiento. Se llaman claves y valores, y el almacén se llama [caché KV](/glossary/kv-cache/). Cuando el modelo escribe la respuesta, mira el prompt a través de ese almacén y no vuelve a leer el texto.

El almacén también se puede conservar entre peticiones. Si mil preguntas empiezan con la misma instrucción, basta con leerla una vez. Esto se llama caché de prompts, y con ella el texto repetido cuesta menos y la respuesta empieza antes.

## Por qué importa

**Para esperar menos.** El tiempo hasta la primera palabra se compone sobre todo del prefill y de la espera en la cola. Si su servicio contesta despacio, mire primero la longitud del prompt.

**Para entender el precio.** Un token del prompt suele ser más barato que uno de la respuesta, porque al leer el equipo se aprovecha mejor.

**Para configurar el servidor.** Mientras el modelo lee el documento largo de alguien, las respuestas de los demás pueden detenerse. Por eso los prompts largos se cortan en partes que se leen entre los pasos de escritura, o las dos etapas se dan a computadoras distintas.

## Otro significado

La palabra *prefill* también se usa para otra cosa, cuando un desarrollador escribe el comienzo de la respuesta en lugar del modelo. Por ejemplo, si la respuesta empieza con una llave de apertura, lo más probable es que el modelo continúe en el formato JSON, la forma habitual de anotar datos para los programas.
