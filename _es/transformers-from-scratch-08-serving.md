---
layout: post
lang: es
permalink: /es/blog/2026/transformers-from-scratch-08-serving/
title: "Un Transformer detrás de FastAPI y bajo carga"
date: 2025-11-21 17:00:00
last_updated: 2026-11-02
description: "Ponemos el traductor detrás de una API y medimos cuánto espera la gente. Caché KV, un int8 que no compensa, lotes dinámicos y teoría de colas."
tags: [transformers-from-scratch, fastapi, inference, load-testing, queueing-theory]
categories: [machine-learning, system-design]
thumbnail: /assets/posts/tfs/08/es/cover.png
og_image: https://modelsofmind.com/assets/posts/tfs/08/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Transformers desde cero hasta producción</strong> · lección 8 de 10 · <a href="/teaching/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformers-from-scratch-08-serving-under-load">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformers-from-scratch/blob/main/notebooks/colab/08_serving.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformers-from-scratch">código en GitHub</a></p>

En noviembre de 2006 Greg Linden, el creador de las recomendaciones de Amazon, dio una charla en Stanford. En una diapositiva se leía «+100 ms → −1% de ventas en Amazon» y, al lado, «+500 ms → −20% de tráfico en Google»<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Linden, G. (2006). Make Data Useful, a talk at Stanford. The slide with Amazon&#x27;s 100 ms and Google&#x27;s 500 ms.">1</a>]</sup>.

Desde entonces las dos líneas se citan sin descanso y casi siempre sin la letra pequeña. La página lenta de Google traía además treinta resultados en lugar de diez, así que el experimento midió también el efecto de una página más pesada.

Tres años después Google hizo un experimento bien controlado. Retrasó las búsquedas entre 100 y 400 ms, y la gente buscó entre un 0,2 y un 0,6% menos<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Brutlag, J. (2009). Speed Matters for Google Web Search. Google.">2</a>]</sup>. El efecto es menor que en la leyenda, pero existe.

Falta la otra mitad de la historia, lo que pasa cuando mucha gente pregunta a la vez. Una solicitud que por sí sola se resuelve enseguida puede quedarse esperando detrás de otras, y al usuario le da igual si el tiempo se fue en la cola o en el cálculo. Además, las solicitudes lentas pesan más de lo que su número haría pensar.

Dean y Barroso hicieron la cuenta en su artículo sobre los servidores de Google. Si para contestar a un usuario hay que preguntar a cien servidores y cada uno es lento una vez de cada cien, el 63% de los usuarios tendrá que esperar a alguno lento<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Dean, J., Barroso, L. A. (2013). The Tail at Scale. Communications of the ACM 56(2).">3</a>]</sup>. Por eso aquí, además de la media, mediremos las solicitudes más lentas.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/08/es/hero-light.png" width="760" alt="Cuantos más servidores intervienen en una respuesta, más a menudo toca esperar a uno lento. Proporción de solicitudes lentas según el número de servidores, cuando cada uno es lento una vez de cada cien: 1% con un servidor, alrededor del 10% con diez, 63% con cien" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/08/es/hero-dark.png" width="760" alt="Cuantos más servidores intervienen en una respuesta, más a menudo toca esperar a uno lento. Proporción de solicitudes lentas según el número de servidores, cuando cada uno es lento una vez de cada cien: 1% con un servidor, alrededor del 10% con diez, 63% con cien" loading="lazy">

Vamos a poner perevod, nuestro traductor, detrás de una API HTTP y a medirlo en las condiciones en que lo usará la gente, es decir, bajo carga. Por el camino lo haremos varias veces más rápido sin cambiar ni una traducción, probaremos un truco famoso que aquí no compensa y averiguaremos por qué la latencia depende mucho más de la cola que del modelo.

**Qué vamos a hacer**

1. Cronometrar un traductor de verdad y el nuestro, y ver en qué se va el tiempo de una traducción.
2. Llevar la caché KV de la lección 5 a la búsqueda en haz de perevod y comprobar que no cambia ninguna traducción.
3. Probar la cuantización int8, comprobar con mediciones que a este modelo no le sirve y entender por qué.
4. Montar un servicio con FastAPI, enviarle solicitudes como lo harían los usuarios de verdad y comparar las curvas con la teoría de colas.
5. Añadir lotes dinámicos y una página de Gradio, y publicar perevod 0.2.0.

**Qué hace falta**: una CPU, como en la lección 7; bastan las sesiones gratuitas de CPU de Kaggle. Se descargan opus-mt (300 MB), para comparar, y el modelo de la lección 7 (40 MB). Todo tarda alrededor de un cuarto de hora, y dos tercios se van en las pruebas de carga, que transcurren en tiempo real y no se pueden acelerar.

En su propia máquina podrá abrir además el servicio en el navegador; en Kaggle y en Colab es el notebook el que le envía las solicitudes, desde Python.

## Preparativos
{: id="setup"}

Un pequeño paquete auxiliar, `tfs`, dibuja los gráficos y los tokens coloreados del curso y sabe dónde se ejecuta el notebook (en Kaggle, en Colab o en su máquina). Todo lo que la lección enseña está escrito en el propio notebook.

```python
import importlib.util
import subprocess
import sys

TFS = "git+https://github.com/mlsamurai/transformers-from-scratch@main"
if importlib.util.find_spec("tfs") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", TFS])

from tfs import env
from tfs.viz import table, token_chips, use_course_style

env.quiet()  # no progress bars or environment warnings in the outputs
SEED = 42
env.seed_everything(SEED)
COLORS = use_course_style()
WORK_DIR = env.work_dir()
```

```python
import asyncio
import math
import os
import random
import shutil
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

for package in ["sacrebleu", "httpx"]:  # Kaggle has them, Colab may not
    if importlib.util.find_spec(package) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])
import httpx
import sacrebleu

print("CPU cores Python sees:", os.cpu_count())
print("threads PyTorch uses:", torch.get_num_threads())
```

<pre class="tfs-printed" markdown="0"><code>CPU cores Python sees: 4
threads PyTorch uses: 2</code></pre>

## 1. Cuánto tarda una traducción
{: id="1-how-long-a-translation-takes"}

Empecemos por un modelo serio en esta misma máquina. opus-mt-en-ru, la referencia del curso, es un Transformer de la familia Marian con seis capas de codificador y seis de decodificador, entrenado con millones de pares de frases. Traducirá las frases de una en una, como le irían llegando a un servicio, con la búsqueda en haz que trae por defecto:

```python
from transformers import MarianMTModel, MarianTokenizer

OPUS = "Helsinki-NLP/opus-mt-en-ru"
opus_tokenizer = MarianTokenizer.from_pretrained(OPUS)
opus = MarianMTModel.from_pretrained(OPUS).eval()

DATA_REVISION = "540be5b93bf77cd0846b02d55f2558a5596887a9"
test_path = hf_hub_download("xmarva/tfs-tatoeba-en-ru", "data/test.parquet",
                            repo_type="dataset", revision=DATA_REVISION)
test = pd.read_parquet(test_path)
probe = list(test.sample(30, random_state=SEED).en)


@torch.inference_mode()
def opus_translate(sentence):
    batch = opus_tokenizer([sentence], return_tensors="pt")
    output = opus.generate(**batch, num_beams=4, max_new_tokens=128)
    return opus_tokenizer.decode(output[0], skip_special_tokens=True)


def latencies(translate, sentences):
    times = []
    for sentence in sentences:
        start = time.perf_counter()
        translate(sentence)
        times.append(time.perf_counter() - start)
    return np.array(times)


opus_times = latencies(opus_translate, probe)
n_opus = sum(parameter.numel() for parameter in opus.parameters())
print(f"opus-mt: {n_opus / 1e6:.0f}M parameters, "
      f"median {np.median(opus_times) * 1000:.0f} ms per sentence")
```

<pre class="tfs-printed" markdown="0"><code>opus-mt: 77M parameters, median 264 ms per sentence</code></pre>

Y ahora perevod, el paquete de la lección 7. El código está en el repositorio del curso. Clonamos la versión publicada, por su etiqueta, y solo la carpeta `perevod/`, para que ocupe poco. En ella trabajaremos toda la lección:

```python
REPO = WORK_DIR / "course"
shutil.rmtree(REPO, ignore_errors=True)
URL = "https://github.com/mlsamurai/transformers-from-scratch"
QUIET = ["-c", "advice.detachedHead=false"]
subprocess.run(["git", *QUIET, "clone", "-q", "--depth", "1", "--branch", "perevod-v0.1.0",
                "--filter=blob:none", "--sparse", URL, str(REPO)], check=True)
subprocess.run(["git", "sparse-checkout", "set", "perevod"], cwd=REPO, check=True)
os.chdir(REPO)


def write(path, text):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text.lstrip("\n"), encoding="utf-8")


!{sys.executable} -m pip install -q ./perevod
importlib.invalidate_caches()

import perevod
from perevod import Translator

translator = Translator.from_pretrained(device="cpu")
n_ours = sum(parameter.numel() for parameter in translator.model.parameters())
ours_times = latencies(translator, probe)
print(f"perevod {perevod.__version__}: {n_ours / 1e6:.1f}M parameters, "
      f"median {np.median(ours_times) * 1000:.0f} ms")
```

<pre class="tfs-printed" markdown="0"><code>  Installing build dependencies ... done
  Getting requirements to build wheel ... done
  Preparing metadata (pyproject.toml) ... done
  Building wheel for perevod (pyproject.toml) ... done
perevod 0.1.0: 9.6M parameters, median 73 ms</code></pre>

El nuestro es ocho veces más pequeño y tres veces y media más rápido. ¿Por qué no ocho? Porque el `generate` de opus-mt lleva una caché KV, el truco de la lección 5, y perevod 0.1.0 todavía no. Se la añadiremos en la sección 3.

Una frase en menos de una décima de segundo parece un buen resultado, pero hay dos problemas.

El primero es que el tiempo depende de la longitud de la frase, y la sección siguiente muestra hasta qué punto. El segundo es que un servicio no traduce una sola frase: tiene que atender todo lo que recibe, y en el momento en que lo recibe. De las consecuencias se ocupa la sección 7.

## 2. En qué se va el tiempo de una traducción
{: id="2-where-a-translation-spends-its-time"}

Una traducción son dos cálculos muy distintos. El codificador lee la frase inglesa una sola vez, con todas las posiciones en paralelo.

El decodificador escribe la frase rusa token a token, y cada token exige otra pasada. Cronometremos los dos con una frase larga, paso a paso:

```python
from perevod import decoding

model, tokenizer = translator.model, translator.tokenizer
LONG = ("The European Central Bank raised interest rates by a quarter of a percentage "
        "point on Thursday, citing persistent inflation in the services sector.")
src = torch.tensor([decoding.source_ids(tokenizer, LONG, model.config.max_len)])
pad_id, bos, eos = decoding.special_ids(tokenizer)

with torch.inference_mode():
    start = time.perf_counter()
    memory = model.encode(src)
    encode_ms = (time.perf_counter() - start) * 1000
    written = torch.full((1, 1), bos)
    plain_steps = []
    for _ in range(100):  # past the end of the translation too: only the clock matters here
        start = time.perf_counter()
        next_id = model.decode(written, memory, src)[:, -1].argmax(dim=-1)
        plain_steps.append((time.perf_counter() - start) * 1000)
        written = torch.cat([written, next_id[:, None]], dim=1)
print(f"encoder: {encode_ms:.1f} ms for {src.shape[1]} tokens")
print(f"decoder step 1: {plain_steps[0]:.1f} ms, step 100: {plain_steps[99]:.1f} ms")
```

<pre class="tfs-printed" markdown="0"><code>encoder: 6.6 ms for 39 tokens
decoder step 1: 5.4 ms, step 100: 16.5 ms</code></pre>

El codificador lee todos los tokens ingleses más o menos en el tiempo de un solo paso del decodificador. Cada token ruso cuesta un paso, de modo que casi todo el tiempo se va en el decodificador. Además, los pasos se alargan a medida que crece la traducción.

Al decodificador se le entrega cada vez todo lo escrito hasta el momento, y por eso en cada paso vuelve a calcular las posiciones anteriores para puntuar la siguiente. El paso $$t$$ procesa $$t$$ posiciones, y una traducción de $$T$$ tokens procesa

$$1 + 2 + \dots + T = \frac{T(T+1)}{2}$$

posiciones en total. Si la frase es el doble de larga, las posiciones se multiplican por cuatro. Aquí el tiempo crece menos que eso. El paso 100 procesa cien veces más posiciones que el paso 1 y solo tarda el triple, porque una única secuencia corta deja la CPU casi ociosa y lo que más pesa es el costo fijo de cada llamada.

La búsqueda en haz procesa a la vez cuatro hipótesis de cada frase del lote, y ahí lo que más pesa es el número de posiciones, como mediremos en la sección siguiente.

Este problema ya apareció en la lección 5, donde lo resolvimos para la decodificación voraz con una **caché KV**. perevod 0.1.0 salió sin ella porque en la lección 7 pasamos al paquete la decodificación más sencilla. La búsqueda en haz, que es la que el paquete usa por defecto, nunca ha tenido caché.

## 3. La caché KV entra en el paquete
{: id="3-the-kv-cache-in-the-package"}

Un repaso rápido de la lección 5. En el paso $$t$$ la consulta del token nuevo necesita las claves y los valores de todas las posiciones anteriores. Una vez calculados ya no cambian, así que los guardamos capa por capa y calculamos solo los del token nuevo. Las claves y los valores de la atención cruzada salen únicamente del texto original y se calculan una vez por frase.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/08/es/kv-step-light.png" width="760" alt="Con caché, el quinto paso trabaja sobre un solo token. Sin ella, el decodificador recorre los cinco y vuelve a calcular las claves y los valores de los cuatro primeros. Con ella, procesa solo el quinto, añade su clave y su valor a la caché y atiende a los cinco" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/08/es/kv-step-dark.png" width="760" alt="Con caché, el quinto paso trabaja sobre un solo token. Sin ella, el decodificador recorre los cinco y vuelve a calcular las claves y los valores de los cuatro primeros. Con ella, procesa solo el quinto, añade su clave y su valor a la caché y atiende a los cinco" loading="lazy">

La búsqueda en haz trae una complicación que en la lección 5 no existía. Después de cada paso el haz se elige de nuevo, y una hipótesis puede dejar dos descendientes y otra, ninguno.

Cada hipótesis que sobrevive prolonga una del paso anterior, su madre, de modo que en la caché le corresponde la fila de esa madre. Antes del paso siguiente, la caché se reordena según ese parentesco:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/08/es/beam-reorder-light.png" width="760" alt="La caché sigue a las hipótesis que sobreviven. Búsqueda en haz con un haz de tres: después de un paso, las tres mejores continuaciones salen de las filas 0, 0 y 2 de la caché, porque la hipótesis de la fila 1 quedó fuera del haz y la de la fila 0 tuvo dos hijas. La caché se recompone con el índice [0, 0, 2], y así la fila de cada hipótesis nueva contiene las claves y los valores de su madre" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/08/es/beam-reorder-dark.png" width="760" alt="La caché sigue a las hipótesis que sobreviven. Búsqueda en haz con un haz de tres: después de un paso, las tres mejores continuaciones salen de las filas 0, 0 y 2 de la caché, porque la hipótesis de la fila 1 quedó fuera del haz y la de la fila 0 tuvo dos hijas. La caché se recompone con el índice [0, 0, 2], y así la fila de cada hipótesis nueva contiene las claves y los valores de su madre" loading="lazy">

Este es el nuevo `decoding.py` de perevod. Las funciones auxiliares del principio son las de la lección 7:

```python
%%writefile perevod/src/perevod/decoding.py
# Greedy decoding and beam search of lesson 3, batched as in lesson 4, with lesson 5's KV
# cache: every step feeds the decoder only the newest token. A source longer than the
# model's positions is cut to fit, instead of failing inside the model.

import torch
import torch.nn.functional as F

from .model import apply_rope


def special_ids(tokenizer):
    pad_id = tokenizer.token_to_id("<pad>")
    return pad_id, tokenizer.token_to_id("<bos>"), tokenizer.token_to_id("<eos>")


def source_ids(tokenizer, sentence, limit):
    return tokenizer.encode(sentence).ids[:limit]


def pad(sequences, pad_id, device):
    longest = max(len(ids) for ids in sequences)
    batch = torch.full((len(sequences), longest), pad_id, device=device)
    for row, ids in enumerate(sequences):
        batch[row, : len(ids)] = torch.tensor(ids, device=device)
    return batch


def batches(sources, batch_size):
    # sentences in batches of similar length, so that little of a batch is padding
    order = sorted(range(len(sources)), key=lambda i: len(sources[i]))
    return [order[start : start + batch_size] for start in range(0, len(order), batch_size)]


def length_penalty(length, alpha=0.6):
    # Wu et al. (2016): ((5 + |y|) / 6) ** alpha
    return ((5 + length) / 6) ** alpha
```

<pre class="tfs-printed" markdown="0"><code>Overwriting perevod/src/perevod/decoding.py</code></pre>

`attend` es una subcapa de atención para el último token. Trabaja con los módulos `Attention` del propio modelo, así que los pesos son los mismos y lo único nuevo es el orden de las operaciones.

En la autoatención aplica la rotación de RoPE a la consulta y a la clave recién calculadas y añade la clave y el valor a la caché. No necesita máscara causal, porque la única consulta es la del último token y todo lo que hay en la caché es su pasado.

En la atención cruzada la caché se calcula una sola vez, a partir del texto original, y lleva la marca `"fixed"` para que no se le añada nada:

```python
%%writefile -a perevod/src/perevod/decoding.py


def attend(attention, x, cache, mask, angles):
    # one attention sublayer for the newest token; the cache holds everything before it
    q = attention.split_heads(attention.w_q(x))
    if angles is not None:  # RoPE: self-attention rotates queries and keys by position
        q = apply_rope(q, angles)
    if "fixed" not in cache:  # self-attention: add the new token's key and value
        k = attention.split_heads(attention.w_k(x))
        v = attention.split_heads(attention.w_v(x))
        if angles is not None:
            k = apply_rope(k, angles)
        if "k" in cache:
            k = torch.cat([cache["k"], k], dim=2)
            v = torch.cat([cache["v"], v], dim=2)
        cache["k"], cache["v"] = k, v
    out = F.scaled_dot_product_attention(q, cache["k"], cache["v"], attn_mask=mask)
    batch, _, length, _ = out.shape
    return attention.w_o(out.transpose(1, 2).reshape(batch, length, -1))
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/decoding.py</code></pre>

`decode_step` hace pasar un token por el decodificador de `model.py`, en el mismo orden: normalización previa, autoatención, atención cruzada, feed-forward. Repite la aritmética del modelo fuera del modelo, y eso es deuda técnica. Cuando cambie `model.py` habrá que cambiar también esta función, y si alguien se olvida, fallará la prueba patrón (golden test) de la lección 7, la que compara las traducciones con otras guardadas.

```python
%%writefile -a perevod/src/perevod/decoding.py


def new_caches(model, memory):
    # per decoder layer: an empty self-attention cache, and the cross-attention's keys and
    # values, which depend only on the source and are computed once
    caches = []
    for layer in model.decoder:
        attention = layer.cross_attention
        k = attention.split_heads(attention.w_k(memory))
        v = attention.split_heads(attention.w_v(memory))
        caches.append({"self": {}, "cross": {"fixed": True, "k": k, "v": v}})
    return caches


def decode_step(model, token, memory_mask, caches, position):
    # the decoder of model.py, in the same order, for one new token; dropout is off anyway
    x = model.embed(token)
    angles = model.angles[position : position + 1]
    for layer, cache in zip(model.decoder, caches, strict=True):
        x = x + attend(layer.self_attention, layer.norm1(x), cache["self"], None, angles)
        x = x + attend(layer.cross_attention, layer.norm2(x), cache["cross"], memory_mask,
                       None)
        x = x + layer.feed_forward(layer.norm3(x))
    return (model.decoder_norm(x) @ model.embedding.weight.T)[:, -1]
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/decoding.py</code></pre>

`reorder` mueve las claves y los valores guardados para que sigan a sus hipótesis, como en la figura de arriba. Se ocupa de las dos cachés, de modo que también las claves y los valores del original acompañan a su frase.

```python
%%writefile -a perevod/src/perevod/decoding.py


def reorder(caches, rows):
    # the cached keys and values follow their hypotheses: row r of the new caches is row
    # rows[r] of the old ones
    for cache in caches:
        for part in cache.values():
            for key in ("k", "v"):
                if key in part:
                    part[key] = part[key][rows]
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/decoding.py</code></pre>

La decodificación voraz con caché es la función `greedy_cached` de la lección 5, ahora por lotes:

```python
%%writefile -a perevod/src/perevod/decoding.py


@torch.inference_mode()
def greedy(model, tokenizer, sentences, max_tokens=128, batch_size=256):
    model.eval()
    device = next(model.parameters()).device
    pad_id, bos, eos = special_ids(tokenizer)
    sources = []
    for sentence in sentences:
        sources.append(source_ids(tokenizer, sentence, model.config.max_len))
    max_tokens = min(max_tokens, model.config.max_len - 1)
    translations = [None] * len(sentences)
    for indices in batches(sources, batch_size):
        src = pad([sources[i] for i in indices], pad_id, device)
        memory_mask = (src != pad_id)[:, None, None, :]
        caches = new_caches(model, model.encode(src))
        token = torch.full((len(indices), 1), bos, device=device)
        written = []
        done = torch.zeros(len(indices), dtype=torch.bool, device=device)
        for position in range(max_tokens):
            scores = decode_step(model, token, memory_mask, caches, position)
            next_ids = scores.argmax(dim=-1)
            next_ids[done] = pad_id  # a finished sentence only collects padding
            written.append(next_ids)
            done |= next_ids == eos
            token = next_ids[:, None]
            if done.all():
                break
        written = torch.stack(written, dim=1)
        for row, i in enumerate(indices):
            ids = []
            for token_id in written[row].tolist():
                if token_id in (eos, pad_id):
                    break
                ids.append(token_id)
            translations[i] = tokenizer.decode(ids)
    return translations
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/decoding.py</code></pre>

La búsqueda en haz es la de la lección 3, paso por paso, con dos cambios. Cada hipótesis recuerda cuál es su fila en la caché, y la caché se reordena antes de cada paso.

```python
%%writefile -a perevod/src/perevod/decoding.py


@torch.inference_mode()
def beam_search(model, tokenizer, sentences, beam_size=4, alpha=0.6, max_tokens=128,
                batch_size=64):
    model.eval()
    device = next(model.parameters()).device
    pad_id, bos, eos = special_ids(tokenizer)
    sources = []
    for sentence in sentences:
        sources.append(source_ids(tokenizer, sentence, model.config.max_len))
    max_tokens = min(max_tokens, model.config.max_len - 1)
    translations = [None] * len(sentences)
    for indices in batches(sources, batch_size):
        src = pad([sources[i] for i in indices], pad_id, device)
        memory_mask = (src != pad_id)[:, None, None, :]
        caches = new_caches(model, model.encode(src))
        # per sentence: (tokens so far, total log-probability, its row in the caches)
        beams = []
        for k in range(len(indices)):
            beams.append([([bos], 0.0, k)])
        finished = [[] for _ in indices]
        active = [True for _ in indices]
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/decoding.py</code></pre>

En cada paso ocurren tres cosas. Primero se reúnen las filas de las hipótesis vivas de todas las frases que aún se están traduciendo, y las cachés se reordenan según esas filas.

Después del primer paso, la única fila de cada frase se convierte así en una fila por hipótesis; más adelante, las frases terminadas se retiran junto con sus filas. A continuación el decodificador da un paso con todas las hipótesis a la vez y propone para cada una los `beam_size` mejores tokens siguientes.

Por último, frase por frase, cada hipótesis se prolonga con los tokens propuestos y se ordenan las candidatas. Las que acaban en `<eos>` se apartan como terminadas, y de las demás sobreviven las `beam_size` mejores. La frase está lista cuando reúne `beam_size` hipótesis terminadas.

```python
%%writefile -a perevod/src/perevod/decoding.py

        for position in range(max_tokens):
            rows, owners, last = [], [], []
            for k in range(len(indices)):
                if active[k]:
                    for tokens, _, row in beams[k]:
                        rows.append(row)
                        owners.append(k)
                        last.append(tokens[-1])
            if not rows:
                break
            reorder(caches, torch.tensor(rows, device=device))
            token = torch.tensor(last, device=device)[:, None]
            owner = torch.tensor(owners, device=device)
            scores = decode_step(model, token, memory_mask[owner], caches, position)
            top = scores.float().log_softmax(dim=-1).topk(beam_size)
            values, ids = top.values.tolist(), top.indices.tolist()

            row = 0
            for k in range(len(indices)):
                if not active[k]:
                    continue
                candidates = []
                for tokens, total, _ in beams[k]:
                    for log_p, token_id in zip(values[row], ids[row], strict=True):
                        candidates.append((tokens + [token_id], total + log_p, row))
                    row += 1
                candidates.sort(key=lambda candidate: candidate[1], reverse=True)
                beams[k] = []
                for tokens, total, parent in candidates:
                    if tokens[-1] == eos:
                        finished[k].append((tokens, total))
                    else:
                        beams[k].append((tokens, total, parent))
                    if len(beams[k]) == beam_size:
                        break
                if len(finished[k]) >= beam_size:
                    active[k] = False
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/decoding.py</code></pre>

Al final cada frase se queda con su mejor hipótesis según la puntuación normalizada por la longitud, igual que en la lección 3:

```python
%%writefile -a perevod/src/perevod/decoding.py

        for k, i in enumerate(indices):

            def normalized(candidate):
                tokens, total = candidate[0], candidate[1]
                return total / length_penalty(len(tokens) - 1, alpha)  # without <bos>

            best = max(finished[k] or beams[k], key=normalized)
            translations[i] = tokenizer.decode(best[0][1:])  # decode drops <eos>
    return translations
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/decoding.py</code></pre>

El archivo ya tiene el código nuevo y el paquete instalado conserva el viejo, y por un momento eso nos conviene. El módulo viejo está importado como `decoding`, y el archivo nuevo se puede cargar a su lado con otro nombre.

```python
def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


old = decoding  # perevod 0.1.0, as installed
new = load_module("perevod.decoding_new", "perevod/src/perevod/decoding.py")
print("old:", old.__file__)
print("new:", new.__file__)
```

<pre class="tfs-printed" markdown="0"><code>old: /usr/local/lib/python3.13/dist-packages/perevod/decoding.py
new: /kaggle/working/tfs/course/perevod/src/perevod/decoding.py</code></pre>

La caché no debe cambiar ni una traducción. Comparemos el código viejo con el nuevo, los dos con búsqueda en haz, en 500 frases de los datos de prueba y 30 de los datos de noticias de la lección 7:

```python
from sacrebleu.utils import get_source_file

tatoeba = test.sample(500, random_state=SEED)
news_file = Path(get_source_file("wmt20", "en-ru"))
news = random.Random(SEED).sample(news_file.read_text(encoding="utf-8").splitlines(), 30)

rows = []
for name, sentences in [("Tatoeba", list(tatoeba.en)), ("WMT20 news", news)]:
    start = time.perf_counter()
    before = old.beam_search(model, tokenizer, sentences)
    middle = time.perf_counter()
    after = new.beam_search(model, tokenizer, sentences)
    end = time.perf_counter()
    assert after == before, name
    rows.append({"test set": name, "sentences": len(sentences),
                 "without the cache, s": middle - start, "with it, s": end - middle,
                 "faster": (middle - start) / (end - middle)})
speed = pd.DataFrame(rows)
display(table(speed))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">test set</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">sentences</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">without the cache, s</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">with it, s</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">faster</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tatoeba</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.54</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">WMT20 news</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">68.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.77</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">18.16</td></tr></tbody></table></div>

<p class="takeaway" markdown="1">Las mismas traducciones, palabra por palabra. En lotes de hasta 64 frases salen 4,54 veces más rápido en Tatoeba y 18,16 veces más rápido en las noticias.</p>

Ahí se nota el $$T^2$$. Las frases de Tatoeba son cortas, y repetir los cálculos de unos pocos pasos sale barato; una frase de noticias necesita decenas de pasos, y los cálculos repetidos se llevan casi todo el tiempo. Se ve a simple vista al poner los tiempos por paso de la sección 2 junto a los que se obtienen con la caché:

```python
with torch.inference_mode():
    memory_mask = (src != pad_id)[:, None, None, :]
    caches = new.new_caches(model, model.encode(src))
    token = torch.full((1, 1), bos)
    cached_steps = []
    for position in range(100):
        start = time.perf_counter()
        scores = new.decode_step(model, token, memory_mask, caches, position)
        next_id = scores.argmax(dim=-1)
        cached_steps.append((time.perf_counter() - start) * 1000)
        token = next_id[:, None]

fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(range(1, 101), plain_steps, color=COLORS["dec"], label="recompute everything")
ax.plot(range(1, 101), cached_steps, color=COLORS["enc"], label="with the KV cache")
ax.set_xlabel("decoding step")
ax.set_ylabel("ms per step")
ax.set_ylim(bottom=0)
ax.set_title("One decoding step, on a CPU")
ax.legend(frameon=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/08/es/output-01.png" alt="Con la caché KV, el último paso cuesta casi lo mismo que el primero. Milisegundos por paso de decodificación en una CPU: si se vuelve a calcular todo, la línea sube desde algo más de 5 ms hasta 16 o 17; con la caché se queda entre 3 y 4" loading="lazy">

Sin caché, los pasos tardan más conforme crece la traducción; con ella, todos cuestan más o menos lo mismo.

## 4. ¿Compensa la cuantización int8?
{: id="4-int8-quantization-measured"}

El siguiente recurso al que acude todo el mundo para acelerar un modelo es la **cuantización**. Los pesos se guardan como enteros de 8 bits, en lugar de números de coma flotante de 32, y se multiplica con enteros. Cada matriz de pesos recibe una escala $$s$$ tal que $$w \approx s \cdot q$$, donde $$q$$ es un entero entre −128 y 127.

En PyTorch, la cuantización dinámica se pide con una sola función. Los pesos de cada `nn.Linear` pasan a int8 de una vez por todas; después, cada vez que la capa recibe una entrada, mide su rango, la pasa a int8 del mismo modo, multiplica con enteros y devuelve el resultado a la escala original<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: PyTorch: dynamic quantization, CPU threading.">4</a>]</sup>.

```python
from torch.ao.quantization import quantize_dynamic

engines = torch.backends.quantized.supported_engines
if torch.backends.quantized.engine == "none" and "qnnpack" in engines:  # ARM, e.g. a Mac
    torch.backends.quantized.engine = "qnnpack"
quantized = quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
sentences = list(tatoeba.en)
start = time.perf_counter()
fp32 = new.beam_search(model, tokenizer, sentences)
fp32_seconds = time.perf_counter() - start
start = time.perf_counter()
int8 = new.beam_search(quantized, tokenizer, sentences)
int8_seconds = time.perf_counter() - start
changed = sum(a != b for a, b in zip(fp32, int8))
fp32_chrf = sacrebleu.corpus_chrf(fp32, [list(tatoeba.ru)]).score
int8_chrf = sacrebleu.corpus_chrf(int8, [list(tatoeba.ru)]).score
print(f"float32: {fp32_seconds:.1f} s, chrF {fp32_chrf:.1f}")
print(f"int8:    {int8_seconds:.1f} s, chrF {int8_chrf:.1f}, {changed} of {len(sentences)} "
      "translations changed")
```

<pre class="tfs-printed" markdown="0"><code>float32: 4.9 s, chrF 61.0
int8:    4.8 s, chrF 59.9, 178 of 500 translations changed</code></pre>

Va casi igual de rápido que antes y traduce peor. La ganancia que promete int8 viene de las matrices grandes, donde mover números de 8 bits en vez de 32 reduce el tráfico con la memoria. Contemos, capa por capa, en qué se va el trabajo de un paso de nuestro modelo:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/08/es/step-flops-light.png" width="760" alt="Más de la mitad del trabajo de un paso se va en proyectar sobre el vocabulario. Multiplicaciones de un paso de decodificación del modelo publicado: la proyección de salida sobre 16 000 tokens es la parte más grande, mayor que todas las proyecciones de la atención juntas. La cuantización dinámica convierte solo las capas nn.Linear y deja en float32 la proyección de salida, que reutiliza la matriz de embeddings" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/08/es/step-flops-dark.png" width="760" alt="Más de la mitad del trabajo de un paso se va en proyectar sobre el vocabulario. Multiplicaciones de un paso de decodificación del modelo publicado: la proyección de salida sobre 16 000 tokens es la parte más grande, mayor que todas las proyecciones de la atención juntas. La cuantización dinámica convierte solo las capas nn.Linear y deja en float32 la proyección de salida, que reutiliza la matriz de embeddings" loading="lazy">

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

El 59% de las multiplicaciones de un paso se hace en la proyección de salida, sobre los 16 000 tokens del vocabulario. Ahí el modelo reutiliza la matriz de embeddings en lugar de un `nn.Linear`, y por eso la cuantización no la toca.
</div>

Aunque con int8 los `nn.Linear` salieran gratis, más de la mitad del trabajo seguiría en float32. Y las capas que la cuantización sí toca tienen 256 de ancho, demasiado poco para que los enteros compensen lo que cuesta medir y escalar la entrada en cada llamada.

Con un modelo de este tamaño y en esta CPU, la cuantización quita calidad y no da nada a cambio, así que perevod 0.2.0 no la usa. (PyTorch está trasladando la cuantización a su biblioteca `torchao`, y de eso avisa la advertencia que imprime la celda. Con la API nueva, las cuentas serán las mismas.)

## 5. Lotes e hilos
{: id="5-batches-and-threads"}

Una CPU rinde más con matrices grandes. El costo fijo de cada llamada y la lectura de los pesos desde la memoria se pagan una vez por lote, en vez de una vez por frase. Midamos el caudal de perevod, es decir, cuántas frases traduce por segundo, con 256 frases repartidas en lotes de distintos tamaños.

`beam_search` junta en cada lote frases de longitud parecida, para que ninguna espere demasiado a una vecina mucho más larga, así que estas cifras son el mejor de los casos:

```python
sentences = list(test.sample(256, random_state=SEED + 1).en)
rows = []
for batch_size in [1, 2, 4, 8, 16, 32, 64]:
    start = time.perf_counter()
    new.beam_search(model, tokenizer, sentences, batch_size=batch_size)
    seconds = time.perf_counter() - start
    rows.append({"batch": batch_size, "sentences per second": len(sentences) / seconds,
                 "ms per batch": 1000 * seconds / math.ceil(len(sentences) / batch_size)})
by_batch = pd.DataFrame(rows)
display(table(by_batch, digits=1))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">batch</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">sentences per second</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per batch</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">18.4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">54.2</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">28.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">70.7</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">93.0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">142.2</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">72.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">221.6</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">82.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">387.4</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">83.4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">767.2</td></tr></tbody></table></div>

<p class="takeaway" markdown="1">Al pasar de una frase suelta a lotes de dieciséis, el caudal se multiplica por cuatro, de 18 frases por segundo a 72. El lote entero tarda solo cuatro veces lo que una frase.</p>

En ese dato se apoya la segunda mitad de la lección. Dieciséis frases traducidas de una vez cuestan más o menos lo mismo que cuatro por separado. Más allá de dieciséis la mejora es cada vez menor.

Con lotes de 64 el caudal sube de 72 frases por segundo a 83, pero cada lote tarda tres cuartos de segundo, y esa espera la pagan todas las frases que van dentro. Los lotes del servidor no pasarán de dieciséis.

Queda por ajustar el número de hilos. PyTorch reparte cada multiplicación de matrices entre varios hilos de la CPU, y poner más no siempre ayuda:

```python
threads_before = torch.get_num_threads()
rows = []
for threads in [1, 2, 4]:
    torch.set_num_threads(threads)
    start = time.perf_counter()
    new.beam_search(model, tokenizer, sentences[:128], batch_size=16)
    rows.append({"threads": threads, "seconds": time.perf_counter() - start})
torch.set_num_threads(threads_before)
display(table(pd.DataFrame(rows)))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">threads</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">seconds</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.34</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.08</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.15</td></tr></tbody></table></div>

En la sesión gratuita de Kaggle, Python ve cuatro núcleos, pero son dos físicos con dos hilos de hardware cada uno, y dos hilos que comparten núcleo se turnan casi todo el tiempo. PyTorch pone en marcha un hilo por núcleo físico, aquí dos, y con cuatro no se gana nada.

El valor por defecto acierta en esta máquina y puede equivocarse en otra. Un contenedor lanzado con `--cpus=2` sigue mostrando al proceso todos los núcleos de la máquina anfitriona, y PyTorch crea un hilo por cada núcleo físico que ve.

Compruebe el número en la máquina donde vaya a desplegar y, si no es el adecuado, fíjelo a mano, con `torch.set_num_threads(n)` en el código o con la variable de entorno `OMP_NUM_THREADS` antes de que arranque el proceso<sup class="cite">[<a href="#ref-4" id="cite-5" data-ref="4" aria-label="Referencia 4: PyTorch: dynamic quantization, CPU threading.">4</a>]</sup>.

## 6. Un servicio con FastAPI
{: id="6-a-fastapi-service"}

La línea de comandos carga el modelo en cada llamada, y en la lección 7 ya medimos que cargarlo cuesta más que traducir una frase. Un **servicio** lo carga una vez y contesta solicitudes por HTTP mientras siga encendido.

En Python se construye con dos programas. El servidor, que aquí es [uvicorn](https://www.uvicorn.org), escucha en un puerto, habla HTTP y le pasa cada solicitud a la aplicación. La aplicación, escrita con [FastAPI](https://fastapi.tiangolo.com), decide qué contestar.

(La interfaz entre los dos se llama ASGI; verá ese nombre en los mensajes de error.) Dentro de la aplicación, un **manejador** (handler) es la función que atiende una dirección.

Tendremos dos, un POST a `/translate`, con un cuerpo JSON del tipo `{"text": "..."}`, y un GET a `/health`, que confirma a quien pregunte que el servicio está en funcionamiento.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/08/es/service-light.png" width="760" alt="El camino de una solicitud por el servicio de perevod. La solicitud HTTP llega a uvicorn y a FastAPI, que la valida y la pone en una cola; un agrupador recoge las que han llegado con pocos milisegundos de diferencia, las traduce como un solo lote en un hilo aparte y le devuelve a cada una su traducción" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/08/es/service-dark.png" width="760" alt="El camino de una solicitud por el servicio de perevod. La solicitud HTTP llega a uvicorn y a FastAPI, que la valida y la pone en una cola; un agrupador recoge las que han llegado con pocos milisegundos de diferencia, las traduce como un solo lote en un hilo aparte y le devuelve a cada una su traducción" loading="lazy">

FastAPI se apoya en pydantic, que convierte una clase con campos tipados en un validador. Si el cuerpo de la solicitud no encaja, se rechaza con una explicación antes de que se ejecute nuestro código.

El modelo lee como mucho 256 tokens, unos mil caracteres de inglés, y por eso la API rechaza los textos más largos en lugar de cortarlos sin avisar. Un servicio de verdad partiría el texto en frases y las traduciría una por una.

```python
%%writefile perevod/src/perevod/server.py
import argparse
import asyncio
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import __version__
from .translator import MODEL, Translator


class TranslateRequest(BaseModel):
    # the model reads at most 256 tokens, about a thousand characters of English
    text: str = Field(max_length=1000, examples=["Tom is afraid of the dark."])


class TranslateResponse(BaseModel):
    translation: str
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/src/perevod/server.py</code></pre>

Puede haber muchas solicitudes abiertas al mismo tiempo, y al modelo hay que dárselas lote a lote. En medio va una cola, y de la cola se encarga asyncio, la parte de Python sobre la que funciona uvicorn. Conviene dedicarle un par de párrafos.

uvicorn ejecuta la aplicación en un **bucle de eventos**, un único hilo que atiende por turnos todas las solicitudes abiertas. Una función definida con `async def` es una **corrutina**. En cada `await`, cuando le toca esperar a la red, a una cola o a un temporizador, se detiene y deja que el bucle se ocupe de otra cosa. Así un solo proceso mantiene cientos de solicitudes sin necesidad de cientos de hilos.

El inconveniente es que el código que calcula sin ningún `await` acapara el bucle entero. Una traducción de 60 ms dejaría congeladas durante 60 ms a todas las demás solicitudes. Por eso el modelo trabaja en otro hilo, con `asyncio.to_thread`, y el bucle lo espera como espera a la red.

Falta el **future**, una caja para un resultado que todavía no existe. `await answer` se detiene hasta que alguien llama a `answer.set_result(...)`, y entonces devuelve ese valor.

Con esas piezas se construye el **agrupador** (batcher). Cada solicitud deja en la cola su texto y un future, y espera a que la caja se llene. El agrupador saca de la cola la primera, llegue cuando llegue, y luego todas las que aparezcan en los `max_wait` segundos siguientes, hasta un máximo de `max_batch` (`wait_for` deja de esperar cuando se agota el tiempo que quedaba).

Con `max_batch=1` es una cola corriente, que atiende las solicitudes de una en una. Triton, el servidor de inferencia de NVIDIA, agrupa con estos mismos dos ajustes<sup class="cite">[<a href="#ref-5" id="cite-6" data-ref="5" aria-label="Referencia 5: NVIDIA Triton: dynamic batcher.">5</a>]</sup>.

```python
%%writefile -a perevod/src/perevod/server.py


class Batcher:
    """Translates requests that arrive close together as one batch.

    A batch closes when it holds max_batch requests or max_wait seconds after its first one.
    """

    def __init__(self, translator, max_batch=16, max_wait=0.005):
        self.translator = translator
        self.max_batch, self.max_wait = max_batch, max_wait
        self.queue = asyncio.Queue()
        self.batch_sizes = []

    async def translate(self, text):
        answer = asyncio.get_running_loop().create_future()
        await self.queue.put((text, answer))
        return await answer  # until run() gives the future its result
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/server.py</code></pre>

```python
%%writefile -a perevod/src/perevod/server.py

    async def collect(self):
        batch = [await self.queue.get()]  # waits for the first request, however long
        deadline = time.monotonic() + self.max_wait
        while len(batch) < self.max_batch:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(self.queue.get(), remaining))
            except asyncio.TimeoutError:
                break
        return batch
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/server.py</code></pre>

El agrupador traduce cada lote en un hilo aparte y le entrega a cada solicitud su traducción. Si la traducción falla, todas las solicitudes del lote reciben el error, en vez de quedarse esperando para siempre.

Las comprobaciones con `done()` cubren un caso más silencioso. Un cliente que deja de esperar, por ejemplo porque se agotó su tiempo límite, deja tras de sí un future cancelado. Asignarle un resultado provoca un error, y sin la comprobación ese error acabaría con `run()`. Desde ese momento todas las solicitudes esperarían para siempre, mientras `/health` seguiría contestando «ok».

```python
%%writefile -a perevod/src/perevod/server.py

    async def run(self):
        while True:
            batch = await self.collect()
            self.batch_sizes.append(len(batch))
            texts = [text for text, _ in batch]
            try:  # in a thread, so that the event loop keeps serving requests meanwhile
                translations = await asyncio.to_thread(self.translator.translate, texts)
            except Exception as error:  # noqa: BLE001, every request of the batch gets it
                for _, answer in batch:
                    if not answer.done():
                        answer.set_exception(error)
                continue
            for (_, answer), translation in zip(batch, translations, strict=True):
                if not answer.done():  # done already if its caller stopped waiting
                    answer.set_result(translation)
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/server.py</code></pre>

Queda la aplicación. `lifespan` se ejecuta cuando el servidor arranca y cuando se detiene. Al arrancar carga el modelo, una sola vez, y pone en marcha el agrupador como tarea de fondo, al lado de los manejadores (`create_task`); al final la cancela.

Los manejadores encuentran el agrupador en `app.state`. La opción `demo` añade la página de Gradio de la sección 9.

```python
%%writefile -a perevod/src/perevod/server.py


def create_app(model=MODEL, revision=None, max_batch=16, max_wait=0.005, demo=False):
    @asynccontextmanager
    async def lifespan(app):
        # before yield: when the server starts; after it: when it stops
        translator = Translator.from_pretrained(model, revision)
        app.state.batcher = Batcher(translator, max_batch, max_wait)
        worker = asyncio.create_task(app.state.batcher.run())  # runs next to the handlers
        yield
        worker.cancel()

    app = FastAPI(title="perevod", version=__version__, lifespan=lifespan)

    @app.post("/translate")
    async def translate(request: TranslateRequest) -> TranslateResponse:
        translation = await app.state.batcher.translate(request.text)
        return TranslateResponse(translation=translation)

    @app.get("/health")
    async def health():
        return {"status": "ok", "version": __version__}

    if demo:
        import gradio as gr  # only the demo extra installs it

        from .demo import build_demo

        app = gr.mount_gradio_app(app, build_demo(app), path="/")
    return app
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/server.py</code></pre>

Y un comando, `perevod-server`, con los ajustes del agrupador como opciones:

```python
%%writefile -a perevod/src/perevod/server.py


def main(argv=None):
    parser = argparse.ArgumentParser(prog="perevod-server",
                                     description="Serve perevod over HTTP.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-batch", type=int, default=16, help="1 turns batching off")
    parser.add_argument("--max-wait-ms", type=float, default=5.0)
    parser.add_argument("--demo", action="store_true", help="serve a Gradio page at /")
    args = parser.parse_args(argv)

    import uvicorn  # only the serve extra installs it; the tests don't need it

    app = create_app(max_batch=args.max_batch, max_wait=args.max_wait_ms / 1000,
                     demo=args.demo)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/server.py</code></pre>

El paquete gana una dependencia opcional, la del servidor. Si se instala como `perevod[serve]`, trae FastAPI y uvicorn; si se instala como `perevod`, sin más, sigue siendo tan ligero como antes. El servidor lleva su propio comando, `perevod-server`.

La versión pasa a ser la 0.2.0, y desde ahora se escribe en un solo sitio. En la lección 7 estaba en dos, en `pyproject.toml` y en `__init__.py`, y la prueba de la versión comparaba la salida del comando con la segunda copia, así que con la primera versión nueva las dos podían dejar de coincidir sin que ninguna prueba lo detectara.

Ahora `pyproject.toml` declara la versión como `dynamic`, y hatchling la lee de `__init__.py` cuando construye el wheel:

```python
write("perevod/pyproject.toml", """
[project]
name = "perevod"
dynamic = ["version"]  # read from src/perevod/__init__.py, see [tool.hatch.version]
description = "English-to-Russian translation with a small Transformer built from scratch"
readme = "README.md"
license = "MIT"
requires-python = ">=3.10"
dependencies = [
    "torch>=2.1",
    "tokenizers>=0.15",
    "huggingface_hub>=0.20",
    "safetensors>=0.4",
]

[project.optional-dependencies]
serve = ["fastapi>=0.110", "uvicorn>=0.29"]
demo = ["fastapi>=0.110", "uvicorn>=0.29", "gradio>=4.40"]
test = ["pytest>=8", "ruff>=0.6", "sacrebleu>=2.4", "pandas>=2.0", "pyarrow>=14",
        "fastapi>=0.110", "httpx>=0.27"]

[project.scripts]
perevod = "perevod.cli:main"
perevod-server = "perevod.server:main"

[project.urls]
Source = "https://github.com/mlsamurai/transformers-from-scratch/tree/main/perevod"
Model = "https://huggingface.co/xmarva/perevod-en-ru"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.version]
path = "src/perevod/__init__.py"  # the one place the version is written

[tool.pytest.ini_options]
markers = ["slow: downloads the published model and translates real sentences"]

[tool.ruff]
line-length = 92  # what a notebook cell shows: lesson 7 writes these files in its cells
""")
```

```python
%%writefile perevod/src/perevod/__init__.py
__version__ = "0.2.0"


def __getattr__(name):
    # `import perevod` stays light, so that --help and --version answer at once;
    # PyTorch is loaded only when someone asks for the translator
    if name == "Translator":
        from .translator import Translator

        return Translator
    raise AttributeError(f"module 'perevod' has no attribute {name!r}")
```

<pre class="tfs-printed" markdown="0"><code>Overwriting perevod/src/perevod/__init__.py</code></pre>

De aquí en adelante iremos cambiando el paquete sobre la marcha, y por eso lo instalamos en modo **editable**. En lugar de una copia, pip deja en site-packages un puntero a `perevod/src`, y cualquier proceso que importe perevod recibe los archivos tal como están en ese momento.

Es la instalación que conviene a quien trabaja en un paquete. De comprobar la copia que recibirán los usuarios se encarga la tarea de CI que instala el wheel ya construido, y en la sección 10 haremos que compruebe más cosas.

```python
!{sys.executable} -m pip install -q -e "./perevod[serve]"
```

<pre class="tfs-printed" markdown="0"><code>  Installing build dependencies ... done
  Checking if build backend supports build_editable ... done
  Getting requirements to build editable ... done
  Installing backend dependencies ... done
  Preparing editable metadata (pyproject.toml) ... done
  Building editable for perevod (pyproject.toml) ... done
</code></pre>

Un servicio se ejecuta en su propio proceso. `start_server` arranca uno, guarda en un archivo de registro lo que imprime y espera a que conteste `/health`; si el proceso termina antes, el error muestra el final del registro. Después enviamos una frase, por ahora con los lotes desactivados:

```python
def start_server(port, max_batch, max_wait_ms=5, demo=False):
    command = [sys.executable, "-m", "perevod.server", "--port", str(port),
               "--max-batch", str(max_batch), "--max-wait-ms", str(max_wait_ms)]
    if demo:
        command.append("--demo")
    log = Path(f"server-{port}.log")
    with log.open("w") as output:
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
    for _ in range(180):
        if process.poll() is not None:  # it exited: a port in use, a missing package...
            break
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health").status_code == 200:
                return process
        except httpx.HTTPError:
            pass
        time.sleep(1)
    process.kill()
    raise RuntimeError("the server did not start:\n" + log.read_text()[-2000:])


server = start_server(8001, max_batch=1)
URL = "http://127.0.0.1:8001/translate"
answer = httpx.post(URL, json={"text": "Nobody understands me."})
print(answer.status_code, answer.json())
refused = httpx.post(URL, json={"text": "word " * 2000})
print(refused.status_code, refused.json()["detail"][0]["msg"])
```

<pre class="tfs-printed" markdown="0"><code>200 {&#x27;translation&#x27;: &#x27;Никто меня не понимает.&#x27;}
422 String should have at most 1000 characters</code></pre>

Llega una traducción y, para el texto demasiado largo, un 422, que es como HTTP dice «he entendido la solicitud, pero su contenido no es válido», con una explicación comprensible. Esa solicitud no llegó hasta nuestro código, porque a FastAPI le bastó la declaración de `TranslateRequest` para rechazarla.

De las mismas declaraciones salen `/docs`, una página interactiva donde cualquiera puede probar la API (en su propia máquina, abra http://127.0.0.1:8001/docs en el navegador), y `/openapi.json`, una descripción para programas con la que se pueden generar clientes en otros lenguajes:

```python
spec = httpx.get("http://127.0.0.1:8001/openapi.json").json()
for path, operations in spec["paths"].items():
    for method, operation in operations.items():
        print(method.upper(), path, "-", operation["summary"])
```

<pre class="tfs-printed" markdown="0"><code>POST /translate - Translate
GET /health - Health</code></pre>

## 7. Pruebas de carga sin engañarse
{: id="7-load-testing-without-fooling-yourself"}

Llegamos a la pregunta de esta lección: ¿con qué rapidez contesta el servicio cuando lo usa mucha gente? La manera obvia de averiguarlo es un bucle que envía una solicitud, espera la respuesta, apunta el tiempo y envía la siguiente. Para simular a más gente se ponen unos cuantos bucles en paralelo.

Así trabajan las herramientas de «usuarios virtuales» que esperan la respuesta, como Locust o los grupos de hilos habituales de JMeter. Gil Tene le puso nombre a lo que falla en ese método: **omisión coordinada**<sup class="cite">[<a href="#ref-6" id="cite-7" data-ref="6" aria-label="Referencia 6: Tene, G. (2013). Coordinated Omission, on the mechanical-sympathy list; and the talk How NOT to Measure Latency (2015).">6</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/08/es/omission-light.png" width="760" alt="Quien espera cada respuesta apenas nota la parada. Un servidor se detiene durante un segundo. Los usuarios que llegan a su propio ritmo siguen enviando mientras tanto, y una cuarta parte de sus solicitudes resulta lenta. El programa de lazo cerrado, el que espera cada respuesta, no envía nada durante la parada, así que apunta una solicitud lenta de treinta y dos y concluye que el servicio casi nunca es lento" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/08/es/omission-dark.png" width="760" alt="Quien espera cada respuesta apenas nota la parada. Un servidor se detiene durante un segundo. Los usuarios que llegan a su propio ritmo siguen enviando mientras tanto, y una cuarta parte de sus solicitudes resulta lenta. El programa de lazo cerrado, el que espera cada respuesta, no envía nada durante la parada, así que apunta una solicitud lenta de treinta y dos y concluye que el servicio casi nunca es lento" loading="lazy">

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

Cuando el servidor se detiene, el programa que espera cada respuesta se detiene con él. Al final apunta una sola solicitud lenta, cuando los usuarios de verdad, que no se coordinan con el servidor, habrían sufrido decenas.
</div>

El remedio es la prueba de **lazo abierto**. Se decide de antemano cuándo sale cada solicitud, sin mirar las respuestas, y la latencia se mide desde el momento en que la solicitud *debía* salir.

Así funcionan [wrk2](https://github.com/giltene/wrk2), que Tene escribió justo para esto, y los modos de [k6](https://grafana.com/docs/k6/latest/using-k6/scenarios/concepts/open-vs-closed/) que fijan la tasa de llegada. Los usuarios que llegan cada uno por su cuenta, a una tasa media $$\lambda$$, se describen bien con un **proceso de Poisson**, en el que los intervalos entre llegadas siguen una distribución exponencial de media $$1/\lambda$$:

```python
def arrival_times(rate, seconds, seed):
    rng = random.Random(seed)
    times, moment = [], rng.expovariate(rate)
    while moment < seconds:
        times.append(moment)
        moment += rng.expovariate(rate)  # exponential gaps: a Poisson process
    return times


async def load_test(url, rate, seconds, sentences, seed=0):
    # no connection limit: with httpx's default of 100, requests would queue in the
    # client and the test would blame the server; no timeout: a slow answer is a
    # measurement, not an error
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(timeout=None, limits=limits) as client:
        start = time.perf_counter()

        async def one(k, at):
            await asyncio.sleep(max(0.0, start + at - time.perf_counter()))
            response = await client.post(url, json={"text": sentences[k % len(sentences)]})
            response.raise_for_status()
            return time.perf_counter() - (start + at)  # from when it was due, not sent

        tasks = []
        for k, at in enumerate(arrival_times(rate, seconds, seed)):
            tasks.append(one(k, at))
        return np.array(await asyncio.gather(*tasks))
```

Cada solicitud es una corrutina que duerme hasta que le toca y entonces envía su frase. Por lento que vaya el servidor, las corrutinas no se esperan unas a otras, y los usuarios tampoco.

`gather` las ejecuta todas juntas y devuelve los resultados en orden. (En un notebook se puede escribir `await` en el nivel superior; en un script haría falta `asyncio.run(load_test(...))`.)

Esta prueba toma dos atajos que se admiten en una lección, pero no antes de un lanzamiento. Aquí el generador de carga comparte los dos núcleos con el servidor, cuando debería estar en otra máquina. Y `raise_for_status` detiene la prueba al primer error, mientras que una prueba seria cuenta los errores junto a las latencias. Un servidor que contesta «500» a toda velocidad tiene una latencia excelente.

Lo primero es el **tiempo de servicio**, lo que tarda el servidor en una solicitud cuando no hay otra esperando. Para esta medición, y solo para esta, el lazo cerrado es la herramienta adecuada: se envía una solicitud, se espera la respuesta y se envía la siguiente.

Así nunca se forma cola, y lo que se mide es siempre el tiempo de servicio. Usaremos las primeras quinientas frases del tráfico que enviará la prueba de carga, en el mismo orden:

```python
traffic = list(test.sample(2_000, random_state=SEED + 2).en)
service_times, answers = [], []
with httpx.Client(timeout=None) as client:
    for sentence in traffic[:500]:
        start = time.perf_counter()
        response = client.post(URL, json={"text": sentence})
        service_times.append(time.perf_counter() - start)
        answers.append(response.json()["translation"])
service_times = np.array(service_times)
service = service_times.mean()
mu = 1 / service
median, p99 = np.percentile(service_times, [50, 99]) * 1000
print(f"service time: mean {service * 1000:.0f} ms, median {median:.0f} ms, "
      f"99th percentile {p99:.0f} ms")
print(f"one request at a time, at most {mu:.1f} requests per second")
slowest = service_times.argmax()
print(f"\nthe slowest, {service_times[slowest] * 1000:.0f} ms:")
print(traffic[slowest])
print(answers[slowest])
```

<pre class="tfs-printed" markdown="0"><code>service time: mean 60 ms, median 50 ms, 99th percentile 261 ms
one request at a time, at most 16.7 requests per second

the slowest, 777 ms:
I have not read it, but someone who has read the book &quot;On the origin of species&quot; by Charles Darwin guarantees that he claims that all living beings — plants, insects, reptiles, birds, dinosaurs, whales, man — descend from a common ancestor, from which they evolved, diversifying according to a law he calls &quot;natural selection&quot;.
Руководителями, которые утверждают, что он утверждает, что он утверждает, что он заявляет, что он утверждает, что он говорит, что не умеет читать все, которые предвзяваются в том, что он говорит, что он говорит, что всё равно что предлагал в том, что он говорит, что он говорит, что всё, что подслушивает, что он говорит, что он говорит, что всё, по происхождению, из которых предшествует, что он намеревает, что он не читает в том, что он утверждает, что он говорит, что он</code></pre>

La mitad de las solicitudes se resuelve en 50 ms o menos, la media es de 60, y una de cada cien pasa del cuarto de segundo.

La más lenta tardó 777 ms, quince veces la mediana, y la traducción explica por qué. Ante una frase larga el modelo entró en bucle, «он утверждает, что он утверждает…» («él afirma que él afirma…»), y siguió escribiendo hasta llegar al límite de 128 tokens, cada uno con su paso de decodificador. Aquí las solicitudes más lentas son los fallos del modelo.

Un servidor puede acotar esos casos si limita la salida a unas cuantas veces la longitud de la entrada. perevod no lo hace, porque ese límite cambiaría algunas traducciones y esta versión promete no cambiar ninguna.

Un servicio que contesta las solicitudes de una en una tiene una capacidad de $$\mu = 1/S$$ solicitudes por segundo, donde $$S$$ es el tiempo de servicio medio. En las pruebas de carga le pediremos distintas fracciones de esa capacidad, desde un quinto hasta casi toda, durante treinta segundos cada vez.

De la latencia miraremos dos **percentiles**. Por debajo de la mediana, p50, queda la mitad de las solicitudes. Por debajo del percentil 90, p90, quedan nueve de cada diez, y un usuario de cada diez espera más.

El «lento una vez de cada cien» de Dean y Barroso es el percentil 99, pero en treinta segundos caben, como mucho, unos cientos de solicitudes, y el percentil 99 dependería de un puñado de ellas, las más lentas. La prueba de carga que precede a un lanzamiento dura muchos minutos y llega al percentil 99 y más allá.

```python
LOADS = [0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95]
one_at_a_time = {}
for load in LOADS:
    rate = load * mu
    one_at_a_time[rate] = await load_test(URL, rate, 30, traffic, seed=int(100 * load))
    p50, p90 = np.percentile(one_at_a_time[rate], [50, 90]) * 1000
    print(f"{rate:5.1f} requests/s, {load:.0%} of capacity: "
          f"p50 {p50:6.0f} ms, p90 {p90:6.0f} ms")
```

<pre class="tfs-printed" markdown="0"><code>  3.3 requests/s, 20% of capacity: p50     59 ms, p90    121 ms
  6.7 requests/s, 40% of capacity: p50     67 ms, p90    147 ms
 10.0 requests/s, 60% of capacity: p50     83 ms, p90    249 ms
 11.7 requests/s, 70% of capacity: p50     99 ms, p90    440 ms
 13.3 requests/s, 80% of capacity: p50    262 ms, p90   1527 ms
 15.0 requests/s, 90% of capacity: p50    192 ms, p90    719 ms
 15.8 requests/s, 95% of capacity: p50    366 ms, p90    874 ms</code></pre>

A un quinto de su capacidad el servidor contesta más o menos en su tiempo de servicio, con una mediana de 59 ms. Las primeras en empeorar son las solicitudes más lentas. Al 60% de carga la mediana ha crecido un 40%, y el percentil 90 se ha duplicado.

<p class="takeaway" markdown="1">Al 95% la mediana es siete veces el tiempo de servicio mediano, y una solicitud de cada diez espera casi un segundo, aunque el modelo trabaja exactamente igual de rápido que antes. El tiempo se va en la cola.</p>

Hay un punto que no encaja. Con una carga del 80% la prueba salió peor que con una del 90%, con la mediana en un cuarto de segundo y una solicitud de cada diez esperando segundo y medio. Téngalo presente; enseguida volveremos a él.

Antes de la teoría, una comprobación. Esta máquina es compartida, y una CPU en la nube puede volverse más lenta o más rápida mientras uno mide, cuando otros usuarios de la misma máquina empiezan o terminan un trabajo.

Si hubiera ocurrido aquí, el tiempo de servicio que medimos sería, a efectos prácticos, el de otra máquina, y nada de lo que sigue cuadraría. Repitamos las cien primeras frases, de una en una:

```python
again = []
with httpx.Client(timeout=None) as client:
    for sentence in traffic[:100]:
        start = time.perf_counter()
        client.post(URL, json={"text": sentence}).raise_for_status()
        again.append(time.perf_counter() - start)
before, after = 1000 * service_times[:100].mean(), 1000 * np.mean(again)
print(f"the same 100 sentences: {before:.0f} ms before the load tests, "
      f"{after:.0f} ms after")
```

<pre class="tfs-printed" markdown="0"><code>the same 100 sentences: 55 ms before the load tests, 54 ms after</code></pre>

La misma velocidad antes y después, así que el tiempo de servicio que medimos valía también durante las pruebas de carga. En una de las ejecuciones que hice mientras escribía esta lección no fue así.

Mientras medía el tiempo de servicio, la máquina tardaba una vez y media lo normal en cada frase, y para las pruebas de carga ya había recuperado la velocidad. Cerca del límite, las predicciones salieron de tres a cinco veces más altas de lo debido. Vuelva a medir el tiempo de servicio después de una prueba de carga; cuesta unos segundos.

La teoría de colas predice esta curva, y es una predicción que conviene tener antes de comprar servidores. Las fórmulas más sencillas son las de la media, así que a partir de aquí compararemos latencias medias.

El modelo más simple es la **cola M/M/1** (Harchol-Balter, 2013), con llegadas de Poisson a una tasa $$\lambda$$, un servidor y tiempos de servicio exponenciales de media $$S = 1/\mu$$.

La **utilización** $$\rho = \lambda / \mu$$ es la fracción del tiempo que el servidor está ocupado. Tiene que quedarse por debajo de 1, o la cola crecerá sin fin. El tiempo medio que una solicitud pasa en el sistema, sumados la espera y el servicio, es entonces

$$\mathbb{E}[T] = \frac{1}{\mu - \lambda} = \frac{S}{1 - \rho}.$$

Todo depende del factor $$1/(1 - \rho)$$. Con $$\rho = 0{,}5$$ una solicitud tarda, en promedio, el doble de su tiempo de servicio; con $$0{,}9$$, diez veces ese tiempo; con $$0{,}99$$, cien. El último 10% de la capacidad cuesta más latencia que todo el 90% anterior.

Por eso los servicios se dimensionan para quedar bastante lejos del límite incluso en su hora de más tráfico, a menudo con una ocupación del 60 al 70%. Ahí la espera añade entre 1,5 y 2,3 tiempos de servicio, y una ráfaga de solicitudes no los desborda.

Los tiempos de servicio reales rara vez son exponenciales. La aproximación de Kingman conserva el factor y lo corrige según lo dispersos que estén esos tiempos<sup class="cite">[<a href="#ref-7" id="cite-8" data-ref="7" aria-label="Referencia 7: Kingman, J. F. C. (1961). The single server queue in heavy traffic. Proceedings of the Cambridge Philosophical Society 57(4).">7</a>]</sup>:

$$\mathbb{E}[T] \approx S + \frac{\rho}{1 - \rho} \cdot \frac{c_a^2 + c_s^2}{2} \cdot S,$$

donde $$c_a$$ y $$c_s$$ son los coeficientes de variación (la desviación estándar dividida por la media) de los intervalos entre llegadas y de los tiempos de servicio.

Con llegadas de Poisson, $$c_a = 1$$, y la fórmula deja de ser una aproximación. Es la de Pollaczek–Khinchine, exacta para un solo servidor con cualquier distribución de los tiempos de servicio. Si además el servicio es exponencial, $$c_s = 1$$ y se convierte en la de M/M/1. Calculemos nuestro coeficiente con los quinientos tiempos de servicio:

```python
c_s = service_times.std() / service_times.mean()
print(f"coefficient of variation of the service time: {c_s:.2f}")
rows = []
for rate, times in one_at_a_time.items():
    rho = rate / mu
    kingman = service + rho / (1 - rho) * (1 + c_s**2) / 2 * service
    rows.append({"load, %": round(100 * rho), "measured mean, ms": 1000 * times.mean(),
                 "M/M/1, ms": 1000 * service / (1 - rho), "Kingman, ms": 1000 * kingman})
theory = pd.DataFrame(rows)
display(table(theory, digits=0))
```

<pre class="tfs-printed" markdown="0"><code>coefficient of variation of the service time: 0.91</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">load, %</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">measured mean, ms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">M/M/1, ms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Kingman, ms</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">72</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">75</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">74</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">96</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">122</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">150</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">142</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">189</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">200</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">188</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">532</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">300</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">279</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">311</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">601</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">552</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">439</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,201</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,098</td></tr></tbody></table></div>

Las dos fórmulas describen una cola en **régimen estacionario**, cuando ya lleva funcionando lo suficiente para olvidar cómo empezó. Nuestras pruebas arrancan con la cola vacía, y cerca del límite de capacidad una cola olvida despacio.

En M/M/1, lo que tarda en olvidar, el tiempo de relajación, es $$S/(1 - \sqrt{\rho})^2$$, que crece como $$1/(1 - \rho)^2$$<sup class="cite">[<a href="#ref-8" id="cite-9" data-ref="8" aria-label="Referencia 8: Morse, P. M. (1955). Stochastic Properties of Waiting Lines. Operations Research 3(3). The relaxation time of a queue.">8</a>]</sup>. Son unos 90 tiempos de servicio con una carga del 80%, 380 con el 90% y 1560 con el 95%. Una prueba que arranca en vacío y termina antes de que la cola se asiente da latencias más bajas que las del régimen estacionario.

Además, una prueba de treinta segundos es una sola realización de un proceso aleatorio. Si llega una ráfaga al principio, un servidor con poca capacidad de sobra tarda en vaciar la cola acumulada, y la media de toda la prueba sube.

¿Cuánto varían esas pruebas de una vez a otra? Se puede calcular. Un solo servidor que contesta por orden de llegada sigue la **recursión de Lindley**<sup class="cite">[<a href="#ref-9" id="cite-10" data-ref="9" aria-label="Referencia 9: Lindley, D. V. (1952). The theory of queues with a single server. Proceedings of the Cambridge Philosophical Society 48(2).">9</a>]</sup>, según la cual una solicitud empieza a atenderse cuando llega o cuando termina la anterior, lo que ocurra más tarde.

La aplicaremos de dos maneras. Primero reproducimos por cálculo cada una de nuestras pruebas, con los tiempos de llegada que tuvo y, para la solicitud $$k$$, el tiempo de servicio que medimos con la frase $$k$$, que es la que envió.

Después simulamos, para cada carga, doscientas pruebas con llegadas nuevas y tiempos de servicio sacados al azar de los quinientos. Así se ve cuánto puede variar una prueba de treinta segundos:

```python
def simulated_mean(arrivals, service_times):
    done, spent = 0.0, []
    for arrived, service_time in zip(arrivals, service_times, strict=True):
        done = max(arrived, done) + service_time  # on arrival, or when the last one ends
        spent.append(done - arrived)
    return np.mean(spent)


def simulate(arrivals):
    return simulated_mean(arrivals, rng.choice(service_times, len(arrivals)))


for load in [0.8, 0.9, 0.95]:
    print(f"relaxation time at {load:.0%} load: {service / (1 - load**0.5) ** 2:.0f} s")
rng = np.random.default_rng(SEED)
rows = []
for load, (rate, times) in zip(LOADS, one_at_a_time.items(), strict=True):
    own = arrival_times(rate, 30, seed=int(100 * load))  # the arrivals this test had
    sent = np.arange(len(own)) % len(service_times)  # request k sent sentence k
    replay = simulated_mean(own, service_times[sent])
    others = [simulate(arrival_times(rate, 30, seed=1_000 + k)) for k in range(200)]
    low, high = np.percentile(others, [10, 90])
    rows.append({"load, %": round(100 * load), "measured mean, ms": 1000 * times.mean(),
                 "replay, ms": 1000 * replay,
                 "8 in 10 tests: from": 1000 * low, "to": 1000 * high})
simulated = pd.DataFrame(rows)
display(table(simulated, digits=0))
```

<pre class="tfs-printed" markdown="0"><code>relaxation time at 80% load: 5 s
relaxation time at 90% load: 23 s
relaxation time at 95% load: 94 s</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">load, %</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">measured mean, ms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">replay, ms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">8 in 10 tests: from</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">to</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">72</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">96</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">83</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">73</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">122</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">117</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">98</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">198</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">189</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">182</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">118</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">259</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">532</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">514</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">161</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">427</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">311</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">305</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">221</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">903</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">439</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">460</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">261</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,243</td></tr></tbody></table></div>

```python
rhos = np.linspace(0.05, 0.97, 100)
fig, ax = plt.subplots(figsize=(8, 3.8))
measured = [1000 * times.mean() for times in one_at_a_time.values()]
ax.plot(rhos, 1000 * (service + rhos / (1 - rhos) * (1 + c_s**2) / 2 * service),
        color=COLORS["att"], label="Kingman's approximation")
ax.plot(rhos, 1000 * service / (1 - rhos), color=COLORS["muted"], linestyle=(0, (3, 3)),
        label="M/M/1")
ax.vlines(LOADS, simulated["8 in 10 tests: from"], simulated["to"],
          color=COLORS["dec"], alpha=0.3, linewidth=7,
          label="8 in 10 simulated 30-second tests")
ax.plot(LOADS, simulated["replay, ms"], "x", color=COLORS["dec"], markersize=8,
        label="replay of the test")
ax.plot(LOADS, measured, "o", color=COLORS["dec"], label="measured mean")
ax.set_xlabel("utilization ρ = λ / μ")
ax.set_ylabel("mean latency, ms")
ax.set_ylim(0, 1.15 * max(max(measured), simulated["to"].max()))
ax.set_title("Latency against load, one request at a time")
ax.legend(frameon=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/08/es/output-02.png" alt="Cerca del límite de capacidad, la latencia se dispara y los resultados de las pruebas se dispersan. Latencia media según la utilización, con las solicitudes de una en una. La curva de Kingman y la línea discontinua de M/M/1 casi coinciden, y las medias medidas las siguen hasta 0,7. Las bandas pálidas muestran dónde caen 8 de cada 10 pruebas simuladas; el punto de 0,8 queda por encima de la suya, y las cruces, que son las mismas pruebas reproducidas por cálculo, casi tapan los puntos medidos" loading="lazy">

Nuestros tiempos de servicio están casi tan dispersos como los de una distribución exponencial, $$c_s = 0{,}91$$, a causa de las pocas frases en las que el modelo entra en bucle, y por eso la curva de Kingman casi coincide con la de M/M/1. Las medias medidas siguen a las dos curvas hasta el 70% de la capacidad. Más arriba los resultados se dispersan mucho, como muestran las bandas, y el punto del 80% queda incluso fuera de su banda.

Las pruebas reproducidas por cálculo resuelven la duda. Una docena de líneas de aritmética, sin ningún servidor, toma los tiempos de llegada de cada prueba y el tiempo de servicio de cada frase enviada y reproduce todas las medias medidas, incluida la del 80%, con un error máximo del 7%.

En esa prueba, entre el segundo 18 y el 21, cayó una ráfaga que superaba en una cuarta parte lo que el servidor podía atender, y con ella dos de las frases más lentas del tráfico, una de ellas la de Darwin, la que acabó en bucle. La cola que se formó tardó en vaciarse casi todo lo que quedaba de prueba.

En la prueba del 90% esas dos frases llegaron justo antes de un rato más tranquilo, y a los tres segundos su cola había desaparecido. Por lo tanto, este servidor se comporta como una cola y nada más, y cada prueba de treinta segundos es una tirada de dados.

De aquí salen dos reglas prácticas. Por debajo del 70% de la capacidad, más o menos, basta una prueba corta. Cerca del límite, una sola prueba puede dar casi cualquier resultado. Al 95%, la media de ocho de cada diez pruebas de treinta segundos queda entre la cuarta parte y algo más del valor que da la fórmula de Kingman para el régimen estacionario.

Eso explica que el punto medido al 95% esté tan por debajo de la curva. Con esa carga el tiempo de relajación es de 94 segundos, y en treinta, un tercio de ese tiempo, una cola que empieza vacía no llega al régimen estacionario. Cerca del límite, haga pruebas largas, o muchas, antes de fiarse de un número.

## 8. Lotes dinámicos
{: id="8-dynamic-batching"}

En la sección 5 vimos que un lote de dieciséis cuesta lo que unas pocas frases sueltas. Las solicitudes que esperan en una cola ya son un lote, y al agrupador de la sección 6 le basta con tomarlas juntas. La primera y todo lo que llegue en los milisegundos siguientes se traduce de una vez.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/08/es/batching-light.png" width="760" alt="Por lotes, la cola se vacía con la mitad de llamadas al modelo. Las mismas solicitudes, que llegan a lo largo del tiempo, atendidas de dos maneras. De una en una, cada solicitud espera a todas las anteriores. Con lotes dinámicos, las que llegan mientras se traduce un lote pasan juntas al siguiente" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/08/es/batching-dark.png" width="760" alt="Por lotes, la cola se vacía con la mitad de llamadas al modelo. Las mismas solicitudes, que llegan a lo largo del tiempo, atendidas de dos maneras. De una en una, cada solicitud espera a todas las anteriores. Con lotes dinámicos, las que llegan mientras se traduce un lote pasan juntas al siguiente" loading="lazy">

El precio es una espera, de `max_wait` como mucho, para la primera solicitud de cada lote cuando el servidor está ocioso. A cambio, bajo carga se traducen muchas solicitudes por lo que cuestan unas pocas.

Con los datos de la sección 5 se puede hacer además un pronóstico. Allí los lotes de dieciséis daban unas cuatro veces el caudal de las frases sueltas.

El servidor rendirá menos, porque agrupa lo que llega, frases cortas y largas mezcladas, y cada solicitud espera a la más larga de su lote. Entre dos y cuatro veces la capacidad de antes parece una estimación razonable.

Probemos el mismo servidor con lotes de hasta dieciséis, primero con las mismas cargas y las mismas llegadas, y después con cargas que antes no podía aguantar:

```python
server.terminate()
server.wait()
server = start_server(8002, max_batch=16, max_wait_ms=5)
URL = "http://127.0.0.1:8002/translate"
batched = {}
for load in LOADS + [1.5, 2, 2.5, 3]:
    rate = load * mu
    batched[rate] = await load_test(URL, rate, 30, traffic, seed=int(100 * load))
    p50, p90 = np.percentile(batched[rate], [50, 90]) * 1000
    print(f"{rate:5.1f} requests/s, {load:.0%} of the capacity one at a time: "
          f"p50 {p50:6.0f} ms, p90 {p90:6.0f} ms")
```

<pre class="tfs-printed" markdown="0"><code>  3.3 requests/s, 20% of the capacity one at a time: p50     61 ms, p90    131 ms
  6.7 requests/s, 40% of the capacity one at a time: p50     69 ms, p90    138 ms
 10.0 requests/s, 60% of the capacity one at a time: p50     77 ms, p90    164 ms
 11.7 requests/s, 70% of the capacity one at a time: p50     88 ms, p90    216 ms
 13.3 requests/s, 80% of the capacity one at a time: p50    103 ms, p90    310 ms
 15.0 requests/s, 90% of the capacity one at a time: p50    104 ms, p90    279 ms
 15.8 requests/s, 95% of the capacity one at a time: p50    104 ms, p90    228 ms
 25.0 requests/s, 150% of the capacity one at a time: p50    162 ms, p90    439 ms
 33.3 requests/s, 200% of the capacity one at a time: p50    265 ms, p90    867 ms
 41.6 requests/s, 250% of the capacity one at a time: p50    573 ms, p90   1449 ms
 50.0 requests/s, 300% of the capacity one at a time: p50   1392 ms, p90   2948 ms</code></pre>

```python
fig, ax = plt.subplots(figsize=(8, 3.8))
for runs, colour, name in [(one_at_a_time, COLORS["dec"], "one at a time"),
                           (batched, COLORS["enc"], "dynamic batching, up to 16")]:
    rates = list(runs)
    p50 = [1000 * np.percentile(runs[rate], 50) for rate in rates]
    p90 = [1000 * np.percentile(runs[rate], 90) for rate in rates]
    ax.plot(rates, p50, "o-", color=colour, label=f"{name}: median")
    ax.plot(rates, p90, "o--", color=colour, alpha=0.6, label=f"{name}: 90th percentile")
ax.axvline(mu, color=COLORS["muted"], linewidth=1, linestyle=(0, (3, 3)))
ax.text(mu, ax.get_ylim()[1] * 0.92, " capacity one at a time", color=COLORS["muted"],
        fontsize=9)
ax.set_yscale("log")
ax.set_xlabel("requests per second")
ax.set_ylabel("latency, ms (log scale)")
ax.set_title("The same server, without and with dynamic batching")
ax.legend(frameon=False, fontsize=8)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/08/es/output-03.png" alt="Con lotes dinámicos el servidor aguanta cargas muy por encima de su antigua capacidad. De una en una (en rojo), la latencia se dispara antes de llegar a la línea vertical discontinua que marca esa capacidad. Con lotes de hasta 16 (en verde), las pruebas siguen hasta 50 solicitudes por segundo, y la mediana solo pasa de 1000 ms en la última. Líneas continuas para la mediana y discontinuas para el percentil 90; escala logarítmica en la latencia" loading="lazy">

Con las cargas que el servidor ya aguantaba, los lotes apenas se notan en las más bajas y se notan mucho cerca del límite.

Al 20% de la capacidad antigua los dos servidores contestan casi igual de rápido, y el de los lotes tarda un par de milisegundos más, que es lo que cuesta `max_wait`. Al 95% la mediana baja de 366 ms a 104, y el percentil 90, de 874 ms a 228.

Además, el servidor aguanta ahora cargas con las que antes no podía. Con una vez y media la capacidad antigua la mediana es de 162 ms, y con el doble, de 265 ms. Con dos veces y media la latencia sube mucho, y con el triple la cola no deja de crecer mientras dura la prueba.

<p class="takeaway" markdown="1">La capacidad se multiplicó más o menos por dos y medio. Cae dentro del pronóstico, y no llega al cuádruple de la sección 5 porque cada lote espera a su frase más larga.</p>

Quedan por elegir los dos ajustes, y las mediciones de arriba dicen cómo. Con el servidor ocioso, `max_wait` es latencia añadida; bajo carga casi no cuenta, porque la cola llena los lotes mientras el modelo trabaja. Déjelo en una fracción pequeña del tiempo de servicio.

`max_batch` conviene ponerlo donde se aplana el caudal de la sección 5. A partir de ahí, un lote más grande apenas añade caudal, y todas las solicitudes que lleva tienen que esperar a que termine entero.

<div class="callout" markdown="1">
<p class="callout-label">En la práctica</p>

A este servidor le falta una cosa, un límite para la cola. Por encima de la capacidad la latencia crece mientras dure la sobrecarga, y los últimos puntos del gráfico dependen más de lo que dure la prueba que del servidor. En producción se le pone tope a la cola, y a las solicitudes que no caben se les contesta con un 503, «inténtelo más tarde».
</div>

Los servidores de grandes modelos de lenguaje llevan la idea más lejos. Para una sola solicitud un LLM genera cientos de tokens, y si hubiera que esperar a que terminara el lote entero, las respuestas cortas quedarían retenidas detrás de las largas. Por eso vLLM y sus predecesores agrupan paso a paso. La secuencia terminada sale del lote después de su último token, y en el paso siguiente entra otra<sup class="cite">[<a href="#ref-10" id="cite-11" data-ref="10" aria-label="Referencia 10: Yu, G.-I. et al. (2022). Orca: A Distributed Serving System for Transformer-Based Generative Models. OSDI. Iteration-level scheduling.">10</a>, <a href="#ref-11" id="cite-12" data-ref="11" aria-label="Referencia 11: Kwon, W. et al. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP. vLLM.">11</a>]</sup>.

Nuestras frases son lo bastante cortas para que compense agrupar solicitudes enteras.

## 9. Una página con Gradio
{: id="9-a-gradio-page"}

Una API es para programas. A las personas les sirve más una página con un cuadro de texto. Con [Gradio](https://www.gradio.app/docs) se hace en unas líneas, y puede vivir dentro de la misma aplicación de FastAPI, de modo que la página y la API comparten un solo modelo y una sola cola:

```python
%%writefile perevod/src/perevod/demo.py
import gradio as gr

EXAMPLES = ["My brother lives in a small town by the sea.",
            "Every morning I drink tea and read the news.",
            "The cat is sleeping on the windowsill.", "Tom is afraid of the dark."]
ABOUT = """# perevod
English to Russian with a small Transformer built from scratch in the course
[Transformers: from scratch to production][course]. It was trained on short everyday
sentences; its [model card][card] says where it fails.

[course]: https://github.com/mlsamurai/transformers-from-scratch
[card]: https://huggingface.co/xmarva/perevod-en-ru"""


def build_demo(app):
    async def translate(text):
        return await app.state.batcher.translate(text)  # through the same queue as the API

    with gr.Blocks(title="perevod") as demo:
        gr.Markdown(ABOUT)
        source = gr.Textbox(label="English", lines=3)
        target = gr.Textbox(label="Russian", lines=3)
        button = gr.Button("Translate", variant="primary")
        # no limit: Gradio would otherwise send its visitors one at a time
        button.click(translate, source, target, concurrency_limit=None)
        gr.Examples(EXAMPLES, source)
    return demo
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/src/perevod/demo.py</code></pre>

La página traduce por medio de `app.state.batcher`. Las personas que la usan y los programas que llaman a la API esperan en la misma cola y llenan los mismos lotes.

Para conseguirlo hace falta un parámetro. Gradio pasa los clics por una cola propia, por defecto de uno en uno, y con `concurrency_limit=None` los deja llegar todos a la nuestra.

Gradio es una dependencia pesada, y por eso va en un extra aparte, `demo`, y la página solo aparece con `--demo`. Este es su aspecto:

<img class="tfs-figure" src="/assets/posts/tfs/08/gradio.png" width="700" alt="La página de perevod hecha con Gradio. Una descripción breve con enlaces al curso y a la ficha del modelo, un cuadro para el texto inglés con «My brother lives in a small town by the sea.», debajo el del ruso con «Мой брат живёт в маленьком городке у моря.», un botón Translate y cuatro frases de ejemplo" loading="lazy">

```python
server.terminate()
server.wait()
!{sys.executable} -m pip install -q -e "./perevod[demo]"
server = start_server(8003, max_batch=16, demo=True)
page = httpx.get("http://127.0.0.1:8003/")
answer = httpx.post("http://127.0.0.1:8003/translate", json={"text": "Do you dream?"})
server.terminate()
server.wait()
print("the page:", page.status_code, "| the API:", answer.json())
```

<pre class="tfs-printed" markdown="0"><code>  Installing build dependencies ... done
  Checking if build backend supports build_editable ... done
  Getting requirements to build editable ... done
  Installing backend dependencies ... done
  Preparing editable metadata (pyproject.toml) ... done
  Building editable for perevod (pyproject.toml) ... done
ERROR: pip&#x27;s dependency resolver does not currently take into account all the packages that are installed. This behaviour is the source of the following dependency conflicts.
dopamine-rl 4.1.2 requires gym&lt;=0.25.2, but you have gym 0.26.2 which is incompatible.
the page: 200 | the API: {&#x27;translation&#x27;: &#x27;Ты видишь сны?&#x27;}</code></pre>

La página y la API contestan. En Kaggle, pip imprime además un error sobre `dopamine-rl` y `gym`, dos paquetes del entorno de Kaggle que son incompatibles entre sí. Con los nuestros no tiene nada que ver.

## 10. Las pruebas del paquete y la versión 0.2.0
{: id="10-tests-and-the-release-of-020"}

El servidor tiene sus propias pruebas, con el modelo diminuto de la lección 7. pytest ejecuta la aplicación dentro de su mismo proceso. El `TestClient` de FastAPI la llama sin pasar por la red y pone en marcha su lifespan, así que el agrupador es el de verdad.

La última prueba es la que más importa. Comprueba que cada solicitud de un lote reciba su propia traducción. El fallo que busca es el de la lección 7, «las traducciones vuelven en otro orden», un nivel más arriba, donde la solicitud A recibiría la traducción de la B.

`TestClient` envía una solicitud y espera la respuesta, y así nunca puede meter dos en un lote. Por eso esa prueba envía sus cuatro a la vez, con un cliente asíncrono de HTTPX.

Con `ASGITransport`, HTTPX llama a la aplicación directamente, sin uvicorn ni red, pero así el lifespan no se ejecuta. La prueba entra en él por su cuenta, dentro de un bucle de eventos propio que le da `asyncio.run`, y después comprueba que el agrupador vio de verdad un solo lote de cuatro.

```python
%%writefile perevod/tests/test_server.py
import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from perevod.server import create_app


@pytest.fixture
def client(tiny_dir):
    app = create_app(str(tiny_dir), max_wait=0.05)
    with TestClient(app) as client:  # entering it runs the lifespan: model and batcher
        yield client


def test_the_health_check(client):
    assert client.get("/health").json()["status"] == "ok"


def test_the_api_translates_like_the_package(client, translator, pairs):
    english = next(iter(pairs))
    response = client.post("/translate", json={"text": english})
    assert response.json() == {"translation": translator.translate(english)}


def test_a_text_too_long_is_refused(client):
    assert client.post("/translate", json={"text": "tom " * 2000}).status_code == 422


def test_requests_in_one_batch_get_their_own_translations(tiny_dir, pairs):
    app = create_app(str(tiny_dir), max_wait=0.2)

    async def ask_all():
        async with app.router.lifespan_context(app):  # the model and the batcher
            transport = httpx.ASGITransport(app=app)
            base_url = "http://perevod"
            async with httpx.AsyncClient(transport=transport, base_url=base_url) as client:
                requests = []
                for english in pairs:
                    requests.append(client.post("/translate", json={"text": english}))
                return await asyncio.gather(*requests)

    responses = asyncio.run(ask_all())
    assert app.state.batcher.batch_sizes == [len(pairs)]  # one batch for all of them
    for response, russian in zip(responses, pairs.values(), strict=True):
        assert response.json()["translation"] == russian
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/tests/test_server.py</code></pre>

Al releer la lección 7 para preparar esta versión encontré dos huecos en sus pruebas, y la 0.2.0 los cierra.

En la lección 7 introdujimos a propósito, entre otros errores, un dropout que se queda encendido, para ver qué pruebas lo detectaban. Una de las que lo detectaron fue la que exige que la misma entrada dé la misma traducción.

Luego, en la sección 11 de esa lección, hicimos que el modelo diminuto se aprendiera de memoria sus cuatro pares, y quedó tan seguro de sí mismo que el dropout ya solo le cambia alguna palabra de vez en cuando. Desde entonces la prueba solo detecta el error si hay suerte, y en la segunda cuadrícula de la lección 7 no la hubo.

Una prueba que compara salidas puede perder así su eficacia cuando cambia el modelo; una comprobación directa, no. Este es el archivo, con una prueba más al final:

```python
%%writefile perevod/tests/test_translator.py
import pytest


def test_an_empty_input_has_an_empty_translation(translator):
    assert translator.translate(["", "   ", "tom reads"])[:2] == ["", ""]


def test_a_string_gives_a_string_and_a_list_gives_a_list(translator):
    assert isinstance(translator.translate("tom reads"), str)
    assert isinstance(translator.translate(["tom reads"]), list)


def test_spaces_and_line_breaks_change_nothing(translator):
    expected = translator.translate("tom reads a book")
    assert translator.translate("tom  reads\na book") == expected


def test_a_long_input_is_cut_with_a_warning(translator):
    long_text = " ".join(["tom reads a book ."] * 10)  # 50 tokens, the model has 32 places
    with pytest.warns(UserWarning, match="cut"):
        translation = translator.translate(long_text)
    assert isinstance(translation, str)


def test_the_translator_switches_dropout_off(translator):
    assert not translator.model.training
```

<pre class="tfs-printed" markdown="0"><code>Overwriting perevod/tests/test_translator.py</code></pre>

El segundo hueco está en la CI. La tarea del wheel solo ejecutaba `perevod --version`, y gracias al `import perevod` ligero de la lección 7 ese comando no carga ni PyTorch ni el código del modelo. Un wheel sin `decoding.py` habría pasado la prueba.

Ahora esa tarea instala el wheel con las dependencias de prueba y ejecuta contra él las pruebas rápidas, desde una carpeta que está fuera del código fuente. Y la tarea de calidad empieza en cuanto alguien le pone a un pull request la etiqueta `model`, sin esperar al siguiente push:

```python
write(".github/workflows/perevod.yml", """
name: perevod

on:
  push:
    branches: [main]
    paths: ["perevod/**", ".github/workflows/perevod.yml"]
  pull_request:
    types: [opened, synchronize, reopened, labeled]  # labeled: see the quality job
    paths: ["perevod/**", ".github/workflows/perevod.yml"]
  schedule:
    - cron: "0 6 * * 1"  # Mondays: the published model against the golden file

defaults:
  run:
    working-directory: perevod  # the package lives in a folder of the course repository

env:
  # PyTorch's CPU build, without gigabytes of CUDA libraries
  PIP_EXTRA_INDEX_URL: https://download.pytorch.org/whl/cpu

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python: ["3.10", "3.13"]  # the oldest Python the package promises, and the newest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: ${{ matrix.python }}
      - run: pip install -e ".[test]"
      - run: ruff check .
      - run: pytest -q -m "not slow"

  wheel:
    # tests import the package from its folder; this job checks what users install
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: "3.12"
      - run: pip wheel --no-deps --wheel-dir dist .
      - run: pip install "$(ls dist/*.whl)[test]"
      - name: The installed command works outside the source tree
        working-directory: /tmp
        run: perevod --version
      - name: The fast tests pass against the installed wheel, outside the source tree
        working-directory: /tmp
        run: pytest -q -p no:cacheprovider -m "not slow" "$GITHUB_WORKSPACE/perevod/tests"

  quality:
    # slow, downloads the model: on main, on Mondays, on pull requests labelled "model"
    if: >-
      github.event_name != 'pull_request' ||
      contains(github.event.pull_request.labels.*.name, 'model')
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: "3.12"
      - uses: actions/cache@v6
        with:
          path: ~/.cache/huggingface
          key: huggingface-${{ hashFiles('perevod/src/perevod/translator.py') }}
      - run: pip install -e ".[test]"
      - run: pytest -q -m slow
""")
```

```python
!{sys.executable} -m pip install -q -e "./perevod[test,serve]"
!cd perevod && {sys.executable} -m pytest -q -p no:cacheprovider --color=no
```

<pre class="tfs-printed" markdown="0"><code>  Installing build dependencies ... done
  Checking if build backend supports build_editable ... done
  Getting requirements to build editable ... done
  Installing backend dependencies ... done
  Preparing editable metadata (pyproject.toml) ... done
  Building editable for perevod (pyproject.toml) ... done
..........................                                               [100%]
26 passed in 12.65s
</code></pre>

Pasan todas, incluidas las lentas. Esta versión se apoya sobre todo en la prueba patrón de la lección 7. La búsqueda en haz con caché, el nuevo paso de decodificación y las cachés reordenadas producen exactamente lo que producía la 0.1.0 en las doce frases guardadas. El umbral de chrF sigue donde estaba, y en la sección 3 comparamos otras 530 frases palabra por palabra.

Por eso la 0.2.0 es una versión **menor**, en los términos de la lección 7. Trae cosas nuevas (el servidor, la página, la velocidad) y no cambia ninguna traducción ni rompe ninguna llamada que funcionara en la 0.1.0.

La versión es un commit y una etiqueta, `perevod-v0.2.0`, en el repositorio del curso. En su propia máquina se instala y arranca así (en Linux sin GPU, añada `--extra-index-url https://download.pytorch.org/whl/cpu` al primer comando, o pip descargará con PyTorch gigabytes de bibliotecas de CUDA):

```bash
pip install "perevod[demo] @ git+https://github.com/mlsamurai/transformers-from-scratch@perevod-v0.2.0#subdirectory=perevod" "tokenizers<1"
perevod-server --port 8000 --demo
```

El `tokenizers<1` está ahí porque la 0.2.0 salió antes que `tokenizers` 1.0, donde los métodos que llama perevod pasaron a otra clase. Sin ese límite, pip toma el `tokenizers` más reciente, y el servidor arranca, pero responde a todas las traducciones con un error 500.

Después abra http://127.0.0.1:8000 para ver la página y http://127.0.0.1:8000/docs para la API, o pregunte desde una terminal:

```bash
curl -X POST http://127.0.0.1:8000/translate -H "Content-Type: application/json" -d '{"text": "Hello!"}'
```

## 11. Lo mismo con su propio modelo
{: id="11-the-same-for-your-own-model"}

El método no depende de perevod. Mida primero el tiempo de servicio, con las solicitudes una detrás de otra y con entradas como las que envían sus usuarios, y calcule la capacidad $$\mu = 1/S$$.

Luego haga pruebas de lazo abierto con distintas cargas, desde un quinto de $$\mu$$ hasta casi el total; `arrival_times` y `load_test`, las funciones de arriba, sirven para cualquier servicio HTTP.

Cerca del límite de capacidad, mantenga cada carga durante muchos tiempos de relajación de la cola, es decir, minutos en vez de segundos. Descarte el primer tramo, mientras la cola se llena, y cuente los errores junto con las latencias. Mire la mediana y el percentil 90; el 99, solo si tiene miles de solicitudes.

Después ponga las medias al lado de la curva de Kingman. Si la siguen, ya entiende su servidor y puede predecir qué pasará cuando crezca el tráfico.

Si no la siguen, hay algo más que la cola. Quizá otro proceso ocupa la CPU, o los tiempos de servicio se midieron con entradas que no se parecen a las reales. En la hora de más tráfico, la carga no debería pasar del 60–70% de la capacidad. Si con eso el servidor se le queda corto, agrupe en lotes y vuelva a medir.

## Fuentes
{: id="references"}

1. {:#ref-1} Linden, G. (2006). [Make Data Useful](https://glinden.blogspot.com/2006/12/slides-from-my-talk-at-stanford.html), charla en Stanford. *La diapositiva con los 100 ms de Amazon y los 500 ms de Google.* <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Brutlag, J. (2009). [Speed Matters for Google Web Search](https://services.google.com/fh/files/blogs/google_delayexp.pdf). Google. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Dean, J., Barroso, L. A. (2013). [The Tail at Scale](https://doi.org/10.1145/2408776.2408794). Communications of the ACM 56(2). <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} PyTorch: [cuantización dinámica](https://docs.pytorch.org/docs/stable/generated/torch.ao.quantization.quantize_dynamic.html), [hilos en la CPU](https://docs.pytorch.org/docs/2.8/notes/cpu_threading_torchscript_inference.html). <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} [NVIDIA Triton: agrupador dinámico](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html). <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Tene, G. (2013). [Coordinated Omission](https://groups.google.com/g/mechanical-sympathy/c/icNZJejUHfE/m/BfDekfBEs_sJ), en la lista mechanical-sympathy; y la charla [How NOT to Measure Latency](https://www.youtube.com/watch?v=lJ8ydIuPFeU) (2015). <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Kingman, J. F. C. (1961). [The single server queue in heavy traffic](https://doi.org/10.1017/S0305004100036094). Proceedings of the Cambridge Philosophical Society 57(4). <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Morse, P. M. (1955). [Stochastic Properties of Waiting Lines](https://doi.org/10.1287/opre.3.3.255). Operations Research 3(3). *El tiempo de relajación de una cola.* <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Lindley, D. V. (1952). [The theory of queues with a single server](https://doi.org/10.1017/S0305004100027638). Proceedings of the Cambridge Philosophical Society 48(2). <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Yu, G.-I. et al. (2022). [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu). OSDI. *Lotes que se recomponen en cada paso.* <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Kwon, W. et al. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180). SOSP. *vLLM.* <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Generadores de carga de lazo abierto: [wrk2](https://github.com/giltene/wrk2); k6, [modelos abierto y cerrado](https://grafana.com/docs/k6/latest/using-k6/scenarios/concepts/open-vs-closed/).
13. {:#ref-13} Harchol-Balter, M. (2013). *Performance Modeling and Design of Computer Systems: Queueing Theory in Action*. Cambridge University Press. *La cola M/M/1.*
14. {:#ref-14} [FastAPI](https://fastapi.tiangolo.com), [Uvicorn](https://www.uvicorn.org), [Gradio](https://www.gradio.app/docs), [HTTPX](https://www.python-httpx.org).
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformers-from-scratch-07-package/">← Lección 7. De un notebook a un paquete de Python</a> <a href="/blog/2026/transformers-from-scratch-09-docker/">Lección 9. Una imagen de Docker que arranque igual dentro de un año →</a></p>

{% endraw %}
