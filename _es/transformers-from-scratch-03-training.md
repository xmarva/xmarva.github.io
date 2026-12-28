---
layout: post
lang: es
permalink: /es/blog/2026/transformers-from-scratch-03-training/
title: "Enseñamos a traducir a un Transformer"
date: 2025-07-22 12:00:00
last_updated: 2026-11-02
description: "Medio millón de pares de frases, una GPU gratuita y veinte minutos. Después, tres maneras de decodificar: la voraz, la búsqueda en haz y el muestreo."
tags: [transformers-from-scratch, training, decoding, beam-search, pytorch]
categories: machine-learning
thumbnail: /assets/posts/tfs/03/es/cover.png
og_image: https://modelsofmind.com/assets/posts/tfs/03/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Transformers desde cero hasta producción</strong> · lección 3 de 10 · <a href="/teaching/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformers-from-scratch-03-training-decoding">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformers-from-scratch/blob/main/notebooks/colab/03_training.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformers-from-scratch">código en GitHub</a></p>

Hágale dos veces la misma pregunta a un chatbot y puede que le dé dos respuestas distintas. Pídale dos veces la misma traducción a un traductor automático y obtendrá dos veces el mismo texto. Las redes que llevan dentro son parientes cercanas, así que la diferencia no está en el modelo.

Está en el paso siguiente. Todos los modelos de esta familia dan probabilidades para el próximo token, y un procedimiento aparte, la **decodificación**, convierte esas probabilidades en texto. Así vienen configurados de fábrica cuatro modelos reales, según sus propios archivos de configuración:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/03/es/hero-light.png" width="760" alt="Los traductores buscan y los modelos de chat sortean. opus-mt-en-ru y m2m100 traducen con búsqueda en haz, con 4 y 5 candidatas; Llama 3.1 Instruct y Qwen 2.5 Instruct muestrean con temperaturas de 0,6 y 0,7" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/03/es/hero-dark.png" width="760" alt="Los traductores buscan y los modelos de chat sortean. opus-mt-en-ru y m2m100 traducen con búsqueda en haz, con 4 y 5 candidatas; Llama 3.1 Instruct y Qwen 2.5 Instruct muestrean con temperaturas de 0,6 y 0,7" loading="lazy">

Los traductores *buscan* la frase más probable. Los modelos de chat *muestrean*, es decir, sortean cada token según su probabilidad. Al final de esta lección habrá programado los dos métodos y sabrá por qué cada grupo eligió el suyo.

Antes hace falta un modelo con probabilidades que valga la pena decodificar. En la lección 2 nuestro Transformer solo sabía repetir como un loro el token que acababa de leer, o recitar dieciséis frases aprendidas de memoria.

Ahora lo entrenaremos con medio millón de pares de frases, en una GPU gratuita y en unos veinte minutos, según la receta del artículo de 2017: lotes medidos en tokens, una pérdida suavizada, Adam con calentamiento y aritmética de media precisión. Cada pieza se explica y se prueba antes de incorporarla al bucle.

**Qué vamos a hacer**

1. Repartir medio millón de pares en lotes que apenas desperdicien espacio en relleno.
2. Armar el paso de entrenamiento: suavizado de etiquetas, Adam con el calendario de la tasa de aprendizaje del
   artículo, recorte del gradiente, precisión mixta. Y entrenar una vez sin calentamiento, para ver qué aporta.
3. Entrenar el Transformer de la lección 2 y leer sus traducciones época tras época.
4. Decodificar de tres maneras: voraz, con búsqueda en haz y por muestreo.
5. Mirar dentro: ¿se fija ya *сказала* en *she*? Y poner nuestro modelo al lado de opus-mt-en-ru.

**Qué hace falta**: una GPU. En Kaggle, *Settings → Accelerator → GPU*; en Colab, *Runtime → Change runtime type → T4 GPU*.

El notebook descarga los datos y el tokenizador de la lección 1 e importa el modelo de la lección 2. Ejecutarlo entero lleva menos de una hora.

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
import json
import math
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from tfs.model import Transformer
from tfs.viz import heatmap
from tokenizers import Tokenizer

SMOKE = env.smoke()  # CI runs the lesson on a tiny slice; you train in full
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda" or SMOKE, "This lesson trains a model: switch to a GPU (see above)."
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

Los datos y el tokenizador de la lección 1 se descargan del Hub de Hugging Face:

```python
tokenizer_path = hf_hub_download("xmarva/tfs-bpe-en-ru-16k", "tokenizer.json")
tokenizer = Tokenizer.from_file(tokenizer_path)

splits = {}
for name in ["train", "validation", "test"]:
    path = hf_hub_download(
        "xmarva/tfs-tatoeba-en-ru", f"data/{name}.parquet", repo_type="dataset"
    )
    splits[name] = pd.read_parquet(path)
train, valid, test = splits["train"], splits["validation"], splits["test"]

VOCAB_SIZE = tokenizer.get_vocab_size()
PAD = tokenizer.token_to_id("<pad>")
BOS = tokenizer.token_to_id("<bos>")
EOS = tokenizer.token_to_id("<eos>")
print("train:", len(train), "validation:", len(valid), "test:", len(test))
```

<pre class="tfs-printed" markdown="0"><code>train: 508093 validation: 10370 test: 36385</code></pre>

## 1. Cómo pasan los modelos reales de las probabilidades al texto
{: id="1-how-real-models-turn-probabilities-into-text"}

Un modelo como el nuestro nunca entrega una frase. En cada paso da una probabilidad para cada token de su vocabulario, a partir de la frase original y de lo que ya lleva escrito. Así escribe nuestra frase opus-mt-en-ru, el traductor con el que nos mediremos en la lección 4:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/03/es/decode-steps-light.png" width="760" alt="Una traducción se escribe token a token. opus-mt-en-ru traduce «The researcher said she was exhausted.»; se ven cuatro de sus pasos, cada uno con los cuatro tokens más probables. En el verbo, «сказал» recibe 0,52, «сказала» 0,20 y el sufijo «ница» 0,03. Si se toma siempre el token más probable, sale «Исследователь сказал, что она устала.»" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/03/es/decode-steps-dark.png" width="760" alt="Una traducción se escribe token a token. opus-mt-en-ru traduce «The researcher said she was exhausted.»; se ven cuatro de sus pasos, cada uno con los cuatro tokens más probables. En el verbo, «сказал» recibe 0,52, «сказала» 0,20 y el sufijo «ница» 0,03. Si se toma siempre el token más probable, sale «Исследователь сказал, что она устала.»" loading="lazy">

Hay pasos fáciles. Después de *Ис*, casi toda la probabilidad es para *следователь*. En otros hay que elegir de verdad. Al llegar al verbo («dijo», que en ruso tiene género), el modelo da cerca de la mitad de la probabilidad al masculino *сказал* y una quinta parte al femenino *сказала*. Incluso reserva una pequeña parte para *ница*, el sufijo que convertiría al investigador en investigadora.

El modelo solo da estos números. Con ellos, un procedimiento aparte, la **decodificación**, elige el token que se escribe. En la figura se usa el más sencillo de todos, que toma en cada paso el token más probable. De ahí sale la traducción en masculino que veremos en la sección 8.

Un modelo del Hub de Hugging Face puede traer un `generation_config.json`, donde sus autores dejan la configuración que recomiendan para decodificar. Leamos cuatro, los de dos traductores y los de dos modelos de chat:

```python
GENERATION_CONFIGS = {
    "opus-mt-en-ru (translator)": "Helsinki-NLP/opus-mt-en-ru",
    "m2m100 418M (translator)": "facebook/m2m100_418M",
    "Llama 3.1 8B Instruct (chat)": "unsloth/Meta-Llama-3.1-8B-Instruct",
    "Qwen 2.5 7B Instruct (chat)": "Qwen/Qwen2.5-7B-Instruct",
}

rows = []
for name, repo in GENERATION_CONFIGS.items():
    with open(hf_hub_download(repo, "generation_config.json")) as f:
        config = json.load(f)
    rows.append(
        {
            "model": name,
            "beams": config.get("num_beams", 1),
            "samples": config.get("do_sample", False),
            "temperature": config.get("temperature", "–"),
            "top-p": config.get("top_p", "–"),
        }
    )
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">beams</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">samples</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">temperature</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">top-p</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">opus-mt-en-ru (translator)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">False</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">–</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">–</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">m2m100 418M (translator)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">False</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">–</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">–</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Llama 3.1 8B Instruct (chat)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen 2.5 7B Instruct (chat)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.80</td></tr></tbody></table></div>

En los dos traductores, la columna *beams* dice 4 y 5. Es el tamaño del **haz**, es decir, cuántas traducciones candidatas se siguen en paralelo para que el modelo pueda elegir la frase entera más probable, en lugar de la palabra siguiente más probable.

Los modelos de chat, en cambio, **muestrean** con una **temperatura** menor que 1 y un recorte **top-p**, dos ajustes que regulan cuánto riesgo admite el sorteo. Todo esto lo construiremos en las secciones 8 y 9.

La diferencia viene de lo que se entiende en cada caso por un buen resultado. Una traducción tiene que ser fiel; una respuesta en una conversación, variada y viva.

## 2. El plan
{: id="2-the-plan"}

Entrenar es repetir un mismo paso miles de veces. Cada pieza del bucle tendrá su propia sección:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/03/es/step-light.png" width="760" alt="Un paso de entrenamiento, de principio a fin. Un lote de pares de frases pasa por el Transformer, la pérdida compara los logits con las respuestas correctas, la retropropagación calcula los gradientes, estos se recortan y Adam actualiza los pesos con la tasa de aprendizaje que marca el calendario" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/03/es/step-dark.png" width="760" alt="Un paso de entrenamiento, de principio a fin. Un lote de pares de frases pasa por el Transformer, la pérdida compara los logits con las respuestas correctas, la retropropagación calcula los gradientes, estos se recortan y Adam actualiza los pesos con la tasa de aprendizaje que marca el calendario" loading="lazy">

Primero el modelo recibe un lote de pares de frases y puntúa, en cada posición, todos los tokens que podrían venir a continuación; esas puntuaciones en bruto se llaman **logits**. Después se mide cuánto se alejan de las respuestas correctas (la **pérdida**), se calcula cómo tendría que cambiar cada peso para reducir esa distancia (los **gradientes**, por retropropagación) y se mueve cada peso un poco en la dirección calculada.

La **tasa de aprendizaje** decide cuánto se mueve cada peso, y la manera en que cambia a lo largo del entrenamiento es su **calendario** (schedule).

## 3. Los lotes
{: id="3-batches"}

La GPU lee los datos por lotes, y habrá que decidir qué es un lote. Antes convertimos cada frase en identificadores de tokens, una sola vez, para que el bucle de entrenamiento no tenga que trabajar con texto. `encode_batch` pasa muchas frases a la vez por el tokenizador escrito en Rust:

```python
if SMOKE:
    train = train.sample(3_000, random_state=SEED)
    valid = valid.head(300)


def encode_all(sentences):
    return [encoding.ids for encoding in tokenizer.encode_batch(list(sentences))]


start = time.perf_counter()
train_src, train_tgt = encode_all(train.en), encode_all(train.ru)
valid_src, valid_tgt = encode_all(valid.en), encode_all(valid.ru)
seconds = round(time.perf_counter() - start, 1)
print("tokenized", len(train_src) + len(valid_src), "pairs in", seconds, "s")
```

<pre class="tfs-printed" markdown="0"><code>tokenized 518463 pairs in 35.7 s</code></pre>

¿Cuánto miden las frases, en tokens?

```python
en_lengths = [len(ids) for ids in train_src]
ru_lengths = [len(ids) for ids in train_tgt]

fig, ax = plt.subplots(figsize=(6.4, 3))
bins = np.arange(0, max(en_lengths + ru_lengths) + 2)
ax.hist(en_lengths, bins=bins, color=COLORS["enc"], alpha=0.6, label="English")
ax.hist(ru_lengths, bins=bins, histtype="step", color=COLORS["dec"], label="Russian")
ax.set_yscale("log")  # to see the rare long sentences next to the common short ones
ax.set_xlabel("tokens per sentence")
ax.set_ylabel("sentences")
ax.set_title("Tatoeba sentences are short")
ax.legend()
plt.show()

print("longest English:", max(en_lengths), "tokens; longest Russian:", max(ru_lengths))
```

<img class="tfs-output" src="/assets/posts/tfs/03/es/output-01.png" alt="Las frases de Tatoeba son cortas. Histograma del número de tokens por frase en los datos de entrenamiento, en inglés y en ruso; el eje vertical es logarítmico y la cola de frases largas llega hasta los 90 tokens" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>longest English: 90 tokens; longest Russian: 90</code></pre>

La mayoría de las frases ocupa unos pocos tokens (fíjese en que la escala es logarítmica), y una cola fina de frases largas se extiende hacia la derecha. Para la GPU, esa cola importa.

Dentro de un lote todas las frases se rellenan hasta la longitud de la más larga, y una posición de relleno cuesta tanto como una de verdad. Basta una sola frase larga para que el resto del lote sea casi todo relleno. Por eso dejamos fuera los pocos pares en los que alguno de los dos lados pasa de 64 tokens:

```python
MAX_LEN = 64

keep = []
for i in range(len(train_src)):
    if len(train_src[i]) <= MAX_LEN and len(train_tgt[i]) + 1 <= MAX_LEN:  # +1: <bos>/<eos>
        keep.append(i)
print("training pairs kept:", len(keep), "of", len(train_src))
```

<pre class="tfs-printed" markdown="0"><code>training pairs kept: 508021 of 508093</code></pre>

Ahora, los lotes. Si todos tuvieran el mismo número de frases, los de frases largas saldrían mucho más caros que los demás, así que el tamaño de un lote se mide en **tokens**. A cada lote se le añaden frases mientras el total no pase de `MAX_TOKENS` posiciones, relleno incluido.

Y como el relleno es trabajo perdido, importa *qué* frases comparten lote. Compare un lote aleatorio con otro de frases de longitud parecida. Las celdas violetas son tokens de verdad; las grises, relleno:

```python
def pad_batch(sequences):
    longest = max(len(ids) for ids in sequences)
    batch = torch.full((len(sequences), longest), PAD)
    for row, ids in enumerate(sequences):
        batch[row, : len(ids)] = torch.tensor(ids)
    return batch


by_length = sorted(keep, key=lambda i: len(train_tgt[i]))  # shortest Russian first
examples = {
    "random": random.sample(keep, 12),
    "similar lengths": by_length[len(by_length) // 2 :][:12],  # 12 pairs from the middle
}

for name, rows_of_batch in examples.items():
    batch = pad_batch([train_tgt[i] for i in rows_of_batch])
    padding = (batch == PAD).float().mean().item()
    title = f"A {name} batch: {padding:.0%} padding"
    heatmap(batch != PAD, low="grid", cell=0.18, title=title)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/03/es/output-02.png" alt="Más de la mitad de un lote aleatorio es relleno. Doce frases rusas, una por fila; en violeta los tokens, en gris el relleno, que ocupa el 57% de las celdas" loading="lazy">

<img class="tfs-output" src="/assets/posts/tfs/03/es/output-03.png" alt="Con frases de la misma longitud no hace falta relleno. Doce filas de siete tokens, con todas las celdas en violeta" loading="lazy">

El remedio habitual es **agrupar por longitud** (bucketing). Se ordenan los pares del más corto al más largo, se corta la lista en lotes y se baraja el orden de los lotes. Así, a lo largo de una época, el modelo sigue viendo una mezcla aleatoria de longitudes, y en cada lote casi no queda relleno.

De eso se encarga `make_batches`, que además construye los tres tensores que necesita un paso de entrenamiento, como en la lección 2: los identificadores ingleses; los rusos precedidos de `<bos>`, que lee el decodificador, y los mismos rusos seguidos de `<eos>`, que es lo que tiene que predecir.

```python
def make_batches(src, tgt, rows, max_tokens, sort=True):
    if sort:
        # similar lengths side by side
        rows = sorted(rows, key=lambda i: (len(tgt[i]), len(src[i])))
    batches, current, longest = [], [], 0
    for i in rows:
        new_longest = max(longest, len(src[i]), len(tgt[i]) + 1)
        if current and new_longest * (len(current) + 1) > max_tokens:  # the batch is full
            batches.append(current)
            current, new_longest = [], max(len(src[i]), len(tgt[i]) + 1)
        current.append(i)
        longest = new_longest
    batches.append(current)

    tensors = []
    for batch in batches:
        src_ids = pad_batch([src[i] for i in batch])
        tgt_in = pad_batch([[BOS] + tgt[i] for i in batch])
        tgt_out = pad_batch([tgt[i] + [EOS] for i in batch])
        tensors.append((src_ids, tgt_in, tgt_out))
    return tensors


def padding_share(batches):
    real, total = 0, 0
    for src_ids, _, tgt_out in batches:
        real += int((src_ids != PAD).sum() + (tgt_out != PAD).sum())
        total += src_ids.numel() + tgt_out.numel()
    return 1 - real / total


MAX_TOKENS = 6_000  # positions per batch and side, padding included

train_batches = make_batches(train_src, train_tgt, keep, MAX_TOKENS)
valid_batches = make_batches(valid_src, valid_tgt, range(len(valid_src)), MAX_TOKENS)
print("training batches:", len(train_batches), "validation batches:", len(valid_batches))
print(f"padding in the bucketed batches: {padding_share(train_batches):.1%}")
```

<pre class="tfs-printed" markdown="0"><code>training batches: 814 validation batches: 22
padding in the bucketed batches: 1.8%</code></pre>

Queda muy poco relleno. Para comparar, formemos los lotes con el mismo límite de tokens, pero con los pares en orden aleatorio:

```python
random_rows = random.sample(keep, len(keep))
unsorted = make_batches(train_src, train_tgt, random_rows, MAX_TOKENS, sort=False)
print(f"padding in random batches: {padding_share(unsorted):.1%}")
print("random batches:", len(unsorted), "bucketed:", len(train_batches))
del unsorted  # only needed for the comparison
```

<pre class="tfs-printed" markdown="0"><code>padding in random batches: 70.6%
random batches: 2733 bucketed: 814</code></pre>

<p class="takeaway" markdown="1">Los lotes aleatorios gastan en relleno el 70,6% de sus posiciones, frente al 1,8% de los agrupados por longitud, y necesitan 2733 pasos en lugar de 814 para recorrer los mismos datos.</p>

Agrupar por longitud tiene su precio. Ahora cada lote contiene frases de una sola longitud, y su gradiente representa al conjunto de los datos un poco peor que el de un lote aleatorio. En la práctica esto no perjudica si se baraja el orden de los lotes en cada época, y los autores del artículo de 2017 formaban los suyos de la misma manera.

## 4. Una pérdida suavizada
{: id="4-the-loss-smoothed"}

La pérdida es la entropía cruzada de la lección 2. En cada posición el modelo convierte sus logits $$\mathbf{z}$$ en probabilidades con softmax, $$p_j = e^{z_j} / \sum_k e^{z_k}$$, y paga $$-\log p_y$$, donde $$y$$ es el token correcto:

$$\mathcal{L} = -\log p_y.$$

Lea $$-\log p$$ como una medida de la sorpresa. Un modelo que dio probabilidad 1 al token correcto no se sorprende de nada y paga 0. Si le dio 0,5, paga 0,69. Si estaba seguro de otra cosa y al correcto le dejó 0,01, paga 4,6, y el precio crece sin límite cuando $$p_y \to 0$$.

El promedio de estos pagos en todos los tokens rusos del lote es el número que el entrenamiento intenta bajar.

Escrita como una suma sobre el vocabulario, la misma pérdida compara la distribución $$p$$ del modelo con una distribución objetivo $$q$$, que pone toda su masa en el token correcto:

$$\mathcal{L} = -\sum_{j=1}^{\lvert\mathcal{V}\rvert} q_j \log p_j, \qquad q_j = \begin{cases} 1 & j = y \\ 0 &
\text{en otro caso.} \end{cases}$$

Ese objetivo exige certeza absoluta. En datos como los nuestros, donde *He's stupid.* tiene dos docenas de traducciones correctas (lección 1), estar del todo seguro de una es equivocarse. El **suavizado de etiquetas** (label smoothing)<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., Wojna, Z. (2016). Rethinking the Inception Architecture for Computer Vision. CVPR. Label smoothing.">1</a>]</sup>, que el artículo de 2017 usa con $$\varepsilon = 0{,}1$$, relaja el objetivo. Deja $$1 - \varepsilon$$ de la masa en el token correcto y reparte $$\varepsilon$$ por igual entre todo el vocabulario,

$$q_j = (1 - \varepsilon)\,[j = y] + \frac{\varepsilon}{\lvert\mathcal{V}\rvert}.$$

Las dos ideas caben en una imagen: lo que cuesta una probabilidad y los dos objetivos, dibujados con un vocabulario de ocho tokens para que se vea la parte repartida (en el nuestro, a cada uno de los dieciséis mil tokens le toca $$\varepsilon / 16\,000$$).

```python
EPSILON = 0.1

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.3, 1]})

ax = axes[0]
p_right = np.linspace(0.005, 1, 400)
ax.plot(p_right, -np.log(p_right), color=COLORS["data"])
for p_value in [0.9, 0.5, 0.1, 0.01]:
    surprise = -math.log(p_value)
    ax.plot(p_value, surprise, "o", color=COLORS["data"])
    ax.annotate(f"p = {p_value}: {surprise:.2f}", (p_value, surprise), xytext=(8, 4),
                textcoords="offset points", fontsize=9)
ax.set_xlabel("probability the model gives the right token")
ax.set_ylabel("loss, −log p")
ax.set_title("The price of a probability")

ax = axes[1]
tokens = np.arange(8)
one_hot = np.zeros(8)
one_hot[2] = 1  # token 2 is the right one
smoothed = (1 - EPSILON) * one_hot + EPSILON / 8
ax.bar(tokens - 0.2, one_hot, width=0.38, color=COLORS["muted"], label="plain target")
label = f"smoothed, ε = {EPSILON}"
ax.bar(tokens + 0.2, smoothed, width=0.38, color=COLORS["data"], label=label)
ax.set_xticks(tokens, [f"t{k}" for k in tokens])
ax.set_xlabel("token (a vocabulary of 8)")
ax.set_title("Two targets")
ax.legend(fontsize=9)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/03/es/output-04.png" alt="El precio de una probabilidad y los dos objetivos. A la izquierda, la pérdida −log p baja de 4,61 cuando p = 0,01 a 0,11 cuando p = 0,9. A la derecha, el objetivo normal se lo da todo al token t2, mientras que el suavizado le deja algo más de 0,9 y reparte un poco a cada uno de los ocho" loading="lazy">

¿Por qué importa tanto el objetivo? Por el gradiente. Al derivar la pérdida respecto a los logits se cancela casi todo:

$$\frac{\partial \mathcal{L}}{\partial z_j} = p_j - q_j.$$

El entrenamiento empuja cada logit en proporción a la distancia entre la probabilidad que da el modelo y el objetivo. El del token correcto sube, con una fuerza de $$1 - p_y$$ como mucho; los demás bajan, cada uno con una fuerza igual a su propia probabilidad.

Con el objetivo normal, el empujón al token correcto no cesa hasta que $$p_y = 1$$, y para eso su logit tendría que quedar infinitamente por encima de los otros.

Con el objetivo suavizado cesa cuando $$p = q$$, así que se premia al modelo por estar *casi* seguro. Según el artículo, esto empeora la perplejidad (la medida de cuánto duda el modelo, que veremos más adelante), porque el modelo aprende a estar menos seguro, pero mejora las traducciones.

Comparemos las dos fórmulas, la de la pérdida y la de su gradiente, con lo que calcula PyTorch. Bastan cinco tokens, y así la cuenta se puede seguir a mano:

```python
scores = torch.tensor([[2.0, 0.5, -1.0, 0.0, 1.0]], requires_grad=True)  # one position
right = torch.tensor([0])  # the right token is token 0

q = torch.full((1, 5), EPSILON / 5)  # spread epsilon evenly...
q[0, 0] += 1 - EPSILON  # ...and keep the rest on the right token

p = scores.softmax(dim=-1)
ours = -(q * p.log()).sum()
theirs = F.cross_entropy(scores, right, label_smoothing=EPSILON)
assert torch.allclose(ours, theirs)

theirs.backward()  # the gradient of PyTorch's loss with respect to the scores
assert torch.allclose(scores.grad, p - q)

print("target q:      ", q)
print("probabilities: ", p.detach().round(decimals=4))
print("gradient p - q:", scores.grad.round(decimals=4))
print("loss:", round(ours.item(), 4), "= PyTorch's", round(theirs.item(), 4))
```

<pre class="tfs-printed" markdown="0"><code>target q:       tensor([[0.9200, 0.0200, 0.0200, 0.0200, 0.0200]])
probabilities:  tensor([[0.5630, 0.1256, 0.0280, 0.0762, 0.2071]])
gradient p - q: tensor([[-0.3570,  0.1056,  0.0080,  0.0562,  0.1871]])
loss: 0.7244 = PyTorch&#x27;s 0.7244</code></pre>

El gradiente del token correcto es negativo, así que el entrenamiento subirá su logit. Los otros cuatro gradientes son positivos, y esos logits bajarán.

Cuando lea las curvas de entrenamiento, recuerde que con un objetivo suavizado la pérdida no puede llegar a cero. Su mínimo se alcanza cuando $$p = q$$, y entonces vale lo mismo que la entropía de $$q$$:

```python
q_right = 1 - EPSILON + EPSILON / VOCAB_SIZE
q_other = EPSILON / VOCAB_SIZE
floor = -(q_right * math.log(q_right) + (VOCAB_SIZE - 1) * q_other * math.log(q_other))
print("lowest possible smoothed loss:", round(floor, 3))
```

<pre class="tfs-printed" markdown="0"><code>lowest possible smoothed loss: 1.293</code></pre>

Por eso vamos a vigilar dos números. Uno es la pérdida suavizada con la que se entrena el modelo, que se estabilizará por encima de ese mínimo. El otro es la entropía cruzada normal sobre los datos de validación, y ese es el que de verdad queremos bajar.

## 5. El optimizador y la tasa de aprendizaje
{: id="5-the-optimizer-and-the-learning-rate"}

### El descenso de gradiente y el tamaño de su paso
{: id="gradient-descent-and-what-the-learning-rate-does"}

El gradiente $$\nabla \mathcal{L}(\theta)$$ apunta hacia donde la pérdida crece más deprisa. El **descenso de gradiente** da un paso en sentido contrario, cuya longitud depende de la **tasa de aprendizaje** $$\eta$$:

$$\theta \leftarrow \theta - \eta\, \nabla \mathcal{L}(\theta).$$

¿Cuánto puede valer $$\eta$$? Para saberlo basta la pérdida más sencilla, una parábola con un solo peso, $$\mathcal{L}(\theta) = \tfrac{\lambda}{2}\theta^2$$, cuya curvatura $$\lambda$$ dice lo empinada que es. El gradiente es $$\lambda\theta$$, así que después de un paso

$$\theta_{t+1} = \theta_t - \eta\lambda\theta_t = (1 - \eta\lambda)\,\theta_t.$$

Cada paso multiplica por $$1 - \eta\lambda$$ la distancia al mínimo. Si $$0 < \eta\lambda < 1$$, el peso se va acercando al mínimo por un solo lado. Entre 1 y 2 salta de un lado al otro, cada vez más cerca. Con $$\eta\lambda > 2$$ cada salto cae más lejos que el anterior y el entrenamiento diverge. Aquí se ven cuatro tasas de aprendizaje en una parábola con $$\lambda = 1$$:

```python
def descend(eta, curvature=1.0, start=3.0, n_steps=8):
    theta = start
    path = [theta]
    for _ in range(n_steps):
        gradient = curvature * theta
        theta = theta - eta * gradient
        path.append(theta)
    return np.array(path)


grid = np.linspace(-5, 5, 200)
fig, axes = plt.subplots(1, 4, figsize=(11, 2.8), sharey=True)
for ax, eta in zip(axes, [0.1, 0.6, 1.6, 2.1]):
    path = descend(eta)
    shown = path[np.abs(path) <= 5]  # a diverging path leaves the picture: draw what fits
    ax.plot(grid, grid**2 / 2, color=COLORS["grid"], linewidth=3)
    ax.plot(shown, shown**2 / 2, "-o", color=COLORS["enc"], markersize=4, linewidth=1.2)
    factor = 1 - eta  # 1 - eta * curvature, with curvature 1
    shown_factor = f"{factor:.1f}".replace("-", "−")  # a typographic minus
    if factor < 0:
        shown_factor = f"({shown_factor})"
    verdict = "diverges" if abs(factor) > 1 else "converges"
    ax.set_title(f"η = {eta}: ×{shown_factor} per step, {verdict}", fontsize=10)
    ax.set_xticks([])
axes[0].set_ylabel("loss")
plt.tight_layout()
plt.show()

for eta in [0.1, 0.6, 1.6, 2.1]:
    distance = abs(descend(eta)[-1])
    print(f"η = {eta}: {distance:.2f} from the minimum after 8 steps, starting from 3")
```

<img class="tfs-output" src="/assets/posts/tfs/03/es/output-05.png" alt="De la tasa de aprendizaje depende que el descenso converja. Con η = 0,1 y η = 0,6 el punto baja hacia el mínimo por un lado; con η = 1,6 salta de una ladera a la otra y acaba llegando; con η = 2,1 cada salto lo deja más arriba" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>η = 0.1: 1.29 from the minimum after 8 steps, starting from 3
η = 0.6: 0.00 from the minimum after 8 steps, starting from 3
η = 1.6: 0.05 from the minimum after 8 steps, starting from 3
η = 2.1: 6.43 from the minimum after 8 steps, starting from 3</code></pre>

Una pérdida real tiene millones de direcciones, cada una con su curvatura, y una sola tasa de aprendizaje para todas. El límite lo pone la dirección más empinada, en la que el descenso diverge en cuanto se pasa de $$\eta = 2 / \lambda_{\max}$$.

Con ese límite, en la dirección más llana la distancia al mínimo se multiplica en cada paso por $$1 - \eta\lambda_{\min}$$, un factor que apenas baja de 1 cuando las dos curvaturas son muy distintas. Tomemos un valle 100 veces más empinado a lo ancho que a lo largo, $$\mathcal{L}(\theta) = \tfrac12(100\,\theta_1^2 + \theta_2^2)$$, donde con cualquier $$\eta$$ mayor que $$2/100 = 0{,}02$$ el descenso diverge.

### Adam
{: id="adam"}

El optimizador del artículo de 2017, y de casi todos los Transformers desde entonces, es **Adam**<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Kingma, D. P., Ba, J. (2015). Adam: A Method for Stochastic Optimization. ICLR.">2</a>]</sup>, que da a cada peso su propio tamaño de paso. Para cada uno mantiene dos promedios móviles, el del gradiente y el de su cuadrado:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/03/es/adam-light.png" width="760" alt="Así actualiza Adam un solo peso. Del gradiente salen dos promedios móviles, m, el del propio gradiente, y v, el de su cuadrado; tras una corrección, porque ambos empiezan en cero, el peso se mueve η por m̂ dividido entre la raíz de v̂" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/03/es/adam-dark.png" width="760" alt="Así actualiza Adam un solo peso. Del gradiente salen dos promedios móviles, m, el del propio gradiente, y v, el de su cuadrado; tras una corrección, porque ambos empiezan en cero, el peso se mueve η por m̂ dividido entre la raíz de v̂" loading="lazy">

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1)\, g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2)\, g_t^2,$$

$$\hat m_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat v_t = \frac{v_t}{1 - \beta_2^t}, \qquad
\theta_t = \theta_{t-1} - \eta\, \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}.$$

- $$g_t$$ es el gradiente de este peso en el paso $$t$$.
- $$m_t$$ es su promedio sobre los últimos $$1 / (1 - \beta_1)$$ pasos, más o menos. El ruido de un lote a otro se
  cancela y la dirección que persiste se acumula; a eso se le llama inercia (momentum).
- $$v_t$$ es el promedio de su cuadrado, así que $$\sqrt{v_t}$$ da el tamaño habitual del gradiente.
- $$\hat m_t, \hat v_t$$ son los dos promedios corregidos. Ambos empiezan en 0 y durante los primeros pasos se quedarían
  cortos; dividir entre $$1 - \beta^t$$ lo arregla, y la corrección se desvanece a medida que $$\beta^t \to 0$$.
- $$\hat m_t / \sqrt{\hat v_t}$$ es el gradiente medido en unidades de su propio tamaño habitual, cercano a $$\pm 1$$
  cuando el gradiente es estable y menor cuando es ruidoso. Por eso ningún peso se mueve mucho más de $$\eta$$, sean sus
  gradientes enormes o minúsculos, y las direcciones empinadas y las llanas del valle avanzan a un ritmo parecido.
- $$\epsilon$$ evita dividir entre cero.

El artículo usa $$\beta_1 = 0{,}9$$, $$\beta_2 = 0{,}98$$, $$\epsilon = 10^{-9}$$. En código, aplicada a un tensor de pesos, la actualización sigue la fórmula línea por línea:

```python
def adam_step(theta, gradient, state, step, eta, beta1=0.9, beta2=0.98, eps=1e-9):
    state["m"] = beta1 * state["m"] + (1 - beta1) * gradient
    state["v"] = beta2 * state["v"] + (1 - beta2) * gradient**2
    m_hat = state["m"] / (1 - beta1**step)
    v_hat = state["v"] / (1 - beta2**step)
    return theta - eta * m_hat / (v_hat.sqrt() + eps)
```

Probémosla en el valle, al lado del descenso de gradiente corriente y del `torch.optim.Adam` de PyTorch con los mismos valores, que tiene que acabar exactamente en el mismo punto:

```python
curvatures = torch.tensor([100.0, 1.0])  # steep across, flat along


def valley_loss(theta):
    return 0.5 * (curvatures * theta**2).sum()


start = torch.tensor([-1.0, 4.0])
n_steps = 60

gradient_descent = [start]
theta = start
for _ in range(n_steps):
    gradient = curvatures * theta  # the gradient of the valley
    theta = theta - 0.019 * gradient  # just below the limit of 0.02
    gradient_descent.append(theta)

adam_path = [start]
theta = start
state = {"m": torch.zeros(2), "v": torch.zeros(2)}
for step in range(1, n_steps + 1):
    theta = adam_step(theta, curvatures * theta, state, step, eta=0.1)
    adam_path.append(theta)

weights = start.clone().requires_grad_()
reference = torch.optim.Adam([weights], lr=0.1, betas=(0.9, 0.98), eps=1e-9)
for _ in range(n_steps):
    reference.zero_grad()
    valley_loss(weights).backward()
    reference.step()
assert torch.allclose(adam_path[-1], weights.detach(), atol=1e-6)
print("adam_step lands where torch.optim.Adam does:", adam_path[-1].tolist())
```

<pre class="tfs-printed" markdown="0"><code>adam_step lands where torch.optim.Adam does: [0.021380223333835602, -0.09399668872356415]</code></pre>

```python
x_grid, y_grid = np.meshgrid(np.linspace(-1.4, 1.4, 200), np.linspace(-1, 4.5, 200))
landscape = 0.5 * (100 * x_grid**2 + y_grid**2)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
paths = [("gradient descent, η = 0.019", gradient_descent), ("Adam, η = 0.1", adam_path)]
for ax, (title, path) in zip(axes, paths):
    path = torch.stack(path).numpy()
    levels = np.geomspace(0.05, 100, 12)  # contour lines of the loss
    ax.contour(x_grid, y_grid, landscape, levels=levels, colors=COLORS["grid"])
    ax.plot(path[:, 0], path[:, 1], "-o", color=COLORS["enc"], markersize=3, linewidth=1.2)
    ax.plot(0, 0, "*", color=COLORS["dec"], markersize=12)  # the minimum
    final_loss = valley_loss(torch.tensor(path[-1]))
    ax.set_title(f"{title}: loss {final_loss:.3f} after {n_steps} steps", fontsize=10)
    ax.set_xlabel("θ₁, steep")
    ax.grid(False)
axes[0].set_ylabel("θ₂, flat")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/03/es/output-06.png" alt="El descenso de gradiente rebota entre las laderas y Adam baja por el valle. A la izquierda, tras 60 pasos en zigzag, el descenso sigue lejos del mínimo, con una pérdida de 0,801. A la derecha, Adam baja trazando una onda que se va apagando y termina junto al mínimo, con 0,027" loading="lazy">

El descenso de gradiente usa la mayor tasa de aprendizaje que tolera la dirección empinada. Va en zigzag de ladera a ladera y a lo largo del valle casi no avanza; después de sesenta pasos sigue lejos del mínimo. Los pasos de Adam miden más o menos lo mismo en las dos direcciones, y por eso baja por el valle. La inercia lo lleva más allá del mínimo y lo trae de vuelta, en vaivenes cada vez más cortos.

La diferencia depende de la forma del valle. Hagámoslo 25, 100 y 400 veces más empinado a lo ancho que a lo largo, demos al descenso de gradiente la mejor tasa de aprendizaje en cada caso, justo por debajo de $$2/\lambda_{\max}$$, y dejemos fija la $$\eta$$ de Adam:

```python
def final_point_gradient_descent(curvatures, eta, n_steps=60):
    theta = start
    for _ in range(n_steps):
        theta = theta - eta * curvatures * theta
    return theta


def final_point_adam(curvatures, eta, n_steps=60):
    theta = start
    state = {"m": torch.zeros(2), "v": torch.zeros(2)}
    for step in range(1, n_steps + 1):
        theta = adam_step(theta, curvatures * theta, state, step, eta)
    return theta


rows, adam_points = [], []
for ratio in [25, 100, 400]:
    valley = torch.tensor([float(ratio), 1.0])
    best_eta = 0.95 * 2 / ratio  # 95% of the limit
    descent_point = final_point_gradient_descent(valley, best_eta)
    adam_point = final_point_adam(valley, 0.1)
    adam_points.append(adam_point)
    rows.append(
        {
            "steep / flat": ratio,
            "gradient descent: η": best_eta,
            "loss after 60 steps": 0.5 * (valley * descent_point**2).sum().item(),
            "Adam: loss after 60 steps": 0.5 * (valley * adam_point**2).sum().item(),
        }
    )
table(pd.DataFrame(rows), digits=4)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">steep / flat</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">gradient descent: η</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">loss after 60 steps</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Adam: loss after 60 steps</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0760</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0006</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0101</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0190</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8007</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0273</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">400</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0047</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.5187</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0958</td></tr></tbody></table></div>

```python
same_path = all(torch.allclose(point, adam_points[0], atol=1e-5) for point in adam_points)
print("Adam ends at the same point in all three valleys:", same_path)
```

<pre class="tfs-printed" markdown="0"><code>Adam ends at the same point in all three valleys: True</code></pre>

En un valle poco desigual, un descenso de gradiente bien ajustado incluso va por delante. Pero en cuanto la desigualdad crece se queda muy atrás, mientras que Adam termina exactamente en el mismo punto en los tres valles.

Adam divide el gradiente de cada coordenada entre su tamaño habitual, y por eso no le afecta que el paisaje se estire en una dirección. En la pérdida de un Transformer hay millones de direcciones cuyas curvaturas difieren en varios órdenes de magnitud. De ahí que se entrene con Adam y no con el descenso de gradiente corriente.

### El calendario de la tasa de aprendizaje
{: id="the-learning-rate-schedule"}

La tasa de aprendizaje $$\eta_t$$ tampoco es constante. El artículo la cambia en cada paso:

$$\eta_t = d_{\text{model}}^{-0{,}5} \cdot \min\!\big(t^{-0{,}5},\ t \cdot t_{\text{cal}}^{-1{,}5}\big).$$

Durante los primeros $$t_{\text{cal}}$$ pasos el menor de los dos términos es el segundo, y la tasa crece en línea recta desde cero. Es el **calentamiento** (warm-up). Después el menor es el primero y la tasa decae como $$1/\sqrt{t}$$, de modo que los pasos se acortan a medida que el modelo se acerca a una buena solución.

Los dos términos se igualan en $$t = t_{\text{cal}}$$, el pico, y el factor $$d_{\text{model}}^{-0{,}5}$$ hace que los modelos más anchos den pasos más pequeños. Nuestro entrenamiento dura `EPOCHS` pasadas por los datos, y cada época tiene `len(train_batches)` pasos:

```python
def learning_rate(step, d_model=256, warmup=4_000):
    step = max(step, 1)  # step 0 would divide by zero
    return d_model**-0.5 * min(step**-0.5, step * warmup**-1.5)


WARMUP = 4_000
EPOCHS = 20 if not SMOKE else 1  # the length of the training run in section 7
total_steps = EPOCHS * len(train_batches)

steps = np.arange(1, total_steps + 1)
fig, ax = plt.subplots(figsize=(6.4, 3))
ax.plot(steps, [learning_rate(s, warmup=WARMUP) for s in steps], color=COLORS["enc"])
warmup_end = min(WARMUP, total_steps)
ax.axvspan(0, warmup_end, color=COLORS["enc"], alpha=0.08)
ax.text(warmup_end / 2, 0.0001, "warm-up", ha="center", fontsize=9, color=COLORS["enc"])
for epoch in range(1, EPOCHS + 1):
    ax.axvline(epoch * len(train_batches), color=COLORS["line"], linewidth=0.6)
ax.set_xlabel("step (thin lines: ends of epochs)")
ax.set_ylabel("learning rate")
ax.set_title("Warm up, then decay")
plt.show()

peak = learning_rate(WARMUP, warmup=WARMUP)
print("peak learning rate:", f"{peak:.2e}", "at step", WARMUP)
print("warm-up lasts", round(WARMUP / len(train_batches), 1), "epochs of", EPOCHS)
```

<img class="tfs-output" src="/assets/posts/tfs/03/es/output-07.png" alt="Primero el calentamiento y luego la bajada. La tasa de aprendizaje sube en línea recta casi hasta 0,001 en el paso 4000 y después decae poco a poco hasta cerca de 0,0005" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>peak learning rate: 9.88e-04 at step 4000
warm-up lasts 4.9 epochs of 20</code></pre>

¿Por qué empezar despacio? Al principio, el promedio $$v$$ de Adam ha visto muy pocos gradientes, estima mal su tamaño y algunos pasos salen demasiado grandes<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Liu, L. et al. (2020). On the Variance of the Adaptive Learning Rate and Beyond. ICLR. Why Adam needs a warm-up.">3</a>]</sup>.

Además, un Transformer que normaliza después de la suma residual, como el nuestro, arranca con gradientes especialmente grandes cerca de la salida<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Xiong, R. et al. (2020). On Layer Normalization in the Transformer Architecture. ICML. Why post-norm Transformers do.">4</a>]</sup>. Unos primeros pasos demasiado largos pueden lanzar los pesos a un lugar del que el entrenamiento ya no sale.

No hace falta creerlo sin más, porque se puede comprobar. Entrenaremos dos copias del modelo durante 1500 pasos, con el mismo pico de la tasa de aprendizaje, una con calentamiento y otra sin él. Antes escribimos las piezas del paso de entrenamiento, que volveremos a usar en la sección 7:

```python
CONFIG = {  # the model of lesson 2
    "vocab_size": VOCAB_SIZE,
    "d_model": 256,
    "n_heads": 4,
    "d_ff": 1024,
    "n_layers": 3,
    "dropout": 0.1,
    "pad_id": PAD,
}


def new_model():
    return Transformer(**CONFIG).to(device)


def adam(model):
    # the learning rate is set before every step, from the schedule
    return torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
```

La pérdida de un lote es la de la sección 4, promediada sobre todos los tokens rusos que no son relleno:

```python
def batch_loss(model, batch):
    src_ids, tgt_in, tgt_out = (t.to(device) for t in batch)
    logits = model(src_ids, tgt_in).float()  # the loss in float32 (section 6)
    flat_logits = logits.reshape(-1, VOCAB_SIZE)
    targets = tgt_out.reshape(-1)
    return F.cross_entropy(flat_logits, targets, ignore_index=PAD, label_smoothing=EPSILON)
```

Y este es el bucle de entrenamiento: `n_steps` pasos por los lotes en orden barajado, cada uno como en la figura de la sección 2. Devuelve la pérdida de cada paso.

```python
def train_steps(model, optimizer, schedule, n_steps, first_step=1, use_amp=True, clip=1.0):
    use_amp = use_amp and device == "cuda"
    scaler = torch.amp.GradScaler(device, enabled=use_amp)
    model.train()
    losses = []
    while len(losses) < n_steps:
        order = list(range(len(train_batches)))
        random.shuffle(order)  # a new order on every pass over the data
        for index in order:
            for group in optimizer.param_groups:
                group["lr"] = schedule(first_step + len(losses))

            with torch.autocast(device, dtype=torch.float16, enabled=use_amp):
                loss = batch_loss(model, train_batches[index])

            optimizer.zero_grad()
            scaler.scale(loss).backward()  # gradients of the scaled loss (section 6)
            scaler.unscale_(optimizer)  # back to their true size before clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(optimizer)
            scaler.update()

            losses.append(loss.item())
            if len(losses) == n_steps:
                break
    return losses
```

En `train_steps` están todas las cajas de aquella figura. Las líneas de `autocast` y `scaler` se explican en la sección 6.

Para leer el experimento hace falta una referencia. Imagine un modelo que ignora la frase y predice siempre la misma distribución, la frecuencia de cada token ruso en los datos de entrenamiento. Un modelo que no haya aprendido nada más se queda en esta pérdida:

```python
counts = torch.zeros(VOCAB_SIZE)
for _, _, tgt_out in train_batches:
    counts += torch.bincount(tgt_out[tgt_out != PAD], minlength=VOCAB_SIZE)
frequencies = (counts + 1) / (counts + 1).sum()  # +1 to every count: no probability is 0
log_f = frequencies.log()

# the smoothed loss of always predicting the frequencies:
# 1 - eps of the target on the right token, eps spread evenly over all of them
right_part = -(counts * log_f).sum() / counts.sum()
spread_part = -log_f.mean()
frequency_only = (1 - EPSILON) * right_part + EPSILON * spread_part
frequency_only = frequency_only.item()
print("smoothed loss of predicting only the token frequencies:", round(frequency_only, 2))
```

<pre class="tfs-printed" markdown="0"><code>smoothed loss of predicting only the token frequencies: 6.96</code></pre>

En el experimento usamos un pico alto, para que el efecto se vea con claridad:

```python
PEAK = 3e-3
EXPERIMENT_STEPS = 1_500 if not SMOKE else 10
experiments = {
    "no warm-up": lambda step: PEAK,
    "warm-up over 1 000 steps": lambda step: PEAK * min(1.0, step / 1_000),
}

curves = {}
for name, schedule in experiments.items():
    torch.manual_seed(SEED)  # the same starting weights for both
    model = new_model()
    curves[name] = train_steps(model, adam(model), schedule, EXPERIMENT_STEPS)

fig, ax = plt.subplots(figsize=(6.4, 3.2))
for (name, losses), color in zip(curves.items(), [COLORS["dec"], COLORS["enc"]]):
    smooth = pd.Series(losses).rolling(25, min_periods=1).mean()  # average out the noise
    ax.plot(smooth, color=color, label=name)
ax.axhline(frequency_only, color=COLORS["muted"], linestyle=(0, (3, 3)), linewidth=1)
label = "knows only the token frequencies"
x, y = EXPERIMENT_STEPS * 0.98, frequency_only + 0.45  # above the line, clear of the curves
ax.text(x, y, label, ha="right", va="bottom", fontsize=9)
ax.set_xlabel("step")
ax.set_ylabel("training loss (smoothed)")
ax.set_title("The same peak learning rate, with and without warm-up")
ax.legend()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/03/es/output-08.png" alt="Sin calentamiento la pérdida se estanca. Con el mismo pico de la tasa de aprendizaje, el modelo sin calentamiento se queda junto a la línea discontinua, la de un modelo que solo conoce la frecuencia de los tokens; con calentamiento baja hasta cerca de 3 en 1500 pasos" loading="lazy">

<p class="takeaway" markdown="1">Con calentamiento, la pérdida baja de forma constante. Sin él se queda junto a la línea discontinua de 6,96, la de un modelo que sabe qué tokens son frecuentes y poco más.</p>

El modelo, los datos y el pico de la tasa son los mismos; solo cambian los primeros mil pasos. Sin calentamiento, los primeros pasos, a toda velocidad, llevan los pesos a un lugar del que el modelo no se recupera. En el entrenamiento de verdad el calentamiento durará más y el pico será más bajo, pero la razón es la que acaba de ver.

La última protección es el **recorte del gradiente**, la línea de `clip_grad_norm_`. Si la longitud del vector gradiente completo, con todos los pesos del modelo, pasa de un límite $$c$$, el vector se reduce hasta esa longitud,

$$g \leftarrow g \cdot \min\!\left(1, \frac{c}{\lVert g \rVert}\right).$$

La dirección no cambia; solo se acorta, de vez en cuando, un paso enorme<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Pascanu, R., Mikolov, T., Bengio, Y. (2013). On the difficulty of training recurrent neural networks. ICML. Gradient clipping.">5</a>]</sup>. El artículo de 2017 no lo menciona, pero desde entonces forma parte de casi cualquier receta de entrenamiento, y $$c = 1$$ es un valor habitual.

## 6. Media precisión
{: id="6-half-precision"}

Una GPU calcula mucho más deprisa con números de 16 bits que con los habituales de 32. Por la memoria pasa la mitad de los datos y la T4 tiene además unidades especiales (tensor cores) para multiplicar matrices de 16 bits. A cambio se pierden rango y precisión:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/03/es/formats-light.png" width="760" alt="Tres maneras de guardar un número. Reparto de los bits en float32, bfloat16 y float16, con el número más grande de cada formato y el menor número normal, es decir, el menor que guarda con toda su precisión; float16 solo tiene 5 bits de exponente y abarca un rango mucho menor" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/03/es/formats-dark.png" width="760" alt="Tres maneras de guardar un número. Reparto de los bits en float32, bfloat16 y float16, con el número más grande de cada formato y el menor número normal, es decir, el menor que guarda con toda su precisión; float16 solo tiene 5 bits de exponente y abarca un rango mucho menor" loading="lazy">

float16 guarda 10 bits de precisión, de sobra para las activaciones y los pesos de un producto de matrices, pero solo 5 bits de exponente. Por encima de 65 504 no puede guardar nada. Por debajo de $$2^{-14} \approx 6 \cdot 10^{-5}$$ la precisión se va perdiendo, y por debajo de $$2^{-24} \approx 6 \cdot 10^{-8}$$ solo queda el cero. Y de un gradiente redondeado a cero no se aprende nada:

```python
tiny_gradient = torch.tensor(1e-8)
print("in float16:", tiny_gradient.half().item())
print("times 65 536, in float16:", (tiny_gradient * 65_536).half().item())
```

<pre class="tfs-printed" markdown="0"><code>in float16: 0.0
times 65 536, in float16: 0.0006551742553710938</code></pre>

¿Son tan pequeños los gradientes reales? Tomemos el modelo del experimento anterior, después de sus 1500 pasos, calculemos con toda la precisión de float32 los gradientes de todos sus pesos en un lote y miremos dónde caen en la escala de float16:

```python
model.train()
model.zero_grad()
batch_loss(model, train_batches[0]).backward()
gradients = torch.cat([w.grad.flatten() for w in model.parameters()]).abs().cpu()
gradients = gradients[gradients > 0]  # the logarithm needs positive numbers

SCALE = 2**16
zero_in_float16 = 2.0**-24  # below this, float16 rounds to 0
imprecise_in_float16 = 2.0**-14  # below this, float16 loses precision
```

```python
fig, ax = plt.subplots(figsize=(6.4, 3.2))
bins = np.linspace(-12, 4, 100)
raw = gradients.log10().numpy()
scaled = (gradients * SCALE).log10().numpy()
ax.hist(raw, bins=bins, color=COLORS["data"], alpha=0.85, label="gradients")
ax.hist(scaled, bins=bins, histtype="step", color=COLORS["enc"], label="× 65 536")
below_legend = 0.68  # the lines stop under the legend
zero = math.log10(zero_in_float16)
ax.axvline(zero, ymax=below_legend, color=COLORS["dec"], label="float16: 0 to the left")
imprecise = math.log10(imprecise_in_float16)
label = "float16: imprecise to the left"
ax.axvline(imprecise, ymax=below_legend, color=COLORS["dec"], ls=(0, (3, 3)), label=label)
ax.set_ylim(top=ax.get_ylim()[1] * 1.45)  # room for the legend above the bars
ax.set_xlabel("log₁₀ |gradient|")
ax.set_ylabel("weights")
ax.set_title("Gradients on float16's scale")
ax.legend(fontsize=8, loc="upper center", ncol=2)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/03/es/output-09.png" alt="La mayoría de los gradientes son demasiado pequeños para float16. A la izquierda de la línea continua se convierten en cero y a la izquierda de la discontinua pierden precisión; multiplicados por 65 536, el histograma entero se desplaza a la derecha, hasta el rango útil" loading="lazy">

```python
below_zero = (gradients < zero_in_float16).float().mean().item()
below_precise = (gradients < imprecise_in_float16).float().mean().item()
after_scaling = (gradients * SCALE < zero_in_float16).float().mean().item()
print(f"gradients float16 would round to 0:    {below_zero:.2%}")
print(f"gradients where float16 loses precision: {below_precise:.1%}")
print(f"rounded to 0 after scaling by 65 536:  {after_scaling:.4%}")
```

<pre class="tfs-printed" markdown="0"><code>gradients float16 would round to 0:    4.23%
gradients where float16 loses precision: 74.2%
rounded to 0 after scaling by 65 536:  0.0016%</code></pre>

<p class="takeaway" markdown="1">En float16, el 4,23% de los gradientes se convertiría en cero. En total, contando esos, perdería precisión el 74,2%.</p>

Si la pérdida se multiplica por $$2^{16}$$, todos los gradientes se multiplican por ese mismo factor (la regla de la cadena es lineal), el histograma entero se desplaza hacia la derecha y casi todos entran en el rango.

La receta completa se llama **precisión mixta**<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Micikevicius, P. et al. (2018). Mixed Precision Training. ICLR.">6</a>]</sup>. Los productos de matrices se calculan en float16 bajo `torch.autocast`, mientras que los pesos y las operaciones delicadas (softmax, la pérdida) se quedan en float32. A eso se añade el **escalado de la pérdida**, que consiste en multiplicarla por un factor grande antes de la retropropagación y dividir luego los gradientes entre ese factor, antes de que los use el optimizador.

`GradScaler` hace las dos cuentas y además elige el factor. Lo sube mientras todo va bien y, en cuanto un gradiente se desborda, se salta ese paso y lo baja. En `train_steps`, la precisión mixta son las líneas con `autocast` y `scaler`.

¿Y qué ganamos? Cronometremos unos cuantos pasos de cada manera:

```python
TIMING_STEPS = 40 if not SMOKE else 3
timings = {}
for name, use_amp in [("float32", False), ("mixed precision", True)]:
    torch.manual_seed(SEED)
    model = new_model()
    optimizer = adam(model)
    train_steps(model, optimizer, lambda step: 5e-4, 5, use_amp=use_amp)  # warm the GPU up
    if device == "cuda":
        torch.cuda.synchronize()  # wait for the GPU to finish before reading the clock
    start = time.perf_counter()
    train_steps(model, optimizer, lambda step: 5e-4, TIMING_STEPS, use_amp=use_amp)
    if device == "cuda":
        torch.cuda.synchronize()
    timings[name] = (time.perf_counter() - start) / TIMING_STEPS

speedup = timings["float32"] / timings["mixed precision"]
for name, seconds in timings.items():
    print(f"{name}: {seconds * 1000:.0f} ms per step")
print(f"mixed precision is {speedup:.1f} times faster")
```

<pre class="tfs-printed" markdown="0"><code>float32: 141 ms per step
mixed precision: 69 ms per step
mixed precision is 2.0 times faster</code></pre>

## 7. El entrenamiento
{: id="7-training"}

Ya está todo listo. Entrenamos con el calendario del artículo, un calentamiento de `WARMUP` pasos, suavizado de etiquetas y precisión mixta. Después de cada época, o sea, de cada pasada por todos los lotes, haremos tres cosas: medir la entropía cruzada normal con los datos de validación, guardar los pesos si son los mejores hasta el momento y traducir tres frases testigo, para ver cómo va aprendiendo el modelo.

```python
@torch.no_grad()
def validation_loss(model):
    model.eval()
    total, count = 0.0, 0
    for src_ids, tgt_in, tgt_out in valid_batches:
        src_ids, tgt_in, tgt_out = src_ids.to(device), tgt_in.to(device), tgt_out.to(device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            logits = model(src_ids, tgt_in)
        flat = logits.reshape(-1, VOCAB_SIZE).float()
        loss = F.cross_entropy(flat, tgt_out.reshape(-1), ignore_index=PAD, reduction="sum")
        total += loss.item()
        count += int((tgt_out != PAD).sum())
    return total / count  # plain cross-entropy per target token


@torch.no_grad()
def translate_greedy(model, sentence, max_tokens=60):
    model.eval()
    src_ids = torch.tensor([tokenizer.encode(sentence).ids], device=device)
    memory = model.encode(src_ids)
    written = [BOS]
    for _ in range(max_tokens):
        tgt = torch.tensor([written], device=device)
        next_id = model.decode(tgt, memory, src_ids)[0, -1].argmax().item()
        if next_id == EOS:
            break
        written.append(next_id)
    return tokenizer.decode(written[1:])


EN_EXAMPLE = "The researcher said she was exhausted."
PROBES = [EN_EXAMPLE, "Tom forgot to lock the door.", "I can't believe you did that."]
```

Ahora sí, a entrenar, `EPOCHS` pasadas por los datos. En cada época el bucle imprime una línea con las dos pérdidas, la de entrenamiento y la de validación, y los minutos transcurridos. Es la celda que más tarda en toda la lección.

```python
CHECKPOINT = WORK_DIR / "transformer.pt"

torch.manual_seed(SEED)
random.seed(SEED)
model = new_model()
optimizer = adam(model)

def schedule(step):
    return learning_rate(step, warmup=WARMUP)


history = []
best = float("inf")
steps_done = 0
start = time.perf_counter()
for epoch in range(1, EPOCHS + 1):
    n_steps = len(train_batches)  # one epoch
    losses = train_steps(model, optimizer, schedule, n_steps, first_step=steps_done + 1)
    steps_done += len(losses)

    record = {
        "epoch": epoch,
        "step": steps_done,
        "training loss": float(np.mean(losses)),
        "validation loss": validation_loss(model),
        "minutes": (time.perf_counter() - start) / 60,
    }
    for probe in PROBES:
        record[probe] = translate_greedy(model, probe)
    history.append(record)

    if record["validation loss"] < best:
        best = record["validation loss"]
        torch.save(model.state_dict(), CHECKPOINT)
    print(
        f"epoch {epoch:2d}  training {record['training loss']:.3f}  "
        f"validation {record['validation loss']:.3f}  {record['minutes']:.1f} min"
    )
```

<pre class="tfs-printed" markdown="0"><code>epoch  1  training 6.488  validation 4.497  0.9 min
epoch  2  training 4.501  validation 2.912  1.9 min
epoch  3  training 3.514  validation 2.137  2.9 min
epoch  4  training 3.008  validation 1.724  3.8 min
epoch  5  training 2.754  validation 1.550  4.7 min
epoch  6  training 2.582  validation 1.424  5.7 min
epoch  7  training 2.447  validation 1.292  6.6 min
epoch  8  training 2.351  validation 1.237  7.6 min
epoch  9  training 2.283  validation 1.189  8.5 min
epoch 10  training 2.228  validation 1.169  9.5 min
epoch 11  training 2.185  validation 1.157  10.4 min
epoch 12  training 2.149  validation 1.134  11.4 min
epoch 13  training 2.117  validation 1.114  12.3 min
epoch 14  training 2.092  validation 1.109  13.3 min
epoch 15  training 2.068  validation 1.091  14.2 min
epoch 16  training 2.047  validation 1.075  15.2 min
epoch 17  training 2.029  validation 1.083  16.1 min
epoch 18  training 2.013  validation 1.084  17.0 min
epoch 19  training 1.998  validation 1.067  18.0 min
epoch 20  training 1.984  validation 1.063  18.9 min</code></pre>

La pérdida de validación es una entropía cruzada, y su exponencial, la **perplejidad**, se entiende sin fórmulas. El modelo duda sobre el próximo token, en promedio, como si tuviera que elegir entre esa cantidad de opciones igual de probables.

```python
print("best validation loss:", round(best, 3))
print("perplexity:", round(math.exp(best), 2))
```

<pre class="tfs-printed" markdown="0"><code>best validation loss: 1.063
perplexity: 2.9</code></pre>

```python
history_table = pd.DataFrame(history)

epochs = history_table.epoch
fig, ax = plt.subplots(figsize=(6.4, 3.4))
training, validation = history_table["training loss"], history_table["validation loss"]
ax.plot(epochs, training, marker="o", color=COLORS["enc"], label="training, smoothed")
ax.plot(epochs, validation, marker="o", color=COLORS["dec"], label="validation, plain")
ax.axhline(floor, color=COLORS["muted"], linestyle=(0, (3, 3)), linewidth=1)
# the label goes under the line at the left, where no curve passes
ax.text(1, floor - 0.08, "floor of the smoothed loss", va="top", fontsize=9)
ax.set_xlabel("epoch")
ax.set_ylabel("loss")
ax.set_title("Training")
ax.legend()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/03/es/output-10.png" alt="La pérdida baja deprisa y luego se aplana. La de entrenamiento, suavizada, termina cerca de 2; la de validación, normal, algo por encima de 1, bajo la línea discontinua que marca el mínimo de la pérdida suavizada" loading="lazy">

La pérdida de validación cae deprisa durante unas cuantas épocas y después se aplana. Casi todo lo que este modelo puede aprender de Tatoeba lo aprende pronto.

La curva de entrenamiento va *por encima* de la de validación. Parece un error, pero no lo es. La pérdida de entrenamiento se mide con el suavizado de etiquetas, que no la deja bajar de la línea discontinua, y con el dropout, que en cada paso apaga una décima parte del modelo.

La de validación es entropía cruzada normal, que no tiene ese mínimo, y desde la séptima época va por debajo de la línea.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

La pérdida con la que se entrena un modelo y el número con el que se lo juzga son cosas distintas. Compare solo lo comparable.
</div>

Las frases testigo en varios momentos del entrenamiento:

```python
shown_epochs = [1, 2, 3, 5, 10, EPOCHS]
progress = history_table[history_table.epoch.isin(shown_epochs)]
table(progress[["epoch", *PROBES]])
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">epoch</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">The researcher said she was exhausted.</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Tom forgot to lock the door.</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">I can&#x27;t believe you did that.</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">С С очень очень очень</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том хотел дверь.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я не могу это это это.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Корррр, что она сказала.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том забыл, чтобы я забыл дверь.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я не могу, что ты это сделал.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Старрр сказала, что она измер.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том забыл запереть дверь.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Не могу поверить, что ты это сделал.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мерник сказал, что она изможён.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том забыл запереть дверь.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я не могу поверить, что ты это сделал.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследование сказал, что она измощена.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том забыл запереть дверь.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Не могу поверить, что ты это сделал.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователи сказали, что она измотанная.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том забыл запереть дверь.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Поверить не могу, что ты это сделал.</td></tr></tbody></table></div>

En la primera época el modelo encadena palabras frecuentes y se repite. A las pocas épocas las frases cotidianas ya salen bien, y así se quedan.

Nuestra frase también mejora y pasa del disparate a un ruso casi correcto, pero nunca llega a la traducción buena, porque el investigador jamás resulta ser una mujer. En la sección 10 averiguaremos por qué.

## 8. Decodificar por búsqueda
{: id="8-decoding-by-search"}

Para cualquier frase inglesa y cualquier comienzo en ruso, el modelo entrenado da la probabilidad de cada token que podría seguir. Una traducción es una frase entera, y pasar de los tokens a la frase es más delicado de lo que parece.

Durante el entrenamiento, el decodificador siempre leía un comienzo correcto en ruso. Cuando traduce, lee lo que él mismo ha escrito, y un error temprano condiciona todas las palabras siguientes. Este es un caso real, del traductor con el que nos mediremos:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/03/es/exposure-light.png" width="760" alt="Al entrenar, el decodificador lee la respuesta; al traducir, su propio texto. opus-mt-en-ru escribe «Исследователь сказал, что она устала»; la primera palabra sale en masculino y el verbo concuerda con el error" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/03/es/exposure-dark.png" width="760" alt="Al entrenar, el decodificador lee la respuesta; al traducir, su propio texto. opus-mt-en-ru escribe «Исследователь сказал, что она устала»; la primera palabra sale en masculino y el verbo concuerda con el error" loading="lazy">

La primera palabra salió en masculino, y el verbo, escrito después, concuerda con ella. La frase rusa está bien construida, pero dice otra cosa: un hombre contó que cierta mujer estaba cansada. En inglés lo natural es entender que se habla de una sola persona. En ruso tienen que ser dos, igual que en español cuando se dice «el investigador dijo que estaba agotada».

Partimos del mejor modelo del entrenamiento y de la decodificación voraz, la más sencilla, que en cada paso toma el token más probable. Junto a cada traducción imprimimos su **puntuación**, el logaritmo de la probabilidad que el modelo da a la frase entera, $$\log P(\mathbf{y} \mid \mathbf{x}) = \sum_t \log p(y_t \mid y_{<t}, \mathbf{x})$$. Es la suma de los logaritmos de las probabilidades de sus tokens, y cuanto más probable es la frase, más cerca está de 0.

```python
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model.eval()


@torch.no_grad()
def sentence_score(model, sentence, translation):
    src_ids = torch.tensor([tokenizer.encode(sentence).ids], device=device)
    ids = tokenizer.encode(translation).ids
    tgt_in = torch.tensor([[BOS] + ids], device=device)
    tgt_out = torch.tensor([ids + [EOS]], device=device)
    log_probs = model(src_ids, tgt_in).float().log_softmax(dim=-1)[0]  # (T, |V|)
    positions = torch.arange(len(ids) + 1)
    # at every position, the log-probability of the token that comes next; <eos> included
    return log_probs[positions, tgt_out[0]].sum().item()


MINIMAL_PAIRS = [
    "The researcher said she was exhausted.",
    "The researcher said he was exhausted.",
    "The teacher said she was tired.",
    "The teacher said he was tired.",
    "My neighbour said she was busy.",
    "My neighbour said he was busy.",
]

rows = []
for sentence in MINIMAL_PAIRS:
    translation = translate_greedy(model, sentence)
    score = sentence_score(model, sentence, translation)
    rows.append({"English": sentence, "greedy": translation, "score": score})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">greedy</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">score</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The researcher said she was exhausted.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователи сказали, что она измотанная.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-4.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The researcher said he was exhausted.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователи сказали, что он измотан.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-3.02</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The teacher said she was tired.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Учитель сказал, что она устала.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.76</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The teacher said he was tired.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Учитель сказал, что он устал.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1.43</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">My neighbour said she was busy.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой сосед сказал, что она занята.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1.58</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">My neighbour said he was busy.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой сосед сказал, что занят.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1.47</td></tr></tbody></table></div>

El pronombre y lo que viene detrás siguen al inglés: *она* y una forma femenina para *she*, *он* o un masculino *занят* para *he* (ahí el ruso suele omitir el pronombre). La primera mitad nunca cambia con el pronombre. Quien habla es un hombre, o varias personas, diga lo que diga el inglés.

Las frases del profesor y del vecino, sencillas y frecuentes en los datos, obtienen puntuaciones mucho más cercanas a 0 que las del investigador, donde *researcher* es una palabra rara. Estas dos observaciones nos harán falta en la sección 10.

La decodificación voraz nunca corrige un token ya escrito, y eso tiene un costo, porque el más probable en un paso no siempre es el comienzo de la frase más probable:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/03/es/beam-toy-light.png" width="760" alt="La decodificación voraz elige el mejor primer token y pierde la mejor frase. En este modelo de juguete toma A, el primer token más probable, y luego su mejor continuación, x, con probabilidad 0,20; la búsqueda en haz conserva los dos mejores comienzos y encuentra B seguido de z, con probabilidad 0,36" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/03/es/beam-toy-dark.png" width="760" alt="La decodificación voraz elige el mejor primer token y pierde la mejor frase. En este modelo de juguete toma A, el primer token más probable, y luego su mejor continuación, x, con probabilidad 0,20; la búsqueda en haz conserva los dos mejores comienzos y encuentra B seguido de z, con probabilidad 0,36" loading="lazy">

La **búsqueda en haz** (beam search) conserva las $$k$$ traducciones parciales más probables, el haz, en vez de una sola. En cada paso prolonga cada una con todos los tokens posibles, puntúa las $$k \cdot \lvert\mathcal{V}\rvert$$ candidatas por el logaritmo de su probabilidad total y se queda con las $$k$$ mejores. La candidata que acaba en `<eos>` está terminada y se aparta. Con $$k = 1$$ tenemos la decodificación voraz; con una $$k$$ tan grande como el número de frases posibles encontraríamos siempre la traducción más probable, pero el costo sería prohibitivo. Entre los dos extremos, un puñado de candidatas ya resuelve la mayoría de los casos en que la voraz se equivoca.

Hace falta una corrección.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

Cada token multiplica la probabilidad por un número menor que 1. La puntuación de una traducción, por tanto, solo puede bajar mientras se alarga, y una búsqueda en haz sin corregir prefiere las que terminan pronto.
</div>

Lo habitual es dividir la puntuación entre una **penalización por longitud**<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Wu, Y. et al. (2016). Google&#x27;s Neural Machine Translation System. The length penalty.">7</a>]</sup>,

$$\operatorname{lp}(\mathbf{y}) = \left(\frac{5 + \lvert\mathbf{y}\rvert}{6}\right)^{\alpha},$$

que crece con la longitud $$\lvert\mathbf{y}\rvert$$. Con $$\alpha = 0$$ queda desactivada; el artículo de 2017 usó $$\alpha = 0{,}6$$ y $$k = 4$$.

```python
def length_penalty(length, alpha=0.6):
    return ((5 + length) / 6) ** alpha
```

La búsqueda mantiene dos listas, la de las candidatas vivas (*beams* en el código), cada una con sus tokens y el logaritmo de su probabilidad, y la de las traducciones terminadas. En cada paso, todas las candidatas vivas entran en el decodificador como un solo lote:

```python
@torch.no_grad()
def beam_search(model, sentence, beam_size=4, alpha=0.6, max_tokens=60, trace=None):
    model.eval()
    src_ids = torch.tensor([tokenizer.encode(sentence).ids], device=device)
    memory = model.encode(src_ids)
    beams = [([BOS], 0.0)]  # (tokens so far, their total log-probability)
    finished = []

    for _ in range(max_tokens):
        k = len(beams)
        tgt = torch.tensor([tokens for tokens, _ in beams], device=device)  # one batch
        scores = model.decode(tgt, memory.expand(k, -1, -1), src_ids.expand(k, -1))[:, -1]
        log_probs = scores.float().log_softmax(dim=-1)  # (k, |V|)

        candidates = []
        for (tokens, total), row in zip(beams, log_probs):
            top = row.topk(beam_size)  # more than beam_size per beam can never survive
            for log_p, token_id in zip(top.values.tolist(), top.indices.tolist()):
                candidates.append((tokens + [token_id], total + log_p))
        candidates.sort(key=lambda candidate: candidate[1], reverse=True)  # best first

        beams = []
        for tokens, total in candidates:
            if tokens[-1] == EOS:
                finished.append((tokens, total))
            else:
                beams.append((tokens, total))
            if len(beams) == beam_size:
                break
        if trace is not None:
            trace.append([(tokenizer.decode(tokens[1:]), total) for tokens, total in beams])
        if len(finished) >= beam_size:
            break

    def normalized(candidate):
        tokens, total = candidate
        return total / length_penalty(len(tokens) - 1, alpha)  # length without <bos>

    best_tokens, _ = max(finished or beams, key=normalized)
    return tokenizer.decode(best_tokens[1:])  # decode drops <eos>
```

Veamos crecer las cuatro candidatas con nuestra frase durante los primeros pasos. Debajo de cada traducción parcial va su puntuación, y la que encabeza cada paso tiene el fondo oscuro.

```python
trace = []
beam = beam_search(model, EN_EXAMPLE, trace=trace)

rows, totals, labels = [], [], []
for step in range(min(7, len(trace))):
    rows.append([text for text, _ in trace[step]])
    totals.append([f"{total:.2f}" for _, total in trace[step]])
    labels.append(f"step {step + 1}")

def is_leader(row, col, text):
    return col == 0  # the best partial translation of each step


token_chips(rows, ids=totals, labels=labels, strong=is_leader, mark_spaces=False, size=10)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/03/es/output-11.png" alt="Las cuatro candidatas del haz en los siete primeros pasos. En el quinto, el plural «Исследователи» pasa al primer lugar y ya no lo pierde; el singular «Исследователь» queda detrás" loading="lazy">

```python
print("greedy:     ", translate_greedy(model, EN_EXAMPLE))
print("beam search:", beam)
```

<pre class="tfs-printed" markdown="0"><code>greedy:      Исследователи сказали, что она измотанная.
beam search: Исследователи сказали, что она измотанная.</code></pre>

En cada paso quedan cuatro traducciones parciales, ordenadas por su puntuación, que con cada token solo baja. Las que van detrás son las alternativas que la búsqueda considera: un sujeto en plural, otra forma del verbo, a veces una palabra inexistente que pierde puestos y acaba descartada.

El plural *Исследователи* pasa pronto al primer lugar y ahí se queda, así que en esta frase la búsqueda en haz da el mismo resultado que la decodificación voraz; el singular *Исследователь* sigue en el haz, por detrás. En otras frases alguna alternativa adelanta a la que iba primera, como se ve en la comparación de abajo.

Comparemos las dos maneras de decodificar en frases de validación. Queremos saber cuántas veces cambia la traducción con la búsqueda en haz, y si las traducciones que elige son de verdad más probables según el modelo.

```python
n_sample = 150 if not SMOKE else 5
sample_pairs = valid.drop_duplicates("en").sample(n_sample, random_state=SEED)

rows = []
start = time.perf_counter()
for en, ru in zip(sample_pairs.en, sample_pairs.ru):
    greedy = translate_greedy(model, en)
    beam = beam_search(model, en)
    rows.append(
        {
            "English": en,
            "reference": ru,
            "greedy": greedy,
            "beam": beam,
            "greedy score": sentence_score(model, en, greedy),
            "beam score": sentence_score(model, en, beam),
        }
    )
decoded = pd.DataFrame(rows)
seconds = round(time.perf_counter() - start)
print("decoded", len(decoded), "sentences twice in", seconds, "s")

changed = decoded[decoded.greedy != decoded.beam]
print(f"beam search changed {len(changed)} of {len(decoded)} translations")
print("average score, greedy:", round(decoded["greedy score"].mean(), 3))
print("average score, beam:  ", round(decoded["beam score"].mean(), 3))
table(changed[["English", "reference", "greedy", "beam"]].head(6))
```

<pre class="tfs-printed" markdown="0"><code>decoded 150 sentences twice in 14 s
beam search changed 35 of 150 translations
average score, greedy: -2.965
average score, beam:   -2.551</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">reference</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">greedy</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">beam</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">But father, what if something happens to you?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Но, отец, а если с тобой что-то случится?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">А отец, что с тобой происходит?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Но отец, что с тобой происходит?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom sang and Mary danced.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том пел, а Мария танцевала.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том пел, а Мэри танцевала.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том пел и Мэри танцевали.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Do you have a Twitter account?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У тебя есть аккаунт в Твиттере?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У тебя есть аккаунт в Твитте?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У тебя есть аккаунт в Твиттере?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom is only bluffing.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том всего лишь блефует.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том всего лишь блефует.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том лишь блефует.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">He took off his coat and put it on again.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Он снял своё пальто и снова надел его.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Он снял пальто и снова его надел.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Он снял пальто и снова надел его.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">We do need you.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты нам очень нужен.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты нам действительно нужен.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Вы нам действительно нужны.</td></tr></tbody></table></div>

<p class="takeaway" markdown="1">La búsqueda en haz cambia 35 de 150 traducciones y sube la puntuación media que les da el modelo de −2,965 a −2,551, que es justo su objetivo.</p>

Si además son *mejores* traducciones es otra pregunta, que se decide frase por frase. La responde la lección 4, con métricas que comparan lo que escribe el modelo con las traducciones de referencia.

## 9. Decodificar por muestreo
{: id="9-decoding-by-sampling"}

La búsqueda intenta encontrar la salida más probable de todas, y para una traducción eso es lo que nos interesa. Para un modelo de chat, o para cualquier texto abierto, no sirve. La continuación más probable de una conversación es insulsa, y la búsqueda en haz tiene fama de acabar repitiéndose en los textos abiertos y largos<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Holtzman, A., Buys, J., Du, L., Forbes, M., Choi, Y. (2020). The Curious Case of Neural Text Degeneration. ICLR. Top-p sampling.">8</a>]</sup>.

Por eso los modelos de chat **muestrean**. En cada paso sortean el próximo token con las probabilidades que han calculado.

El sorteo se regula con dos ajustes. La **temperatura** $$\tau$$ divide los logits antes del softmax,

$$p_j = \frac{e^{z_j / \tau}}{\sum_k e^{z_k / \tau}}:$$

con $$\tau < 1$$ la distribución se concentra en los tokens más probables, con $$\tau > 1$$ se aplana, y cuando $$\tau \to 0$$ el muestreo se convierte en decodificación voraz. Esta es la distribución del token que sigue a *Исследовательница сказала, что* («La investigadora dijo que») con tres temperaturas:

```python
prefix = "Исследовательница сказала, что"
src_ids = torch.tensor([tokenizer.encode(EN_EXAMPLE).ids], device=device)
tgt = torch.tensor([[BOS] + tokenizer.encode(prefix).ids], device=device)
with torch.no_grad():
    next_scores = model(src_ids, tgt)[0, -1].float().cpu()

top_ids = next_scores.topk(8).indices.tolist()
labels = [tokenizer.id_to_token(i) for i in top_ids] + [f"the other\n{VOCAB_SIZE - 8:,}"]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, temperature in zip(axes, [0.5, 1.0, 1.5]):
    probs = (next_scores / temperature).softmax(dim=-1)
    top = probs[top_ids]
    rest = 1 - top.sum()  # all the other tokens together
    ax.bar(range(8), top, color=COLORS["data"])
    ax.bar(8, rest, color=COLORS["muted"])
    ax.set_xticks(range(9), labels, rotation=60, fontsize=9)
    ax.set_title(f"temperature {temperature}", fontsize=10)
axes[0].set_ylabel("probability")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/03/es/output-12.png" alt="Cuanto más alta es la temperatura, más probabilidad pasa a la cola. Con 0,5 casi toda es para «она»; con 1,0 asoma una barra gris, la de los demás tokens, que son 15 992; con 1,5 esa barra ya pasa de 0,7" loading="lazy">

Una temperatura baja da casi toda la probabilidad al token más probable. Con temperatura 1, que deja la distribución del modelo tal cual, se ve una cola larga, la barra gris donde se juntan todos los tokens que no están entre los ocho primeros. Con 1,5 la cola se queda con la mayor parte de la probabilidad, y lo normal será que el token sorteado salga de ahí.

El segundo ajuste, **top-p** o muestreo de núcleo (nucleus sampling), recorta esa cola. Se ordenan los tokens por probabilidad, se conserva el conjunto más pequeño cuyas probabilidades suman al menos $$p$$ y se sortea solo dentro de él, con las probabilidades reajustadas para que vuelvan a sumar 1.

En la cola hay miles de tokens que uno por uno son improbables, pero juntos suman una parte sorprendentemente grande de la probabilidad, y basta con que el sorteo caiga ahí una vez para que la frase pueda descarrilar.

```python
@torch.no_grad()
def translate_sampling(model, sentence, temperature=1.0, top_p=1.0, max_tokens=60):
    model.eval()
    src_ids = torch.tensor([tokenizer.encode(sentence).ids], device=device)
    memory = model.encode(src_ids)
    written = [BOS]
    for _ in range(max_tokens):
        tgt = torch.tensor([written], device=device)
        scores = model.decode(tgt, memory, src_ids)[0, -1].float()
        probs = (scores / temperature).softmax(dim=-1)

        if top_p < 1.0:
            sorted_probs, order = probs.sort(descending=True)
            before = sorted_probs.cumsum(dim=0) - sorted_probs  # mass of the tokens ahead
            in_nucleus = before < top_p  # keep tokens until the running total reaches top_p
            probs = torch.zeros_like(probs)
            probs[order[in_nucleus]] = sorted_probs[in_nucleus]
            probs = probs / probs.sum()

        next_id = torch.multinomial(probs, 1).item()  # one random draw
        if next_id == EOS:
            break
        written.append(next_id)
    return tokenizer.decode(written[1:])
```

Probemos tres configuraciones, con tres sorteos cada una: la distribución del modelo tal cual, la configuración de los modelos de chat de la sección 1 y otra con la temperatura muy alta.

```python
torch.manual_seed(SEED)
rows = []
for name, settings in [
    ("temperature 1", dict(temperature=1.0)),
    ("temperature 0.6, top-p 0.9", dict(temperature=0.6, top_p=0.9)),
    ("temperature 1.5", dict(temperature=1.5)),
]:
    for _ in range(3):
        translation = translate_sampling(model, EN_EXAMPLE, **settings)
        rows.append({"settings": name, "translation": translation})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">settings</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">translation</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">temperature 1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователь сказал, что она изможённа.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">temperature 1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Утрои Прис попробуем Откуда-то измо нарушён.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">temperature 1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследованная тяжалась передо приезжающаясь have.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">temperature 0.6, top-p 0.9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователи сказали, что она изможена.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">temperature 0.6, top-p 0.9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователи сказали, что она измота.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">temperature 0.6, top-p 0.9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователи сказали, что она изможена.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">temperature 1.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ижарselvestestairs лекарства атkingthплее просить. psy.ением вегетариа stateинys согласна. неё какаяхи запас присобе носит.ерк ногтиucleри ктостьghediansсси piecesсер Р brought rescued бо but diamonduteченвидноck написано гряставили carr тупой наружу. handwrit относительно</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">temperature 1.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Искатка зарпла nature попросишь fish Ваши бercвания пусты studied mat.врознаваются.сь пара contain кровьжный begin узнает маме учё умный удостожденияologistбой Дождь improve странныйationоружении шкаф diary Two</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">temperature 1.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ваешьсяпет ЖальТы встрече cup cupранцмучен hope ровно привет попросилапечаткли напуга mu юмораум фанановый билеты заплачет сом chat шутишьейчас visitingegялась instead менееamidubeдерж great ху breadнтересоваться процерик Ещёшка подтвержд great поте M Кто asked</td></tr></tbody></table></div>

Con temperatura 1 las muestras divagan. De cuando en cuando el sorteo cae en la larga cola de dieciséis mil tokens, donde también hay tokens ingleses, porque en la lección 1 construimos un solo vocabulario para los dos idiomas.

Con 1,5 el texto deja de tener sentido. Una temperatura baja con un recorte top-p, como en los modelos de chat de la sección 1, no se aleja mucho de la traducción voraz y varía un poco de un sorteo a otro.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

En una traducción esa variedad no es ninguna virtud. Queremos una sola versión, la mejor, y por eso los traductores buscan.
</div>

## 10. Dentro del modelo entrenado
{: id="10-inside-the-trained-model"}

La lección 2 terminaba con un mapa de atención plano. El modelo había memorizado dieciséis pares, y la atención cruzada de la última capa del decodificador se repartía por igual sobre toda la frase inglesa. Aquí están los mismos mapas en el modelo ya entrenado, uno por cada capa del decodificador, promediados sobre las cuatro cabezas.

El modelo lee la traducción de referencia de nuestra frase, y cada fila es el paso en el que escribe un token ruso. En la fila *▁сказала*, por ejemplo, el modelo decide escribir *сказала* («dijo», en femenino), y las celdas muestran en qué tokens ingleses se fija al hacerlo.

```python
RU_EXAMPLE = "Исследовательница сказала, что вымоталась."
ru_ids = tokenizer.encode(RU_EXAMPLE).ids
src_ids = torch.tensor([tokenizer.encode(EN_EXAMPLE).ids], device=device)
tgt_in = torch.tensor([[BOS] + ru_ids], device=device)
with torch.no_grad():
    logits = model(src_ids, tgt_in)  # the attention modules keep their weights

en_tokens = tokenizer.encode(EN_EXAMPLE).tokens
written = tokenizer.encode(RU_EXAMPLE).tokens + ["<eos>"]  # row t writes token t

fig, axes = plt.subplots(1, len(model.decoder), figsize=(9, 4.6), sharey=True)
for number, (layer, ax) in enumerate(zip(model.decoder, axes), start=1):
    weights = layer.cross_attention.weights[0].mean(dim=0).float().cpu()  # (T_ru, T_en)
    title = f"decoder layer {number}"
    heatmap(weights, rows=written, cols=en_tokens, vmax=1, ax=ax, title=title)
axes[0].set_ylabel("the Russian token being written")
axes[1].set_xlabel("English (keys)")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/03/es/output-13.png" alt="La atención cruzada en las tres capas del decodificador entrenado. En las filas, los tokens rusos que se escriben; en las columnas, los ingleses que el modelo mira al escribirlos. Cuanto más oscura la celda, más atención" loading="lazy">

Del mapa plano de la lección 2 no queda nada. Para cada token ruso, este es el token inglés que más mira cada capa:

```python
rows = []
for t, token in enumerate(written):
    row = {"writing": token}
    for number, layer in enumerate(model.decoder, start=1):
        weights = layer.cross_attention.weights[0].mean(dim=0)[t]  # this step, all heads
        row[f"layer {number} looks at"] = en_tokens[weights.argmax().item()]
    rows.append(row)
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">writing</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">layer 1 looks at</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">layer 2 looks at</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">layer 3 looks at</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁И</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁The</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁rese</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁rese</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">сс</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁The</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁rese</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁rese</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ледо</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">cher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">cher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">cher</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ватель</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">cher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">cher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ница</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁she</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁said</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">cher</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁сказала</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁said</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁said</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁said</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">,</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁said</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁she</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁что</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁she</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁she</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁вы</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁was</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁she</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁she</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">мот</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁she</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁exhausted</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁exhausted</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">алась</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁exhausted</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁exhausted</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">&lt;eos&gt;</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁exhausted</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">.</td></tr></tbody></table></div>

El decodificador ha aprendido a emparejar las palabras de las dos frases, lo que se llama alineación. Con la raíz *Исследо-ватель* mira los trozos de *researcher*; con *сказала*, *said*; con *-мот-*, *exhausted*, y con *что*, donde empieza la parte que habla de ella, *she*.

Nadie le dijo al modelo qué palabra traduce a cuál. Mirar la palabra inglesa adecuada facilitaba la predicción del token siguiente, y el entrenamiento lo descubrió por su cuenta. La capa que apunta con más precisión es la segunda; las otras dos reparten más la atención.

Con esto se responde la pregunta que dejó abierta la lección 2. No, *сказала* no mira a *she*. Tampoco le hace falta, como verá enseguida.

Entonces, si la atención funciona, ¿por qué el modelo no escribe nunca *Исследовательница*, «investigadora»?

Preguntémoselo. Le damos la traducción de referencia y leemos la probabilidad que asigna a cada token en el momento de escribirlo. Los que le parecen improbables, por debajo de 0,1, llevan el fondo oscuro:

```python
probs = logits[0].float().softmax(dim=-1)  # (T, |V|)
targets = ru_ids + [EOS]
token_probs = [probs[t, token_id].item() for t, token_id in enumerate(targets)]

token_chips(
    [written],
    ids=[[f"{p:.2f}" for p in token_probs]],  # the probability under each token
    strong=lambda row, col, token: token_probs[col] < 0.1,
)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/03/output-14.png" alt="Qué probabilidad da el modelo a cada token de la traducción de referencia. Con fondo oscuro, los tres que menos se esperaba: «ница», con 0,01; «▁вы», con 0,00, y el punto final, con 0,03" loading="lazy">

El modelo está seguro de *Исследо-*, bastante menos de *-ватель*, y al sufijo femenino *ница* no le da casi nada. Una vez escrito *ница* (lo pusimos nosotros), *сказала* se vuelve probable. La concordancia dentro del ruso, entre una palabra y la siguiente, sí la ha aprendido.

Lo que no ha aprendido es a poner el sustantivo en femenino por un *she* que en inglés llega dos palabras después. (Los otros dos tokens con fondo oscuro no son un problema de gramática. El modelo habría preferido seguir con *что она* y no con *что вы-*, y después de *вымоталась*, una palabra rara, no espera que la frase termine.)

¿Y mira siquiera a *she* mientras escribe ese sufijo? Estas son todas las cabezas de todas las capas en ese único paso:

```python
step = written.index("ница")
rows, labels = [], []
for number, layer in enumerate(model.decoder, start=1):
    for head in range(layer.cross_attention.n_heads):
        rows.append(layer.cross_attention.weights[0, head, step].float().cpu())
        labels.append(f"layer {number}, head {head + 1}")
at_suffix = torch.stack(rows)  # (layers × heads, T_en)

title = "Where each head looks while writing «ница»"
heatmap(at_suffix, rows=labels, cols=en_tokens, vmax=1, title=title)
plt.show()

she = en_tokens.index("▁she")
print("the most any head gives to ▁she here:", round(at_suffix[:, she].max().item(), 2))
```

<img class="tfs-output" src="/assets/posts/tfs/03/es/output-15.png" alt="Adónde mira cada cabeza al escribir «ница». Doce cabezas, cuatro en cada una de las tres capas. La mayoría mira a «said» o al final de «researcher»; la tercera de la primera capa mira a «she»" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>the most any head gives to ▁she here: 0.63</code></pre>

La mayoría de las cabezas mira a *said* y al final de *researcher*. Pero hay una en la primera capa que dedica a *she* la mayor parte de su atención, así que la información sí llega al paso donde se decide el sufijo. Y aun así el modelo le da a *ница* una probabilidad cercana a cero.

No basta con mirar la palabra adecuada. Las capas superiores tendrían que haber aprendido además qué efecto tiene *she* sobre un sustantivo, y para eso necesitan ejemplos.

¿Cuántos han visto? Vamos a los datos de entrenamiento. Tomamos unos cuantos sustantivos ingleses de persona, contamos los pares donde aparecen y vemos cómo pasan al ruso, en masculino o en femenino.

Buscamos por raíces, para que cuenten todas las formas de la declinación (*учителем*, *учительницы*). Y repetimos la cuenta con los pares cuya frase inglesa contiene además *she* o *her*:

```python
NOUNS = {  # English noun pattern: (stem of the masculine form, stem of the feminine form)
    "teacher": ("учител", "учительниц"),
    "student": ("студент", "студентк"),
    "neighbou?r": ("сосед", "соседк"),  # British and American spelling
    "researcher": ("исследовател", "исследовательниц"),
}
mentions_she = train.en.str.contains(r"\b(?:she|her)\b", case=False)

rows = []
for noun, (masculine, feminine) in NOUNS.items():
    has_noun = train.en.str.contains(rf"\b{noun}", case=False)
    is_feminine = train.ru.str.contains(feminine, case=False)
    is_masculine = train.ru.str.contains(masculine, case=False) & ~is_feminine
    rows.append(
        {
            "English": noun.replace("ou?", "ou"),
            "pairs": int(has_noun.sum()),
            "masculine": int((has_noun & is_masculine).sum()),
            "feminine": int((has_noun & is_feminine).sum()),
            "with she/her": int((has_noun & mentions_she).sum()),
            "of them feminine": int((has_noun & mentions_she & is_feminine).sum()),
        }
    )
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">pairs</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">masculine</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">feminine</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">with she/her</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">of them feminine</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,269</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">989</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">104</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">74</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">student</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">900</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">549</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">66</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">21</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">neighbour</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">476</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">373</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">researcher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr></tbody></table></div>

Las formas femeninas son una pequeña minoría, y *researcher*, en los pocos pares en que aparece, ni una sola vez se traduce en femenino. Tampoco la presencia de *she* garantiza el femenino, ni mucho menos, y hay una buena razón. Vea algunos de esos pares:

```python
teacher_and_she = train.en.str.contains(r"\bteacher", case=False) & mentions_she
feminine_noun = train.ru.str.contains("учительниц", case=False)
masculine_noun = train.ru.str.contains("учител", case=False) & ~feminine_noun
table(train[teacher_and_she & masculine_noun].head(5))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">en</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ru</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The woman speaks as if she were a teacher.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Женщина говорит так, словно она учитель.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ann apologized to her teacher for coming to school late.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Анна извинилась перед учителем за то, что опоздала в школу.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">She&#x27;s our teacher.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Она наш учитель.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">My sister has made up her mind to be a teacher.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Моя сестра решила стать учителем.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">She always writes down every word her teacher says.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Она всегда записывает каждое слово за своим учителем.</td></tr></tbody></table></div>

Muchas veces *she* es otra persona (*Ann apologized to her teacher…*). Y cuando la profesora es ella, el ruso sigue usando el masculino, *Она наш учитель*, *Моя сестра решила стать учителем*, como si en español dijéramos «ella es nuestro profesor». Es ruso corriente, porque en ruso los nombres de oficio en masculino sirven también para las mujeres.

De modo que los datos le enseñan al modelo, y con razón, que lo normal es *учитель*, y rara vez le muestran una frase en la que *she* obligue a escribir *учительница* y un verbo en femenino. Con *исследовательница* no le muestran ninguna.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

Un modelo aprende la distribución de sus datos. Las construcciones raras las aprende al final, o no las aprende.
</div>

Y no le pasa solo a nuestro modelo pequeño, como se ve en la sección siguiente.

## 11. Al lado de un traductor de verdad
{: id="11-next-to-a-real-translator"}

opus-mt-en-ru, el rival de la lección 4, está en el Hub con sus pesos, y la biblioteca `transformers` lo ejecuta en pocas líneas, con su propia configuración para decodificar, un haz de cuatro. Compararemos los dos modelos en las frases de antes, las que solo se distinguen por el pronombre, y en unas cuantas de los datos de prueba. Estas últimas nuestro modelo no las vio al entrenar; opus-mt-en-ru quizá sí, y en la lección 4 lo comprobaremos.

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

opus_tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-ru")
opus = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-ru").to(device).eval()


@torch.no_grad()
def translate_opus(sentences):
    batch = opus_tokenizer(list(sentences), return_tensors="pt", padding=True).to(device)
    output = opus.generate(**batch)  # its generation_config: 4 beams
    return opus_tokenizer.batch_decode(output, skip_special_tokens=True)


test_sentences = list(test.en.sample(6, random_state=SEED))
sentences = MINIMAL_PAIRS + test_sentences
rows = []
for sentence, theirs in zip(sentences, translate_opus(sentences)):
    ours = beam_search(model, sentence)
    rows.append({"English": sentence, "ours, beam of 4": ours, "opus-mt-en-ru": theirs})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ours, beam of 4</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">opus-mt-en-ru</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The researcher said she was exhausted.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователи сказали, что она измотанная.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователь сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The researcher said he was exhausted.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователи сказали, что он измотан.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователь сказал, что он устал.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The teacher said she was tired.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Учитель сказал, что она устала.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Учительница сказала, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The teacher said he was tired.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Учитель сказал, что он устал.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Учитель сказал, что устал.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">My neighbour said she was busy.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой сосед сказал, что она занята.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Моя соседка сказала, что она занята.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">My neighbour said he was busy.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой сосед сказал, что занят.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой сосед сказал, что он занят.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The novel has been translated into German.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Роман был переведён на немецкий роман.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Роман был переведен на немецкий язык.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I wonder why you never told me about it.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Интересно, почему ты никогда мне об этом не рассказывал.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Интересно, почему ты никогда не говорил мне об этом.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Arguing is no way to go about it.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Спасание — не способа пойти об этом.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Спорить - это не способ.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Please tell me I&#x27;m right.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Пожалуйста, скажи мне, что я прав.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Пожалуйста, скажи мне, что я прав.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I watch TV all the time.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я постоянно смотрю телевизор.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я все время смотрю телевизор.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tell Tom that I may be late.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Скажи Тому, что я, возможно, опоздаю.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Скажи Тому, что я, возможно, опоздаю.</td></tr></tbody></table></div>

opus-mt-en-ru acierta con la profesora y con la vecina, en el sustantivo y en el verbo. Se entrenó con [OPUS](https://opus.nlpl.eu), una colección de textos traducidos de todo tipo donde Tatoeba es una parte pequeña, y lo más probable es que haya visto muchas más frases como estas.

Con la investigadora también falla, *Исследователь сказал*; ni siquiera tantos datos le enseñaron esa palabra. La arquitectura de los dos es la misma, como vimos en la lección 2, aunque opus-mt-en-ru es casi ocho veces más grande. Lo que los separa es, sobre todo, lo que ha visto cada uno.

En las frases de prueba el nuestro es irregular, como cabe esperar de veinte minutos de entrenamiento. Unas traducciones coinciden palabra por palabra con las de opus-mt-en-ru y otras no tienen sentido. Es solo la impresión que deja una docena de frases. La lección 4 la sustituirá por mediciones sobre todos los datos de prueba, con BLEU, chrF y COMET, y por un análisis de dónde se equivoca cada modelo.

## 12. Guardar y publicar
{: id="12-save-and-publish"}

La lección 4 evalúa este modelo con todos los datos de prueba y necesita sus pesos. Los guardamos en el formato `safetensors`, que contiene tensores y nada más, de modo que cargar el archivo no puede ejecutar código. Al lado va un `config.json` donde consta cómo reconstruir el modelo.

```python
from safetensors.torch import load_file, save_file

MODEL_DIR = WORK_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)
save_file(model.state_dict(), MODEL_DIR / "model.safetensors")
(MODEL_DIR / "config.json").write_text(json.dumps(CONFIG, indent=2))

reloaded = Transformer(**CONFIG).to(device)
reloaded.load_state_dict(load_file(MODEL_DIR / "model.safetensors", device=device))
assert beam_search(reloaded, EN_EXAMPLE) == beam_search(model, EN_EXAMPLE)
print("saved and reloaded:", sorted(path.name for path in MODEL_DIR.iterdir()))
```

<pre class="tfs-printed" markdown="0"><code>saved and reloaded: [&#x27;config.json&#x27;, &#x27;model.safetensors&#x27;]</code></pre>

````python
layers = f'{CONFIG["n_layers"]} + {CONFIG["n_layers"]} layers, {CONFIG["n_heads"]} heads'
MODEL_CARD = f"""---
license: cc-by-2.0
language: [en, ru]
tags: [translation, transformer]
datasets: [xmarva/tfs-tatoeba-en-ru]
---
# A small English→Russian Transformer, trained from scratch

Built in lesson 3 of the course "Transformers: from scratch to production":
https://github.com/mlsamurai/transformers-from-scratch

- the encoder-decoder Transformer of Vaswani et al. (2017) at half its base size
- {layers}, d_model {CONFIG["d_model"]}
- trained on xmarva/tfs-tatoeba-en-ru with the tokenizer xmarva/tfs-bpe-en-ru-16k
- best validation cross-entropy: {best:.3f}

The model class is `tfs.model.Transformer` from the course repository:

```python
# pip install git+https://github.com/mlsamurai/transformers-from-scratch
import json

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from tfs.model import Transformer

repo = "xmarva/tfs-transformer-en-ru"
with open(hf_hub_download(repo, "config.json")) as f:
    model = Transformer(**json.load(f))
model.load_state_dict(load_file(hf_hub_download(repo, "model.safetensors")))
```

Lesson 3 shows how to translate with it, greedily or with beam search.
"""

HUB_USER = os.environ.get("TFS_HUB_USER")
hf_token = env.secret("HF_TOKEN")

if HUB_USER and hf_token and not SMOKE:
    api = HfApi(token=hf_token)
    model_repo = f"{HUB_USER}/tfs-transformer-en-ru"
    api.create_repo(model_repo, exist_ok=True)
    api.upload_folder(folder_path=str(MODEL_DIR), repo_id=model_repo)
    card = MODEL_CARD.encode()
    api.upload_file(path_or_fileobj=card, path_in_repo="README.md", repo_id=model_repo)
    print("published", model_repo)
else:
    print("not publishing; lesson 4 downloads the course's copy:")
    print("xmarva/tfs-transformer-en-ru")
````

<pre class="tfs-printed" markdown="0"><code>not publishing; lesson 4 downloads the course&#x27;s copy:
xmarva/tfs-transformer-en-ru</code></pre>

## Fuentes
{: id="references"}

1. {:#ref-1} Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., Wojna, Z. (2016). [Rethinking the Inception Architecture for Computer Vision](https://arxiv.org/abs/1512.00567). CVPR. *Suavizado de etiquetas.* <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Kingma, D. P., Ba, J. (2015). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980). ICLR. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Liu, L. et al. (2020). [On the Variance of the Adaptive Learning Rate and Beyond](https://arxiv.org/abs/1908.03265). ICLR. *Por qué Adam necesita calentamiento.* <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Xiong, R. et al. (2020). [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745). ICML. *Por qué lo necesitan los Transformers que normalizan después de la suma residual.* <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Pascanu, R., Mikolov, T., Bengio, Y. (2013). [On the difficulty of training recurrent neural networks](https://arxiv.org/abs/1211.5063). ICML. *Recorte del gradiente.* <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Micikevicius, P. et al. (2018). [Mixed Precision Training](https://arxiv.org/abs/1710.03740). ICLR. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Wu, Y. et al. (2016). [Google's Neural Machine Translation System](https://arxiv.org/abs/1609.08144). *La penalización por longitud.* <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Holtzman, A., Buys, J., Du, L., Forbes, M., Choi, Y. (2020). [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751). ICLR. *Muestreo top-p.* <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Vaswani, A. et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS. *La receta de entrenamiento y la configuración para decodificar.*
10. {:#ref-10} Müller, R., Kornblith, S., Hinton, G. (2019). [When Does Label Smoothing Help?](https://arxiv.org/abs/1906.02629). NeurIPS.
11. {:#ref-11} Stanovsky, G., Smith, N. A., Zettlemoyer, L. (2019). [Evaluating Gender Bias in Machine Translation](https://arxiv.org/abs/1906.00591). ACL.
12. {:#ref-12} Tiedemann, J., Thottingal, S. (2020). [OPUS-MT: Building open translation services for the World](https://aclanthology.org/2020.eamt-1.61/). EAMT.
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformers-from-scratch-02-transformer/">← Lección 2. Un Transformer desde cero en PyTorch</a> <a href="/blog/2026/transformers-from-scratch-04-evaluation/">Lección 4. Cómo medir la calidad de una traducción automática →</a></p>

{% endraw %}
