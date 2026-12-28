---
layout: post
lang: es
permalink: /es/blog/2026/transformers-from-scratch-05-llama/
title: "Qué cambió Llama en el Transformer"
date: 2025-09-01 14:00:00
last_updated: 2026-11-02
description: "Pre-norm, RMSNorm, SwiGLU y RoPE en PyTorch, probados uno por uno en nuestro traductor. Cuánto mejora cada cambio y cuánto es solo suerte con la semilla."
tags: [transformers-from-scratch, llama, rope, transformer, pytorch]
categories: machine-learning
thumbnail: /assets/posts/tfs/05/es/cover.png
og_image: https://modelsofmind.com/assets/posts/tfs/05/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Transformers desde cero hasta producción</strong> · lección 5 de 10 · <a href="/teaching/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformers-from-scratch-05-what-llama-changed">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformers-from-scratch/blob/main/notebooks/colab/05_llama.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformers-from-scratch">código en GitHub</a></p>

Llama 3.1, la familia de modelos abiertos de Meta, llega hasta los 405 mil millones de parámetros. Su diseño es el del Transformer de 2017, el que usted construyó en la lección 2, con un puñado de detalles cambiados.

Para saber cuáles, no hace falta descargar dieciséis gigabytes de pesos. La configuración y los encabezados de los archivos de pesos lo cuentan todo:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/05/es/hero-light.png" width="760" alt="Llama 3.1 8B es mucho más grande que nuestro Transformer, pero en el diseño solo los separan cinco detalles. En Llama las cabezas comparten claves y valores por grupos, RMSNorm va antes de cada subcapa en lugar de LayerNorm después, SwiGLU ocupa el sitio de ReLU, las posiciones se codifican con giros en lugar de sinusoides sumadas y no hay términos de sesgo" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/05/es/hero-dark.png" width="760" alt="Llama 3.1 8B es mucho más grande que nuestro Transformer, pero en el diseño solo los separan cinco detalles. En Llama las cabezas comparten claves y valores por grupos, RMSNorm va antes de cada subcapa en lugar de LayerNorm después, SwiGLU ocupa el sitio de ReLU, las posiciones se codifican con giros en lugar de sinusoides sumadas y no hay términos de sesgo" loading="lazy">

Llama 3.1 8B es unas ochocientas veces mayor que nuestro modelo, y eso no sorprende a nadie. El artículo de Meta habla del resto con franqueza: Llama 3 «usa una arquitectura Transformer densa y estándar», y lo que mejora se debe «ante todo a que los datos son mejores y más variados y a que se entrena a mayor escala»<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Llama Team, AI @ Meta (2024). The Llama 3 Herd of Models.">1</a>]</sup>.

Las cinco filas resaltadas son más interesantes. Cada una recoge un cambio que ha sobrevivido a años de intentos de mejorar el Transformer, y la mayoría de esos intentos no sobrevivió. Un equipo de Google reimplementó en un mismo código decenas de modificaciones publicadas, y la mayoría no supuso ninguna diferencia real<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Narang, S. et al. (2021). Do Transformer Modifications Transfer Across Implementations and Applications?. EMNLP.">2</a>]</sup>.

Por eso en esta lección no daremos por buenas las decisiones de Llama. Las probaremos en nuestro propio traductor, una por una, entrenaremos cada versión con el mismo presupuesto y juzgaremos el resultado con las métricas y el bootstrap de la lección 4.

Lo que le sirve a un chatbot de 7 mil millones de parámetros no tiene por qué servirle a un traductor de diez millones, y la única manera de saberlo es medir.

**Qué vamos a hacer**

1. Leer la configuración de Llama 3.1 y las formas de sus pesos sin descargar los pesos.
2. Acelerar el entrenamiento con la atención fusionada, lo primero que cambia cualquier implementación moderna.
3. Escribir pre-norm, RMSNorm, SwiGLU y las posiciones rotatorias (RoPE), y comprobar cada pieza con una referencia.
4. Entrenar una escalera de ablación, cinco modelos en los que cada uno añade un cambio al anterior, y ver qué parte de sus conclusiones no resiste un cambio de semilla.
5. Añadir una caché KV, entrenar el modelo final con la receta completa de la lección 3, compararlo con el de aquella lección y publicarlo.

**Qué hace falta**: una GPU. En Kaggle, *Settings → Accelerator → GPU*; en Colab, *Runtime → Change runtime type → T4 GPU*.

El notebook descarga los datos y el tokenizador de la lección 1, el modelo de la lección 3, el checkpoint de COMET de la lección 4 y los resultados del curso con otras semillas. Entrena diez modelos, casi todos por poco tiempo, y en una T4 tarda alrededor de una hora y cuarto.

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
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, get_safetensors_metadata, hf_hub_download
from safetensors.torch import load_file, save_file
from tfs import decoding, training
from tfs.comet import Comet
from tfs.model import Transformer, positional_encoding
from tokenizers import Tokenizer

# sacreBLEU, the reference implementation of BLEU and chrF
if importlib.util.find_spec("sacrebleu") is None:
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    subprocess.check_call(pip + ["sacrebleu==2.6.0"])
import sacrebleu

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you train in full
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda" or SMOKE, "This lesson trains ten models: switch to a GPU."
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Llama 3.1 por dentro
{: id="1-inside-llama-31"}

El repositorio de Meta en el Hugging Face Hub pide aceptar una licencia antes de descargar nada. Los archivos de abajo vienen de una copia exacta que no la pide, y de ella leemos solo la configuración, unos pocos kilobytes:

```python
LLAMA = "unsloth/Meta-Llama-3.1-8B-Instruct"  # Meta's Llama 3.1 8B, no license gate
with open(hf_hub_download(LLAMA, "config.json")) as f:
    llama = json.load(f)

FIELDS = ["num_hidden_layers", "hidden_size", "num_attention_heads", "num_key_value_heads",
          "intermediate_size", "hidden_act", "rms_norm_eps", "rope_theta", "vocab_size"]
table(pd.DataFrame({"setting": FIELDS, "value": [str(llama[name]) for name in FIELDS]}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">setting</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">value</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">num_hidden_layers</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">32</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">hidden_size</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">4096</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">num_attention_heads</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">32</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">num_key_value_heads</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">intermediate_size</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">14336</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">hidden_act</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">silu</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">rms_norm_eps</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1e-05</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">rope_theta</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">500000.0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vocab_size</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">128256</td></tr></tbody></table></div>

Los pesos se guardan en archivos **safetensors**, como los nuestros desde la lección 3. Cada archivo empieza con un encabezado donde constan el nombre, la forma y el tipo de todos los tensores, y el Hub puede servir solo ese encabezado.

Bastan unas pocas solicitudes para conocer la forma de cada matriz de pesos. Esta es la primera de las 32 capas de Llama:

```python
metadata = get_safetensors_metadata(LLAMA)
rows, total, biases = [], 0, []
for file_metadata in metadata.files_metadata.values():
    for name, tensor in file_metadata.tensors.items():
        total += math.prod(tensor.shape)
        if name.endswith("bias"):
            biases.append(name)
        if ".layers.0." in name:
            short = name.removeprefix("model.layers.0.")
            rows.append({"tensor": short, "shape": str(tensor.shape)})
print(f"parameters, counted from the headers: {total / 1e9:.2f} billion")
print("bias tensors:", len(biases))
table(pd.DataFrame(rows))
```

<pre class="tfs-printed" markdown="0"><code>parameters, counted from the headers: 8.03 billion
bias tensors: 0</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">tensor</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">shape</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">input_layernorm.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[4096]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">mlp.down_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[4096, 14336]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">mlp.gate_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[14336, 4096]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">mlp.up_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[14336, 4096]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">post_attention_layernorm.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[4096]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">self_attn.k_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[1024, 4096]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">self_attn.o_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[4096, 4096]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">self_attn.q_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[4096, 4096]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">self_attn.v_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[1024, 4096]</td></tr></tbody></table></div>

Las formas se leen como una ficha técnica. La proyección de las consultas mide 4096 × 4096, o sea, 32 cabezas de 128 números.

Las proyecciones de las claves y los valores solo tienen 1024 de ancho, es decir, 8 cabezas de 128, así que cada cuatro cabezas de consulta comparten una de clave y una de valor. Es la **atención de consultas agrupadas** (GQA)<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Ainslie, J. et al. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. EMNLP.">3</a>]</sup>, y reduce a la cuarta parte lo que el modelo tiene que recordar de cada token mientras escribe (sección 11).

La capa feed-forward tiene tres matrices, `gate`, `up` y `down`, señal de que es SwiGLU (sección 7). En cada capa hay dos normalizaciones, y cada una es un solo vector, una escala sin desplazamiento, como corresponde a RMSNorm (sección 6).

Una va antes de la atención y la otra antes de la capa feed-forward. Los nombres lo dejan claro en cuanto se sabe que `post_attention` significa «después de la atención y antes de la feed-forward». Es pre-norm (sección 5). En ocho mil millones de parámetros no hay un solo término de sesgo. Tampoco hay ninguna tabla de posiciones, porque RoPE las calcula (sección 8).

## 2. El plan
{: id="2-the-plan"}

De todo eso adoptaremos cuatro cambios: pre-norm, RMSNorm, SwiGLU y RoPE. La atención de consultas agrupadas ahorra memoria cuando el modelo tiene muchas cabezas y contextos largos; con nuestras cuatro cabezas y frases de una docena de tokens no hay nada que ahorrar.

Llama, además, conserva solo el decodificador, porque su tarea es continuar un texto. Un traductor lee primero la frase original entera, y por eso el nuestro conserva también el codificador. Cada cambio se aplica a las dos mitades.

El método se llama **escalera de ablación**. Partimos del diseño de 2017 y vamos cambiando una sola cosa cada vez. Todos los modelos se entrenan durante el mismo número de pasos, con los mismos datos y desde la misma semilla.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/05/es/ladder-light.png" width="760" alt="Una escalera con un cambio en cada peldaño. Al diseño de 2017 se le añaden, uno tras otro, pre-norm, RMSNorm, SwiGLU y RoPE. Todos los modelos se entrenan con los mismos datos y el mismo presupuesto y se miden igual; el de 2017 se entrena dos veces, con dos semillas, para ver cuánto varían las puntuaciones solo por azar" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/05/es/ladder-dark.png" width="760" alt="Una escalera con un cambio en cada peldaño. Al diseño de 2017 se le añaden, uno tras otro, pre-norm, RMSNorm, SwiGLU y RoPE. Todos los modelos se entrenan con los mismos datos y el mismo presupuesto y se miden igual; el de 2017 se entrena dos veces, con dos semillas, para ver cuánto varían las puntuaciones solo por azar" loading="lazy">

Cada peldaño se distingue del anterior en un solo cambio, de modo que la diferencia entre vecinos se debe a ese cambio. O casi, porque los cambios pueden influir unos en otros y el orden de los peldaños lo hemos elegido nosotros.

RMSNorm va después de pre-norm porque Llama lo usa en esa posición. Para probar todas las combinaciones harían falta dieciséis modelos, y una GPU gratuita da para seis entrenamientos.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

El sexto entrenamiento es el más importante, y sorprende cuántos artículos se lo saltan. Es de nuevo el diseño de 2017, con otra semilla. A los dos modelos de 2017 solo los separa el azar, y por eso la diferencia entre ellos es la vara con la que se mide todo lo demás.
</div>

## 3. Los datos y el bucle de entrenamiento de la lección 3
{: id="3-data-and-the-training-loop-of-lesson-3"}

Los datos y el tokenizador de la lección 1 llegan del Hub:

```python
tokenizer_path = hf_hub_download("xmarva/tfs-bpe-en-ru-16k", "tokenizer.json")
tokenizer = Tokenizer.from_file(tokenizer_path)
splits = {}
for name in ["train", "validation", "test"]:
    path = hf_hub_download("xmarva/tfs-tatoeba-en-ru", f"data/{name}.parquet",
                           repo_type="dataset")
    splits[name] = pd.read_parquet(path)
train, valid, test = splits["train"], splits["validation"], splits["test"]
if SMOKE:
    train = train.sample(3_000, random_state=SEED)
    valid = valid.head(300)
    test = test.sample(300, random_state=SEED)

VOCAB_SIZE = tokenizer.get_vocab_size()
PAD = tokenizer.token_to_id("<pad>")
BOS = tokenizer.token_to_id("<bos>")
EOS = tokenizer.token_to_id("<eos>")
print("train:", len(train), "validation:", len(valid), "test:", len(test))
```

<pre class="tfs-printed" markdown="0"><code>train: 508093 validation: 10370 test: 36385</code></pre>

El bucle de entrenamiento de la lección 3 está ahora en el paquete del curso, en `tfs.training`, y no ha cambiado: lotes de unos 6000 tokens con frases de longitud parecida, entropía cruzada con suavizado de etiquetas, Adam, recorte del gradiente y precisión mixta.

```python
def encode_all(sentences):
    return [encoding.ids for encoding in tokenizer.encode_batch(list(sentences))]


train_src, train_tgt = encode_all(train.en), encode_all(train.ru)
valid_src, valid_tgt = encode_all(valid.en), encode_all(valid.ru)

MAX_LEN = 64  # lesson 3 left out the few longer pairs
keep = []
for i in range(len(train_src)):
    if len(train_src[i]) <= MAX_LEN and len(train_tgt[i]) + 1 <= MAX_LEN:
        keep.append(i)

special = {"pad_id": PAD, "bos_id": BOS, "eos_id": EOS}
train_batches = training.make_batches(train_src, train_tgt, keep, 6_000, **special)
valid_rows = range(len(valid_src))
valid_batches = training.make_batches(valid_src, valid_tgt, valid_rows, 6_000, **special)
print("training batches:", len(train_batches), "validation batches:", len(valid_batches))
```

<pre class="tfs-printed" markdown="0"><code>training batches: 814 validation batches: 22</code></pre>

## 4. La atención fusionada
{: id="4-fused-attention"}

Vamos a entrenar diez modelos, y conviene empezar por el cambio que los acelera a todos sin alterar un solo resultado.

La atención de la lección 2 da tres pasos, y en cada uno recorre la memoria de la GPU. Primero calcula las puntuaciones $$QK^\top$$, una matriz de $$T \times T$$ números por cabeza, y la escribe; luego la lee para aplicarle el softmax y escribe los pesos, y al final vuelve a leer los pesos para multiplicarlos por $$V$$.

**FlashAttention**<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Dao, T. et al. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS.">4</a>]</sup> calcula exactamente lo mismo, pero por bloques tan pequeños que caben en la memoria rápida del chip, y así la matriz de $$T \times T$$ no viaja nunca a la memoria lenta. El resultado es exacto; lo único que cambia es el orden de las operaciones.

PyTorch reúne varias implementaciones de este tipo detrás de una sola función, `F.scaled_dot_product_attention`, y elige la más rápida que admita la GPU. FlashAttention necesita una GPU más nueva que la T4. En la T4 se usa otra implementación, pensada para gastar poca memoria, que también recorre la matriz por trozos.

Esta es la atención de la lección 2 con un solo cambio. La máscara es ahora booleana, con `True` donde una posición se puede ver, tal como la espera la función fusionada. Después comprobamos que las dos calculan lo mismo:

```python
def attention(q, k, v, mask=None):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))  # hidden positions get no weight
    return scores.softmax(dim=-1) @ v


q, k, v = (torch.randn(8, 4, 40, 64, device=device) for _ in range(3))
causal = torch.ones(40, 40, dtype=torch.bool, device=device).tril()[None, None]
ours = attention(q, k, v, causal)
fused = F.scaled_dot_product_attention(q, k, v, attn_mask=causal)
assert torch.allclose(ours, fused, atol=1e-5)
print("largest difference:", (ours - fused).abs().max().item())
```

<pre class="tfs-printed" markdown="0"><code>largest difference: 5.960464477539062e-07</code></pre>

Son iguales, salvo por el redondeo. Cuánto acelera esto el entrenamiento lo mediremos en la sección 9, con el modelo completo.

## 5. Pre-norm
{: id="5-pre-norm"}

Fíjese en el flujo residual, el vector $$x_l$$ que atraviesa la pila de capas y al que cada capa le suma algo. El diseño de 2017 normaliza ese flujo *después* de cada suma. Pre-norm normaliza solo la copia que *entra* en la subcapa y suma el resultado al flujo, que se queda como estaba:

$$\text{post-norm:}\quad x_{l+1} = \mathrm{Norm}\big(x_l + F_l(x_l)\big), \qquad
\text{pre-norm:}\quad x_{l+1} = x_l + F_l\big(\mathrm{Norm}(x_l)\big).$$

$$F_l$$ es la subcapa, la de atención o la feed-forward. Si se desarrolla la versión pre-norm, lo que sale por arriba es la entrada más todo lo que han ido sumando las capas:

$$x_L = x_0 + \sum_{l=0}^{L-1} F_l\big(\mathrm{Norm}(x_l)\big).$$

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/05/es/blocks-light.png" width="760" alt="En 2017 la normalización estaba en medio del camino principal; en Llama ese camino solo tiene sumas. A la izquierda, un bloque del codificador de 2017: autoatención, suma, LayerNorm, feed-forward con ReLU, suma y LayerNorm. A la derecha, el mismo bloque al estilo de Llama: RMSNorm, autoatención con giros según la posición, suma, RMSNorm, feed-forward SwiGLU y suma" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/05/es/blocks-dark.png" width="760" alt="En 2017 la normalización estaba en medio del camino principal; en Llama ese camino solo tiene sumas. A la izquierda, un bloque del codificador de 2017: autoatención, suma, LayerNorm, feed-forward con ReLU, suma y LayerNorm. A la derecha, el mismo bloque al estilo de Llama: RMSNorm, autoatención con giros según la posición, suma, RMSNorm, feed-forward SwiGLU y suma" loading="lazy">

¿Y qué se gana con eso? El gradiente recorre los mismos caminos en sentido contrario. En pre-norm llega directo a cada capa, por la suma, mientras que en post-norm tiene que atravesar todas las normalizaciones que encuentra al bajar.

[Xiong et al. (2020)](https://arxiv.org/abs/2002.04745) demostraron que, por esta razón, al principio del entrenamiento los gradientes de post-norm son mayores cerca de la salida, y que «usar una tasa de aprendizaje grande con esos gradientes vuelve inestable el entrenamiento».

Para eso estaba el calentamiento de la lección 3. Con pre-norm, según ellos, se entrena sin él. En la sección 10 lo comprobaremos.

<p class="flow"><span>post-norm</span><span>los gradientes mayores están cerca de la salida</span><span>una tasa de aprendizaje grande es inestable</span><span>hace falta calentamiento</span></p>

La historia es curiosa. Cinco meses después del artículo original, el código de sus propios autores, [tensor2tensor](https://github.com/tensorflow/tensor2tensor), adoptó pre-norm como opción por defecto.

En ese código sigue un comentario de Noam Shazeer, uno de los autores, según el cual post-norm es «la versión publicada del Transformer» y pre-norm «parece mejor para los modelos que cuesta más entrenar, así que probablemente debería ser la opción por defecto». En 2019 GPT-2 llevó la normalización «a la entrada de cada subbloque», GPT-3 la dejó ahí y Llama se remite a GPT-3.

Hay un reparo que nos toca de cerca. [Wang et al. (2019)](https://aclanthology.org/P19-1176/) vieron que en los modelos poco profundos pre-norm queda un poco *por detrás* de post-norm. El nuestro tiene tres capas en cada mitad.

En el código, las dos variantes se distinguen por el sitio que ocupa una llamada. Pre-norm tiene además una consecuencia fácil de pasar por alto. Como el flujo en sí no se normaliza nunca, al final de la pila hace falta una normalización más, justo antes de la capa de salida.

```python
def residual(x, sublayer, norm, dropout, pre_norm):
    if pre_norm:
        return x + dropout(sublayer(norm(x)))  # normalize the copy, add to the stream
    return norm(x + dropout(sublayer(x)))  # 2017: add, then normalize the stream
```

## 6. RMSNorm
{: id="6-rmsnorm"}

LayerNorm, la de la lección 2, le hace dos cosas a un vector: le resta la media de sus $$d$$ números y lo divide entre la desviación estándar. Después aplica una escala $$\mathbf{g}$$ y un desplazamiento $$\mathbf{b}$$, los dos aprendidos. **RMSNorm**<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Zhang, B., Sennrich, R. (2019). Root Mean Square Layer Normalization. NeurIPS.">5</a>]</sup> conserva solo la división, que ahora es entre la raíz de la media de los cuadrados (root mean square), y solo la escala:

$$\mathrm{LayerNorm}(\mathbf{x}) = \mathbf{g} \odot \frac{\mathbf{x} - \mu}{\sqrt{\sigma^2 + \epsilon}} +
\mathbf{b}, \qquad \mathrm{RMSNorm}(\mathbf{x}) = \mathbf{g} \odot \frac{\mathbf{x}}{\sqrt{\frac{1}{d}
\sum_{i=1}^{d} x_i^2 + \epsilon}}.$$

$$\mu$$ y $$\sigma^2$$ son la media y la varianza de los $$d$$ números del propio vector, $$\epsilon$$ es una constante pequeña que evita dividir entre cero y $$\odot$$ es la multiplicación elemento a elemento. Un mismo vector con las dos normalizaciones:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/05/es/norms-light.png" width="760" alt="LayerNorm centra y escala; RMSNorm solo escala. A la izquierda, ocho números. LayerNorm les resta la media y los divide entre la desviación estándar, y quedan repartidos a los dos lados del cero. RMSNorm solo los divide entre la raíz de la media de los cuadrados, así que las barras encogen, pero siguen por encima del cero" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/05/es/norms-dark.png" width="760" alt="LayerNorm centra y escala; RMSNorm solo escala. A la izquierda, ocho números. LayerNorm les resta la media y los divide entre la desviación estándar, y quedan repartidos a los dos lados del cero. RMSNorm solo los divide entre la raíz de la media de los cuadrados, así que las barras encogen, pero siguen por encima del cero" loading="lazy">

Zhang y Sennrich apostaron a que LayerNorm funciona gracias al reescalado, que mantiene a raya el tamaño de los vectores, y a que el recentrado «es prescindible». Sin él se ahorran una media y una resta por vector.

En un Transformer de traducción obtuvieron un BLEU a la par del de LayerNorm y un entrenamiento cerca de un 7% más rápido; el «7%∼64%» de su resumen viene de otros modelos. Un siete por ciento es modesto. Pero en un modelo que se entrena durante meses en miles de GPU, lo modesto es mucho dinero.

Estas cuentas se hacen en float32 aunque lo demás vaya en media precisión, porque una suma de mil cuadrados es justo lo que float16 calcula mal (lección 3, sección 6).

```python
class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))  # g; there is no b

    def forward(self, x):
        x32 = x.float()
        mean_square = x32.pow(2).mean(dim=-1, keepdim=True)
        normed = x32 * torch.rsqrt(mean_square + self.eps)  # rsqrt: 1 / sqrt
        return (normed * self.weight).to(x.dtype)


x = torch.randn(8, 16, 256)
ours = RMSNorm(256)(x)
theirs = nn.RMSNorm(256, eps=1e-6)(x)  # PyTorch's own, since version 2.4
assert torch.allclose(ours, theirs, atol=1e-6)
print("RMSNorm agrees with torch.nn.RMSNorm")
```

<pre class="tfs-printed" markdown="0"><code>RMSNorm agrees with torch.nn.RMSNorm</code></pre>

## 7. SwiGLU
{: id="7-swiglu"}

La capa feed-forward de 2017 son dos matrices con una ReLU en medio. **SwiGLU**<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Shazeer, N. (2020). GLU Variants Improve Transformer.">6</a>]</sup> usa tres. El resultado de la primera pasa por una activación y se convierte en una **compuerta** que multiplica, elemento a elemento, el resultado de la segunda; el producto pasa por la tercera:

$$\mathrm{FFN}_{\text{ReLU}}(x) = \max(0,\, xW_1 + b_1)\, W_2 + b_2, \qquad
\mathrm{FFN}_{\text{SwiGLU}}(x) = \big(\mathrm{SiLU}(xW_{\text{gate}}) \odot xW_{\text{up}}\big)\, W_{\text{down}}.$$

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/05/es/swiglu-light.png" width="760" alt="En SwiGLU una matriz hace de compuerta de la otra. En 2017, x se multiplica por W₁, pasa por ReLU y se multiplica por W₂. En SwiGLU, x va a dos matrices a la vez; el resultado de la primera pasa por SiLU y se multiplica, elemento a elemento, por el de la segunda, y el producto pasa por la tercera. Como son tres matrices en lugar de dos, cada una tiene dos tercios del ancho, y el número de pesos no cambia" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/05/es/swiglu-dark.png" width="760" alt="En SwiGLU una matriz hace de compuerta de la otra. En 2017, x se multiplica por W₁, pasa por ReLU y se multiplica por W₂. En SwiGLU, x va a dos matrices a la vez; el resultado de la primera pasa por SiLU y se multiplica, elemento a elemento, por el de la segunda, y el producto pasa por la tercera. Como son tres matrices en lugar de dos, cada una tiene dos tercios del ancho, y el número de pesos no cambia" loading="lazy">

La activación es **SiLU**, $$\mathrm{SiLU}(z) = z \cdot \sigma(z)$$, donde $$\sigma$$ es la sigmoide logística. En el artículo se llama Swish, y de ahí sale el nombre. Al lado de ReLU se ve así:

```python
z = torch.linspace(-5, 3, 400)
fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.plot(z, torch.relu(z), color=COLORS["muted"], label="ReLU")
ax.plot(z, F.silu(z), color=COLORS["enc"], label="SiLU(z) = z·σ(z)")
ax.axhline(0, color=COLORS["line"], linewidth=0.8)
ax.set_xlabel("z")
ax.set_title("ReLU and SiLU")
ax.legend()
plt.show()
print("smallest value of SiLU:", round(F.silu(z).min().item(), 3))
```

<img class="tfs-output" src="/assets/posts/tfs/05/es/output-01.png" alt="Donde ReLU tiene una esquina, SiLU tiene una curva. Con z negativa la curva baja un poco por debajo de cero; con z positiva se va acercando a la recta de ReLU" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>smallest value of SiLU: -0.278</code></pre>

SiLU es una ReLU con la esquina limada: suave en todas partes, algo negativa cuando la entrada es negativa y casi igual a la entrada cuando esta es grande. Pero la activación es lo de menos. En la capa con ReLU, cada unidad oculta se enciende o se apaga según una sola proyección de la entrada. En SwiGLU una proyección decide, de forma gradual, qué parte de otra se deja pasar.

Por qué habría de funcionar mejor no lo sabe nadie con exactitud, ni siquiera el autor, que termina así el artículo:

<blockquote class="pull" markdown="1">
No ofrecemos ninguna explicación de por qué parecen funcionar estas arquitecturas; atribuimos su éxito, como todo lo demás, a la benevolencia divina.

<cite>Noam Shazeer, GLU Variants Improve Transformer (2020)</cite>
</blockquote>

Con explicación o sin ella, fue uno de los pocos cambios que superaron la prueba de Narang et al., el equipo de Google del que hablé al principio.

Tres matrices en lugar de dos serían más pesos. Para que la comparación sea justa, el ancho oculto se reduce a dos tercios del de la capa con ReLU, como en el artículo y en la primera LLaMA, y aquí se redondea a un múltiplo de 8, que es lo que prefieren las GPU:

```python
class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class FeedForward(nn.Module):  # lesson 2's, for comparison
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear2(torch.relu(self.linear1(x)))


def swiglu_width(d_ff, multiple=8):
    return multiple * round(2 * d_ff / 3 / multiple)


def parameters(module):
    return sum(p.numel() for p in module.parameters())


print("ReLU, d_ff = 1024:", parameters(FeedForward(256, 1024)))
print(f"SwiGLU, d_ff = {swiglu_width(1024)}:", parameters(SwiGLU(256, swiglu_width(1024))))
```

<pre class="tfs-printed" markdown="0"><code>ReLU, d_ff = 1024: 525568
SwiGLU, d_ff = 680: 522240</code></pre>

La diferencia entre dos matrices de ancho completo y tres de dos tercios no llega al uno por ciento.

## 8. Las posiciones rotatorias
{: id="8-rotary-position-embeddings"}

En la lección 2 le decíamos al modelo dónde estaba cada token sumándole al embedding un vector de sinusoides. Desde ese momento la posición viaja dentro del vector del token por todas las capas, mezclada con el significado.

**RoPE** (rotary position embedding)<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Su, J. et al. (2021). RoFormer: Enhanced Transformer with Rotary Position Embedding.">7</a>]</sup> no suma nada a los embeddings. Actúa dentro de la atención, donde, antes del producto escalar, gira cada consulta y cada clave un ángulo que crece con la posición del token.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/05/es/rope-light.png" width="760" alt="RoPE convierte la posición en un ángulo. La consulta del token en la posición m gira m veces θ, y la clave del token en la posición n gira n veces θ, de modo que el ángulo entre las dos depende solo de n − m. En los tres dibujos hay dos posiciones de distancia y el ángulo es el mismo, 107°, estén donde estén los dos tokens en la frase" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/05/es/rope-dark.png" width="760" alt="RoPE convierte la posición en un ángulo. La consulta del token en la posición m gira m veces θ, y la clave del token en la posición n gira n veces θ, de modo que el ángulo entre las dos depende solo de n − m. En los tres dibujos hay dos posiciones de distancia y el ángulo es el mismo, 107°, estén donde estén los dos tokens en la frase" loading="lazy">

Los $$d_k$$ números de una consulta o de una clave se reparten en parejas, y la pareja $$i$$ gira, como un punto en un plano, un ángulo $$m\theta_i$$ si el token está en la posición $$m$$:

$$\begin{pmatrix} q'_{2i} \\ q'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\
\sin m\theta_i & \cos m\theta_i \end{pmatrix} \begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix}, \qquad
\theta_i = b^{-2i/d_k},\quad i = 0, \dots, \tfrac{d_k}{2} - 1.$$

Llamemos $$R(\alpha)$$ al giro de ángulo $$\alpha$$. La traspuesta de un giro es el giro contrario, $$R(\alpha)^\top =
R(-\alpha)$$, y dos giros seguidos suman sus ángulos. Para una consulta en la posición $$m$$ y una clave en la posición $$n$$ queda, entonces:

$$\big(R(m\theta)\,q\big)^\top \big(R(n\theta)\,k\big) = q^\top R(-m\theta) R(n\theta)\, k = q^\top
R\big((n - m)\theta\big)\, k.$$

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

La puntuación de atención depende de las posiciones solo a través de $$n - m$$, la distancia entre los dos tokens. Es una posición **relativa** que la atención recibe ya hecha. Con las sinusoides de 2017 solo cabía esperar que el modelo la dedujera por su cuenta.
</div>

Cada pareja gira a su velocidad. Con $$b = 10\,000$$, la primera avanza un radián por token y la última necesita decenas de miles de tokens para dar una vuelta. La vuelta completa de la pareja $$i$$ dura $$2\pi / \theta_i$$ tokens:

```python
def rope_angles(max_len, d_k, base=10_000):
    theta = base ** (-torch.arange(0, d_k, 2) / d_k)  # one speed per pair: (d_k / 2,)
    positions = torch.arange(max_len)
    return positions[:, None] * theta[None, :]  # the angle m·θ_i: (max_len, d_k / 2)


d_k = 256 // 4  # our heads
wavelengths = 2 * math.pi / rope_angles(2, d_k)[1]  # tokens per full turn, pair by pair
llama_wavelengths = 2 * math.pi / rope_angles(2, 128, base=llama["rope_theta"])[1]

fig, ax = plt.subplots(figsize=(6.4, 3))
label = "ours: d_k = 64, b = 10 000"
ax.plot(wavelengths, "o", color=COLORS["enc"], markersize=4, label=label)
label = f"Llama 3.1: d_k = 128, b = {llama['rope_theta']:,.0f}"
ax.plot(llama_wavelengths, ".", color=COLORS["att"], markersize=3, label=label)
ax.axhline(MAX_LEN, color=COLORS["dec"], linestyle=(0, (3, 3)), linewidth=1)
ax.text(40, MAX_LEN * 1.4, "our longest training sentence", fontsize=9, color=COLORS["dec"])
ax.set_yscale("log")
ax.set_xlabel("pair i")
ax.set_ylabel("tokens per full turn")
ax.set_title("Every pair rotates at its own speed")
ax.legend(fontsize=9)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/05/es/output-02.png" alt="Cada pareja gira más despacio que la anterior. En horizontal, el número de la pareja; en vertical, en escala logarítmica, los tokens que tarda en dar una vuelta. En nuestro modelo van de unos pocos a decenas de miles; Llama 3.1 tiene el doble de parejas y la última tarda millones. La línea discontinua marca nuestra frase de entrenamiento más larga" loading="lazy">

En nuestra frase más larga, las parejas rápidas dan muchas vueltas y las lentas apenas empiezan a girar. Entre todas distinguen las posiciones cercanas y también las lejanas, como las manecillas de un reloj. Llama tiene el doble de parejas y una base cincuenta veces mayor, con lo que la más lenta tarda millones de tokens en dar una vuelta. Así, en un contexto de muchos miles de tokens, dos posiciones muy separadas siguen recibiendo ángulos distintos.

En código se giran todas las parejas a la vez. De cada consulta o clave se toman por un lado los números en posición par y por otro los de posición impar, y a cada pareja se le aplica su ángulo.

```python
def apply_rope(x, angles):
    # x: (B, H, T, d_k); angles: (T, d_k / 2), one angle per position and pair
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    even, odd = x[..., 0::2], x[..., 1::2]
    rotated = torch.empty_like(x)
    rotated[..., 0::2] = even * cos - odd * sin
    rotated[..., 1::2] = even * sin + odd * cos
    return rotated
```

Hacen falta dos comprobaciones. La fórmula promete que solo importa $$n - m$$, así que, si desplazamos una consulta y una clave el mismo número de posiciones, ninguna puntuación debe cambiar. La otra viene del código original de Llama, que calcula el mismo giro de otra manera, con números complejos. Una pareja $$(a, b)$$ es el número $$a + ib$$, y al multiplicarlo por $$e^{im\theta_i}$$ gira $$m\theta_i$$. Nuestra versión tiene que coincidir también con esa.

```python
q, k = torch.randn(1, 1, 30, 64), torch.randn(1, 1, 30, 64)
angles = rope_angles(100, 64)
scores_here = apply_rope(q, angles[:30]) @ apply_rope(k, angles[:30]).transpose(-1, -2)
scores_later = apply_rope(q, angles[7:37]) @ apply_rope(k, angles[7:37]).transpose(-1, -2)
assert torch.allclose(scores_here, scores_later, atol=1e-4)

# Meta's way (llama/model.py): pairs as complex numbers, times e^(i·angle)
q_complex = torch.view_as_complex(q.reshape(1, 1, 30, 32, 2))
rotation = torch.polar(torch.ones(30, 32), angles[:30])  # e^(i·m·θ_i)
meta = torch.view_as_real(q_complex * rotation).flatten(-2)
assert torch.allclose(meta, apply_rope(q, angles[:30]), atol=1e-6)
print("shift-invariant, and equal to the complex-number version")
```

<pre class="tfs-printed" markdown="0"><code>shift-invariant, and equal to the complex-number version</code></pre>

¿Dónde se pone RoPE en un traductor? Llama solo tiene autoatención. En nuestro codificador, la autoatención compara tokens ingleses con tokens ingleses, y en el decodificador, rusos con rusos. Ahí RoPE hace lo mismo que en Llama.

La atención cruzada compara una posición rusa con otra inglesa, en dos frases distintas, y la diferencia entre las dos no significa nada en particular. Por eso la dejamos sin giros, para que aprenda qué palabra corresponde a cuál solo por el contenido. Los mapas de atención de la lección 3 mostraron que es capaz de hacerlo.

## 9. Un modelo con interruptores
{: id="9-the-model-with-every-change-behind-a-switch"}

Ahora juntamos las piezas en un modelo con tres interruptores: `norm` (`post` para 2017, `pre` para pre-norm con LayerNorm, `rms` para pre-norm con RMSNorm), `ffn` (`relu` o `swiglu`) y `pos` (`sinusoidal` o `rope`).

Los parámetros se llaman igual que en la lección 2. Así la configuración de 2017 puede cargar los pesos entrenados en la lección 3, y no hay mejor prueba de que no ha cambiado nada más.

Primero, la atención. Recibe los ángulos de RoPE para sus consultas y sus claves (en la atención cruzada, ninguno), usa la función fusionada y acepta una `cache`, que se explica en la sección 11.

```python
class Attention(nn.Module):
    def __init__(self, d_model, n_heads, fused=True):
        super().__init__()
        self.n_heads, self.d_k, self.fused = n_heads, d_model // n_heads, fused
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def split_heads(self, x):
        batch, length, _ = x.shape
        return x.view(batch, length, self.n_heads, self.d_k).transpose(1, 2)

    def keys_values(self, x, angles=None):
        k, v = self.split_heads(self.w_k(x)), self.split_heads(self.w_v(x))
        if angles is not None:
            k = apply_rope(k, angles)
        return k, v

    def forward(self, x_query, x_key_value, mask, angles=None, cache=None):
        q = self.split_heads(self.w_q(x_query))
        if angles is not None:
            q = apply_rope(q, angles)
        if cache is not None and cache.get("fixed"):  # cross-attention, once (section 11)
            k, v = cache["k"], cache["v"]
        else:
            k, v = self.keys_values(x_key_value, angles)
            if cache is not None:  # self-attention: the cached past plus the new ones
                if "k" in cache:
                    k = torch.cat([cache["k"], k], dim=2)
                    v = torch.cat([cache["v"], v], dim=2)
                cache["k"], cache["v"] = k, v
        if self.fused:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            out = attention(q, k, v, mask)
        batch, _, length, _ = out.shape
        return self.w_o(out.transpose(1, 2).reshape(batch, length, -1))
```

Después viene el bloque, que sirve para el codificador y para el decodificador; el del decodificador lleva en medio la atención cruzada. Todas las subcapas pasan por la función `residual` de la sección 5.

```python
class Block(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout, cross, setup):
        super().__init__()
        self.pre_norm = setup["norm"] != "post"
        Norm = RMSNorm if setup["norm"] == "rms" else nn.LayerNorm
        fused = setup.get("fused", True)
        self.self_attention = Attention(d_model, n_heads, fused)
        self.cross_attention = Attention(d_model, n_heads, fused) if cross else None
        if setup["ffn"] == "swiglu":
            self.feed_forward = SwiGLU(d_model, swiglu_width(d_ff))
        else:
            self.feed_forward = FeedForward(d_model, d_ff)
        self.norm1, self.norm2 = Norm(d_model), Norm(d_model)
        if cross:
            self.norm3 = Norm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask, angles, memory=None, memory_mask=None, cache=None):
        def sub(x, sublayer, norm):
            return residual(x, sublayer, norm, self.dropout, self.pre_norm)

        own = cache["self"] if cache else None
        x = sub(x, lambda h: self.self_attention(h, h, mask, angles, own), self.norm1)
        if self.cross_attention is None:  # an encoder block
            return sub(x, self.feed_forward, self.norm2)
        other = cache["cross"] if cache else None

        def cross(h):
            return self.cross_attention(h, memory, memory_mask, cache=other)

        x = sub(x, cross, self.norm2)
        return sub(x, self.feed_forward, self.norm3)
```

Y el modelo. Con RoPE no hay sinusoides que sumar, solo una tabla de ángulos, y con pre-norm cada pila de capas acaba en una normalización propia. Todo lo demás es de la lección 2.

```python
class Seq2Seq(nn.Module):
    def __init__(self, setup, vocab_size, d_model=256, n_heads=4, d_ff=1024, n_layers=3,
                 dropout=0.1, pad_id=0, max_len=256):
        super().__init__()
        self.setup, self.d_model, self.pad_id = setup, d_model, pad_id
        self.embedding = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=d_model**-0.5)
        if setup["pos"] == "sinusoidal":
            self.register_buffer("pe", positional_encoding(max_len, d_model))
        else:
            self.register_buffer("angles", rope_angles(max_len, d_model // n_heads))
        args = (d_model, n_heads, d_ff, dropout)
        self.encoder = nn.ModuleList([Block(*args, False, setup) for _ in range(n_layers)])
        self.decoder = nn.ModuleList([Block(*args, True, setup) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)
        if setup["norm"] != "post":  # pre-norm: one more norm at the end of each stack
            Norm = RMSNorm if setup["norm"] == "rms" else nn.LayerNorm
            self.encoder_norm, self.decoder_norm = Norm(d_model), Norm(d_model)

    def embed(self, ids, start=0):
        x = self.embedding(ids) * math.sqrt(self.d_model)
        if self.setup["pos"] == "sinusoidal":
            x = x + self.pe[start : start + ids.shape[1]]
        return self.dropout(x)

    def rope(self, length, start=0):
        if self.setup["pos"] != "rope":
            return None
        return self.angles[start : start + length]

    def encode(self, src):
        mask = (src != self.pad_id)[:, None, None, :]  # (B, 1, 1, S): which keys are real
        x = self.embed(src)
        for layer in self.encoder:
            x = layer(x, mask, self.rope(src.shape[1]))
        return self.encoder_norm(x) if self.setup["norm"] != "post" else x

    def decode(self, tgt, memory, src):
        length = tgt.shape[1]
        causal = torch.ones(length, length, dtype=torch.bool, device=tgt.device).tril()
        mask = causal[None, None] & (tgt != self.pad_id)[:, None, None, :]
        memory_mask = (src != self.pad_id)[:, None, None, :]
        x = self.embed(tgt)
        for layer in self.decoder:
            x = layer(x, mask, self.rope(length), memory, memory_mask)
        if self.setup["norm"] != "post":
            x = self.decoder_norm(x)
        return x @ self.embedding.weight.T

    def forward(self, src, tgt):
        return self.decode(tgt, self.encode(src), src)
```

Los cinco peldaños de la escalera:

```python
VARIANTS = {
    "2017": {"norm": "post", "ffn": "relu", "pos": "sinusoidal"},
    "+ pre-norm": {"norm": "pre", "ffn": "relu", "pos": "sinusoidal"},
    "+ RMSNorm": {"norm": "rms", "ffn": "relu", "pos": "sinusoidal"},
    "+ SwiGLU": {"norm": "rms", "ffn": "swiglu", "pos": "sinusoidal"},
    "+ RoPE": {"norm": "rms", "ffn": "swiglu", "pos": "rope"},
}


def new_model(setup, seed=SEED):
    torch.manual_seed(seed)  # the same starting weights wherever the shapes allow
    return Seq2Seq(setup, VOCAB_SIZE, pad_id=PAD).to(device)


rows = []
for name, setup in VARIANTS.items():
    rows.append({"model": name, "parameters": parameters(new_model(setup))})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">parameters</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2017</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9,625,600</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ pre-norm</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9,626,624</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ RMSNorm</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9,622,272</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ SwiGLU</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9,602,304</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ RoPE</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9,602,304</td></tr></tbody></table></div>

Pre-norm añade dos normalizaciones y RMSNorm les quita el desplazamiento. SwiGLU tiene casi los mismos parámetros que ReLU, con menos de un uno por ciento de diferencia, y RoPE no elimina nada aprendido, porque las sinusoides nunca se aprendieron. Los tamaños son casi iguales, de modo que la escalera compara diseños.

Queda la prueba más exigente. La configuración de 2017 tiene que *ser* el modelo de la lección 3. Le cargamos los pesos que entrenamos allí y comparamos las salidas en un lote de frases de validación.

```python
MODEL_REPO = "xmarva/tfs-transformer-en-ru"
with open(hf_hub_download(MODEL_REPO, "config.json")) as f:
    CONFIG = json.load(f)
lesson3 = Transformer(**CONFIG).to(device).eval()
lesson3.load_state_dict(load_file(hf_hub_download(MODEL_REPO, "model.safetensors")))

rebuilt = new_model(VARIANTS["2017"]).eval()
rebuilt.load_state_dict(lesson3.state_dict())  # every name must match, nothing left over
src_ids, tgt_in, _ = (t.to(device) for t in valid_batches[0])
with torch.no_grad():
    difference = (lesson3(src_ids, tgt_in) - rebuilt(src_ids, tgt_in)).abs().max().item()
assert difference < 1e-3
print("largest difference from lesson 3's model:", difference)
```

<pre class="tfs-printed" markdown="0"><code>largest difference from lesson 3&#x27;s model: 1.1444091796875e-05</code></pre>

La diferencia es de redondeo, porque la función fusionada suma los mismos números en otro orden. El primer peldaño de la escalera es, por tanto, el propio modelo de la lección 3, y los demás se apartan de él en lo que digan sus interruptores y en nada más.

¿Cuánto ahorra la atención fusionada al entrenar? Lo medimos en el modelo de 2017, con unas decenas de pasos de cada manera después de unos pocos para calentar la GPU.

```python
def ms_per_step(model, n_steps=30):
    optimizer = training.adam(model)
    run = dict(pad_id=PAD, device=device)
    training.train_steps(model, optimizer, train_batches, lambda step: 1e-4, 5, **run)
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    training.train_steps(model, optimizer, train_batches, lambda step: 1e-4, n_steps, **run)
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / n_steps * 1000


TIMING_STEPS = 30 if not SMOKE else 2
manual = ms_per_step(new_model({**VARIANTS["2017"], "fused": False}), TIMING_STEPS)
fused = ms_per_step(new_model(VARIANTS["2017"]), TIMING_STEPS)
print(f"lesson 2's attention: {manual:.0f} ms per step; fused: {fused:.0f} ms per step")
```

<pre class="tfs-printed" markdown="0"><code>lesson 2&#x27;s attention: 65 ms per step; fused: 62 ms per step</code></pre>

En nuestras frases, de una docena de tokens, ahorra muy poco, porque las matrices $$T \times T$$ son diminutas y el tiempo se va en otras cosas. La ventaja de FlashAttention crece con la longitud de la secuencia, y por eso la usan todos los modelos de contexto largo. Para nosotros es una pequeña ganancia que sale gratis, con los mismos resultados.

## 10. La escalera de ablación
{: id="10-the-ablation-ladder"}

### Primero, el calentamiento
{: id="first-warm-up"}

Según la sección 5, con pre-norm se entrena sin calentamiento. En la lección 3 vimos lo que le pasa al diseño de 2017 sin él: con 1500 pasos a una tasa de aprendizaje alta y constante, la pérdida se atasca. Repitamos aquel experimento con el modelo pre-norm al lado:

```python
PEAK = 3e-3  # lesson 3's experiment
EXPERIMENT_STEPS = 1_500 if not SMOKE else 10
experiments = [
    ("2017, no warm-up", VARIANTS["2017"], lambda step: PEAK),
    ("2017, warm-up over 1 000 steps", VARIANTS["2017"],
     lambda step: PEAK * min(1.0, step / 1_000)),
    ("pre-norm, no warm-up", VARIANTS["+ pre-norm"], lambda step: PEAK),
]
curves = {}
for name, setup, schedule in experiments:
    random.seed(SEED)
    model = new_model(setup)
    optimizer = training.adam(model)
    run = dict(pad_id=PAD, device=device)
    curves[name] = training.train_steps(model, optimizer, train_batches, schedule,
                                        EXPERIMENT_STEPS, **run)

fig, ax = plt.subplots(figsize=(6.4, 3.2))
colors = [COLORS["dec"], COLORS["muted"], COLORS["enc"]]
for (name, losses), color in zip(curves.items(), colors):
    smooth = pd.Series(losses).rolling(25, min_periods=1).mean()
    ax.plot(smooth, color=color, label=name)
ax.set_xlabel("step")
ax.set_ylabel("training loss (smoothed)")
ax.set_title("A high learning rate from the first step")
ax.legend(fontsize=9)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/05/es/output-03.png" alt="Sin calentamiento el modelo de 2017 se atasca y el de pre-norm aprende. Pérdida de entrenamiento suavizada a lo largo de 1500 pasos. La de 2017 sin calentamiento se queda cerca de 7, la de pre-norm baja hasta unos 4,5 y la de 2017 con calentamiento en 1000 pasos llega más abajo que las dos, a cerca de 3,3" loading="lazy">

Sin calentamiento, el modelo de 2017 se queda atascado, como en la lección 3. El de pre-norm no, y su pérdida baja desde los primeros pasos, que ya se dan con la tasa de aprendizaje completa.

Queda, eso sí, por detrás del modelo de 2017 *con* calentamiento. Con pre-norm el calentamiento deja de ser necesario, pero sigue siendo útil.

### Cinco modelos con el mismo presupuesto
{: id="five-models-one-budget"}

Ahora cada modelo se entrena durante el mismo número de pasos, con los mismos lotes, el mismo calendario y la misma semilla. El calentamiento de la lección 3 dura casi cinco épocas, prácticamente lo que duran estos entrenamientos, y por eso usamos otro más corto. La tasa de aprendizaje llega al mismo pico que en la lección 3, pero en 1000 pasos, y después baja igual, como $$1/\sqrt{t}$$.

Cinco épocas por modelo quedan lejos de las veinte de la lección 3. Es el compromiso habitual en una ablación: se entrenan muchos modelos durante poco tiempo, en lugar de uno a fondo, con la confianza de que lo que ayuda al principio seguirá ayudando después. En la sección 12 veremos si se cumple con el modelo final.

```python
ABLATION_EPOCHS = 5 if not SMOKE else 1
ABLATION_PEAK, ABLATION_WARMUP = 1e-3, 1_000


def ablation_schedule(step):
    return ABLATION_PEAK * min(step / ABLATION_WARMUP, math.sqrt(ABLATION_WARMUP / step))


def train_model(setup, epochs, schedule, seed=SEED, checkpoint=None):
    random.seed(seed)
    model = new_model(setup, seed)
    optimizer = training.adam(model)
    history, done, best = [], 0, float("inf")
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        losses = training.train_steps(model, optimizer, train_batches, schedule,
                                      len(train_batches), pad_id=PAD, first_step=done + 1,
                                      device=device)
        done += len(losses)
        loss = training.validation_loss(model, valid_batches, pad_id=PAD, device=device)
        minutes = (time.perf_counter() - start) / 60
        history.append({"epoch": epoch, "validation loss": loss, "minutes": minutes})
        if checkpoint is not None and loss < best:  # keep the best weights
            best = loss
            save_file(model.state_dict(), checkpoint)
    return model, history
```

Son seis entrenamientos, los cinco peldaños y otra vez el modelo de 2017 con otra semilla. Lo que separa a los dos de 2017 es lo que el azar por sí solo hace con los números, y un cambio que mueva menos que eso no ha demostrado nada. Esta es la celda larga de la lección.

```python
RUNS = [(name, setup, SEED) for name, setup in VARIANTS.items()]
RUNS.append(("2017, another seed", VARIANTS["2017"], SEED + 1))

ladder_models, ladder_history = {}, {}
for name, setup, seed in RUNS:
    model, history = train_model(setup, ABLATION_EPOCHS, ablation_schedule, seed)
    ladder_models[name], ladder_history[name] = model, history
    last = history[-1]
    loss, minutes = round(last["validation loss"], 3), round(last["minutes"], 1)
    print(name, "| validation loss", loss, "|", minutes, "min")
```

<pre class="tfs-printed" markdown="0"><code>2017 | validation loss 1.309 | 4.4 min
+ pre-norm | validation loss 1.352 | 4.4 min
+ RMSNorm | validation loss 1.351 | 5.1 min
+ SwiGLU | validation loss 1.296 | 5.3 min
+ RoPE | validation loss 1.269 | 5.7 min
2017, another seed | validation loss 1.337 | 4.4 min</code></pre>

```python
fig, ax = plt.subplots(figsize=(6.4, 3.4))
colors = [COLORS["muted"], COLORS["data"], COLORS["dec"], COLORS["enc"], COLORS["att"],
          COLORS["line"]]
for (name, history), color in zip(ladder_history.items(), colors):
    epochs = [record["epoch"] for record in history]
    losses = [record["validation loss"] for record in history]
    style = (0, (3, 3)) if "seed" in name else "-"
    ax.plot(epochs, losses, marker="o", markersize=3, color=color, linestyle=style,
            label=name)
ax.set_xlabel("epoch")
ax.set_ylabel("validation loss")
ax.set_title("Six models, one budget")
ax.legend(fontsize=8)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/05/es/output-04.png" alt="Seis curvas que caen casi juntas. Pérdida de validación en cada una de las cinco épocas. Al final queda por debajo de todas «+ RoPE», el modelo con los cuatro cambios, y por encima, «+ pre-norm» y «+ RMSNorm»" loading="lazy">

Las seis curvas caen a la par, y las diferencias al final son pequeñas. Mire también los minutos en la salida del programa. Cada uno de los tres últimos cambios, RMSNorm, SwiGLU y RoPE, alargó un poco el entrenamiento.

Nuestros RMSNorm y RoPE constan de varias operaciones pequeñas, y cada una es un viaje aparte por la memoria de la GPU, justo lo que evita la atención fusionada. En producción estas operaciones también se fusionan.

La pérdida de validación no dice cómo son las traducciones. Con cada modelo traduciremos una muestra de 5000 pares de prueba, con decodificación voraz, como en la comparación de la lección 4, y puntuaremos el resultado con las mismas métricas: BLEU y chrF de sacreBLEU, con el que allí contrastamos los nuestros, y COMET de `tfs.comet`, que es el código que escribimos en aquella lección. Antes comprobamos el paquete con las mismas puntuaciones oficiales:

```python
comet = Comet(device)
# (source, translation, reference, score from unbabel-comet 2.2.7), as in lesson 4
PACKAGE_SCORES = [
    ("The researcher said she was exhausted.", "Исследователь сказал, что она устала.",
     "Исследовательница сказала, что вымоталась.", 0.873125),
    ("Tom forgot to lock the door.", "Tom forgot to lock the door.",
     "Том забыл запереть дверь.", 0.614086),
]
for source, translation, reference, theirs in PACKAGE_SCORES:
    ours = comet.score([source], [translation], [reference])[0]
    assert abs(ours - theirs) < 1e-4
print("tfs.comet gives the package's scores")
```

<pre class="tfs-printed" markdown="0"><code>tfs.comet gives the package&#x27;s scores</code></pre>

```python
sample = test.sample(min(5_000, len(test)), random_state=SEED).reset_index(drop=True)
rows = []
for name, model in ladder_models.items():
    hypotheses = decoding.greedy(model, tokenizer, list(sample.en))
    sample[name] = hypotheses
    sample[f"COMET {name}"] = comet.score(sample.en, hypotheses, sample.ru)
    rows.append(
        {
            "model": name,
            "validation loss": ladder_history[name][-1]["validation loss"],
            "BLEU": sacrebleu.corpus_bleu(hypotheses, [list(sample.ru)]).score,
            "chrF": sacrebleu.corpus_chrf(hypotheses, [list(sample.ru)]).score,
            "COMET": sample[f"COMET {name}"].mean(),
        }
    )
ladder_scores = pd.DataFrame(rows)
table(ladder_scores, digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">validation loss</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2017</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.309</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34.831</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">53.130</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.820</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ pre-norm</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.352</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34.206</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.647</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.813</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ RMSNorm</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.351</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">33.921</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.530</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.813</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ SwiGLU</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.296</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35.136</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">53.796</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.823</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ RoPE</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.269</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35.718</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">54.302</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.826</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2017, another seed</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.337</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34.232</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">53.185</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.827</td></tr></tbody></table></div>

Lea primero la última fila, el diseño de 2017 entrenado otra vez con otra semilla. No ha cambiado nada más que el azar, y los dos entrenamientos se separan en COMET más o menos lo mismo que dos peldaños vecinos. Ni siquiera coinciden en la dirección, porque el segundo tiene peor pérdida y mejor COMET.

Téngalo presente al leer el resto de la tabla. Pre-norm subió la pérdida y bajó COMET, justo lo que advertían Wang et al. de los modelos poco profundos. RMSNorm dejó las dos cosas donde estaban, y no prometía más. SwiGLU y RoPE bajaron la pérdida y subieron COMET.

¿Cuáles de estas diferencias son reales? Recurrimos al bootstrap pareado de la lección 4, y a COMET, que allí resultó la métrica menos ruidosa frase a frase. Cada modelo se compara con el de 2017 en los mismos mil conjuntos de prueba remuestreados.

```python
def bootstrap_against(name, baseline="2017", draws=1_000):
    rng = np.random.default_rng(SEED)
    a = sample[f"COMET {name}"].to_numpy()
    b = sample[f"COMET {baseline}"].to_numpy()
    differences = []
    for _ in range(draws):
        rows_drawn = rng.integers(0, len(sample), size=len(sample))  # with replacement
        differences.append(a[rows_drawn].mean() - b[rows_drawn].mean())
    return np.array(differences)


rows = []
for name in ladder_models:
    if name == "2017":
        continue
    differences = bootstrap_against(name)
    low, high = np.percentile(differences, [2.5, 97.5])
    rows.append({"model − 2017": name, "COMET difference": differences.mean(),
                 "95% of draws from": low, "to": high,
                 "better in": f"{(differences > 0).mean():.0%}"})
table(pd.DataFrame(rows), digits=4)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model − 2017</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET difference</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">95% of draws from</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">to</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">better in</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ pre-norm</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.0070</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.0102</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.0036</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ RMSNorm</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.0071</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.0103</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.0039</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ SwiGLU</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0035</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.0001</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0071</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">97%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ RoPE</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0065</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0031</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0098</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2017, another seed</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0069</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0037</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0104</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100%</td></tr></tbody></table></div>

El bootstrap está seguro de casi todas las filas, incluida la que no puede significar nada. Según él, el segundo entrenamiento del diseño de 2017 es mejor que el primero en todas las muestras, y por un margen parecido al del peldaño de RoPE.

El bootstrap no se equivoca. Remuestrea las frases de prueba y deja fijos los modelos ya entrenados, y por eso contesta a una pregunta más modesta: ¿cambiarían de puesto estos mismos modelos con otro conjunto de prueba?

Si otro entrenamiento llegaría al mismo resultado es ya otra cuestión, y basta cambiar la semilla para que cambie la respuesta, porque los pesos iniciales son otros y los lotes llegan en otro orden.

Eso solo se puede medir entrenando de nuevo. Para el curso entrené tres modelos más del diseño de 2017 y cuatro del último peldaño, cada uno con otra semilla y con el código de esta lección (`seed_runs.py`, al lado del notebook), y publiqué las puntuaciones. Con los entrenamientos de este notebook son cinco de cada diseño:

```python
SEED_RUNS = "xmarva/tfs-seed-runs-en-ru"
path = hf_hub_download(SEED_RUNS, "data/runs.parquet", repo_type="dataset")
seed_runs = pd.read_parquet(path)
columns = ["setup", "seed", "validation loss", "COMET"]

ours = ladder_scores.set_index("model")
here = []  # this notebook's own runs: (setup, seed, name in the ladder)
here.append(("2017", SEED, "2017"))
here.append(("2017", SEED + 1, "2017, another seed"))
here.append(("+ RoPE", SEED, "+ RoPE"))
rows = []
for setup, seed, name in here:
    rows.append({"setup": setup, "seed": seed, "COMET": ours.loc[name, "COMET"],
                 "validation loss": ours.loc[name, "validation loss"]})
other_seeds = seed_runs[seed_runs.epochs == 5][columns]
short_runs = pd.concat([pd.DataFrame(rows), other_seeds], ignore_index=True)

designs = [("2017", COLORS["muted"]), ("+ RoPE", COLORS["att"])]
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9))
for ax, metric in zip(axes, ["COMET", "validation loss"]):
    for k, (setup, color) in enumerate(designs):
        values = short_runs[short_runs.setup == setup][metric].to_numpy()
        offsets = np.linspace(-0.12, 0.12, len(values))  # close values stay visible
        ax.scatter(k + offsets, values, color=color, s=30, zorder=3)
    ax.set_xticks([0, 1], ["2017", "all four changes"])
    ax.set_xlim(-0.6, 1.6)
axes[0].set_title("COMET, five runs of each design")
axes[1].set_title("validation loss")
plt.show()

def design(setup):
    return "2017" if setup == "2017" else "all four changes"


rows = []
for setup, runs in short_runs.groupby("setup", sort=False):
    losses = runs["validation loss"]
    rows.append({"design": design(setup), "runs": len(runs),
                 "COMET from": runs.COMET.min(), "to": runs.COMET.max(),
                 "validation loss from": losses.min(), "to ": losses.max()})
table(pd.DataFrame(rows), digits=4)
```

<img class="tfs-output" src="/assets/posts/tfs/05/es/output-05.png" alt="En COMET los dos diseños se solapan; en la pérdida de validación, no. Cinco entrenamientos de cada uno, con semillas distintas; en gris el diseño de 2017, en violeta el que lleva los cuatro cambios" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">design</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">runs</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET from</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">to</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">validation loss from</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">to </th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2017</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8198</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8297</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.3085</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.3374</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all four changes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8263</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8322</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.2605</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.2888</td></tr></tbody></table></div>

<p class="takeaway" markdown="1">Cinco entrenamientos del mismo diseño se separan cerca de una centésima de COMET, lo mismo que mide el mayor salto de la escalera.</p>

Con un solo entrenamiento por cambio no se puede ordenar pre-norm, RMSNorm, SwiGLU y RoPE por su COMET en cinco mil frases, por muy seguro que esté el bootstrap.

La pérdida de validación es más estable, y todos los entrenamientos del último peldaño quedan por debajo de todos los del diseño de 2017. En esta medida, por tanto, la conclusión general de la escalera se sostiene: con los cuatro cambios juntos se llega a una pérdida menor en cinco épocas.

Los peldaños por separado son menos seguros. En la pérdida, el efecto de pre-norm y el de SwiGLU superan la dispersión entre semillas; el de RoPE es más o menos igual a ella, y el de RMSNorm es nulo.

Con un solo entrenamiento por cambio y una tabla muy segura de sí misma es fácil engañarse. El remedio solo cuesta horas de GPU.

¿Por qué quedarnos con pre-norm, entonces? Porque esta escalera mide la calidad a las cinco épocas, y lo que da pre-norm es estabilidad, un modelo que se entrena sin calentamiento y aguanta tasas de aprendizaje más altas. Eso importa más cuanto más profundo es el modelo. Cuánto vale para nosotros lo mide la lección 6, donde se ajusta la tasa de aprendizaje.

## 11. Una caché KV
{: id="11-a-kv-cache"}

Falta un cambio que hacen todos los modelos de verdad, y este tiene que ver con usar el modelo una vez entrenado. Al decodificar se escribe un token cada vez, y el decodificador de la lección 3 recalcula en cada paso todo lo que lleva escrito. En el paso $$t$$ vuelve a proyectar los $$t$$ tokens a claves y valores, aunque solo el último es nuevo.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/05/es/kv-cache-light.png" width="760" alt="Con la caché, en el quinto paso se calcula un token en lugar de cinco. Sin ella el decodificador recalcula en cada paso las claves y los valores de todas las posiciones; con ella, los de las cuatro primeras se conservan de los pasos anteriores y solo se calculan los del token nuevo" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/05/es/kv-cache-dark.png" width="760" alt="Con la caché, en el quinto paso se calcula un token en lugar de cinco. Sin ella el decodificador recalcula en cada paso las claves y los valores de todas las posiciones; con ella, los de las cuatro primeras se conservan de los pasos anteriores y solo se calculan los del token nuevo" loading="lazy">

La **caché KV** guarda las claves y los valores que cada capa calculó en los pasos anteriores, de modo que en cada paso el decodificador solo recibe el último token. La máscara causal ya no hace falta, porque la única consulta nueva puede mirar todas las claves de la caché, que son de posiciones anteriores.

Las claves y los valores de la atención cruzada vienen de la salida del codificador, que no cambia mientras se traduce una frase, y basta con calcularlos una vez por frase.

RoPE lo pone fácil. Una clave gira una sola vez, según su propia posición, al entrar en la caché, y no se vuelve a tocar. Con las sinusoides ocurre lo mismo, porque la posición ya entró con el embedding.

La caché cuesta memoria, y ahí entra la atención de consultas agrupadas de la sección 1. Por cada token escrito, cada capa guarda una clave y un valor en cada cabeza de clave y valor. Estas son las cuentas con la configuración de Llama:

```python
def cache_bytes_per_token(layers, kv_heads, head_dim, bytes_per_number=2):
    return 2 * layers * kv_heads * head_dim * bytes_per_number  # a key and a value


head_dim = llama["hidden_size"] // llama["num_attention_heads"]
layers = llama["num_hidden_layers"]
with_gqa = cache_bytes_per_token(layers, llama["num_key_value_heads"], head_dim)
without_gqa = cache_bytes_per_token(layers, llama["num_attention_heads"], head_dim)
print(f"Llama 3.1 8B in bfloat16: {with_gqa / 1024:.0f} KiB per token")
print(f"with a key/value head per query head: {without_gqa / 1024:.0f} KiB per token")
print(f"a full context of 128K tokens: {with_gqa * 128 * 1024 / 2**30:.0f} GiB")
```

<pre class="tfs-printed" markdown="0"><code>Llama 3.1 8B in bfloat16: 128 KiB per token
with a key/value head per query head: 512 KiB per token
a full context of 128K tokens: 16 GiB</code></pre>

<p class="takeaway" markdown="1">Un contexto completo de 128K tokens ocupa 16 GiB de caché, y eso para una única conversación larga y sin contar los pesos. Por eso la atención de consultas agrupadas se extendió tan deprisa.</p>

Nuestro modelo, con cuatro cabezas y frases de una docena de tokens, guarda unos pocos kilobytes por token.

`Attention` ya sabe usar un diccionario `cache` (sección 9). La función que da un paso le entrega uno a cada capa del decodificador, y sobre ella montamos la decodificación voraz:

```python
def decode_step(model, token, memory, src, caches, position):
    memory_mask = (src != model.pad_id)[:, None, None, :]
    x = model.embed(token, start=position)  # (B, 1, d_model): only the newest token
    angles = model.rope(1, start=position)
    for layer, cache in zip(model.decoder, caches):
        x = layer(x, None, angles, memory, memory_mask, cache)  # no mask: all keys are past
    if model.setup["norm"] != "post":
        x = model.decoder_norm(x)
    return (x @ model.embedding.weight.T)[:, -1]


@torch.no_grad()
def greedy_cached(model, sentences, max_tokens=60, batch_size=256):
    model.eval()
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
    translations = [None] * len(sentences)
    for start in range(0, len(order), batch_size):
        rows_here = order[start : start + batch_size]
        ids = [tokenizer.encode(sentences[i]).ids for i in rows_here]
        src = training.pad_batch(ids, PAD).to(device)
        memory = model.encode(src)
        caches = []
        for layer in model.decoder:  # cross-attention: keys and values once per sentence
            k, v = layer.cross_attention.keys_values(memory)
            caches.append({"self": {}, "cross": {"fixed": True, "k": k, "v": v}})
        token = torch.full((len(rows_here), 1), BOS, device=device)
        written = []
        done = torch.zeros(len(rows_here), dtype=torch.bool, device=device)
        for position in range(max_tokens):
            scores = decode_step(model, token, memory, src, caches, position)
            next_ids = scores.argmax(dim=-1)
            next_ids[done] = PAD  # a finished sentence only collects padding
            written.append(next_ids)
            done |= next_ids == EOS
            if done.all():
                break
            token = next_ids[:, None]
        written = torch.stack(written, dim=1).tolist()
        for row, i in zip(written, rows_here):
            ids = []
            for token_id in row:
                if token_id in (EOS, PAD):
                    break
                ids.append(token_id)
            translations[i] = tokenizer.decode(ids)
    return translations
```

La caché no debe cambiar ni una sola traducción. Lo comprobamos con la muestra de la sección 10 y el modelo «+ RoPE», y de paso cronometramos las dos maneras:

```python
model = ladder_models["+ RoPE"]
sentences = list(dict.fromkeys(sample.en))

start = time.perf_counter()
plain = decoding.greedy(model, tokenizer, sentences)
plain_seconds = time.perf_counter() - start
start = time.perf_counter()
cached = greedy_cached(model, sentences)
cached_seconds = time.perf_counter() - start

same = sum(a == b for a, b in zip(plain, cached))
print(f"same translation: {same} of {len(sentences)}")
print(f"without a cache: {plain_seconds:.1f} s, with: {cached_seconds:.1f} s")
```

<pre class="tfs-printed" markdown="0"><code>same translation: 4796 of 4796
without a cache: 9.7 s, with: 2.9 s</code></pre>

Las traducciones son las mismas y salen varias veces más deprisa. Cuanto más larga es la frase, mayor es la ventaja. Sin caché, el paso $$t$$ recalcula $$t$$ posiciones, así que una frase de $$T$$ tokens cuesta unas $$T^2/2$$ posiciones; con caché cuesta $$T$$.

## 12. El modelo final
{: id="12-the-final-model"}

Con cinco semillas, los cuatro cambios juntos llegan en cinco épocas a una pérdida menor que la del diseño de 2017. ¿Se mantiene la ventaja en un entrenamiento completo? Entrenemos el último peldaño, con los cuatro cambios, tal como entrenamos el modelo de la lección 3.

La receta es la de la lección 3 al pie de la letra: veinte épocas, el calendario de 2017 con sus 4000 pasos de calentamiento y los pesos de la época con menor pérdida de validación. Lo único que cambiamos a propósito es la arquitectura; los pesos iniciales también son otros, como entre dos entrenamientos cualesquiera.

```python
FINAL = VARIANTS["+ RoPE"]
FINAL_EPOCHS = 20 if not SMOKE else 1
CHECKPOINT = WORK_DIR / "llama-style.safetensors"

final, final_history = train_model(FINAL, FINAL_EPOCHS, training.paper_schedule,
                                   checkpoint=str(CHECKPOINT))
final.load_state_dict(load_file(CHECKPOINT, device=device))
final.eval()
best = min(record["validation loss"] for record in final_history)
lesson3_loss = training.validation_loss(lesson3, valid_batches, pad_id=PAD, device=device)
print("best validation loss:", round(best, 3))
print("lesson 3's model:", round(lesson3_loss, 3))
```

<pre class="tfs-printed" markdown="0"><code>best validation loss: 1.028
lesson 3&#x27;s model: 1.063</code></pre>

La pérdida es menor que la del modelo de la lección 3, con los mismos datos, el mismo presupuesto y la misma receta.

Ahora evaluamos los dos modelos en todo el conjunto de prueba, con la búsqueda en haz de la lección 3 (un haz de cuatro), las tres métricas y el bootstrap pareado de las diferencias:

```python
sentences = list(dict.fromkeys(test.en))
outputs = {
    "lesson 3": dict(zip(sentences, decoding.beam_search(lesson3, tokenizer, sentences))),
    "this lesson": dict(zip(sentences, decoding.beam_search(final, tokenizer, sentences))),
}
rows = []
for name, translations in outputs.items():
    test[name] = test.en.map(translations)
    test[f"COMET {name}"] = comet.score(test.en, test[name], test.ru)
    rows.append(
        {
            "model": name,
            "BLEU": sacrebleu.corpus_bleu(list(test[name]), [list(test.ru)]).score,
            "chrF": sacrebleu.corpus_chrf(list(test[name]), [list(test.ru)]).score,
            "COMET": test[f"COMET {name}"].mean(),
        }
    )
table(pd.DataFrame(rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40.840</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">59.267</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.875</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">this lesson</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41.540</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">59.896</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.883</td></tr></tbody></table></div>

```python
rng = np.random.default_rng(SEED)
a = test["COMET this lesson"].to_numpy()
b = test["COMET lesson 3"].to_numpy()
differences = []
for _ in range(1_000):
    rows_drawn = rng.integers(0, len(test), size=len(test))
    differences.append(a[rows_drawn].mean() - b[rows_drawn].mean())
low, high = np.percentile(differences, [2.5, 97.5])
print(f"COMET, this lesson − lesson 3: {np.mean(differences):+.4f}")
print(f"95% of the draws between {low:+.4f} and {high:+.4f}")
```

<pre class="tfs-printed" markdown="0"><code>COMET, this lesson − lesson 3: +0.0073
95% of the draws between +0.0063 and +0.0083</code></pre>

El modelo nuevo gana en todas las métricas y en todas las muestras del bootstrap. Pero en la sección 10 vimos lo que el bootstrap no ve. El modelo de la lección 3 es un solo entrenamiento del diseño de 2017, y otro habría salido distinto. Los resultados con otras semillas incluyen dos entrenamientos más por diseño, también de veinte épocas, hechos con el código de esta lección y puntuados de la misma manera:

```python
rows = [{"model": "lesson 3", "design": "2017", "validation loss": lesson3_loss,
         "COMET": test["COMET lesson 3"].mean()},
        {"model": "this lesson", "design": "all four changes", "validation loss": best,
         "COMET": test["COMET this lesson"].mean()}]
for _, run in seed_runs[seed_runs.epochs == 20].iterrows():
    rows.append({"model": f"seed {run.seed}", "design": design(run.setup),
                 "validation loss": run["validation loss"], "COMET": run.COMET})
table(pd.DataFrame(rows).sort_values(["design", "COMET"]), digits=4)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">design</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">validation loss</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2017</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.0634</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8753</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">seed 44</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2017</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.0421</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8784</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">seed 43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2017</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.0378</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8793</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">seed 43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all four changes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.0333</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8818</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">this lesson</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all four changes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.0283</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8827</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">seed 44</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all four changes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.0271</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8827</td></tr></tbody></table></div>

```python
path = hf_hub_download(SEED_RUNS, "data/test.parquet", repo_type="dataset")
per_sentence = pd.read_parquet(path)
per_sentence = per_sentence.loc[test.index]  # the same pairs, in the order of our test set
assert (per_sentence.en.to_numpy() == test.en.to_numpy()).all()
a = test["COMET this lesson"].to_numpy()
for name in ["2017 s43, 20 epochs", "2017 s44, 20 epochs"]:
    b = per_sentence[f"COMET {name}"].to_numpy()
    rng = np.random.default_rng(SEED)
    differences = []
    for _ in range(1_000):
        rows_drawn = rng.integers(0, len(test), size=len(test))
        differences.append(a[rows_drawn].mean() - b[rows_drawn].mean())
    low, high = np.percentile(differences, [2.5, 97.5])
    seed = name.removesuffix(", 20 epochs")
    print(f"this lesson − {seed}: {np.mean(differences):+.4f}, "
          f"95% of the draws between {low:+.4f} and {high:+.4f}")
```

<pre class="tfs-printed" markdown="0"><code>this lesson − 2017 s43: +0.0034, 95% of the draws between +0.0024 and +0.0044
this lesson − 2017 s44: +0.0042, 95% of the draws between +0.0033 and +0.0052</code></pre>

A las veinte épocas las semillas coinciden mucho más que a las cinco. Los tres entrenamientos del diseño nuevo caben en una milésima de COMET. El modelo de la lección 3 es el más flojo de los tres de 2017, así que parte de la ventaja de arriba se debía a su mala suerte.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

Frente a los modelos de 2017 entrenados con el código de esta lección la ganancia es menor, pero se mantiene. Todos los entrenamientos del diseño nuevo quedan por encima de todos los del antiguo. Esto es, sin adornos, lo que da una arquitectura cuando los datos no cambian: unas milésimas de COMET, una fracción de lo que nos separa de opus-mt-en-ru.
</div>

En la lección 4 descubrimos que el modelo de la lección 3 se derrumba en las frases largas. ¿Aguanta más el nuevo?

```python
encoded = tokenizer.encode_batch(list(test.en))
test["English tokens"] = [len(encoding.ids) for encoding in encoded]
edges = [0, 5, 8, 11, 15, 20, 30, 1000]
test["length"] = pd.cut(test["English tokens"], edges)
columns = ["COMET lesson 3", "COMET this lesson"]
by_length = test.groupby("length", observed=True)[columns].mean()

labels = []
for interval in by_length.index:
    if interval.right == edges[-1]:
        labels.append(f"over {interval.left}")
    else:
        labels.append(f"{interval.left + 1}–{interval.right}")
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for column, color in zip(columns, [COLORS["muted"], COLORS["att"]]):
    name = column.removeprefix("COMET ")
    ax.plot(labels, by_length[column], marker="o", color=color, label=name)
ax.set_xlabel("length of the English sentence, tokens")
ax.set_ylabel("COMET, mean")
ax.set_title("Long sentences")
ax.legend()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/05/es/output-06.png" alt="Cuanto más larga es la frase, más se nota la ventaja del modelo nuevo. En horizontal, la longitud de la frase inglesa en tokens; en vertical, la media de COMET. En las más cortas los dos pasan de 0,9; en las de más de 30 tokens el nuevo se queda en unos 0,45 y el de la lección 3, en 0,41" loading="lazy">

La ganancia no se reparte por igual. En las frases cortas los dos modelos empatan. Cuanto más larga es la frase, más se adelanta el nuevo, y las largas son justo donde se derrumbaba el de la lección 3. El nuevo también falla pasados los treinta tokens, solo que más tarde y en menor medida.

Estas son las traducciones de los dos modelos para las frases de la lección 3, unas al lado de otras:

```python
PROBES = [
    "The researcher said she was exhausted.",
    "The teacher said she was tired.",
    "Tom forgot to lock the door.",
    "We're up to our ears in debt.",
    "Australia is now considering removing humpback whales from the endangered "
    "species list because of their growing numbers.",
]
rows = []
for sentence in PROBES:
    rows.append({"English": sentence,
                 "lesson 3": decoding.beam_search(lesson3, tokenizer, [sentence])[0],
                 "this lesson": decoding.beam_search(final, tokenizer, [sentence])[0]})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">lesson 3</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">this lesson</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The researcher said she was exhausted.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователи сказали, что она измотанная.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователь сказал, что она истощена.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The teacher said she was tired.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Учитель сказал, что она устала.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Учитель сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom forgot to lock the door.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том забыл запереть дверь.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том забыл запереть дверь.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">We&#x27;re up to our ears in debt.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы по уши в долгах.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы по уши в долгах.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Australia is now considering removing humpback whales from the endangered species list because of their growing numbers.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Австралия сейчас рассматривает колосс-похимирные шапки с корпуса из-за того, что у неё реализа того, чтобы выбрасывать чисровые чисровые чистые числы из-за того, чтобы вычивать чи</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Теперь Австралия рассматривает путех чисных чисел из-за их растительных чисел.</td></tr></tbody></table></div>

En las frases cortas los dos modelos escriben casi lo mismo. En la de la investigadora hay un error menos, porque ahora habla un solo investigador y antes eran varios. El sustantivo y el verbo siguen en masculino, la misma concordancia que buscábamos en los mapas de atención de la lección 2.

La frase larga de las ballenas sigue siendo un disparate, aunque más breve. Las primeras palabras están bien, y luego el modelo pierde el hilo.

## 13. Guardar y publicar
{: id="13-save-and-publish"}

El modelo va al Hub, junto al de la lección 3, y su código, al paquete del curso, con el nombre de `tfs.modern`, para las lecciones en que lo serviremos y lo desplegaremos. La clase del paquete tiene que dar exactamente las mismas salidas que esta lección:

```python
from tfs.modern import Seq2Seq as PackageSeq2Seq

packaged = PackageSeq2Seq(FINAL, VOCAB_SIZE, pad_id=PAD).to(device).eval()
packaged.load_state_dict(final.state_dict())
with torch.no_grad():
    difference = (packaged(src_ids, tgt_in) - final(src_ids, tgt_in)).abs().max().item()
assert difference == 0
print("tfs.modern.Seq2Seq gives the same outputs")
```

<pre class="tfs-printed" markdown="0"><code>tfs.modern.Seq2Seq gives the same outputs</code></pre>

```python
MODEL_DIR = WORK_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)
save_file(final.state_dict(), MODEL_DIR / "model.safetensors")
FINAL_CONFIG = {"setup": FINAL, "vocab_size": VOCAB_SIZE, "d_model": 256, "n_heads": 4,
                "d_ff": 1024, "n_layers": 3, "dropout": 0.1, "pad_id": PAD}
(MODEL_DIR / "config.json").write_text(json.dumps(FINAL_CONFIG, indent=2))
print("saved:", sorted(path.name for path in MODEL_DIR.iterdir()))
```

<pre class="tfs-printed" markdown="0"><code>saved: [&#x27;config.json&#x27;, &#x27;model.safetensors&#x27;]</code></pre>

````python
MODEL_CARD = f"""---
license: cc-by-2.0
language: [en, ru]
tags: [translation, transformer, rope, swiglu, rmsnorm]
datasets: [xmarva/tfs-tatoeba-en-ru]
---
# A small English→Russian Transformer with Llama's changes

Built in lesson 5 of the course "Transformers: from scratch to production":
https://github.com/mlsamurai/transformers-from-scratch

- lesson 3's encoder-decoder (3 + 3 layers, d_model 256, 4 heads) and its recipe
- pre-norm with RMSNorm, SwiGLU feed-forward layers, rotary position embeddings
- best validation cross-entropy: {best:.3f}

```python
# pip install git+https://github.com/mlsamurai/transformers-from-scratch
import json

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from tfs.modern import Seq2Seq

repo = "xmarva/tfs-transformer-en-ru-llama"
with open(hf_hub_download(repo, "config.json")) as f:
    config = json.load(f)
model = Seq2Seq(**config)
model.load_state_dict(load_file(hf_hub_download(repo, "model.safetensors")))
```
"""

HUB_USER = os.environ.get("TFS_HUB_USER")
hf_token = env.secret("HF_TOKEN")
if HUB_USER and hf_token and not SMOKE:
    api = HfApi(token=hf_token)
    model_repo = f"{HUB_USER}/tfs-transformer-en-ru-llama"
    api.create_repo(model_repo, exist_ok=True)
    api.upload_folder(folder_path=str(MODEL_DIR), repo_id=model_repo)
    api.upload_file(path_or_fileobj=MODEL_CARD.encode(), path_in_repo="README.md",
                    repo_id=model_repo)
    print("published", model_repo)
else:
    print("not publishing; later lessons download the course's copy:")
    print("xmarva/tfs-transformer-en-ru-llama")
````

<pre class="tfs-printed" markdown="0"><code>not publishing; later lessons download the course&#x27;s copy:
xmarva/tfs-transformer-en-ru-llama</code></pre>

## Fuentes
{: id="references"}

1. {:#ref-1} Llama Team, AI @ Meta (2024). [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783). <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Narang, S. et al. (2021). [Do Transformer Modifications Transfer Across Implementations and Applications?](https://arxiv.org/abs/2102.11972). EMNLP. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Ainslie, J. et al. (2023). [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245). EMNLP. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Dao, T. et al. (2022). [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135). NeurIPS. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Zhang, B., Sennrich, R. (2019). [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467). NeurIPS. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Shazeer, N. (2020). [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202). <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Su, J. et al. (2021). [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864). <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Vaswani, A. et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS.
9. {:#ref-9} Touvron, H. et al. (2023). [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971). *Normalización previa [GPT3], SwiGLU [PaLM], posiciones rotatorias [GPTNeo].*
10. {:#ref-10} Xiong, R. et al. (2020). [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745). ICML.
11. {:#ref-11} Wang, Q. et al. (2019). [Learning Deep Transformer Models for Machine Translation](https://aclanthology.org/P19-1176/). ACL.
12. {:#ref-12} Radford, A. et al. (2019). [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). OpenAI. *GPT-2 y pre-norm.*
13. {:#ref-13} Kwon, W. et al. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180). SOSP. *El tamaño de una caché KV.*
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformers-from-scratch-04-evaluation/">← Lección 4. Cómo medir la calidad de una traducción automática</a> <a href="/blog/2026/transformers-from-scratch-06-sweeps/">Lección 6. Una hora de GPU gratis para ajustar hiperparámetros →</a></p>

{% endraw %}
