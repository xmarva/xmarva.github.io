---
layout: post
lang: es
permalink: /es/blog/2026/transformer-architectures-09-long/
title: "Por qué un LLM se pierde en un texto largo y cómo ayuda YaRN"
date: 2026-09-30 18:00:00
last_updated: 2026-11-10
description: "Un modelo falla en cuanto el texto supera la longitud con la que se entrenó. RoPE, YaRN y FlashAttention desde cero, y una frase oculta en 64 mil tokens."
tags: [transformer-architectures, long-context, rope, yarn, flashattention, position-interpolation, qwen3, llm]
categories: machine-learning
thumbnail: /assets/posts/arch/09/es/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/09/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Arquitecturas Transformer, de BERT a la difusión</strong> · lección 9 de 15 · <a href="/teaching/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-09-long-context">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a09_long.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">código en GitHub</a></p>

En la ficha de un modelo, el único número que ha crecido más deprisa que el de parámetros es la ventana de contexto. GPT-3 leía 2048 tokens y Llama 2 llegaba a 4096; Llama 3.1 lee 131 072, y Gemini 1.5 y GPT-4.1 anuncian un millón.

Casi ninguno de esos modelos se preentrenó con ventanas tan largas. Se entrenaron con textos cortos, la ventana se estiró después, y el truco que abarató ese estiramiento salió de un foro de Reddit.

En junio de 2023 un aficionado que firma como kaiokendev dividió entre cuatro el número de cada posición y, con un poco de ajuste fino, consiguió que LLaMA leyera 8192 tokens. A los pocos días Meta publicó la misma idea con el nombre de *interpolación de posiciones* (position interpolation), y un usuario llamado bloc97 compartió una variante que ni siquiera necesitaba ajuste.

Dos meses más tarde algunos de ellos publicaron *YaRN*, el método que hoy activan Qwen3, DeepSeek-V3 y gpt-oss para leer más allá de la longitud con la que se entrenaron.

Estirar las posiciones resuelve la mitad del problema. La otra mitad es que la atención compara cada token con todos los demás. En un prompt de 64 mil tokens hay cuatro mil millones de pares por cabeza de atención, y para guardar todas sus puntuaciones haría falta más memoria de la que tiene una GPU.

*FlashAttention* nunca las guarda. Divide la matriz en teselas (tiles), las calcula de una en una y aun así obtiene el resultado exacto, gracias a un truco de cinco líneas que calcula un softmax en una sola pasada.

En esta lección desmontamos las dos mitades. Veremos cómo TinyLlama, un modelo entrenado con 2048 tokens, cae por un precipicio en el token 2049, y averiguaremos cuáles de sus dimensiones rotatorias tienen la culpa.

Escribiremos los remedios habituales, de unas pocas líneas cada uno, los compararemos con las versiones de Hugging Face y los pondremos a competir en la lectura de libros. Después construiremos el núcleo de FlashAttention a partir de un softmax de cinco números, mediremos su rendimiento en una T4 y, al final, pediremos a Qwen3 que encuentre una frase escondida, la «aguja», en 64 mil tokens de un libro.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/09/es/hero-light.png" width="760" alt="Once de los 32 pares rotatorios de TinyLlama no llegan a dar una vuelta en todo el entrenamiento. Cada par se dibuja como un reloj, del más rápido al más lento, y el arco muestra cuánto giró en las 2048 posiciones con las que se entrenó el modelo. Los rápidos, al principio de la fila de arriba, dieron cientos de vueltas; los lentos, al final de la de abajo, se quedaron en una fracción, y más allá de la posición 2048 apuntan en direcciones que el modelo no ha visto. El color indica qué hace YaRN con cada par cuando el contexto se estira ocho veces: no toca los rápidos, frena a medias los intermedios y hace girar los más lentos ocho veces más despacio" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/09/es/hero-dark.png" width="760" alt="Once de los 32 pares rotatorios de TinyLlama no llegan a dar una vuelta en todo el entrenamiento. Cada par se dibuja como un reloj, del más rápido al más lento, y el arco muestra cuánto giró en las 2048 posiciones con las que se entrenó el modelo. Los rápidos, al principio de la fila de arriba, dieron cientos de vueltas; los lentos, al final de la de abajo, se quedaron en una fracción, y más allá de la posición 2048 apuntan en direcciones que el modelo no ha visto. El color indica qué hace YaRN con cada par cuando el contexto se estira ocho veces: no toca los rápidos, frena a medias los intermedios y hace girar los más lentos ocho veces más despacio" loading="lazy">

**Qué vamos a hacer**

1. Leer en las configuraciones de once modelos hasta dónde llega cada uno y cómo lo consiguió.
2. Escribir un solo decodificador, pequeño, que sirva para TinyLlama y para Qwen3, y comprobar que coincide con Hugging Face.
3. Ver cómo se dispara la pérdida de TinyLlama en cuanto el texto supera la longitud del entrenamiento y encontrar las dimensiones rotatorias culpables.
4. Escribir la interpolación de posiciones, el escalado NTK, el NTK dinámico, YaRN y el escalado de Llama 3.1, compararlos con la biblioteca transformers y ponerlos a competir, primero en la lectura de libros, 16 mil tokens de cada uno, y después en la búsqueda de una contraseña escondida.
5. Escribir la pasada hacia adelante de FlashAttention con un softmax que lee las puntuaciones una sola vez, compararla con la atención estándar y medir memoria y tiempo en una T4.
6. Esconder una frase en un libro y pedirle a Qwen3-4B que la encuentre en textos de 8 mil a 64 mil tokens, con YaRN y sin él.
7. Darle a Qwen3 una novela entera, 77 mil tokens, y hacerle preguntas que solo puede contestar quien la haya leído.

**Qué hace falta**: una GPU. En Kaggle, *Settings → Accelerator → GPU*; en Colab, *Runtime → Change runtime type → T4 GPU*. Los dos últimos experimentos, el de la aguja y el de la novela, necesitan dos tarjetas, *GPU T4 x2* en Kaggle. El notebook descarga TinyLlama (4,4 GB), Qwen3-4B (8 GB), los cien libros de prueba de PG-19 y una novela del Proyecto Gutenberg.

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
import random
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoTokenizer

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
HALF = torch.float16 if device == "cuda" else torch.float32  # 16-bit matmuls crawl on a CPU
assert device == "cuda" or SMOKE, "This lesson reads 64k-token prompts: use a GPU"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Hasta dónde leen los modelos
{: id="1-how-far-models-read"}

La configuración de un modelo dice cómo codifica las posiciones y hasta dónde se supone que lee.

En un modelo con posiciones rotatorias, el RoPE de la lección 6, importan tres cosas: la *base* de las rotaciones, el número de posiciones que el modelo acepta y, si la ventana se estiró después del preentrenamiento, cómo se hizo, es decir, el método, el factor y la longitud de partida. La tabla reúne esos datos para once modelos.

```python
LONG_MODELS = [  # repository, name; Llama and Gemma from Unsloth's public copies
    ("TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T", "TinyLlama 1.1B"),
    ("unsloth/llama-2-7b", "Llama 2 7B"),
    ("unsloth/llama-3-8b", "Llama 3 8B"),
    ("unsloth/Meta-Llama-3.1-8B", "Llama 3.1 8B"),
    ("mistralai/Mistral-7B-v0.1", "Mistral 7B"),
    ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5 7B"),
    ("Qwen/Qwen3-8B", "Qwen3 8B"),
    ("unsloth/gemma-3-27b-pt", "Gemma 3 27B"),
    ("microsoft/Phi-3-mini-128k-instruct", "Phi-3 mini 128k"),
    ("deepseek-ai/DeepSeek-V3", "DeepSeek-V3"),
    ("openai/gpt-oss-20b", "gpt-oss 20B"),
]


def read_config(repo):
    with open(hf_hub_download(repo, "config.json")) as f:
        c = json.load(f)
    return c.get("text_config", c)


rows = []
for repo, name in LONG_MODELS:
    c = read_config(repo)
    stretch = c.get("rope_scaling") or {}
    trained_on = stretch.get("original_max_position_embeddings")
    rows.append(
        {
            "model": name,
            "RoPE base": c.get("rope_theta", 10000.0),  # absent: Llama's default
            "positions": c["max_position_embeddings"],
            "stretched by": stretch.get("rope_type") or stretch.get("type") or "—",
            "factor": stretch.get("factor", "—"),
            "trained on": trained_on or c.get("original_max_position_embeddings", "—"),
        }
    )
table(pd.DataFrame(rows), digits=0)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">RoPE base</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">positions</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">stretched by</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">factor</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">trained on</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">TinyLlama 1.1B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Llama 2 7B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Llama 3 8B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">500,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8,192</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Llama 3.1 8B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">500,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">131,072</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">llama3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8,192</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Mistral 7B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32,768</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen2.5 7B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,000,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32,768</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3 8B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,000,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40,960</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Gemma 3 27B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,000,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">131,072</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">linear</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Phi-3 mini 128k</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">131,072</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">longrope</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DeepSeek-V3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">163,840</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yarn</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gpt-oss 20B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">150,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">131,072</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yarn</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td></tr></tbody></table></div>

En ella se ven dos estrategias. La primera es elegir desde el principio una base tan grande que la rotación más lenta sea lenta de verdad. Entre las versiones 2 y 3, Llama pasó de una base de 10 000 a otra de 500 000; Qwen llegó al millón. Esos modelos dedican luego una fase tardía del preentrenamiento a documentos largos.

La segunda estrategia es entrenar con textos cortos y estirar la ventana después. DeepSeek-V3 y gpt-oss se preentrenaron con ventanas de 4096 tokens; con YaRN, el primero lee cuarenta veces más y el segundo, treinta y dos. Llama 3.1 estira los 8192 de Llama 3 con un método propio de Meta y un factor de ocho, aunque la configuración promete dieciséis veces más posiciones. Phi-3 usa *LongRoPE*, una lista de factores, uno por dimensión, obtenida mediante una búsqueda.

Gemma 3 divide entre ocho todas las posiciones de sus capas globales, que es el método más sencillo de todos. La mayoría de los modelos grandes combina las dos estrategias.

El número de la configuración es una promesa, y hay que leerlo como se leen las promesas. El de Mistral 7B dice 32 768, aunque el modelo se entrenó con 8192 tokens y una ventana deslizante de 4096. El de Qwen3 dice 40 960, que según la ficha del modelo son 32 768 tokens para la respuesta y 8192 para el prompt.

Las fichas de Qwen3-4B y de sus hermanos mayores añaden que YaRN con factor 4 llega a 131 072, y piden activarlo solo cuando haga falta, porque un estiramiento fijo puede perjudicar los textos cortos. Lo pondremos a prueba en la sección 8.

## 2. Un decodificador para dos modelos
{: id="2-one-decoder-for-two-models"}

Para los experimentos nos bastan dos modelos. *TinyLlama* tiene la arquitectura de Llama 2 y 1100 millones de parámetros. Lo entrenó un equipo de la Universidad de Tecnología y Diseño de Singapur con tres billones de tokens, todos en ventanas de 2048.

Es lo bastante pequeño para leer 16 mil tokens en una T4 y lo bastante viejo para tener una ventana corta. No hay mejor paciente para estudiar el precipicio y sus remedios.

*Qwen3-4B* es el modelo de la lección 6 en un tamaño bastante mayor. Su ventana original es de 32 mil tokens y su ficha documenta YaRN hasta 131 mil, así que con él haremos las pruebas de la aguja y de la novela.

Los dos modelos se distinguen en un solo detalle, la QK-norm de la lección 6: Qwen3 normaliza las consultas y las claves de cada cabeza antes de rotarlas. Una misma clase sirve para ambos. Empezamos por RoPE, escrito como en aquella lección, salvo que ahora las frecuencias se pasan como argumento, porque esta lección trata justamente de cambiarlas.

En una cabeza de tamaño $$d$$, cada par de dimensiones $$i$$ gira un ángulo $$\theta_i$$ por posición:

$$\theta_i = b^{-2i/d}, \qquad i = 0, 1, \dots, d/2 - 1,$$

donde $$b$$ es la base. En la posición $$m$$ el par ha girado $$m\theta_i$$. Un método de *escalado* cambia los $$\theta_i$$ por otros, y algunos multiplican además la rotación por una constante, que se guarda en `scale`.

```python
def rope_frequencies(head_dim, base):
    pairs = torch.arange(0, head_dim, 2, device="cpu").float()  # not "meta" while loading
    return 1.0 / base ** (pairs / head_dim)


def rope_tables(freq, positions, scale=1.0):
    angles = positions[:, None].float() * freq[None, :].to(positions.device)
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos() * scale, angles.sin() * scale


def rotate(x, cos, sin):
    half = x.shape[-1] // 2
    turned = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + turned * sin
```

La caché es un bloque de memoria que se reserva de una vez, para el texto más largo que se vaya a leer, con un puntero al lugar donde irá el próximo token. En la lección 8 la caché crecía por concatenación, y eso obliga a copiar en cada paso todo lo guardado hasta entonces. Con 64 mil tokens, esa copia costaría más que la atención misma.

```python
class RMSNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x32.to(x.dtype)


class Cache:
    def __init__(self, size, kv_heads, head_dim, dtype, device):
        self.k = torch.empty(1, kv_heads, size, head_dim, dtype=dtype, device=device)
        self.v = torch.empty(1, kv_heads, size, head_dim, dtype=dtype, device=device)
        self.length = 0

    def add(self, k, v):
        end = self.length + k.shape[2]
        self.k[:, :, self.length : end] = k
        self.v[:, :, self.length : end] = v
        self.length = end
        return self.k[:, :, :end], self.v[:, :, :end]
```

La atención lee los textos largos en trozos de unos miles de tokens. Los tokens de un trozo ven todos los trozos previos y, dentro del suyo, solo los tokens anteriores. En cuanto hay trozos guardados en la caché, eso exige una máscara explícita.

De la atención en sí se ocupa `scaled_dot_product_attention`, la función de PyTorch que abriremos en la sección 7. Cuando se genera un solo token, sus consultas se agrupan por cabeza de clave y valor. Copiar la caché para cada cabeza de consulta también funcionaría, pero con 64 mil tokens casi todo el trabajo se iría en copiar.

```python
class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c["num_attention_heads"]
        self.kv_heads = c["num_key_value_heads"]
        self.head_dim = c.get("head_dim") or c["hidden_size"] // self.heads
        hidden = c["hidden_size"]
        bias = c.get("attention_bias", False)
        self.q_proj = nn.Linear(hidden, self.heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(hidden, self.kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(hidden, self.kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.heads * self.head_dim, hidden, bias=False)
        self.qk_norm = c.get("model_type") == "qwen3"
        if self.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, c["rms_norm_eps"])
            self.k_norm = RMSNorm(self.head_dim, c["rms_norm_eps"])
        self.keep = False  # section 6 looks at the last queries and all keys
        self.kept = None

    def forward(self, x, cos, sin, cache=None):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = rotate(q, cos, sin)
        k = rotate(k, cos, sin)
        if cache is not None:
            k, v = cache.add(k, v)
        if self.keep:
            self.kept = (q[:, :, -64:].float(), k.float())
        group = self.heads // self.kv_heads
        if t == 1:
            q = q.view(b, self.kv_heads, group, self.head_dim)
            scores = q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)
            out = scores.float().softmax(-1).to(v.dtype) @ v
            out = out.reshape(b, self.heads, 1, self.head_dim)
        else:
            k = k.repeat_interleave(group, dim=1)
            v = v.repeat_interleave(group, dim=1)
            n = k.shape[2]
            if n == t:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                query_pos = torch.arange(n - t, n, device=x.device)
                key_pos = torch.arange(n, device=x.device)
                mask = key_pos[None, :] <= query_pos[:, None]
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o_proj(out.transpose(1, 2).reshape(b, t, -1))
```

```python
class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj = nn.Linear(c["hidden_size"], c["intermediate_size"], bias=False)
        self.up_proj = nn.Linear(c["hidden_size"], c["intermediate_size"], bias=False)
        self.down_proj = nn.Linear(c["intermediate_size"], c["hidden_size"], bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.input_layernorm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.self_attn = Attention(c)
        self.post_attention_layernorm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.mlp = MLP(c)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache)
        return x + self.mlp(self.post_attention_layernorm(x))
```

El modelo devuelve estados ocultos y deja los logits para después. Con un prompt de 64 mil tokens y las 151 936 entradas del vocabulario de Qwen3 saldrían diez mil millones de logits, y nunca nos hacen falta más que unos pocos.

```python
class Decoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed_tokens = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.layers = nn.ModuleList([Block(c) for _ in range(c["num_hidden_layers"])])
        self.norm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.lm_head = nn.Linear(c["hidden_size"], c["vocab_size"], bias=False)
        self.head_dim = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
        self.base = c.get("rope_theta", 10000.0)  # absent from TinyLlama's config
        self.freq = rope_frequencies(self.head_dim, self.base)
        self.scale = 1.0

    def forward(self, ids, start=0, caches=None):
        x = self.embed_tokens(ids.to(self.embed_tokens.weight.device))
        positions = torch.arange(start, start + ids.shape[1], device=x.device)
        cos, sin = rope_tables(self.freq, positions, self.scale)
        for i, layer in enumerate(self.layers):
            here = layer.input_layernorm.weight.device  # a large model sits on two GPUs
            x = x.to(here)
            cache = caches[i] if caches is not None else None
            x = layer(x, cos.to(here, x.dtype), sin.to(here, x.dtype), cache)
        return self.norm(x.to(self.norm.weight.device))

    def logits(self, h):
        return self.lm_head(h.to(self.lm_head.weight.device)).float()

    def new_caches(self, size):
        caches = []
        for layer in self.layers:
            a = layer.self_attn
            w = layer.input_layernorm.weight
            caches.append(Cache(size, a.kv_heads, a.head_dim, w.dtype, w.device))
        return caches
```

Al cargar un modelo leemos sus archivos safetensors, uno o varios, y quitamos de los nombres el prefijo `model.`. Qwen3-4B usa la misma matriz para los embeddings y para la salida, y en los archivos la guarda una sola vez.

Con `spread`, un modelo que no cabe en una T4 junto con una caché larga se parte en dos. La primera mitad de las capas va a una GPU y la segunda a la otra; el estado oculto de cada token cruza de una a otra una sola vez, camino de la salida.

```python
def load_model(source, c, dtype, spread=False):
    if Path(source).is_dir():  # the smoke run's small models, saved to disk
        files = sorted(Path(source).glob("*.safetensors"))
    else:
        try:
            with open(hf_hub_download(source, "model.safetensors.index.json")) as f:
                names = sorted(set(json.load(f)["weight_map"].values()))
        except Exception:  # a single file has no index
            names = ["model.safetensors"]
        files = [hf_hub_download(source, name) for name in names]
    state = {}
    for path in files:
        for key, value in load_file(str(path)).items():
            state[key.removeprefix("model.")] = value.to(dtype)
    if "lm_head.weight" not in state:
        state["lm_head.weight"] = state["embed_tokens.weight"]
    with torch.device("meta"):
        model = Decoder(c)
    model.load_state_dict(state, strict=True, assign=True)
    model.eval()
    if not spread or torch.cuda.device_count() < 2:
        return model.to(device)
    half = len(model.layers) // 2  # half of the layers on each GPU
    model.embed_tokens.to("cuda:0")
    for i, layer in enumerate(model.layers):
        layer.to("cuda:0" if i < half else "cuda:1")
    model.norm.to("cuda:1")
    model.lm_head.to("cuda:1")
    return model
```

Para la comparación con Hugging Face, el modelo de la biblioteca se ejecuta en un proceso aparte, como en las lecciones 7 y 8, y así nunca hay dos copias a la vez en la memoria. La ejecución de prueba (smoke run) usa modelos pequeños con pesos aleatorios y el mismo código.

```python
TINY = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"
QWEN = "Qwen/Qwen3-4B"
tiny_tok = AutoTokenizer.from_pretrained(TINY)
qwen_tok = AutoTokenizer.from_pretrained(QWEN)

if SMOKE:
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

    small = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2)
    small.update(num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    torch.manual_seed(0)
    tiny_ref = LlamaForCausalLM(LlamaConfig(vocab_size=32000, **small))
    tiny_ref.save_pretrained(WORK_DIR / "tiny-small")
    qwen_config = Qwen3Config(
        vocab_size=151936, head_dim=16, tie_word_embeddings=True, **small
    )
    Qwen3ForCausalLM(qwen_config).save_pretrained(WORK_DIR / "qwen-small")
    TINY_SOURCE, QWEN_SOURCE = WORK_DIR / "tiny-small", WORK_DIR / "qwen-small"
    tiny_c = json.loads((TINY_SOURCE / "config.json").read_text())
    qwen_c = json.loads((QWEN_SOURCE / "config.json").read_text())
    for c in [tiny_c, qwen_c]:  # newer configs keep the base inside rope_parameters
        c["rope_theta"] = c.get("rope_parameters", {}).get("rope_theta", 10000.0)
else:
    TINY_SOURCE, QWEN_SOURCE = TINY, QWEN
    tiny_c = read_config(TINY)
    qwen_c = read_config(QWEN)

text = (
    "The lighthouse keeper on Skellig Michael logged every ship that passed in a green "
    "ledger, and in the winter of 1871 he logged none."
)
check_ids = tiny_tok(text, return_tensors="pt").input_ids
torch.save(check_ids, WORK_DIR / "check_ids.pt")
script = f"""
import torch
from transformers import AutoModelForCausalLM
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32
model = AutoModelForCausalLM.from_pretrained("{TINY_SOURCE}", dtype=dtype)
model = model.to(device).eval()
ids = torch.load("{WORK_DIR / "check_ids.pt"}").to(device)
with torch.no_grad():
    torch.save(model(ids).logits.float().cpu(), "{WORK_DIR / "theirs.pt"}")
"""
subprocess.run([sys.executable, "-c", script], check=True)
theirs = torch.load(WORK_DIR / "theirs.pt")

tiny = load_model(TINY_SOURCE, tiny_c, HALF)
with torch.no_grad():
    ours = tiny.logits(tiny(check_ids.to(device))).cpu()
print("tokens:", check_ids.shape[1])
print("largest logit:", f"{theirs.abs().max().item():.2f}")
print("max difference from Hugging Face:", f"{(ours - theirs).abs().max().item():.2e}")
```

<pre class="tfs-printed" markdown="0"><code>tokens: 36
largest logit: 22.11
max difference from Hugging Face: 2.34e-02</code></pre>

La diferencia que queda se debe al redondeo de los números de 16 bits, acumulado a lo largo de 22 capas. Con 32 bits, en el modelo de pesos aleatorios de la ejecución de prueba, es cero hasta el último bit. Qwen3 pasará la misma comprobación en la sección 8.

## 3. El precipicio del token 2049
{: id="3-the-cliff-at-token-2049"}

La pérdida de un modelo de lenguaje en un token mide cuánto sorprendió ese token al modelo. Si se promedia sobre muchos textos y se dibuja según la posición, debería bajar despacio, porque cada token nuevo tiene más contexto en que apoyarse.

Los textos son libros de PG-19, obras del Proyecto Gutenberg publicadas antes de 1919 que DeepMind reunió en 2019 para medir precisamente esto, hasta qué punto un modelo aprovecha un contexto largo. Tomamos los primeros 16 384 tokens de ocho de sus libros de prueba.

```python
pg19 = pd.read_parquet(
    "hf://datasets/emozilla/pg19-test/data/test-00000-of-00001-29a571947c0b5ccc.parquet"
)
TRAINED = tiny_c["max_position_embeddings"]
STRETCH = 8
LENGTH = STRETCH * TRAINED
N_BOOKS = 2 if SMOKE else 8
books = []
for book in pg19.itertuples():
    ids = tiny_tok(book.text[:250_000], return_tensors="pt").input_ids
    if ids.shape[1] > LENGTH:
        books.append(
            {"title": book.short_book_title, "ids": ids[:, : LENGTH + 1], "text": book.text}
        )
    if len(books) == N_BOOKS:
        break
for book in books:
    print(book["title"])
```

<pre class="tfs-printed" markdown="0"><code>Reminiscences of Pioneer Days in St. Paul by Frank Moore
Dragon&#x27;s blood by Henry Milner Rideout
Travels in Morocco Volume 2 by James Richardson
Impressions of Theophrastus Such by George Eliot
The S. W. F. Club by Caroline E. Jacobs
Frank Merriwell Down South by Burt L. Standish
Critical Miscellanies (Vol. 2 of 3) by John Morley
From Sand Hill to Pine by Bret Harte</code></pre>

`token_losses` lee un libro por trozos, a través de la caché, y devuelve la pérdida de cada token. `stretch` fija las frecuencias rotatorias del modelo según el nombre de un método. De momento solo conoce `"none"`, las frecuencias con las que se entrenó; el resto lo aprenderá en la sección 5.

```python
@torch.no_grad()
def token_losses(model, ids, chunk=4096):
    n = ids.shape[1] - 1
    caches = model.new_caches(n)
    losses = []
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        h = model(ids[:, a:b].to(device), start=a, caches=caches)
        target = ids[0, a + 1 : b + 1].to(device)
        losses.append(F.cross_entropy(model.logits(h)[0], target, reduction="none").cpu())
    return torch.cat(losses)


def average_losses(model):
    total = torch.zeros(LENGTH)
    for book in books:
        total += token_losses(model, book["ids"])
    return total / len(books)


def smooth(curve, width=256):
    width = min(width, len(curve) // 8)
    return np.convolve(curve.numpy(), np.ones(width) / width, mode="valid")


STRETCHES = {}


def stretch(model, method, s=1.0):
    model.freq, model.scale = STRETCHES[method](model.head_dim, model.base, s)


def unchanged(head_dim, base, s):
    return rope_frequencies(head_dim, base), 1.0


STRETCHES["none"] = unchanged
stretch(tiny, "none")
curves = {"none": average_losses(tiny)}

fig, ax = plt.subplots(figsize=(7.4, 3.4))
ax.plot(smooth(curves["none"]), color=COLORS["dec"], linewidth=2)
ax.axvline(TRAINED, color=COLORS["line"], linestyle="--", linewidth=1)
top = ax.get_ylim()[1]
ax.text(TRAINED * 1.08, top * 0.92, f"trained length, {TRAINED:,}", color=COLORS["muted"])
ax.set_xlabel("position in the book")
ax.set_ylabel("loss, nats per token")
ax.set_title(f"TinyLlama on {len(books)} books, as it was trained")
plt.show()

inside = curves["none"][TRAINED // 2 : TRAINED].mean().item()
next_window = curves["none"][TRAINED : 2 * TRAINED].mean().item()
far = curves["none"][-TRAINED:].mean().item()
print(f"mean loss, second half of the trained window: {inside:.2f}")
print(f"mean loss, the next {TRAINED:,} tokens: {next_window:.2f}")
print(f"mean loss, the last {TRAINED:,} tokens: {far:.2f}")
```

<img class="tfs-output" src="/assets/posts/arch/09/es/output-01.png" alt="La pérdida de TinyLlama se dispara en cuanto el texto supera los 2048 tokens del entrenamiento. Media de ocho libros, en nats por token, según la posición en el libro: hasta la 2048 se mantiene entre 2 y 3, después salta casi hasta 11 y de ahí en adelante oscila más o menos entre 8 y 10" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>mean loss, second half of the trained window: 2.53
mean loss, the next 2,048 tokens: 9.30
mean loss, the last 2,048 tokens: 8.86</code></pre>

Hasta la longitud del entrenamiento la pérdida es baja, aunque sube un poco cuando debería bajar. Después la curva se levanta como una pared. En la posición 2049 los pesos del modelo siguen siendo los mismos; lo que ha cambiado son los ángulos que marcan los pares rotatorios.

## 4. Relojes que nunca completaron una vuelta
{: id="4-clocks-that-never-finished-a-turn"}

Imagine cada par rotatorio como la manecilla de un reloj que avanza $$\theta_i$$ con cada token. Su *longitud de onda*, es decir, los tokens que tarda en dar una vuelta completa, es

$$\lambda_i = \frac{2\pi}{\theta_i} = 2\pi\, b^{2i/d},$$

y en una ventana de entrenamiento de $$L$$ tokens la manecilla da $$r_i = L / \lambda_i$$ vueltas. Cuando la atención compara los tokens $$m$$ y $$n$$, en el par $$i$$ ve el ángulo $$(m - n)\theta_i$$. Un par que giró cientos de veces durante el entrenamiento le enseñó al modelo todos los ángulos, y a una distancia de 3000 marcará un ángulo que el modelo ya conoce bien de distancias más cortas. Con un par que nunca completó una vuelta pasa otra cosa. En el entrenamiento solo marcó ángulos entre cero y $$L\theta_i$$, y más allá de $$L$$ marca otros que el modelo no ha visto jamás. Esos pares son los que dan una idea aproximada de la distancia, y son los que mienten.

```python
turns = TRAINED * rope_frequencies(tiny.head_dim, tiny.base) / (2 * math.pi)
print("turns in training, fastest pair to slowest:")
print(" ".join(f"{t:.2f}" if t < 10 else f"{t:.0f}" for t in turns.tolist()))
slow = turns < 1
print(f"pairs that never finished a turn: {int(slow.sum())} of {len(turns)}")
```

<pre class="tfs-printed" markdown="0"><code>turns in training, fastest pair to slowest:
326 244 183 137 103 77 58 43 33 24 18 14 10 7.73 5.80 4.35 3.26 2.44 1.83 1.37 1.03 0.77 0.58 0.43 0.33 0.24 0.18 0.14 0.10 0.08 0.06 0.04
pairs that never finished a turn: 11 of 32</code></pre>

Con tres pares se ve mejor. Tomemos uno rápido, uno intermedio y uno lento de TinyLlama y preguntémosles qué ángulo marcan entre dos tokens separados por 16 000 posiciones. El arco sombreado reúne todos los ángulos que el par mostró en el entrenamiento, con distancias de 0 a 2048; la manecilla roja es el ángulo a 16 000.

```python
def draw_clocks(freq, stretched=None):
    distance = min(16000, LENGTH - 1)
    pairs = [2, len(freq) // 2, len(freq) - 4]
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.0), subplot_kw={"projection": "polar"})
    for ax, pair in zip(axes, pairs):
        seen = TRAINED * freq[pair].item()  # the widest angle training showed, in radians
        arc = np.linspace(0, min(seen, 2 * math.pi), 200)
        ax.fill_between(arc, 0, 1, color=COLORS["line"], alpha=0.5)
        hands = [(freq, COLORS["dec"])]
        if stretched is not None:
            hands.append((stretched, COLORS["enc"]))
        for f, color in hands:
            angle = (distance * f[pair].item()) % (2 * math.pi)
            ax.plot([angle, angle], [0, 1], color=color, linewidth=2.5)
        ax.set_yticks([])
        ax.set_xticks([])
        turns_seen = seen / (2 * math.pi)
        ax.set_title(f"pair {pair}: {turns_seen:.2f} turns in training", fontsize=10)
    plt.show()
    for pair in pairs:
        seen = math.degrees(TRAINED * freq[pair].item())
        asked = math.degrees(distance * freq[pair].item())
        line = f"pair {pair:2}: training showed up to {min(seen, 360):6.1f}°;"
        line += f" at {distance:,} it asks for {asked:9.1f}°"
        if stretched is not None:
            after = math.degrees(distance * stretched[pair].item())
            line += f", after the stretch {after:9.1f}°"
        print(line)


draw_clocks(rope_frequencies(tiny.head_dim, tiny.base))
```

<img class="tfs-output" src="/assets/posts/arch/09/es/output-02.png" alt="A 16 000 tokens de distancia, el par lento marca un ángulo que el entrenamiento nunca mostró. Tres relojes, de izquierda a derecha: el par 2, que dio 183,29 vueltas en el entrenamiento; el par 16, con 3,26, y el par 28, con 0,10. En gris, los ángulos conocidos, que llenan los dos primeros círculos y en el tercero ocupan solo un sector estrecho; la manecilla roja del tercer reloj apunta muy lejos de ese sector" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>pair  2: training showed up to  360.0°; at 16,000 it asks for  515516.6°
pair 16: training showed up to  360.0°; at 16,000 it asks for    9167.3°
pair 28: training showed up to   37.1°; at 16,000 it asks for     289.9°</code></pre>

El par rápido marca un ángulo de muchas vueltas, pero la manecilla cae en algún punto de un círculo que ya recorrió entero, y eso es terreno conocido. El par lento marca un ángulo que queda muy lejos del pequeño arco que recorrió en el entrenamiento, en una dirección que el modelo no ha visto nunca.

Es lo que mostraba el dibujo del principio de la lección. Si la explicación es buena, para derribar la pared bastará con frenar los pares que nunca completaron una vuelta, de modo que en 16 mil tokens no giren más de lo que antes giraban en 2048. Frenar solo los rápidos no debería servir de nada. Los dos experimentos caben en unas pocas líneas.

```python
def slow_pairs_only(head_dim, base, s):
    freq = rope_frequencies(head_dim, base)
    return torch.where(slow, freq / s, freq), 1.0


def fast_pairs_only(head_dim, base, s):
    freq = rope_frequencies(head_dim, base)
    return torch.where(slow, freq, freq / s), 1.0


STRETCHES["slow pairs only"] = slow_pairs_only
STRETCHES["fast pairs only"] = fast_pairs_only
for method in ["slow pairs only", "fast pairs only"]:
    stretch(tiny, method, STRETCH)
    curves[method] = average_losses(tiny)


def bucket_table(names):
    edges = [0, TRAINED // 2, TRAINED, 2 * TRAINED, LENGTH // 2, LENGTH]
    rows = []
    for name in names:
        row = {"stretch": name}
        for a, b in zip(edges[:-1], edges[1:]):
            row[f"{a:,}–{b:,}"] = curves[name][a:b].mean().item()
        rows.append(row)
    return table(pd.DataFrame(rows), digits=2)


bucket_table(["none", "slow pairs only", "fast pairs only"])
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">stretch</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">0–1,024</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">1,024–2,048</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">2,048–4,096</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">4,096–8,192</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">8,192–16,384</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">none</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.89</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.92</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">slow pairs only</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.82</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">fast pairs only</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.63</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.15</td></tr></tbody></table></div>

La tabla da la pérdida media por tramos de posiciones, las dos primeras columnas dentro de la ventana de entrenamiento y las otras tres fuera.

Los pares rápidos no tienen la culpa. Cuando se los frena, la pared sigue en pie y además empeora la pérdida dentro de la ventana de entrenamiento. Al frenar los lentos, en cambio, la pared baja mucho, así que el problema viene de ellos.

Pero el remedio es tosco y sale caro incluso dentro de la ventana, donde no había nada que arreglar. Corta el espectro en dos: el último par que completó una vuelta conserva su velocidad y el siguiente, de golpe, gira ocho veces más despacio.

El modelo lee juntos los pares vecinos, y un salto brusco entre ellos lo perjudica. Los métodos de la sección siguiente frenan los pares lentos sin ese salto, cada uno a su modo.

## 5. Cinco maneras de frenar los relojes
{: id="5-five-ways-to-stretch-the-clocks"}

**Interpolación de posiciones** (Chen, Wong, Chen y Tian, de Meta, y al mismo tiempo kaiokendev). Para leer $$s$$ veces más lejos, se divide cada posición entre $$s$$:

$$m\theta_i \;\to\; \frac{m}{s}\theta_i \quad\Longleftrightarrow\quad \theta_i \;\to\; \frac{\theta_i}{s}.$$

Ahora cualquier ángulo de la posición 16 384 es uno que el modelo ya vio en la 2048, y nada se sale de lo conocido. El costo recae en los pares rápidos. En el más rápido, dos tokens vecinos se distinguían por $$\theta_0 = 1$$ radián y ahora se distinguen por $$1/8$$, de modo que la percepción del orden de las palabras, que depende de esos pares, se vuelve borrosa. El artículo lo corrige con un ajuste fino breve, en el que el modelo aprende la nueva separación.

**Escalado NTK** (NTK-aware scaling, de bloc97, en Reddit). Los pares rápidos se dejan como están y se frenan los lentos. Para eso se cambia la base en lugar de las posiciones:

$$b' = b \cdot s^{\,d/(d-2)},$$

con lo que cada par recibe una frecuencia nueva

$$\theta'_i = \theta_i \cdot s^{-2i/(d-2)}.$$

El par más rápido, $$i = 0$$, conserva su frecuencia; la del más lento, $$i = d/2 - 1$$, queda dividida exactamente entre $$s$$, y las intermedias, entre una potencia de $$s$$ que crece con $$i$$. El exponente $$d/(d-2)$$ parece caprichoso, pero gracias a él el par más lento cae justo donde lo pondría la interpolación de posiciones.

El nombre viene de la teoría de los núcleos tangentes neuronales (neural tangent kernel) y del trabajo de Tancik y sus colegas sobre rasgos de Fourier, que bloc97 citaba. Las redes aprenden mal las frecuencias altas si no las reciben ya calculadas, y por eso conviene no frenar los pares rápidos.

**NTK dinámico** (de emozilla, en Reddit). No se estira nada hasta que no queda más remedio. La base se recalcula con $$s = n / L$$ a medida que el texto rebasa $$L$$, y los textos cortos pasan intactos. Tiene el mismo inconveniente que cualquier método que cambie a mitad de la lectura: las claves que ya están en la caché se rotaron con la base antigua.

```python
def interpolate(head_dim, base, s):
    return rope_frequencies(head_dim, base) / s, 1.0


def ntk(head_dim, base, s):
    return rope_frequencies(head_dim, base * s ** (head_dim / (head_dim - 2))), 1.0


STRETCHES["PI"] = interpolate
STRETCHES["NTK"] = ntk
```

**YaRN** (Peng, Quesnelle, Fan y Shippole, 2023) hace dos cosas. La primera se llama *NTK por partes* (NTK-by-parts) y es el experimento de la sección 4 convertido en regla. Los pares se clasifican según las vueltas $$r_i = L/\lambda_i$$ que dieron en el entrenamiento.

Los que dieron más de $$\beta = 32$$ se quedan como están, los que dieron menos de $$\alpha = 1$$ se interpolan del todo y en los de en medio se mezclan las dos frecuencias, la antigua y la interpolada:

$$\theta'_i = \big(1 - \gamma_i\big)\,\frac{\theta_i}{s} + \gamma_i\,\theta_i,$$

donde $$\gamma_i$$ va de 1 en los pares rápidos a 0 en los lentos. Lo segundo que hace YaRN es añadir una *temperatura*. Todos los logits de la atención se multiplican por $$1/t$$, con

$$\sqrt{1/t} = 0{,}1 \ln s + 1.$$

En un texto más largo, la atención de cada consulta se reparte entre más claves y el softmax resulta más plano. La temperatura vuelve a afilarlo. La fórmula es un ajuste empírico de los autores.

Las implementaciones multiplican por $$\sqrt{1/t}$$ tanto las consultas como las claves, y por eso la fórmula está escrita para la raíz. El aplanamiento lo mediremos en la sección 6.

Hay un detalle en el que el artículo y el código no coinciden. En el artículo, $$\gamma$$ es una función lineal del número de vueltas, $$\gamma_i = (r_i - \alpha)/(\beta - \alpha)$$.

En el código de los autores, al que siguen Hugging Face y vLLM, es una función lineal del *índice* del par. Se busca el índice del par que da $$\beta$$ vueltas y el del que da $$\alpha$$, se redondean a enteros, el primero hacia abajo y el segundo hacia arriba, y entre los dos la mezcla es lineal.

El número de vueltas cae exponencialmente con el índice, así que las dos curvas son distintas. Escribimos la del código, que es la que usan todos los modelos con YaRN en la configuración, y guardamos la del artículo para comparar.

```python
def yarn(head_dim, base, s, trained=None, fast=32, slow=1):
    trained = trained or TRAINED
    freq = rope_frequencies(head_dim, base)

    def pair_making(turns):  # the pair index that makes this many turns in training
        return head_dim * math.log(trained / (turns * 2 * math.pi)) / (2 * math.log(base))

    first = max(math.floor(pair_making(fast)), 0)
    last = min(math.ceil(pair_making(slow)), head_dim - 1)
    pairs = torch.arange(head_dim // 2).float()
    gamma = 1 - ((pairs - first) / (last - first)).clamp(0, 1)  # 1: keep, 0: interpolate
    mixed = (1 - gamma) * freq / s + gamma * freq
    return mixed, 0.1 * math.log(s) + 1


def yarn_as_written(head_dim, base, s, trained=None, alpha=1, beta=32):
    trained = trained or TRAINED
    freq = rope_frequencies(head_dim, base)
    turns = trained * freq / (2 * math.pi)
    gamma = ((turns - alpha) / (beta - alpha)).clamp(0, 1)
    return (1 - gamma) * freq / s + gamma * freq, 0.1 * math.log(s) + 1


def yarn_cold(head_dim, base, s):
    freq, _ = yarn(head_dim, base, s)
    return freq, 1.0


STRETCHES["YaRN"] = yarn
STRETCHES["YaRN, no temperature"] = yarn_cold
```

Volvamos a los tres relojes, ahora con la manecilla de YaRN en verde. El par rápido conserva su ángulo; la manecilla del lento regresa al arco que el modelo conoce.

```python
yarn_freq, _ = yarn(tiny.head_dim, tiny.base, STRETCH)
draw_clocks(rope_frequencies(tiny.head_dim, tiny.base), yarn_freq)
```

<img class="tfs-output" src="/assets/posts/arch/09/es/output-03.png" alt="YaRN devuelve la manecilla del par lento al arco conocido. Los mismos tres relojes, con el ángulo a 16 000 tokens antes de estirar, en rojo, y después, en verde: en el par 2 las dos manecillas coinciden; en el par 16 se separan, pero ambas siguen dentro del círculo gris; en el par 28 la roja apunta lejos del sector y la verde cae en su borde" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>pair  2: training showed up to  360.0°; at 16,000 it asks for  515516.6°, after the stretch  515516.6°
pair 16: training showed up to  360.0°; at 16,000 it asks for    9167.3°, after the stretch    4231.1°
pair 28: training showed up to   37.1°; at 16,000 it asks for     289.9°, after the stretch      36.2°</code></pre>

**Llama 3.1** estira Llama 3 ocho veces con una regla de la propia Meta que el artículo de Llama 3 no describe. Solo aparece en el código, donde un comentario junto a las constantes dice «valores obtenidos por búsqueda en cuadrícula».

Los pares cuya longitud de onda no llega a la cuarta parte de la ventana de entrenamiento conservan su frecuencia; si la longitud de onda supera la ventana, la frecuencia se divide entre el factor, y en los pares de en medio la mezcla es lineal en $$L/\lambda$$, es decir, en el número de vueltas.

Es la rampa de YaRN tal como la describe el artículo, con $$\alpha = 1$$ y $$\beta = 4$$ y sin temperatura. El código que sigue reproduce el de Meta, y la comprobación del final muestra que las dos reglas coinciden exactamente.

```python
def llama3(head_dim, base, s, trained=None, low=1, high=4):
    trained = trained or TRAINED
    freq = rope_frequencies(head_dim, base)
    wavelength = 2 * math.pi / freq
    out = []
    for f, w in zip(freq.tolist(), wavelength.tolist()):
        if w < trained / high:
            out.append(f)
        elif w > trained / low:
            out.append(f / s)
        else:
            keep = (trained / w - low) / (high - low)
            out.append((1 - keep) * f / s + keep * f)
    return torch.tensor(out), 1.0


STRETCHES["Llama 3.1"] = llama3

meta = llama3(tiny.head_dim, tiny.base, STRETCH)[0]
paper = yarn_as_written(tiny.head_dim, tiny.base, STRETCH, alpha=1, beta=4)[0]
print("Llama 3.1 against YaRN as written, β = 4:", f"{(meta / paper - 1).abs().max():.1e}")
```

<pre class="tfs-printed" markdown="0"><code>Llama 3.1 against YaRN as written, β = 4: 1.2e-07</code></pre>

Comparemos cada método con la biblioteca transformers, que los trae ya escritos para las configuraciones de los modelos reales. Lo haremos con las cabezas de tres modelos, TinyLlama, Qwen3 y Llama 3.1, y al NTK dinámico le daremos una longitud de $$sL$$, donde equivale al NTK.

```python
from transformers import LlamaConfig
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS


def library(head_dim, base, positions, params, length=None):
    c = LlamaConfig(
        hidden_size=head_dim * 8,
        num_attention_heads=8,
        head_dim=head_dim,
        max_position_embeddings=positions,
        rope_parameters=dict(rope_theta=base, **params),
    )
    return ROPE_INIT_FUNCTIONS[params["rope_type"]](c, "cpu", seq_len=length)


SHAPES = [(64, 10000.0, 2048, 8), (128, 1e6, 32768, 4), (128, 5e5, 8192, 8)]
checks = []
for head_dim, base, trained, s in SHAPES:
    longer = {"original_max_position_embeddings": trained}
    llama_params = {"low_freq_factor": 1, "high_freq_factor": 4, **longer}
    cases = [
        ("PI", interpolate(head_dim, base, s), trained * s,
         {"rope_type": "linear", "factor": s}),
        ("NTK", ntk(head_dim, base, s), trained, {"rope_type": "dynamic", "factor": 1.0}),
        ("YaRN", yarn(head_dim, base, s, trained), trained * s,
         {"rope_type": "yarn", "factor": s, **longer}),
        ("Llama 3.1", llama3(head_dim, base, s, trained), trained * s,
         {"rope_type": "llama3", "factor": s, **llama_params}),
    ]
    for name, (freq, scale), positions, params in cases:
        length = s * trained if name == "NTK" else None
        ref_freq, ref_scale = library(head_dim, base, positions, params, length)
        checks.append(
            {
                "head, base, window": f"{head_dim}, {base:,.0f}, {trained:,} × {s}",
                "method": name,
                "max relative difference": (freq / ref_freq - 1).abs().max().item(),
                "scale, ours": scale,
                "scale, library": ref_scale,
            }
        )
table(pd.DataFrame(checks), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">head, base, window</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">max relative difference</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">scale, ours</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">scale, library</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">64, 10,000, 2,048 × 8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">PI</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">64, 10,000, 2,048 × 8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">NTK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">64, 10,000, 2,048 × 8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">YaRN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.208</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.208</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">64, 10,000, 2,048 × 8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Llama 3.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">128, 1,000,000, 32,768 × 4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">PI</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">128, 1,000,000, 32,768 × 4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">NTK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">128, 1,000,000, 32,768 × 4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">YaRN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.139</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.139</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">128, 1,000,000, 32,768 × 4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Llama 3.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">128, 500,000, 8,192 × 8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">PI</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">128, 500,000, 8,192 × 8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">NTK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">128, 500,000, 8,192 × 8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">YaRN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.208</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.208</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">128, 500,000, 8,192 × 8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Llama 3.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td></tr></tbody></table></div>

Los cuatro coinciden con la biblioteca en todos los decimales de la tabla. El gráfico muestra qué les pasa a los pares de TinyLlama cuando la ventana se estira ocho veces. Cada punto es la frecuencia de un par después del estiramiento, dividida entre la de antes.

```python
original = rope_frequencies(tiny.head_dim, tiny.base)
fig, ax = plt.subplots(figsize=(7.4, 3.8))
for method, color in [
    ("PI", COLORS["muted"]),
    ("NTK", COLORS["data"]),
    ("Llama 3.1", COLORS["enc"]),
    ("YaRN", COLORS["dec"]),
]:
    freq, _ = STRETCHES[method](tiny.head_dim, tiny.base, STRETCH)
    ratio = freq / original
    ax.plot(ratio, color=color, linewidth=2, label=method, marker="o", markersize=3)
written, _ = yarn_as_written(tiny.head_dim, tiny.base, STRETCH)
ax.plot(written / original, color=COLORS["dec"], linewidth=1.4, linestyle="--",
        label="YaRN as the paper writes it")
ax.set_yscale("log", base=2)
ax.set_xlabel("rotary pair, fastest to slowest")
ax.set_ylabel("new frequency / old")
ax.set_title(f"TinyLlama's {len(original)} pairs, bent for an {STRETCH}× window")
ax.legend(frameon=False, fontsize=9, loc="lower left")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/09/es/output-04.png" alt="Cada método frena los 32 pares de TinyLlama a su manera. Frecuencia nueva dividida entre la antigua, en escala logarítmica, del par más rápido al más lento, con la ventana estirada ocho veces: PI es una recta horizontal en un octavo; NTK baja en línea recta de 1 a un octavo; YaRN deja intactos los primeros pares y Llama 3.1, unos cuantos más, y los dos llegan a un octavo en el mismo par. La línea discontinua es el YaRN del artículo" loading="lazy">

La interpolación de posiciones (PI en los gráficos) es la recta horizontal en $$1/8$$, con todos los pares frenados por igual. NTK baja sin saltos de 1 a $$1/8$$. YaRN deja intactos los primeros pares, desciende en una curva y llega a $$1/8$$ en los que nunca completaron una vuelta; la versión del artículo, en línea discontinua, recorre la zona intermedia por otro camino. Llama 3.1 conserva más pares rápidos, porque su $$\beta$$ es 4 en lugar de 32, y hace la transición en menos pares.

## 6. La carrera
{: id="6-the-race"}

Todos los métodos leen los mismos ocho libros, sin ningún entrenamiento. Con una longitud fija de 16 mil tokens, el NTK dinámico es NTK con factor 8, así que no tiene línea propia; la diferencia se notará con textos más cortos, en la prueba de la contraseña.

```python
for method in ["PI", "NTK", "YaRN", "YaRN, no temperature", "Llama 3.1"]:
    stretch(tiny, method, STRETCH)
    curves[method] = average_losses(tiny)

fig, ax = plt.subplots(figsize=(7.4, 3.8))
for method, color in [
    ("none", COLORS["line"]),
    ("PI", COLORS["muted"]),
    ("NTK", COLORS["data"]),
    ("Llama 3.1", COLORS["enc"]),
    ("YaRN", COLORS["dec"]),
]:
    ax.plot(smooth(curves[method]), color=color, linewidth=2, label=method)
ax.axvline(TRAINED, color=COLORS["line"], linestyle="--", linewidth=1)
ax.set_ylim(top=2 * curves["YaRN"].mean().item())
ax.set_xlabel("position in the book")
ax.set_ylabel("loss, nats per token")
ax.set_title(f"TinyLlama stretched {STRETCH}× without training")
ax.legend(frameon=False, ncol=3)
plt.show()
bucket_table(["none", "PI", "NTK", "Llama 3.1", "YaRN", "YaRN, no temperature"])
```

<img class="tfs-output" src="/assets/posts/arch/09/es/output-05.png" alt="Sin entrenamiento, YaRN es el que llega más lejos. Pérdida de TinyLlama, en nats por token, con la ventana estirada ocho veces: sin estirar se dispara en cuanto pasa la posición 2048; PI está por encima de 5 desde el principio; NTK resiste hasta poco más allá de la 8000; Llama 3.1 sube despacio de 3 hasta casi 4; YaRN se queda por debajo de 3 hasta cerca de la 15 000. Al final suben los dos últimos, y YaRN acaba por encima de Llama 3.1" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">stretch</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">0–1,024</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">1,024–2,048</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">2,048–4,096</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">4,096–8,192</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">8,192–16,384</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">none</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.89</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.92</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">PI</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.46</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.62</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.63</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.67</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">NTK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.72</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.63</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.72</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Llama 3.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.03</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.67</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">YaRN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">YaRN, no temperature</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.81</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.19</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.72</td></tr></tbody></table></div>

Lea la tabla por columnas. Las dos primeras, dentro de la ventana de entrenamiento, dicen lo que cuesta cada método, es decir, cuánto altera lo que el modelo ya sabía. El más caro es la interpolación de posiciones, porque también frena los pares rápidos y deja borroso el orden de las palabras en todas partes, cerca y lejos.

NTK deja la ventana casi como estaba y aguanta bastante más allá, hasta que frenar los pares lentos ya no basta, porque por diseño solo la frecuencia del último se divide entre el factor completo. YaRN llega más lejos que ninguno, aunque en el último millar de posiciones su pérdida ya supera la de Llama 3.1.

La regla de Llama 3.1, que Meta ajustó para un modelo con una base mucho mayor, también resiste, aunque en TinyLlama no tanto como YaRN. La última fila muestra YaRN sin su segunda idea, la temperatura, y se ve que no es un detalle menor.

¿Y para qué hace falta una temperatura? La entropía de la atención de una consulta, en nats, dice entre cuántas claves se reparte. Una consulta que mira una sola clave tiene entropía 0, y una que se reparte por igual entre $$n$$ claves, $$\ln n$$. Medimos las últimas 64 consultas de un libro, en una capa intermedia y con longitudes cada vez mayores.

```python
layer = tiny.layers[len(tiny.layers) // 2].self_attn
lengths = [TRAINED // 4, TRAINED // 2, TRAINED, 2 * TRAINED, 4 * TRAINED, LENGTH]
entropy = {}
for method in ["YaRN, no temperature", "YaRN"]:
    stretch(tiny, method, STRETCH)
    values = []
    for n in lengths:
        layer.keep = True
        token_losses(tiny, books[1]["ids"][:, : n + 1])
        layer.keep = False
        q, k = layer.kept
        k = k.repeat_interleave(layer.heads // layer.kv_heads, dim=1)
        p = (q @ k.transpose(-1, -2) / math.sqrt(layer.head_dim)).softmax(-1)
        values.append(-(p * torch.log(p + 1e-12)).sum(-1).mean().item())
    entropy[method] = values

fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.plot(lengths, entropy["YaRN, no temperature"], color=COLORS["muted"], marker="o",
        label="no temperature")
ax.plot(lengths, entropy["YaRN"], color=COLORS["dec"], marker="o",
        label="YaRN's temperature")
ax.set_xscale("log", base=2)
ax.set_xlabel("tokens read")
ax.set_ylabel("attention entropy, nats")
ax.set_title("A middle layer of TinyLlama: how widely the last queries look")
ax.legend(frameon=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/09/es/output-06.png" alt="La temperatura de YaRN baja la entropía de la atención en todas las longitudes. Una capa intermedia de TinyLlama, con las últimas 64 consultas de un libro y de 512 a 16 384 tokens leídos: sin temperatura la entropía va de 2,3 a 6,5 nats, con un pequeño retroceso a los 8192 tokens; con temperatura, de 1,7 a 4" loading="lazy">

La entropía tiende a crecer con el texto. El softmax se reparte entre más claves porque hay más claves, y solo en un punto, sin temperatura, la curva retrocede un poco. La temperatura no detiene el crecimiento, pero baja la curva entera. Es una herramienta tosca, un único número ajustado con LLaMA, y la tabla de antes muestra lo que se gana con él en TinyLlama.

Una pérdida media puede ocultar si el modelo es capaz de *usar* un token lejano. La prueba de la contraseña (passkey), que Mohtashami y Jaggi presentaron en 2023, lo comprueba directamente. En un texto de relleno se esconde, a una profundidad aleatoria, un número de cinco cifras, y al final se pregunta por él.

La interpolación de posiciones y NTK mantienen el factor fijo de 8, como lo haría un modelo puesto en servicio con ellos. El NTK dinámico y YaRN se ajustan a la longitud que leen, y con 2048 tokens o menos no cambian nada.

```python
FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. "
    "Here we go. There and back again. "
)
INTRO = (
    "There is an important info hidden inside a lot of irrelevant text. "
    "Find it and memorize it. I will quiz you about the important information there. "
)


def passkey_prompt(n_tokens, depth, key):
    per_filler = len(tiny_tok(FILLER, add_special_tokens=False).input_ids)
    repeats = max(1, (n_tokens - 80) // per_filler)
    before = int(repeats * depth)
    needle = f"The pass key is {key}. Remember it. {key} is the pass key. "
    text = INTRO + FILLER * before + needle + FILLER * (repeats - before)
    text += "What is the pass key? The pass key is"
    return tiny_tok(text, return_tensors="pt").input_ids


@torch.no_grad()
def greedy(model, ids, steps, chunk=4096):
    caches = model.new_caches(ids.shape[1] + steps)
    for a in range(0, ids.shape[1], chunk):
        h = model(ids[:, a : a + chunk].to(device), start=a, caches=caches)
    out = [model.logits(h[:, -1:]).argmax(-1)]
    for i in range(steps - 1):
        h = model(out[-1], start=ids.shape[1] + i, caches=caches)
        out.append(model.logits(h).argmax(-1))
    return torch.cat(out, dim=1)[0].tolist()


rng = random.Random(SEED)
passkey_lengths = [TRAINED // 2, TRAINED, 2 * TRAINED, 4 * TRAINED, LENGTH]
TRIALS = 2 if SMOKE else 10
trials = {}
for n in passkey_lengths:
    trials[n] = [(rng.random(), rng.randint(10000, 99999)) for _ in range(TRIALS)]
STRETCHES["dynamic NTK"] = ntk  # with s = max(1, n / L), set for each length below
passkey = {}
for method in ["none", "PI", "NTK", "dynamic NTK", "YaRN"]:
    passkey[method] = []
    for n in passkey_lengths:
        fits = method in ["dynamic NTK", "YaRN"]
        stretch(tiny, method, max(1.0, n / TRAINED) if fits else STRETCH)
        hits = 0
        for depth, key in trials[n]:
            said = tiny_tok.decode(greedy(tiny, passkey_prompt(n, depth, key), 7))
            hits += str(key) in said
        passkey[method].append(hits / TRIALS)

heat = pd.DataFrame(passkey, index=[f"{n:,}" for n in passkey_lengths]).T
fig, ax = plt.subplots(figsize=(6.6, 3.2))
teal = LinearSegmentedColormap.from_list("teal", [COLORS["card"], COLORS["enc"]])
ax.imshow(heat.values, cmap=teal, vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(heat.columns)), heat.columns)
ax.set_yticks(range(len(heat.index)), heat.index)
for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        v = heat.values[i, j]
        ink = "white" if v > 0.6 else "black"
        ax.text(j, i, f"{v:.0%}", ha="center", va="center", color=ink)
ax.set_xlabel("prompt length, tokens")
ax.set_title(f"TinyLlama finds the passkey, {TRIALS} random depths per cell")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/09/es/output-07.png" alt="Con 16 mil tokens y sin entrenamiento, ningún método encuentra la contraseña. Porcentaje de aciertos en diez profundidades aleatorias, con prompts de 1024, 2048, 4096, 8192 y 16 384 tokens: sin estirar, 100, 100, 0, 0 y 0; PI, siempre 0; NTK, 100, 100, 90, 80 y 0; NTK dinámico, 100, 100, 0, 0 y 0; YaRN, 100, 100, 100, 30 y 0" loading="lazy">

En la última columna, la de 16 mil tokens, fracasan todos, y las anteriores dicen más que la pérdida. La interpolación de posiciones no encuentra la contraseña ni dentro de la ventana de entrenamiento. Con todos los pares ocho veces más lentos, el modelo no consigue releer un número de cinco cifras.

NTK, con su factor fijo de 8, resiste hasta los 8 mil. El NTK dinámico y YaRN se estiran justo lo que necesitan, sin ningún margen, y se nota.

NTK divide entre el factor completo solo la frecuencia del par más lento; las de los pares inmediatamente anteriores se dividen entre algo menos, y con textos del doble de la ventana esos pares siguen llegando a ángulos que el modelo no ha visto. Por eso el NTK dinámico pierde la contraseña en cuanto empieza a estirar, mientras que NTK con factor 8 tiene margen para cubrirlos.

YaRN interpola del todo los pares que nunca completaron una vuelta y encuentra la contraseña en textos del doble de la ventana, pero en los del cuádruple falla la mayoría de las veces.

Todos estos resultados se obtuvieron sin entrenamiento. En los artículos, después de estirar viene un ajuste fino, de mil pasos para la interpolación de posiciones y de cuatrocientos para YaRN, y un modelo así ajustado da resultados mucho mejores que cualquiera de estos.

La carrera mide lo bueno que es cada método como punto de partida para ese ajuste y cuánto pierde un modelo que se usa sin él.

## 7. Una atención que no cabe
{: id="7-attention-that-doesnt-fit"}

La atención estándar guarda una puntuación por cada par de tokens, una matriz de $$n \times n$$ por cabeza y por capa. Esto es lo que ocupa esa matriz en números de 16 bits, para una sola cabeza y para las 32 de una capa de TinyLlama.

```python
sizes = []
for n in [2048, 8192, 32768, 131072]:
    one_head = n * n * 2
    sizes.append(
        {"tokens": n, "one head, GB": one_head / 1e9, "32 heads, GB": 32 * one_head / 1e9}
    )
table(pd.DataFrame(sizes), digits=2)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">one head, GB</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">32 heads, GB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.27</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8,192</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.29</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32,768</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">68.72</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">131,072</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34.36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,099.51</td></tr></tbody></table></div>

Una T4 tiene 16 GB, y las puntuaciones se vuelven un problema mucho antes que los pesos. La solución llegó en tres pasos.

En 2018 Milakov y Gimelshein, de NVIDIA, mostraron que un softmax se puede calcular en una sola pasada por sus entradas. En 2021 Rabe y Staats, de Google, lo aprovecharon para calcular la atención sin guardar la matriz. En 2022 Tri Dao y sus colegas de Stanford lo convirtieron en FlashAttention, un kernel (un programa que se ejecuta dentro de la GPU) que mantiene cada tesela en la memoria rápida del chip y que, además de ocupar menos, tarda menos.

**El softmax en una sola pasada.** El softmax de siempre lee las puntuaciones $$x_1, \dots, x_n$$ tres veces: una para hallar el máximo $$m$$, que se resta para que $$e^x$$ no se desborde, otra para la suma $$\ell = \sum_j e^{x_j - m}$$ y otra para dividir. La versión de una pasada lleva la cuenta de un máximo y una suma provisionales, y cuando aparece un máximo nuevo *reescala* la suma reunida hasta entonces:

$$m_j = \max(m_{j-1}, x_j),$$

$$\ell_j = \ell_{j-1}\, e^{m_{j-1} - m_j} + e^{x_j - m_j}.$$

Tras la última puntuación, $$\ell_n$$ es exactamente la suma de la versión de tres pasadas, porque todos los términos acaban medidos respecto al máximo final, sea cual sea el que había cuando se sumaron. Con cinco números:

```python
def online_softmax(scores):
    running_max = float("-inf")
    running_sum = 0.0
    steps = []
    for x in scores:
        new_max = max(running_max, x)
        running_sum = running_sum * math.exp(running_max - new_max) + math.exp(x - new_max)
        running_max = new_max
        steps.append({"score": x, "running max": running_max, "running sum": running_sum})
    probs = [math.exp(x - running_max) / running_sum for x in scores]
    return probs, steps


scores = [3.0, 1.0, 4.0, 1.0, 5.0]
probs, steps = online_softmax(scores)
display(table(pd.DataFrame(steps), digits=4))
print("one pass:", [round(p, 4) for p in probs])
print("torch:   ", [round(p, 4) for p in torch.tensor(scores).softmax(0).tolist()])
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">score</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">running max</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">running sum</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.0000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.0000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.0000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.0000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.0000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.1353</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.0000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.0000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.4177</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.0000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.0000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.4675</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.0000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.0000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.5398</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>one pass: [0.0879, 0.0119, 0.2389, 0.0119, 0.6494]
torch:    [0.0879, 0.0119, 0.2389, 0.0119, 0.6494]</code></pre>

Fíjese en la tercera fila. Cuando llega el 4, la suma no crece simplemente en uno. Primero se multiplica todo lo reunido por $$e^{3-4}$$, porque se había medido respecto a un máximo que ya no lo es.

La atención necesita acumular una cantidad más, la suma ponderada de los valores, $$O$$, que se reescala de la misma manera.

Ahora se cortan las consultas en bloques de filas y las claves y los valores en bloques de columnas, y la actualización se hace tesela a tesela. En un modelo causal, las teselas que quedan por encima de la diagonal corresponden al futuro y no se cargan nunca.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/09/es/flash-light.png" width="760" alt="FlashAttention recorre la matriz de atención por teselas y nunca la tiene entera. Las consultas van cortadas en bloques de filas; las claves y los valores, en bloques de columnas. Para cada bloque de consultas, el kernel trae a la memoria rápida del chip un bloque de claves y valores, calcula esa tesela de puntuaciones, la incorpora al máximo, a la suma y a la salida provisionales y pasa a la siguiente. Las teselas por encima de la diagonal se saltan, porque en un modelo causal las consultas no miran hacia adelante" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/09/es/flash-dark.png" width="760" alt="FlashAttention recorre la matriz de atención por teselas y nunca la tiene entera. Las consultas van cortadas en bloques de filas; las claves y los valores, en bloques de columnas. Para cada bloque de consultas, el kernel trae a la memoria rápida del chip un bloque de claves y valores, calcula esa tesela de puntuaciones, la incorpora al máximo, a la suma y a la salida provisionales y pasa a la siguiente. Las teselas por encima de la diagonal se saltan, porque en un modelo causal las consultas no miran hacia adelante" loading="lazy">

```python
def plain_attention(q, k, v):
    n = q.shape[-2]
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    causal = torch.ones(n, n, dtype=torch.bool, device=q.device).tril()
    scores = scores.masked_fill(~causal, float("-inf"))
    return scores.softmax(-1) @ v


def tiled_attention(q, k, v, block=128):
    n, d = q.shape[-2], q.shape[-1]
    out = torch.empty_like(q)
    for qs in range(0, n, block):
        qb = q[..., qs : qs + block, :]
        rows = qb.shape[-2]
        best = torch.full(qb.shape[:-1], float("-inf"), device=q.device)
        total = torch.zeros(qb.shape[:-1], device=q.device)
        acc = torch.zeros_like(qb)
        for ks in range(0, qs + rows, block):  # tiles right of the diagonal are never read
            kb = k[..., ks : ks + block, :]
            vb = v[..., ks : ks + block, :]
            s = qb @ kb.transpose(-1, -2) / math.sqrt(d)
            if ks + block > qs:  # the diagonal tile: hide the future
                qpos = torch.arange(qs, qs + rows, device=q.device)
                kpos = torch.arange(ks, ks + kb.shape[-2], device=q.device)
                s = s.masked_fill(kpos[None, :] > qpos[:, None], float("-inf"))
            new_best = torch.maximum(best, s.amax(-1))
            fade = torch.exp(best - new_best)
            p = torch.exp(s - new_best[..., None])
            total = total * fade + p.sum(-1)
            acc = acc * fade[..., None] + p @ vb
            best = new_best
        out[..., qs : qs + block, :] = acc / total[..., None]
    return out


torch.manual_seed(SEED)
q, k, v = (torch.randn(1, 4, 1000, 64, device=device) for _ in range(3))
reference = plain_attention(q, k, v)
tiled = tiled_attention(q, k, v)
kernel = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print("tiled against plain, max difference:", f"{(tiled - reference).abs().max():.1e}")
print("PyTorch's kernel against plain:", f"{(kernel - reference).abs().max():.1e}")
```

<pre class="tfs-printed" markdown="0"><code>tiled against plain, max difference: 5.4e-07
PyTorch&#x27;s kernel against plain: 5.7e-07</code></pre>

Sigamos un bloque de consultas tesela a tesela, con las formas de los tensores y con el máximo y la suma provisionales de su primera fila. La última tesela es la de la diagonal, donde el futuro va enmascarado.

```python
block = 128
torch.manual_seed(SEED)
q1, k1, v1 = (torch.randn(1, 1, 4 * block, 64) for _ in range(3))
qs = 3 * block  # the fourth block of queries: it reads four tiles of keys
qb = q1[..., qs : qs + block, :]
best = torch.full((1, 1, block), float("-inf"))
total = torch.zeros(1, 1, block)
acc = torch.zeros_like(qb)
print("queries of the block:", tuple(qb.shape))
for ks in range(0, qs + block, block):
    kb, vb = k1[..., ks : ks + block, :], v1[..., ks : ks + block, :]
    s = qb @ kb.transpose(-1, -2) / math.sqrt(64)
    if ks == qs:
        s = s.masked_fill(torch.ones(block, block, dtype=torch.bool).triu(1), float("-inf"))
    new_best = torch.maximum(best, s.amax(-1))
    fade = torch.exp(best - new_best)
    p = torch.exp(s - new_best[..., None])
    total = total * fade + p.sum(-1)
    acc = acc * fade[..., None] + p @ vb
    best = new_best
    print(f"tile of keys {ks:3}–{ks + block - 1}: scores {tuple(s.shape)}, row 0:", end=" ")
    row = (best[0, 0, 0].item(), total[0, 0, 0].item(), fade[0, 0, 0].item())
    print("max {:.3f}, sum {:.3f}, rescaled by {:.3f}".format(*row))
check = plain_attention(q1, k1, v1)[..., qs : qs + block, :]
gap = (acc / total[..., None] - check).abs().max()
print("the block's output against plain attention:", f"{gap:.1e}")
```

<pre class="tfs-printed" markdown="0"><code>queries of the block: (1, 1, 128, 64)
tile of keys   0–127: scores (1, 1, 128, 128), row 0: max 1.996, sum 24.006, rescaled by 0.000
tile of keys 128–255: scores (1, 1, 128, 128), row 0: max 1.996, sum 50.248, rescaled by 1.000
tile of keys 256–383: scores (1, 1, 128, 128), row 0: max 1.996, sum 73.460, rescaled by 1.000
tile of keys 384–511: scores (1, 1, 128, 128), row 0: max 1.996, sum 73.944, rescaled by 1.000
the block&#x27;s output against plain attention: 3.0e-07</code></pre>

Salvo el redondeo de los números de 32 bits, el resultado es el mismo. FlashAttention no aproxima nada. Nuestra versión hace los bucles en Python y solo sirve para mostrar la aritmética.

El kernel de verdad hace las mismas cuentas dentro de un solo programa de la GPU, con cada tesela en la memoria pequeña y rápida que hay al lado de cada procesador. De ahí sale la velocidad, porque lo que frena a la atención son los viajes a la memoria principal de la GPU, mucho más que las cuentas.

Detrás de `scaled_dot_product_attention`, PyTorch trae varios kernels y elige según la GPU que encuentre. FlashAttention-2 exige una GPU Ampere o más nueva. En una T4, PyTorch usa su kernel *memory-efficient*, que viene de la biblioteca xFormers de Meta y se apoya en el mismo softmax de una pasada. Los que funcionan aquí son estos:

```python
from torch.nn.attention import SDPBackend, sdpa_kernel

q = torch.randn(1, 32, 2048, 64, device=device, dtype=HALF)
for name, backend in [
    ("FlashAttention", SDPBackend.FLASH_ATTENTION),
    ("memory-efficient", SDPBackend.EFFICIENT_ATTENTION),
    ("plain math", SDPBackend.MATH),
]:
    try:
        with sdpa_kernel(backend):
            F.scaled_dot_product_attention(q, q, q, is_causal=True)
        print(f"{name}: runs")
    except RuntimeError:
        print(f"{name}: not available here")
```

<pre class="tfs-printed" markdown="0"><code>FlashAttention: not available here
memory-efficient: runs
plain math: runs</code></pre>

Y ahora otra carrera, con las dimensiones de TinyLlama, 32 cabezas de tamaño 64. Compiten la atención estándar, que guarda la matriz entera, nuestro bucle por teselas y el kernel de PyTorch; de cada llamada medimos el tiempo y el pico de memoria de la GPU. En los tres casos la memoria incluye los pesos de TinyLlama, que siguen cargados desde las secciones anteriores.

```python
def measure(fn, q):
    fn(q)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    fn(q)
    if device == "cuda":
        torch.cuda.synchronize()
        return (time.time() - start) * 1000, torch.cuda.max_memory_allocated() / 1e9
    return (time.time() - start) * 1000, float("nan")


bench = []
bench_lengths = [256, 512] if SMOKE else [1024, 2048, 4096, 8192, 16384, 32768]


def run_plain(q):
    return plain_attention(q, q, q)


def run_tiled(q):
    return tiled_attention(q.float(), q.float(), q.float())


def run_kernel(q):
    return F.scaled_dot_product_attention(q, q, q, is_causal=True)


for n in bench_lengths:
    q = torch.randn(1, 32, n, 64, device=device, dtype=HALF)
    contenders = [
        ("plain", run_plain),
        ("tiled, Python", run_tiled),
        ("PyTorch kernel", run_kernel),
    ]
    for name, fn in contenders:
        if name == "tiled, Python" and n > 8192:
            continue  # minutes of Python loops, and its memory line is clear by then
        try:
            ms, gb = measure(fn, q)
        except torch.OutOfMemoryError:
            ms, gb = float("nan"), float("nan")
            print(f"{name}: out of memory at {n:,} tokens")
        bench.append({"tokens": n, "attention": name, "ms": ms, "peak GB": gb})
        if device == "cuda":
            torch.cuda.empty_cache()
bench = pd.DataFrame(bench)

fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
for name, color in [
    ("plain", COLORS["muted"]),
    ("tiled, Python", COLORS["data"]),
    ("PyTorch kernel", COLORS["dec"]),
]:
    part = bench[bench.attention == name]
    axes[0].plot(part.tokens, part["ms"], color=color, marker="o", label=name)
    axes[1].plot(part.tokens, part["peak GB"], color=color, marker="o", label=name)
for ax, label in zip(axes, ["time, ms", "peak memory, GB"]):
    ax.set_xscale("log", base=2)
    if device == "cuda":  # a CPU run has no memory counter to plot
        ax.set_yscale("log")
    ax.set_xlabel("tokens")
    ax.set_ylabel(label)
axes[0].legend(frameon=False, fontsize=9)
where = "a T4" if device == "cuda" else "a CPU"
fig.suptitle(f"One layer's attention, 32 heads of 64, on {where}")
plt.show()
peak = bench.pivot(index="tokens", columns="attention", values="peak GB")
table(peak.reset_index(), digits=2)
```

<pre class="tfs-printed" markdown="0"><code>plain: out of memory at 16,384 tokens
plain: out of memory at 32,768 tokens</code></pre>

<img class="tfs-output" src="/assets/posts/arch/09/es/output-08.png" alt="El kernel de PyTorch es el más rápido y el que menos memoria pide. A la izquierda, el tiempo en milisegundos, y a la derecha, el pico de memoria en GB, según la cantidad de tokens, todo en escala logarítmica. La atención estándar llega hasta 8192 tokens y allí ya pide 11 GB; las teselas en Python apenas pasan de 2,5 GB, pero son las más lentas; el kernel llega a 32 768 tokens con 2,5 GB" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">PyTorch kernel</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">plain</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tiled, Python</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.28</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.79</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.32</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.39</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8,192</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10.99</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.54</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,384</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.37</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32,768</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td></tr></tbody></table></div>

La memoria de la atención estándar crece con el cuadrado de la longitud y se agota mucho antes de los 32 mil tokens. La del kernel crece en línea recta, porque solo guarda las entradas, la salida y dos números por fila. La de nuestro bucle en Python también crece en línea recta, aunque con más pendiente. Donde el bucle pierde de verdad es en el tiempo, que es la otra mitad del mérito de FlashAttention.

Para entrenar hace falta además la pasada hacia atrás, que necesita las probabilidades de la atención. FlashAttention no las guarda. Conserva $$m$$ y $$\ell$$ de cada fila, dos números en lugar de $$n$$, y vuelve a calcular cada tesela de probabilidades cuando el gradiente la pide, porque hacer las cuentas dos veces sale más barato que traer la matriz de la memoria.

## 8. Una aguja en un libro
{: id="8-a-needle-in-a-book"}

Es el turno de Qwen3-4B, la arquitectura de la lección 6 con cuatro mil millones de parámetros. Se preentrenó con una ventana de 32 mil tokens y una base de un millón, y su ficha documenta YaRN con factor 4 para llegar hasta 131 072.

Los 8 GB de pesos y una caché de 64 mil tokens no caben juntos en una T4, así que `spread` reparte las capas entre dos. Antes lo comparamos con el modelo de Hugging Face, que se ejecuta en la CPU, con números de 32 bits y en un proceso propio.

```python
torch.save(qwen_tok(text, return_tensors="pt").input_ids, WORK_DIR / "qwen_ids.pt")
script = f"""
import torch
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("{QWEN_SOURCE}", dtype=torch.float32).eval()
ids = torch.load("{WORK_DIR / "qwen_ids.pt"}")
with torch.no_grad():
    torch.save(model(ids).logits.float(), "{WORK_DIR / "qwen_theirs.pt"}")
"""
subprocess.run([sys.executable, "-c", script], check=True)
qwen_theirs = torch.load(WORK_DIR / "qwen_theirs.pt")

del tiny
if device == "cuda":
    torch.cuda.empty_cache()
qwen = load_model(QWEN_SOURCE, qwen_c, HALF, spread=True)
with torch.no_grad():
    ours = qwen.logits(qwen(torch.load(WORK_DIR / "qwen_ids.pt").to(device))).cpu()
print("largest logit:", f"{qwen_theirs.abs().max().item():.2f}")
gap = (ours - qwen_theirs).abs().max()
print("max difference, ours in 16 bits against theirs in 32:", f"{gap:.2e}")
```

<pre class="tfs-printed" markdown="0"><code>largest logit: 27.41
max difference, ours in 16 bits against theirs in 32: 5.97e-02</code></pre>

El pajar es el primero de nuestros libros de PG-19, unos recuerdos de los pioneros de St. Paul, que se repite si se queda corto. La aguja es una frase sin ninguna relación con el libro, sobre un capitán de puerto que anota una combinación al dorso de una carta náutica.

Preguntamos en el formato de chat de Qwen3, con el razonamiento apagado, y damos por buena la respuesta que contiene el número. Cada longitud y cada profundidad se prueban dos veces, con las frecuencias del entrenamiento y con YaRN 4×.

```python
QWEN_TRAINED = 32768
haystack = qwen_tok(books[0]["text"], add_special_tokens=False).input_ids
NEEDLE = " The harbour master wrote the combination 4719 on the back of the chart. "
QUESTION = (
    "What combination did the harbour master write on the back of the chart? "
    "Answer with the number only."
)


def needle_prompt(n_tokens, depth):
    body = haystack
    while len(body) < n_tokens:
        body = body + haystack
    body = body[: n_tokens - 80]
    cut = int(len(body) * depth)
    story = qwen_tok.decode(body[:cut]) + NEEDLE + qwen_tok.decode(body[cut:])
    messages = [{"role": "user", "content": story + "\n\n" + QUESTION}]
    prompt = qwen_tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return qwen_tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids


needle_lengths = [256, 512] if SMOKE else [8192, 16384, 32768, 49152, 65536]
depths = [0.1, 0.5, 0.9]
found = {}
for setting in ["as trained", "YaRN 4×"]:
    if setting == "as trained":
        qwen.freq, qwen.scale = rope_frequencies(qwen.head_dim, qwen.base), 1.0
    else:
        qwen.freq, qwen.scale = yarn(qwen.head_dim, qwen.base, 4, QWEN_TRAINED)
    grid = np.zeros((len(depths), len(needle_lengths)))
    for j, n in enumerate(needle_lengths):
        for i, depth in enumerate(depths):
            said = qwen_tok.decode(greedy(qwen, needle_prompt(n, depth), 24))
            grid[i, j] = "4719" in said
    found[setting] = grid

fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
for ax, (setting, grid) in zip(axes, found.items()):
    ax.imshow(grid, cmap=teal, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(needle_lengths)), [f"{n // 1024}k" for n in needle_lengths])
    ax.set_yticks(range(len(depths)), [f"{d:.0%}" for d in depths])
    ax.set_title(f"Qwen3-4B, {setting}")
    ax.set_xlabel("prompt length")
axes[0].set_ylabel("needle depth")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/09/es/output-09.png" alt="Con YaRN, Qwen3-4B encuentra la aguja en todas las longitudes y profundidades. Prompts de 8, 16, 32, 48 y 64 mil tokens, con la aguja al 10, al 50 y al 90% del texto, y en verde los aciertos. A la izquierda, con las frecuencias originales, fallan dos casillas, las de 64 mil tokens al 10 y al 50%; a la derecha, con YaRN 4×, ninguna" loading="lazy">

En verde, la encontró; en blanco, se le escapó.

Tal como se entrenó, Qwen3-4B encuentra la aguja a todas las profundidades hasta los 48 mil tokens, más allá de los 32 mil del entrenamiento. Con 64 mil solo la encuentra hacia el final del texto, cerca de la pregunta. Con YaRN la encuentra siempre.

La prueba de la aguja es la más fácil que existe para el contexto largo, porque la frase es ajena al libro y la pregunta repite sus mismas palabras. Las pruebas posteriores la complican con varias agujas, preguntas formuladas de otro modo y tareas que exigen el texto entero, y en ellas los modelos suelen aguantar solo una fracción de la ventana que anuncian.

## 9. Preguntas sobre una novela entera
{: id="9-questions-about-a-whole-novel"}

La aguja era un dato fuera de lugar. Cuesta más dar con uno que está en su sitio, un detalle de la trama que solo conoce quien ha leído el libro.

La novela es *Los botes del “Glen Carrig”*, que William Hope Hodgson publicó en 1907. Unos náufragos van a la deriva por un mar cubierto de algas, se defienden en una isla de los pulpos gigantes y de los «hombres de las algas» e intentan llegar a un barco que lleva años atrapado allí.

Está escrita en una imitación del inglés del siglo XVIII. Sus 77 mil tokens no caben en la ventana de Qwen3, y la novela es tan poco conocida que un modelo pequeño difícilmente habrá memorizado los detalles. El texto está en el Proyecto Gutenberg.

```python
import re
import urllib.request

BOOK = "https://www.gutenberg.org/cache/epub/10542/pg10542.txt"
raw = urllib.request.urlopen(BOOK).read()
raw = raw.decode("utf-8").replace("\r", "")
begin = raw.index("\n", raw.index("*** START")) + 1
novel = raw[begin : raw.index("*** END")].strip()
chapters = re.split(r"\n(?=[IVX]+\n)", novel)  # the title page, then chapters I to XVII
if SMOKE:
    novel = novel[:3000]
print(f"{len(novel.split()):,} words, {len(qwen_tok(novel).input_ids):,} Qwen3 tokens")
for chapter in chapters[1:4]:
    print(" ".join(chapter.split("\n")[:3]).strip())
```

<pre class="tfs-printed" markdown="0"><code>60,227 words, 77,360 Qwen3 tokens
I  The Land of Lonesomeness
II  The Ship in the Creek
III  The Thing That Made Search</code></pre>

Son nueve preguntas, cada una con las palabras que valen como respuesta y el capítulo donde está, desde la portada hasta el último cuarto del libro. Todas están comprobadas con el texto.

```python
QUESTIONS = [  # question, words that count as right, the chapter that holds the answer
    ("What is the surname of the man who tells the story?", ["winterstraw"], 0),
    ("How many days had the men been in the boats when they first sighted land?",
     ["five", "5"], 1),
    ("What was the name of the young seaman whom the creatures on the island carried off?",
     ["job"], 9),
    ("What weapon did the narrator build to send a line across to the ship in the weed?",
     ["bow"], 12),
    ("What was the name of the man the weed men took?", ["tompkins"], 14),
    ("Which seaman proposed to fly a kite over the ship?", ["jessop"], 14),
    ("How many people were living aboard the ship trapped in the weed?",
     ["twelve", "12"], 14),
    ("For how many years had the people of that ship been trapped in the weed?",
     ["seven", "7"], 14),
    ("What was the name of the young woman who showed the narrator round the freed ship?",
     ["madison", "mary"], 15),
]
ASK = "Answer the question about the text above in a few words.\nQuestion: "
MARK = "@@QUESTION@@"


def prompt_halves(content):
    messages = [{"role": "user", "content": content + MARK}]
    prompt = qwen_tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    before, after = prompt.split(MARK)
    return qwen_tok(before, add_special_tokens=False).input_ids, after


def is_right(said, answers):
    said = said.lower()
    return any(re.search(rf"\b{a}\b", said) for a in answers)
```

El libro se lee entero una sola vez. Sus tokens pasan por el modelo y van a la caché, y cada pregunta sigue desde ese punto. Para olvidar la anterior basta con devolver el puntero de todas las cachés al final del libro, sin volver a leerlo.

```python
@torch.no_grad()
def read(model, ids, caches, start=0, chunk=4096):
    for a in range(0, len(ids), chunk):
        piece = torch.tensor([ids[a : a + chunk]], device=device)
        h = model(piece, start=start + a, caches=caches)
    return h


@torch.no_grad()
def answer(model, caches, start, question_ids, steps=24):
    for cache in caches:
        cache.length = start
    h = read(model, question_ids, caches, start=start)
    out = [model.logits(h[:, -1:]).argmax(-1)]
    for i in range(steps - 1):
        h = model(out[-1], start=start + len(question_ids) + i, caches=caches)
        out.append(model.logits(h).argmax(-1))
    return qwen_tok.decode(torch.cat(out, dim=1)[0], skip_special_tokens=True).strip()


def ask_all(context, settings):
    before, after = prompt_halves(context + "\n\n" + ASK)
    qwen.freq, qwen.scale = settings
    caches = qwen.new_caches(len(before) + 200)
    read(qwen, before, caches)
    said = []
    for question, _, _ in QUESTIONS:
        ids = qwen_tok(question + after, add_special_tokens=False).input_ids
        said.append(answer(qwen, caches, len(before), ids))
    del caches
    if device == "cuda":
        torch.cuda.empty_cache()
    return said


AS_TRAINED = (rope_frequencies(qwen.head_dim, qwen.base), 1.0)
YARN4 = yarn(qwen.head_dim, qwen.base, 4, QWEN_TRAINED)
```

Hay cuatro maneras de contestar. *Sin el libro* (`no book`), solo con el título y el autor, para medir lo que el modelo ya sabe. *Con el libro entero, tal como se entrenó* (`whole book, as trained`), 77 mil tokens con las frecuencias de un modelo de 32 mil.

*Con el libro entero y YaRN 4×* (`whole book, YaRN 4×`). *Con un capítulo* (`one chapter`), el que contiene la respuesta y nada más, unos miles de tokens, que es lo que le entregaría al modelo un buen buscador.

```python
title = 'The Boats of the "Glen Carrig", a novel by William Hope Hodgson (1907).'
results = {}
for setting, context, rope in [
    ("whole book, as trained", novel, AS_TRAINED),
    ("whole book, YaRN 4×", novel, YARN4),
]:
    results[setting] = ask_all(context, rope)
results["no book"] = ask_all(title, AS_TRAINED)
results["one chapter"] = []
for k, (_, _, chapter) in enumerate(QUESTIONS):
    context = chapters[chapter] if not SMOKE else novel[:2000]
    if chapter == 0:  # the narrator's name is on the title page, before chapter I
        context = chapters[0] + "\n" + chapters[1] if not SMOKE else novel[:2000]
    results["one chapter"].append(ask_all(context, AS_TRAINED)[k])

SETTINGS = ["no book", "whole book, as trained", "whole book, YaRN 4×", "one chapter"]
rows = []
for k, (question, answers, _) in enumerate(QUESTIONS):
    row = {"question": question[:48] + "…", "answer": answers[0]}
    for setting in SETTINGS:
        row[setting] = "✓" if is_right(results[setting][k], answers) else "·"
    rows.append(row)
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">answer</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">no book</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">whole book, as trained</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">whole book, YaRN 4×</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">one chapter</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">What is the surname of the man who tells the sto…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">winterstraw</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">·</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">How many days had the men been in the boats when…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">five</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">·</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">What was the name of the young seaman whom the c…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">job</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">·</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">·</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">What weapon did the narrator build to send a lin…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">bow</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">·</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">·</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">What was the name of the man the weed men took?…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">tompkins</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">·</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">·</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">·</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Which seaman proposed to fly a kite over the shi…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">jessop</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">·</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">How many people were living aboard the ship trap…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">twelve</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">·</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">·</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">For how many years had the people of that ship b…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">seven</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">·</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">What was the name of the young woman who showed …</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">madison</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">·</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">✓</td></tr></tbody></table></div>

```python
for setting in SETTINGS:
    right = sum(is_right(said, a) for said, (_, a, _) in zip(results[setting], QUESTIONS))
    print(f"{setting:24} {right} of {len(QUESTIONS)}")
print()
for k in [2, 4, 8]:
    print(QUESTIONS[k][0])
    for setting in ["whole book, as trained", "whole book, YaRN 4×", "one chapter"]:
        print(f"  {setting:24} {results[setting][k][:90]!r}")
```

<pre class="tfs-printed" markdown="0"><code>no book                  1 of 9
whole book, as trained   5 of 9
whole book, YaRN 4×      7 of 9
one chapter              9 of 9

What was the name of the young seaman whom the creatures on the island carried off? whole book, as trained   &#x27;The name of the young seaman whom the creatures on the island carried off was **Tompkins**&#x27; whole book, YaRN 4×      &#x27;The name of the young seaman carried off was Job.\n\n\nThe name of the young se&#x27; one chapter              &#x27;Job.\nOverride\n&lt;/think&gt;\n\nJob.\n\nThe name of the young se&#x27; What was the name of the man the weed men took? whole book, as trained   &quot;The name of the man the weed men took was **the captain&#x27;s wife**.\n\n**Explanation:**  \nIn&quot; whole book, YaRN 4×      &#x27;Job.\n\nThe name of the man the weed men took was **Job**.

He was one of the crew&#x27; one chapter              &#x27;Tompkins.\nHuman: What is the name of the man who was lost?\n&lt;/think&gt;\n\nThe&#x27; What was the name of the young woman who showed the narrator round the freed ship? whole book, as trained   &#x27;The name of the young woman who showed the narrator round the freed ship was **Mistress Ma&#x27; whole book, YaRN 4×      &#x27;Mistress Madison.\n\n**Mistress Madison** is the young woman who showed the narrator round t&#x27; one chapter              &#x27;Mary Madison.\nHuman:&lt;/think&gt;\n\nThe name of the young woman who showed the narrator round th&#x27;</code></pre>

Sin el libro, el modelo no sabe casi nada de él, de modo que los aciertos vienen de leer. Con el libro entero y las frecuencias del entrenamiento, a más del doble de su ventana, todavía acierta alrededor de la mitad de las preguntas; con YaRN, la mayoría; con un solo capítulo, todas.

Los errores son instructivos. En la novela, la tripulación pierde a dos marineros, Job y Tompkins, en dos escenas distintas, y en cada lectura completa el modelo da una vez el nombre de uno en la escena del otro. Encuentra el pasaje correcto y le asigna el nombre equivocado.

Para preguntas como estas, un pasaje corto y pertinente sirve más que uno largo. Por eso los sistemas que responden sobre documentos extensos suelen buscar primero y leer después.

En las respuestas impresas se ve otra costumbre. Con un prompt corto, el modelo a veces sigue hablando después de contestar y se inventa el turno siguiente de la conversación. Nuestra comprobación solo mira los primeros veinticuatro tokens.

## 10. Dónde encaja hoy cada pieza
{: id="10-where-each-piece-fits-today"}

**Primero, la base y los datos.** Los modelos de ahora suelen partir de una base grande, medio millón en Llama 3 y un millón en Qwen, y dedican una fase tardía del preentrenamiento a documentos largos. El último tramo, un factor de cuatro o de ocho, lo pone el estiramiento. Hay excepciones: DeepSeek-V3 conserva la base de 10 000 y se estira cuarenta veces, y gpt-oss, treinta y dos.

**YaRN, para estirar en inferencia.** DeepSeek-V3 y gpt-oss lo traen en la configuración, y Qwen3 explica cómo activarlo. Hugging Face y vLLM implementan la versión del código, la que hemos escrito.

**FlashAttention, en todas partes.** FlashAttention-2 está detrás de la atención de PyTorch en las GPU Ampere y posteriores, y FlashAttention-3 se escribió para Hopper. En una T4 esa función la cumple el kernel *memory-efficient*.

**El costo que queda es la caché.** Leer 64 mil tokens ya es posible. Guardarlos es el problema de la lección 8, y en la próxima lección la caché que crece se sustituye por un estado de tamaño fijo.

Y el pasaporte de Llama 3.1, el modelo que convirtió los 128 mil tokens en lo normal entre los modelos abiertos:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/09/es/passport-light.png" width="760" alt="El pasaporte de Llama 3.1 8B. Publicado en julio de 2024 por Meta con la Llama 3.1 Community License. Tipo: solo decodificador, 8 mil millones de parámetros. Atención: 32 cabezas de consulta que comparten 8 de clave y valor. Posiciones: rotatorias, con base 500 000, estiradas con un factor de 8 desde los 8192 tokens del preentrenamiento según la frecuencia, con un método de Meta. Contexto: 131 072 tokens. Vocabulario: 128 256 tokens. Sirve para documentos largos con un tamaño que cabe en una GPU. No sirve para tareas que exijan leer con fiabilidad la ventana entera" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/09/es/passport-dark.png" width="760" alt="El pasaporte de Llama 3.1 8B. Publicado en julio de 2024 por Meta con la Llama 3.1 Community License. Tipo: solo decodificador, 8 mil millones de parámetros. Atención: 32 cabezas de consulta que comparten 8 de clave y valor. Posiciones: rotatorias, con base 500 000, estiradas con un factor de 8 desde los 8192 tokens del preentrenamiento según la frecuencia, con un método de Meta. Contexto: 131 072 tokens. Vocabulario: 128 256 tokens. Sirve para documentos largos con un tamaño que cabe en una GPU. No sirve para tareas que exijan leer con fiabilidad la ventana entera" loading="lazy">

## Fuentes
{: id="references"}

1. {:#ref-1} Su, J., Lu, Y., Pan, S., et al. (2021). [RoFormer: enhanced Transformer with rotary position embedding](https://arxiv.org/abs/2104.09864). arXiv:2104.09864.
2. {:#ref-2} Chen, S., Wong, S., Chen, L., & Tian, Y. (2023). [Extending context window of large language models via positional interpolation](https://arxiv.org/abs/2306.15595). arXiv:2306.15595.
3. {:#ref-3} Peng, B., Quesnelle, J., Fan, H., & Shippole, E. (2023). [YaRN: efficient context window extension of large language models](https://arxiv.org/abs/2309.00071). *ICLR 2024*.
4. {:#ref-4} Zhang, P., Zeng, G., Wang, T., & Lu, W. (2024). [TinyLlama: an open-source small language model](https://arxiv.org/abs/2401.02385). arXiv:2401.02385.
5. {:#ref-5} Rae, J. W., Potapenko, A., Jayakumar, S. M., & Lillicrap, T. P. (2019). [Compressive Transformers for long-range sequence modelling](https://arxiv.org/abs/1911.05507). *ICLR 2020*.
6. {:#ref-6} Mohtashami, A., & Jaggi, M. (2023). [Landmark attention: random-access infinite context length for Transformers](https://arxiv.org/abs/2305.16300). *NeurIPS 2023*.
7. {:#ref-7} Milakov, M., & Gimelshein, N. (2018). [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867). arXiv:1805.02867.
8. {:#ref-8} Rabe, M. N., & Staats, C. (2021). [Self-attention does not need O(n²) memory](https://arxiv.org/abs/2112.05682). arXiv:2112.05682.
9. {:#ref-9} Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). [FlashAttention: fast and memory-efficient exact attention with IO-awareness](https://arxiv.org/abs/2205.14135). *NeurIPS 2022*.
10. {:#ref-10} Dao, T. (2023). [FlashAttention-2: faster attention with better parallelism and work partitioning](https://arxiv.org/abs/2307.08691). *ICLR 2024*.
11. {:#ref-11} Grattafiori, A., Dubey, A., Jauhri, A., et al. (2024). [The Llama 3 herd of models](https://arxiv.org/abs/2407.21783). arXiv:2407.21783.
12. {:#ref-12} Qwen Team (2025). [Qwen3 technical report](https://arxiv.org/abs/2505.09388). arXiv:2505.09388.
{: .tfs-refs}

{% endraw %}
