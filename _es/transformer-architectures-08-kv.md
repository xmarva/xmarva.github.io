---
layout: post
lang: es
permalink: /es/blog/2026/transformer-architectures-08-kv/
title: "Cuánto cuesta la caché KV y cómo la abarata DeepSeek"
date: 2026-09-10 17:00:00
last_updated: 2026-11-08
description: "Cuánta memoria gasta un token en la caché de diez modelos, y la atención latente de DeepSeek escrita desde cero, con MiniCPM3-4B y mediciones en una T4."
tags: [transformer-architectures, kv-cache, mla, multi-head-latent-attention, deepseek, gqa, minicpm3, llm]
categories: machine-learning
thumbnail: /assets/posts/arch/08/es/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/08/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Arquitecturas Transformer, de BERT a la difusión</strong> · lección 8 de 15 · <a href="/teaching/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-08-kv-cache-and-mla">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a08_kv.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">código en GitHub</a></p>

En una conversación con un modelo de lenguaje, cada token que el modelo lee deja una clave y un valor en cada una de las capas, y ahí se quedan hasta que la conversación termina.

En la lección 6 calculamos cuánta memoria ocupan y vimos las dos primeras maneras de reducirla. Una es que varias cabezas de consulta compartan claves y valores; la otra, que una parte de las capas atienda solo a los tokens más cercanos.

La tercera la presentó DeepSeek en 2024 y consiste en no guardar ni claves ni valores. De cada token se guarda un vector corto, el *latente*, con el que se calculan, cuando hacen falta, la clave y el valor de cualquier cabeza.

DeepSeek-V3 tiene 128 cabezas de consulta y 61 capas, y aun así un token ocupa en su caché más o menos la mitad que en la de Llama 3.1 8B, un modelo ochenta veces más pequeño. El truco se llama *atención latente multicabeza* (multi-head latent attention, MLA), y a él está dedicada la mayor parte de esta lección.

Vamos a escribirla desde cero, a averiguar por qué tiene que tratar las posiciones aparte, a cargar un modelo pequeño construido con ella y a medir en una T4 cuánto ahorra y cuánto cuesta.

Después intentaremos convertir el Qwen3 de la lección 6 en un modelo latente sin entrenarlo, y veremos dos recursos que sirven para cualquier modelo: gastar menos bits en cada número y organizar la caché como si fuera memoria virtual.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/08/es/hero-light.png" width="760" alt="Lo que deja un token en la caché de una capa según el tipo de atención. Las barras están a escala, para 32 cabezas de 128 números. La atención multicabeza guarda una clave y un valor por cabeza, 8192 números. La de consultas agrupadas, con 8 grupos, guarda una clave y un valor por grupo, 2048. La latente guarda un vector comprimido de 512 números y una pequeña clave rotatoria de 64, y con esos 576 reconstruye la clave y el valor de cada cabeza. La multiconsulta, con una sola clave y un solo valor para todas las cabezas, guarda 256" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/08/es/hero-dark.png" width="760" alt="Lo que deja un token en la caché de una capa según el tipo de atención. Las barras están a escala, para 32 cabezas de 128 números. La atención multicabeza guarda una clave y un valor por cabeza, 8192 números. La de consultas agrupadas, con 8 grupos, guarda una clave y un valor por grupo, 2048. La latente guarda un vector comprimido de 512 números y una pequeña clave rotatoria de 64, y con esos 576 reconstruye la clave y el valor de cada cabeza. La multiconsulta, con una sola clave y un solo valor para todas las cabezas, guarda 256" loading="lazy">

**Qué vamos a hacer**

1. Calcular cuánto cuesta un token en la caché de diez modelos y cuántas conversaciones caben, con cada una de esas cachés, en una T4.
2. Escribir la atención latente multicabeza en sus dos formas, la que reconstruye claves y valores y la que no los reconstruye nunca, y comprobar que dan el mismo resultado.
3. Ver con números por qué las posiciones rotatorias hacen fallar la segunda forma y cómo lo resuelve DeepSeek.
4. Escribir MiniCPM3-4B, un modelo con atención latente que cabe en una T4, cargar sus pesos oficiales y obtener los mismos resultados que con Hugging Face.
5. Medir qué contexto cabe con una caché latente y cuál con una de claves y valores reconstruidos, y cuánto tarda cada token generado en un caso y en otro.
6. Convertir el Qwen3 de la lección 6 en un modelo latente, de dos maneras y sin entrenarlo, y cuantizar su caché a menos bits.

**Qué hace falta**: una GPU. En Kaggle, *Settings → Accelerator → GPU*; en Colab, *Runtime → Change runtime type → T4 GPU*. El notebook descarga MiniCPM3-4B (8 GB) y Qwen3-0.6B (1,5 GB), y en una T4 termina en unos diez minutos.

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
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
HALF = torch.float16 if device == "cuda" else torch.float32  # 16-bit matmuls crawl on a CPU
assert device == "cuda" or SMOKE, "This lesson runs a 4B model: use a GPU"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Lo que cuesta un token
{: id="1-what-a-token-costs"}

En los modelos de la lección 6, el costo de un token sale de una multiplicación: dos (una clave y un valor) por el número de capas $$L$$, por las cabezas de clave y valor $$n_{kv}$$, por el tamaño de cada cabeza $$d_h$$ y por los bytes que ocupa cada número, $$b$$.

$$\text{bytes por token} = 2 \cdot L \cdot n_{kv} \cdot d_h \cdot b.$$

Un modelo con atención latente guarda en cada capa un vector comprimido de $$d_c$$ números y una clave rotatoria de $$d_h^R$$ números, la misma para todas las cabezas:

$$\text{bytes por token} = (d_c + d_h^R) \cdot L \cdot b.$$

Hagamos la cuenta para diez modelos a partir de sus configuraciones, como si todas las capas guardaran la caché completa:

```python
CACHE_MODELS = [  # repository, name; Llama and Gemma from Unsloth's public copies
    ("unsloth/Meta-Llama-3.1-8B", "Llama 3.1 8B"),
    ("mistralai/Mistral-7B-v0.1", "Mistral 7B"),
    ("Qwen/Qwen3-8B", "Qwen3 8B"),
    ("unsloth/gemma-3-27b-pt", "Gemma 3 27B"),
    ("deepseek-ai/deepseek-llm-67b-base", "DeepSeek 67B"),
    ("deepseek-ai/DeepSeek-V2-Lite", "DeepSeek-V2-Lite"),
    ("deepseek-ai/DeepSeek-V2", "DeepSeek-V2"),
    ("deepseek-ai/DeepSeek-V3", "DeepSeek-V3"),
    ("moonshotai/Kimi-K2-Instruct", "Kimi K2"),
    ("openbmb/MiniCPM3-4B", "MiniCPM3 4B"),
]


def read_config(repo):
    with open(hf_hub_download(repo, "config.json")) as f:
        c = json.load(f)
    return c.get("text_config", c)


def cache_elements(c):
    """Numbers kept per token, all layers."""
    layers = c["num_hidden_layers"]
    if c.get("kv_lora_rank"):
        return (c["kv_lora_rank"] + c["qk_rope_head_dim"]) * layers
    head = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    return 2 * layers * c.get("num_key_value_heads", c["num_attention_heads"]) * head


configs = {name: read_config(repo) for repo, name in CACHE_MODELS}
CHAT = 8192  # tokens in one conversation
rows = []
for _, name in CACHE_MODELS:
    c = configs[name]
    per_token = cache_elements(c) * 2  # 16-bit numbers
    latent = bool(c.get("kv_lora_rank"))
    rows.append(
        {
            "model": name,
            "layers": c["num_hidden_layers"],
            "query heads": c["num_attention_heads"],
            "kept per layer": (
                f"latent {c['kv_lora_rank']} + rope {c['qk_rope_head_dim']}"
                if latent
                else f"{c.get('num_key_value_heads', c['num_attention_heads'])} kv heads"
            ),
            "KiB per token": per_token / 1024,
            "GB per 8k chat": per_token * CHAT / 1e9,
            "8k chats in 10 GB": int(10e9 // (per_token * CHAT)),
        }
    )
budget = pd.DataFrame(rows)
table(budget, digits=1)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">layers</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">query heads</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">kept per layer</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">KiB per token</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">GB per 8k chat</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">8k chats in 10 GB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Llama 3.1 8B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 kv heads</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Mistral 7B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 kv heads</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3 8B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 kv heads</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">144.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Gemma 3 27B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">62</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">16 kv heads</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">496.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DeepSeek 67B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 kv heads</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">380.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DeepSeek-V2-Lite</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">latent 512 + rope 64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30.4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">39</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DeepSeek-V2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">latent 512 + rope 64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">67.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DeepSeek-V3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">latent 512 + rope 64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">68.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Kimi K2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">latent 512 + rope 64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">68.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MiniCPM3 4B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">62</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">latent 256 + rope 32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34.9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34</td></tr></tbody></table></div>

Las diferencias son grandes, aunque los modelos densos de la lección 6 andan muy cerca unos de otros. Gemma 3 27B resulta el más caro solo porque contamos enteras todas sus capas. Las locales guardan únicamente una ventana, como vimos en esa lección, y en la práctica la caché de Gemma es mucho menor.

Los modelos latentes son de otra categoría. DeepSeek-V3, con sus 128 cabezas de consulta y sus 61 capas, guarda por token cerca de la mitad que Llama 3.1 8B, y MiniCPM3, la cuarta parte.

DeepSeek anuncia una cifra más vistosa, una caché «reducida en un 93,3%» frente a la de DeepSeek 67B. Según nuestra cuenta, hecha con las configuraciones, la atención latente por sí sola reduce la caché en unas cuatro quintas partes. Lo que falta hasta el 93,3% sale de guardar la caché con unos seis bits por número, detalle que el artículo menciona varias secciones más adelante.

Los 10 GB de la última columna son, más o menos, lo que queda libre en una T4 cuando tiene cargado un modelo de 3 mil millones de parámetros en números de 16 bits. Esa columna dice, por tanto, cuántas personas podrían conversar a la vez con un modelo así si tuviera la caché de cada una de estas arquitecturas.

## 2. La atención latente
{: id="2-latent-attention"}

El artículo de DeepSeek-V2 describe esta atención en una docena de ecuaciones<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: DeepSeek-AI (2024). DeepSeek-V2: a strong, economical, and efficient mixture-of-experts language model. arXiv:2405.04434.">1</a>]</sup>. Para un token con estado oculto $$h_t$$, las claves y los valores de todas las cabezas salen de un único vector comprimido:

$$c_t^{KV} = W^{DKV} h_t,$$

$$k_t^C = W^{UK} c_t^{KV}, \qquad v_t^C = W^{UV} c_t^{KV},$$

donde $$c_t^{KV}$$ tiene $$d_c$$ números, muchos menos que los $$2 n_h d_h$$ de las claves y los valores a los que sustituye. «MLA solo necesita guardar en la caché $$c_t^{KV}$$», escriben los autores, y todavía van más lejos: «como $$W^{UK}$$ puede absorberse en $$W^Q$$, y $$W^{UV}$$ en $$W^O$$, ni siquiera tenemos que calcular las claves y los valores para la atención».

La absorción se explica con una línea de álgebra. En una cabeza cualquiera, la puntuación de la consulta $$q_t$$ frente a la clave $$k_j = W^{UK} c_j$$ es

$$q_t^\top k_j = q_t^\top W^{UK} c_j = \big((W^{UK})^\top q_t\big)^\top c_j,$$

así que nos ahorramos reconstruir una clave por cada token guardado. Basta con llevar la consulta al espacio latente, una sola vez, y compararla allí con los latentes de la caché. A la salida ocurre lo mismo. Una mezcla de valores es $$W^{UV}$$ por una mezcla de latentes, de modo que $$W^{UV}$$ se puede aplicar después de la mezcla o incorporar a la proyección de salida.

Las posiciones se tratan por separado, y en la sección 3 se verá por qué. Cada cabeza recibe unas cuantas dimensiones adicionales de consulta y todas comparten una clave adicional, $$k_t^R$$; RoPE solo gira estos añadidos. En la caché quedan $$c_t^{KV}$$ y $$k_t^R$$. Escribamos la capa de modo que los mismos pesos sirvan para las dos formas:

```python
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * x32.to(self.weight.dtype)


def rotate(x, cos, sin):
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos.to(x.dtype) + rotated * sin.to(x.dtype)


class LatentCache:
    """What latent attention keeps per token: the latent and the shared rotary key."""

    def __init__(self):
        self.c, self.k_rope = None, None

    def add(self, c, k_rope):
        if self.c is not None:
            c, k_rope = (
                torch.cat([self.c, c], dim=1),
                torch.cat([self.k_rope, k_rope], dim=2),
            )
        self.c, self.k_rope = c, k_rope
        return c, k_rope

    def bytes(self):
        return (
            self.c.numel() * self.c.element_size()
            + self.k_rope.numel() * self.k_rope.element_size()
        )


class ExpandedCache:
    """What a plain cache would keep: every head's key and value, rebuilt."""

    def __init__(self):
        self.k, self.v = None, None

    def add(self, k, v):
        if self.k is not None:
            k, v = torch.cat([self.k, k], dim=2), torch.cat([self.v, v], dim=2)
        self.k, self.v = k, v
        return k, v

    def bytes(self):
        return (
            self.k.numel() * self.k.element_size() + self.v.numel() * self.v.element_size()
        )


class MLA(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, self.heads = c["hidden_size"], c["num_attention_heads"]
        self.nope, self.rope = c["qk_nope_head_dim"], c["qk_rope_head_dim"]
        self.v_dim = (
            c.get("v_head_dim") or d // self.heads
        )  # MiniCPM3's config leaves it out
        self.rank = c["kv_lora_rank"]
        q_rank = c["q_lora_rank"]
        eps = c.get("rms_norm_eps", 1e-5)
        self.q_a_proj = nn.Linear(d, q_rank, bias=False)  # queries are compressed too
        self.q_a_layernorm = RMSNorm(q_rank, eps)
        self.q_b_proj = nn.Linear(q_rank, self.heads * (self.nope + self.rope), bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(
            d, self.rank + self.rope, bias=False
        )  # c and k_rope
        self.kv_a_layernorm = RMSNorm(self.rank, eps)
        self.kv_b_proj = nn.Linear(
            self.rank, self.heads * (self.nope + self.v_dim), bias=False
        )
        self.o_proj = nn.Linear(self.heads * self.v_dim, d, bias=False)
        self.scale = (self.nope + self.rope) ** -0.5

    def queries(self, x, cos, sin):
        b, t, _ = x.shape
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))
        q = q.view(b, t, self.heads, self.nope + self.rope).transpose(1, 2)
        q_nope, q_rope = q.split([self.nope, self.rope], dim=-1)
        return q_nope, rotate(q_rope, cos, sin)

    def latents(self, x, cos, sin):
        b, t, _ = x.shape
        c, k_rope = self.kv_a_proj_with_mqa(x).split([self.rank, self.rope], dim=-1)
        k_rope = rotate(k_rope.view(b, t, 1, self.rope).transpose(1, 2), cos, sin)
        return self.kv_a_layernorm(c), k_rope  # b x t x rank, and b x 1 x t x rope

    def up(self):
        """W_UK and W_UV, one block per head: heads x (nope + v) x rank."""
        return self.kv_b_proj.weight.view(self.heads, self.nope + self.v_dim, self.rank)

    def expand(self, c, k_rope):
        b, t, _ = c.shape
        kv = (
            self.kv_b_proj(c).view(b, t, self.heads, self.nope + self.v_dim).transpose(1, 2)
        )
        k_nope, v = kv.split([self.nope, self.v_dim], dim=-1)
        k = torch.cat([k_nope, k_rope.expand(-1, self.heads, -1, -1)], dim=-1)
        return k, v

    def forward(self, x, cos, sin, mask, cache=None, absorb=False):
        b, t, _ = x.shape
        q_nope, q_rope = self.queries(x, cos, sin)
        c, k_rope = self.latents(x, cos, sin)
        if isinstance(cache, ExpandedCache):
            k, v = cache.add(*self.expand(c, k_rope))
        else:
            if cache is not None:
                c, k_rope = cache.add(c, k_rope)
            if not absorb:  # rebuild every head's keys and values, then ordinary attention
                k, v = self.expand(c, k_rope)
        if absorb:  # score against the latents themselves; keys and values are never built
            w_uk, w_uv = self.up().split([self.nope, self.v_dim], dim=1)
            q_latent = torch.einsum("bhtn,hnr->bhtr", q_nope, w_uk)
            scores = (
                q_latent @ c.unsqueeze(1).transpose(-1, -2)
                + q_rope @ k_rope.transpose(-1, -2)
            ) * self.scale
            weights = scores.float().masked_fill(~mask, float("-inf")).softmax(dim=-1)
            mixed = weights.to(c.dtype) @ c.unsqueeze(1)  # b x heads x t x rank
            out = torch.einsum("bhtr,hvr->bhtv", mixed, w_uv)
        else:
            q = torch.cat([q_nope, q_rope], dim=-1)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale)
        return self.o_proj(out.transpose(1, 2).reshape(b, t, -1))
```

Pasemos los mismos datos dos veces por una capa con pesos aleatorios, primero reconstruyendo claves y valores y luego absorbiendo las matrices que los reconstruyen. La salida tiene que ser la misma. En números de 32 bits lo es, salvo por el orden de las sumas:

```python
def rope_tables(positions, dim, theta=10000.0, factors=None):
    exponents = torch.arange(0, dim, 2, device=positions.device).float() / dim
    inv_freq = 1.0 / theta**exponents
    if factors is not None:  # MiniCPM3's long-context RoPE stretches each frequency
        inv_freq = inv_freq / torch.tensor(
            factors, device=positions.device, dtype=torch.float
        )
    angles = positions.float()[..., None] * inv_freq
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos()[:, None], angles.sin()[:, None]


small = {
    "hidden_size": 256,
    "num_attention_heads": 8,
    "qk_nope_head_dim": 32,
    "qk_rope_head_dim": 16,
    "v_head_dim": 32,
    "kv_lora_rank": 64,
    "q_lora_rank": 96,
}
torch.manual_seed(0)
layer = MLA(small)
for p in layer.parameters():
    nn.init.normal_(p, std=0.08) if p.dim() > 1 else None
x = torch.randn(2, 40, 256)
cos, sin = rope_tables(torch.arange(40)[None], 16)
causal = torch.ones(40, 40, dtype=torch.bool).tril()
with torch.no_grad():
    rebuilt = layer(x, cos, sin, causal)
    absorbed = layer(x, cos, sin, causal, absorb=True)
print("max difference:", f"{(rebuilt - absorbed).abs().max().item():.2e}")
heads, head = small["num_attention_heads"], small["qk_nope_head_dim"]
per_token = {
    "rebuilt keys and values": heads
    * (head + small["qk_rope_head_dim"] + small["v_head_dim"]),
    "latent and rotary key": small["kv_lora_rank"] + small["qk_rope_head_dim"],
}
print("numbers cached per token per layer:", per_token)
```

<pre class="tfs-printed" markdown="0"><code>max difference: 9.24e-07
numbers cached per token per layer: {&#x27;rebuilt keys and values&#x27;: 640, &#x27;latent and rotary key&#x27;: 80}</code></pre>

Esa diferencia es puro redondeo. La forma absorbida no aproxima nada: hace las mismas operaciones en otro orden, y lo único que cambia es lo que hay que guardar.

En esta capa de juguete, las claves y los valores reconstruidos ocupan ocho veces lo que el latente con su clave rotatoria. En un modelo de verdad la proporción es mayor, porque a cada latente le corresponden más cabezas, y más anchas.

## 3. Por qué las posiciones necesitan dimensiones propias
{: id="3-why-positions-need-their-own-dimensions"}

Con posiciones rotatorias, la clave del token $$j$$ deja de ser $$W^{UK} c_j$$ y pasa a ser $$R_j W^{UK} c_j$$, donde $$R_j$$ es un giro cuyo ángulo depende de $$j$$. La consulta también gira, con $$R_t$$, y la puntuación se convierte en

$$q_t^\top R_t^\top R_j W^{UK} c_j,$$

donde la matriz que separa la consulta del latente depende ya de las dos posiciones, y no hay manera de incorporarla a la consulta de una vez por todas. DeepSeek lo explica así: «entre $$W^Q$$ y $$W^{UK}$$ quedará una matriz de RoPE ligada al token que se está generando, y la multiplicación de matrices no cumple la propiedad conmutativa. Por eso, durante la inferencia tenemos que volver a calcular las claves de todos los tokens del prefijo». Su remedio fue sacar el giro de la parte comprimida y darle unas pocas dimensiones propias. De ahí vienen la consulta y la clave rotatorias *desacopladas* que ya tiene nuestra capa.

El fallo se ve enseguida. Hagamos lo que parece más natural, girar las claves reconstruidas a partir de los latentes, e intentemos absorber de todos modos:

```python
torch.manual_seed(1)
t, r, dh = 32, 64, 32
w_uk = torch.randn(dh, r) / math.sqrt(r)
latents = torch.randn(t, r)
query = torch.randn(dh)
cos1, sin1 = rope_tables(torch.arange(t)[None], dh)
keys = rotate((latents @ w_uk.T)[None, None], cos1, sin1)[
    0, 0
]  # rotated after the up-projection
q_rot = rotate(query.expand(1, 1, t, dh), cos1[:, :, -1:], sin1[:, :, -1:])[0, 0, 0]
honest = keys @ q_rot  # the scores the model needs, for the query at the last position
absorbed_scores = latents @ (w_uk.T @ q_rot)  # absorb W_UK as if no rotation sat between
without_rope = latents @ (w_uk.T @ query)
print(
    "scores with rotated keys vs absorbed:  max difference",
    f"{(honest - absorbed_scores).abs().max().item():.2f}",
)
print(
    "the same without RoPE:                  max difference",
    f"{((latents @ w_uk.T) @ query - without_rope).abs().max().item():.2e}",
)
```

<pre class="tfs-printed" markdown="0"><code>scores with rotated keys vs absorbed:  max difference 15.72
the same without RoPE:                  max difference 3.34e-06</code></pre>

Si se absorbe pasando por alto el giro, las puntuaciones no se parecen en nada a las correctas; si no hay giro, salen exactas. El diseño desacoplado existe solo por eso. La parte rotatoria es pequeña, la comparten todas las cabezas y se guarda tal cual, mientras que la comprimida, que es la grande, no gira nunca y se puede absorber.

## 4. MiniCPM3 en PyTorch
{: id="4-minicpm3-in-pytorch"}

Los modelos con atención latente de la propia DeepSeek no caben en una T4. Hasta el pequeño, DeepSeek-V2-Lite, necesita, según su ficha, «40GB*1 GPU» para la inferencia en 16 bits, o sea, una tarjeta de 40 GB.

MiniCPM3-4B, de OpenBMB, repite el esquema de DeepSeek-V2, hasta en los nombres, a un tamaño que sí cabe: 62 capas, 40 cabezas, un latente de 256 números y una clave rotatoria de 32. Los pesos se distribuyen con la licencia de los modelos MiniCPM, gratuita para la investigación. Esta es su configuración:

```python
REPO = "openbmb/MiniCPM3-4B"
mini_config = configs["MiniCPM3 4B"]
for key in [
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "kv_lora_rank",
    "q_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "intermediate_size",
    "vocab_size",
    "scale_emb",
    "scale_depth",
    "dim_model_base",
]:
    print(f"{key:20} {mini_config.get(key)}")
```

<pre class="tfs-printed" markdown="0"><code>hidden_size          2560
num_hidden_layers    62
num_attention_heads  40
kv_lora_rank         256
q_lora_rank          768
qk_nope_head_dim     64
qk_rope_head_dim     32
intermediate_size    6400
vocab_size           73448
scale_emb            12
scale_depth          1.4
dim_model_base       256</code></pre>

Tres de esos números son propios de MiniCPM y vienen de los «tensor programs», un método para fijar las escalas con las que se entrena una red. Los embeddings se multiplican por `scale_emb`; cada rama residual, por `scale_depth` dividido entre la raíz cuadrada del número de capas; y el último estado oculto se divide entre `hidden_size / dim_model_base` antes de la capa de salida.

Las posiciones rotatorias llevan un factor de estiramiento para cada frecuencia, `short_factor`, que también figura en la configuración. Lo demás es el decodificador de la lección 6 con la atención que acabamos de escribir.

```python
class FeedForward(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, hidden = c["hidden_size"], c["intermediate_size"]
        self.gate_proj = nn.Linear(d, hidden, bias=False)
        self.up_proj = nn.Linear(d, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        eps = c.get("rms_norm_eps", 1e-5)
        self.input_layernorm = RMSNorm(c["hidden_size"], eps)
        self.self_attn = MLA(c)
        self.post_attention_layernorm = RMSNorm(c["hidden_size"], eps)
        self.mlp = FeedForward(c)
        self.residual_scale = c["scale_depth"] / math.sqrt(c["num_hidden_layers"])

    def forward(self, x, cos, sin, mask, cache=None, absorb=False):
        h = self.self_attn(self.input_layernorm(x), cos, sin, mask, cache, absorb)
        x = (
            x + h.float() * self.residual_scale
        )  # the residual stream stays in 32-bit floats
        return x + self.mlp(self.post_attention_layernorm(x)).float() * self.residual_scale


class MiniCPM3(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.embed_tokens = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.layers = nn.ModuleList([Block(c) for _ in range(c["num_hidden_layers"])])
        self.norm = RMSNorm(c["hidden_size"], c.get("rms_norm_eps", 1e-5))
        self.lm_head = nn.Linear(c["hidden_size"], c["vocab_size"], bias=False)
        scaling = c.get("rope_scaling") or {}
        self.factors = scaling.get("short_factor")
        self.theta = c.get("rope_theta", 10000.0)

    def hidden(self, ids, mask, caches=None, start=0, absorb=False):
        positions = torch.arange(start, start + ids.shape[1], device=ids.device)[None]
        cos, sin = rope_tables(
            positions, self.config["qk_rope_head_dim"], self.theta, self.factors
        )
        x = self.embed_tokens(ids).float() * self.config["scale_emb"]
        for i, layer in enumerate(self.layers):
            cache = caches[i] if caches is not None else None
            x = layer(x, cos, sin, mask, cache, absorb)
        return self.norm(x)

    def logits(self, h):
        c = self.config
        return self.lm_head(h / (c["hidden_size"] / c["dim_model_base"])).float()

    def forward(self, ids, mask, caches=None, start=0, absorb=False):
        return self.logits(self.hidden(ids, mask, caches, start, absorb))


def load_minicpm3(source, c, dtype):
    if Path(source).is_dir():  # the smoke run's small model, saved to disk
        state = load_file(str(next(Path(source).glob("*.safetensors"))))
    else:
        path = hf_hub_download(source, "pytorch_model.bin")
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = {k.removeprefix("model."): v.to(dtype) for k, v in state.items()}
    state.setdefault(
        "lm_head.weight", state["embed_tokens.weight"]
    )  # tied when it isn't stored
    with torch.device("meta"):
        model = MiniCPM3(c)
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device).eval()
```

Comprobemos que nuestro modelo y el de Hugging Face dan lo mismo con los mismos tokens. Como en la lección 7, el de referencia se ejecuta antes y en un proceso aparte, para que las dos copias no coincidan nunca en la memoria.

```python
tok = AutoTokenizer.from_pretrained(REPO)
text = (
    "The Rhine rises in the Swiss Alps, flows through Lake Constance and along "
    "the French–German border, and reaches the North Sea through a delta in the "
    "Netherlands."
)
check_ids = tok(text, return_tensors="pt").input_ids
torch.save(check_ids, WORK_DIR / "check_ids.pt")

if SMOKE:  # a small MiniCPM3 with random weights stands in for the real one
    from transformers import MiniCPM3Config, MiniCPM3ForCausalLM

    small_config = MiniCPM3Config(
        vocab_size=mini_config["vocab_size"],
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        kv_lora_rank=32,
        q_lora_rank=48,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        scale_emb=12,
        scale_depth=1.4,
        dim_model_base=32,
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    reference = MiniCPM3ForCausalLM(small_config).eval()
    SOURCE = WORK_DIR / "minicpm3-small"
    reference.save_pretrained(SOURCE)
    with torch.no_grad():
        theirs = reference(check_ids).logits.float()
    mini_config = json.loads((SOURCE / "config.json").read_text())
    mini_config.pop("rope_scaling", None)
else:
    SOURCE = REPO
    script = f"""
import torch
from transformers import AutoConfig, AutoModelForCausalLM
config = AutoConfig.from_pretrained("{REPO}")
# the library's RoPE wants a stretch factor the config omits; 32k of 32k is 1
config.rope_parameters["factor"] = 1.0
model = AutoModelForCausalLM.from_pretrained("{REPO}", config=config, dtype=torch.float16)
model = model.to("cuda").eval()
ids = torch.load("{WORK_DIR / "check_ids.pt"}").to("cuda")
with torch.no_grad():
    torch.save(model(ids).logits.float().cpu(), "{WORK_DIR / "theirs.pt"}")
"""
    subprocess.run([sys.executable, "-c", script], check=True)
    theirs = torch.load(WORK_DIR / "theirs.pt")

model = load_minicpm3(SOURCE, mini_config, HALF)
t = check_ids.shape[1]
causal = torch.ones(t, t, dtype=torch.bool, device=device).tril()
with torch.no_grad():
    ours = model(check_ids.to(device), causal).cpu()
    ours_absorbed = model(check_ids.to(device), causal, absorb=True).cpu()
print("tokens:", t)
print("largest logit:", f"{theirs.abs().max().item():.2f}")
print(
    "max difference, keys and values rebuilt:", f"{(ours - theirs).abs().max().item():.2e}"
)
print("max difference, absorbed:", f"{(ours_absorbed - theirs).abs().max().item():.2e}")
```

<pre class="tfs-printed" markdown="0"><code>tokens: 36
largest logit: 30.34
max difference, keys and values rebuilt: 8.59e-02
max difference, absorbed: 1.07e-01</code></pre>

Las dos formas de nuestro modelo coinciden con el de Hugging Face hasta donde llega el redondeo de 16 bits a lo largo de 62 capas. En 32 bits, con el modelo diminuto de pesos aleatorios que este notebook usa en su prueba rápida, la diferencia es de unas pocas millonésimas. Los pesos entraron en nuestras clases sin retocar nada, porque la atención de MiniCPM3 es la de DeepSeek-V2 con números más pequeños.

Para generar sirve el bucle de la lección 4, con una caché por capa. A `generate` se le indica qué clase de caché usar y si debe absorber. Así los mismos pesos pueden trabajar con caché latente y absorción, que es como DeepSeek sirve sus modelos, o con una caché de claves y valores reconstruidos, como hace el código publicado con MiniCPM3.

```python
@torch.no_grad()
def generate(model, ids, steps, cache_kind=LatentCache, absorb=True):
    caches = [cache_kind() for _ in model.layers]
    t = ids.shape[1]
    mask = torch.ones(t, t, dtype=torch.bool, device=device).tril()
    logits = model(ids, mask, caches, absorb=absorb and cache_kind is LatentCache)
    out = [logits[:, -1].argmax(-1)]
    for step in range(steps - 1):
        mask = torch.ones(1, t + step + 1, dtype=torch.bool, device=device)
        logits = model(
            out[-1][:, None],
            mask,
            caches,
            start=t + step,
            absorb=absorb and cache_kind is LatentCache,
        )
        out.append(logits[:, -1].argmax(-1))
    return torch.stack(out, dim=1), caches


messages = [{"role": "user", "content": "Explain in two sentences why the sky is blue."}]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
written, caches = generate(model, ids, 12 if SMOKE else 80)
print(tok.decode(written[0], skip_special_tokens=True))
cached = sum(c.bytes() for c in caches)
print(f"cache: {cached / 1024:.0f} KiB for {ids.shape[1] + written.shape[1] - 1} tokens")
```

<pre class="tfs-printed" markdown="0"><code>The sky appears blue because the Earth&#x27;s atmosphere scatters sunlight in all directions. Blue light is scattered more than other colors because it travels as shorter, smaller waves.
cache: 3453 KiB for 99 tokens</code></pre>

## 5. Cuánto contexto cabe en una T4
{: id="5-the-budget-on-a-t4"}

La tabla de la sección 1 es pura aritmética, y ahora toca medir. MiniCPM3 leerá un documento largo en trozos de unos mil tokens, una vez con cada clase de caché, hasta que a la GPU se le acabe la memoria.

Cada trozo atiende a todo lo anterior. Con la caché latente, las claves y los valores de una capa se reconstruyen para ese trozo y se descartan, así que solo quedan los latentes.

```python
def long_document(n_tokens):
    name = "wikitext-103-raw-v1/test-00000-of-00001.parquet"
    path = hf_hub_download("Salesforce/wikitext", name, repo_type="dataset")
    ids = tok("".join(pd.read_parquet(path)["text"].tolist())[: n_tokens * 8]).input_ids[
        :n_tokens
    ]
    return torch.tensor(ids)[None]


CHUNK = 64 if SMOKE else 1024
LIMIT = 512 if SMOKE else 32768
document = long_document(LIMIT).to(device)


@torch.no_grad()
def read_until_full(cache_kind):
    caches = [cache_kind() for _ in model.layers]
    reached, kept = 0, []
    torch.cuda.empty_cache() if device == "cuda" else None
    try:
        for start in range(0, document.shape[1], CHUNK):
            chunk = document[:, start : start + CHUNK]
            n = chunk.shape[1]
            mask = torch.ones(n, start + n, dtype=torch.bool, device=device).tril(
                diagonal=start
            )
            model.hidden(chunk, mask, caches, start=start)
            reached = start + n
            kept.append((reached, sum(c.bytes() for c in caches)))
    except torch.cuda.OutOfMemoryError:
        pass
    del caches
    torch.cuda.empty_cache() if device == "cuda" else None
    return reached, kept


capacity = {}
for name, kind in [
    ("latent cache", LatentCache),
    ("rebuilt keys and values", ExpandedCache),
]:
    reached, kept = read_until_full(kind)
    capacity[name] = kept
    print(
        f"{name:26} read {reached:6,} tokens before running out"
        if reached < LIMIT
        else f"{name:26} read all {reached:,} tokens"
    )

fig, ax = plt.subplots(figsize=(7.4, 3.6))
for (name, kept), color in zip(capacity.items(), [COLORS["enc"], COLORS["dec"]]):
    ax.plot(
        [k for k, _ in kept],
        [b / 1e9 for _, b in kept],
        color=color,
        label=name,
        linewidth=2,
    )
ax.set_xlabel("tokens read")
ax.set_ylabel("cache, GB")
ax.set_title("MiniCPM3-4B on one T4, one document read in chunks")
ax.legend(frameon=False)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>latent cache               read all 32,768 tokens
rebuilt keys and values    read  7,168 tokens before running out</code></pre>

<img class="tfs-output" src="/assets/posts/arch/08/es/output-01.png" alt="MiniCPM3-4B lee un documento por trozos en una sola T4. Tamaño de la caché en gigabytes según los tokens leídos. La caché latente crece despacio y con los 32 768 tokens supera por poco 1 GB; la de claves y valores reconstruidos crece mucho más deprisa, pasa de 5 GB y se corta poco después de los 7000 tokens" loading="lazy">

Con la caché latente, el modelo leyó el documento completo, los 32 768 tokens, y gastó en ella alrededor de un gigabyte. Con claves y valores reconstruidos se quedó sin memoria apenas pasada la quinta parte.

El modelo es el mismo y los pesos también; solo es distinto lo que decidimos guardar. Y la segunda curva no es un rival escogido para que pierda, porque así guardan la caché el código que se publicó con MiniCPM3 y su versión en vLLM.

Falta por medir el tiempo. Con la caché latente cada token nuevo puede seguir dos caminos. En uno se reconstruyen, capa por capa, las claves y los valores de todo el contexto. En el otro se absorbe y se trabaja en el espacio latente, donde la puntuación de cada cabeza es un producto escalar de 256 + 32 números, en lugar de los 64 + 32 de una clave.

Cronometramos un paso de generación con varias longitudes de contexto, de tres maneras:

```python
@torch.no_grad()
def step_time(context, cache_kind, absorb, repeats=5):
    """Median time of one new token after `context` tokens; NaN if the cache doesn't fit."""
    caches = [cache_kind() for _ in model.layers]
    try:
        for start in range(0, context, CHUNK):
            chunk = document[:, start : min(start + CHUNK, context)]
            n = chunk.shape[1]
            mask = torch.ones(n, start + n, dtype=torch.bool, device=device).tril(
                diagonal=start
            )
            model.hidden(chunk, mask, caches, start=start)
        token = document[:, context : context + 1]
        mask = torch.ones(1, context + 1, dtype=torch.bool, device=device)
        timings = []
        for _ in range(repeats):
            if device == "cuda":
                torch.cuda.synchronize()
            begin = time.time()
            model.hidden(token, mask, caches, start=context, absorb=absorb)
            if device == "cuda":
                torch.cuda.synchronize()
            timings.append(time.time() - begin)
            for (
                cache
            ) in caches:  # take the step back out, so every repeat sees the same context
                if isinstance(cache, LatentCache):
                    cache.c, cache.k_rope = cache.c[:, :-1], cache.k_rope[:, :, :-1]
                else:
                    cache.k, cache.v = cache.k[:, :, :-1], cache.v[:, :, :-1]
        return float(np.median(timings))
    except torch.cuda.OutOfMemoryError:
        return float("nan")
    finally:
        del caches
        if device == "cuda":
            torch.cuda.empty_cache()


contexts = [128, 256] if SMOKE else [1024, 2048, 4096, 8192]
ways = [
    ("latent cache, rebuilt each step", LatentCache, False),
    ("latent cache, absorbed", LatentCache, True),
    ("rebuilt keys and values cached", ExpandedCache, False),
]
speed = []
for context in contexts:
    for name, kind, absorb in ways:
        speed.append(
            {
                "context": context,
                "way": name,
                "ms per token": 1000 * step_time(context, kind, absorb),
            }
        )
speed = pd.DataFrame(speed)
table(
    speed.pivot(index="way", columns="context", values="ms per token").reset_index(),
    digits=1,
)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">way</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">1024</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">2048</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">4096</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">8192</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">latent cache, absorbed</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">120.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">120.4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">117.4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128.5</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">latent cache, rebuilt each step</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">106.7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">104.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">142.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">261.8</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">rebuilt keys and values cached</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">104.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">99.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">125.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">nan</td></tr></tbody></table></div>

Las tres se comportan de manera distinta. Con absorción, un token nuevo cuesta aquí más o menos lo mismo con cualquier contexto. El tiempo se va en el resto del modelo, en leer 8 GB de pesos y recorrer 62 capas, y en comparación puntuar unos miles de latentes cuesta muy poco.

Reconstruir las claves y los valores en cada paso cuesta cada vez más a medida que crece el contexto, porque hay que rehacerlos todos. Guardarlos ya reconstruidos es lo más rápido con contextos cortos, pues la atención vuelve a ser la de siempre, pero la memoria se agota antes de los 8192 tokens.

La absorción tampoco sale gratis. Por cada token guardado, cada cabeza puntúa sobre 256 + 32 números en vez de 64 + 32 y mezcla 256 en vez de 64, así que la atención hace varias veces más operaciones.

En una GPU grande y con muchas cabezas, esas operaciones son las que más tiempo consumen. Las notas de DeepSeek sobre sus kernels, las funciones que se ejecutan en la GPU, dicen que «el kernel de MLA está limitado por el cálculo, a pesar de ser un kernel de atención de la fase de decodificación».

Por eso los motores de inferencia usan cada forma donde conviene. Según la documentación de vLLM, la reconstruida sirve para leer el prompt y la absorbida, para generar; la primera «ahorra cálculo» y la segunda «ahorra movimiento de datos».

## 6. Una caché latente para un modelo que se entrenó sin ella
{: id="6-a-latent-cache-for-a-model-that-wasnt-trained-with-one"}

Si la atención latente es tan buena, ¿por qué no convertir los modelos que ya existen? Hay quien lo ha intentado.

MHA2MLA factoriza juntos los pesos de las claves y los de los valores mediante una descomposición en valores singulares (SVD), y después hace un ajuste fino con «entre el 0,6% y el 1%» de los datos<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Ji, T., Guo, B., Wu, Y., et al. (2025). Towards economical inference: enabling DeepSeek&#x27;s multi-head latent attention in any Transformer-based LLMs. arXiv:2502.14837.">2</a>]</sup>. TransMLA parte, en cambio, de las claves y los valores que el modelo produce de verdad y les aplica un análisis de componentes principales (PCA). Sus autores dicen que no les hizo falta entrenar nada: «comprimimos la caché KV de LLaMA-2 en un 68,75%, con una caída del rendimiento de solo el 1,65%»<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Meng, F., Tang, P., Yao, Z., et al. (2025). TransMLA: multi-head latent attention is all you need. arXiv:2502.07864.">3</a>]</sup>.

Nosotros probaremos la versión más sencilla con el Qwen3-0.6B de la lección 6. En cada capa, las claves (antes de normalizarse y girar) y los valores salen de dos matrices y suman 2048 números por token. En lugar de esas matrices pondremos una proyección que baja a $$r$$ números, el latente que iría a la caché, y otra que vuelve a subir:

$$\begin{bmatrix} k \\ v \end{bmatrix} = W x \;\approx\; B\,(A x),$$

$$A \in \mathbb{R}^{r \times d}, \qquad B \in \mathbb{R}^{2048 \times r}.$$

$$A$$ y $$B$$ se pueden elegir de dos maneras. La *SVD de los pesos* toma la mejor aproximación de rango $$r$$ de la propia $$W$$. La *PCA de las activaciones* busca las $$r$$ direcciones en las que más varían las claves y los valores de un texto real, medidas con unos cuantos miles de tokens, y proyecta sobre ellas.

Para la SVD, todas las direcciones de la entrada son igual de probables; la PCA sabe qué entradas ve de verdad el modelo. Vamos a medir la pérdida en un texto reservado mientras $$r$$ se reduce.

El giro se sigue haciendo después de la proyección de subida, así que este modelo podría guardar el latente en la caché, pero no absorber las matrices. Lo que queremos averiguar es hasta qué punto se pueden comprimir las claves y los valores.

```python
QWEN = "Qwen/Qwen3-0.6B"
del model
torch.cuda.empty_cache() if device == "cuda" else None
qwen_tok = AutoTokenizer.from_pretrained(QWEN)
if SMOKE:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    qwen = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=qwen_tok.vocab_size + 300,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
        )
    )
    qwen = qwen.to(device).eval()
else:
    qwen = AutoModelForCausalLM.from_pretrained(QWEN, dtype=HALF).to(device).eval()

name = "wikitext-103-raw-v1/test-00000-of-00001.parquet"
path = hf_hub_download("Salesforce/wikitext", name, repo_type="dataset")
wiki = "".join(pd.read_parquet(path)["text"].tolist())
qwen_ids = qwen_tok(wiki[: 400_000 if not SMOKE else 20_000]).input_ids
SEQ = 64 if SMOKE else 512
n_windows = len(qwen_ids) // SEQ
windows = torch.tensor(qwen_ids[: n_windows * SEQ]).view(n_windows, SEQ)
calibration, held_out = (
    windows[: n_windows // 2],
    windows[n_windows // 2 :][: 4 if SMOKE else 32],
)


def loss_on(batches, batch=8):
    total, count = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(batches), batch):
            ids = batches[i : i + batch].to(device)
            logits = qwen(ids).logits.float()
            total += F.cross_entropy(
                logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten(), reduction="sum"
            ).item()
            count += ids[:, 1:].numel()
    return total / count


attention = [layer.self_attn for layer in qwen.model.layers]
modules = [
    (a.k_proj, a.v_proj) for a in attention
]  # the original projections, put back after each test
original = [(k.weight.detach(), v.weight.detach()) for k, v in modules]
kv_width = original[0][0].shape[0] + original[0][1].shape[0]

# the keys (before norm and rotation) and values of real text, for the PCA
inputs = [[] for _ in attention]
hooks = [
    a.k_proj.register_forward_hook(
        lambda m, i, o, k=k: inputs[k].append(i[0].detach().float().flatten(0, 1).cpu())
    )
    for k, a in enumerate(attention)
]
with torch.no_grad():
    for i in range(0, min(len(calibration), 4 if SMOKE else 16), 4):
        qwen(calibration[i : i + 4].to(device))
for hook in hooks:
    hook.remove()


class LowRank(nn.Module):
    """y = B (A x): the projection goes through r numbers."""

    def __init__(self, a, b):
        super().__init__()
        self.a, self.b = nn.Parameter(a), nn.Parameter(b)

    def forward(self, x):
        return (x @ self.a.T) @ self.b.T


def compress(rank, method):
    for k, a in enumerate(attention):
        w = torch.cat(original[k]).float()  # (2048 x d): keys, then values
        if method == "weight SVD":
            u, s, vt = torch.linalg.svd(w, full_matrices=False)
            down, up = s[:rank, None] * vt[:rank], u[:, :rank]
        else:
            x = torch.cat(inputs[k]).to(w.device)
            y = x @ w.T  # the keys and values this layer produced
            directions = torch.linalg.eigh(y.T @ y / len(y)).eigenvectors[:, -rank:]
            down, up = directions.T @ w, directions
        n_k = original[k][0].shape[0]
        dtype = original[k][0].dtype
        a.k_proj = LowRank(down.to(dtype), up[:n_k].to(dtype))
        a.v_proj = LowRank(down.to(dtype), up[n_k:].to(dtype))


def restore():
    for a, (k_proj, v_proj) in zip(attention, modules):
        a.k_proj, a.v_proj = k_proj, v_proj


base_loss = loss_on(held_out)
ranks = [kv_width // 2, kv_width // 4, kv_width // 8, kv_width // 16, kv_width // 32]
conversion = [
    {"method": m, "latent": kv_width, "loss": base_loss}
    for m in ["weight SVD", "activation PCA"]
]
for method in ["weight SVD", "activation PCA"]:
    for rank in ranks:
        compress(rank, method)
        conversion.append({"method": method, "latent": rank, "loss": loss_on(held_out)})
restore()
conversion = pd.DataFrame(conversion)
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for (method, chunk), color in zip(
    conversion.groupby("method"), [COLORS["att"], COLORS["dec"]]
):
    chunk = chunk.sort_values("latent")
    ax.plot(chunk["latent"], chunk["loss"], marker="o", color=color, label=method)
ax.axhline(base_loss, color=COLORS["line"], linestyle="--", linewidth=1)
ax.set_xscale("log", base=2)
ax.set_xticks([kv_width] + ranks, [str(r) for r in [kv_width] + ranks])
ax.set_xlabel(f"numbers cached per token per layer (keys and values: {kv_width})")
ax.set_ylabel("loss on held-out text")
ax.set_title("Qwen3-0.6B with its keys and values squeezed through a latent, no training")
ax.legend(frameon=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/08/es/output-02.png" alt="Las claves y los valores de Qwen3-0.6B, comprimidos en un latente sin entrenar nada. Pérdida en el texto reservado según los números guardados por token en cada capa, de 64 a 2048. Con 1024 o más, las dos curvas se confunden con la del modelo original, algo por debajo de 4. Con 512, la SVD de los pesos supera 8 y la PCA de las activaciones se queda cerca de 4; con 64, la primera pasa de 16 y la segunda anda por 8" loading="lazy">

Con 1024 números ninguno de los dos métodos pierde nada, y tiene su explicación. El estado oculto de Qwen3-0.6B mide solo 1024 números, y como los 2048 de las claves y los valores salen de él por una operación lineal, no pueden contener más información. El modelo guarda en la caché el doble de lo que necesita.

Por debajo de 1024 los métodos se separan. La SVD de los pesos se viene abajo enseguida, mientras que la PCA de las activaciones empeora poco a poco, y por eso TransMLA trabaja con las claves y los valores que el modelo produce de verdad. Pero hasta la PCA pierde de forma apreciable con la cuarta parte de la caché original, y de ahí para abajo la pérdida aumenta.

De modo que un modelo se puede convertir, pero no sale gratis. MHA2MLA necesita después un ajuste fino, con un 1% de los datos de preentrenamiento como mucho, y TransMLA, sin él, cede algo de rendimiento. Antes, además, hay que separar las posiciones rotatorias, algo que nuestro experimento ni siquiera intentó.

## 7. Menos bits por número
{: id="7-fewer-bits-per-number"}

El formato de los números se puede cambiar en cualquier modelo. Los autores de KIVI descubrieron que las claves y los valores necesitan un trato distinto: «la caché de claves debe cuantizarse por canal […]. En cambio, la de valores debe cuantizarse por token», porque «en la caché de claves algunos canales fijos presentan magnitudes muy grandes, mientras que en la de valores los números atípicos no siguen ningún patrón apreciable»<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Liu, Z., Yuan, J., Jin, H., et al. (2024). KIVI: a tuning-free asymmetric 2bit quantization for KV cache. ICML 2024.">4</a>]</sup>.

Probemos las dos maneras de agrupar con las claves y los valores de Qwen3, a 8, 4 y 2 bits. Los redondeamos justo antes de que entren en la caché y medimos la pérdida.

```python
def fake_quantize(x, bits, dim):
    """Round x to 2**bits levels per slice along `dim`, then back to floats."""
    low, high = x.amin(dim=dim, keepdim=True), x.amax(dim=dim, keepdim=True)
    step = (high - low).clamp(min=1e-8) / (2**bits - 1)
    return ((x - low) / step).round() * step + low


class Quantized(nn.Module):
    def __init__(self, inner, bits, dim):
        super().__init__()
        self.inner, self.bits, self.dim = inner, bits, dim

    def forward(self, x):
        return fake_quantize(self.inner(x), self.bits, self.dim)


def quantize_cache(bits, keys_by, values_by):
    by = {"channel": 1, "token": 2}  # outputs are batch x tokens x channels
    for a, (k_proj, v_proj) in zip(attention, modules):
        a.k_proj = Quantized(k_proj, bits, by[keys_by])
        a.v_proj = Quantized(v_proj, bits, by[values_by])


quantization = [{"bits": 16, "grouping": "none", "loss": base_loss}]
for bits in [8, 4, 2]:
    for keys_by, values_by in [("channel", "token"), ("token", "token")]:
        quantize_cache(bits, keys_by, values_by)
        quantization.append(
            {
                "bits": bits,
                "grouping": f"keys per {keys_by}, values per {values_by}",
                "loss": loss_on(held_out),
            }
        )
restore()
table(pd.DataFrame(quantization), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">bits</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">grouping</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">loss</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">none</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.403</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">keys per channel, values per token</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.403</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">keys per token, values per token</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.404</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">keys per channel, values per token</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.554</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">keys per token, values per token</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.687</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">keys per channel, values per token</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10.709</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">keys per token, values per token</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13.827</td></tr></tbody></table></div>

Ocho bits no cuestan nada que se pueda medir, y por eso en los motores de inferencia la caché de 8 bits, o en FP8, se activa con una simple opción.

Con cuatro bits ya importa cómo se agrupa. Si las claves se redondean por canal, la pérdida queda claramente más cerca de la original que si se redondean por token. Es lo que predice KIVI, porque unos pocos canales de las claves llevan números mucho mayores que los demás.

Con dos bits fallan aquí las dos variantes. KIVI consigue bajar hasta ahí con más cuidado del que tiene nuestra versión simplificada. Redondea las claves en pequeños grupos de tokens, y no de una vez en todo el texto, y conserva los tokens más recientes con toda su precisión.

Nuestro redondeo por canal, además, hace un poco de trampa. Mira la secuencia entera de golpe, y eso no lo puede hacer una caché que se llena token a token.

## 8. Qué conviene en cada caso
{: id="8-where-each-lever-fits"}

Todos los recursos de esta lección ahorran una cosa a costa de otra, y se pueden combinar.

Las consultas agrupadas de la lección 6 son ya lo habitual. Cuestan un poco de calidad y nada más, y casi todos los modelos nuevos las llevan. Las capas locales, también de la lección 6, reducen a una ventana la caché de la mayoría de las capas, pero hay que entrenar el modelo con ellas.

La atención latente recorta bastante más y deja la caché en cerca de la cuarta parte de la que tendría un modelo del mismo tamaño con consultas agrupadas en ocho grupos. A cambio, cada token generado exige más operaciones, y el modelo también tiene que entrenarse con ella desde el principio, o convertirse y pasar por un ajuste fino.

Los recursos que no piden entrenar de nuevo son el formato de los números y el gestor de memoria. Una caché de 8 bits reduce la memoria a la mitad sin costo alguno, como hemos visto; los formatos más cortos exigen cuidado.

El gestor de memoria importa más de lo que parece. Antes de vLLM, según midieron sus autores, «en los sistemas existentes, solo entre el 20,4% y el 38,2% de la memoria de la caché KV se usa para guardar los estados reales de los tokens»<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Kwon, W., Li, Z., Zhuang, S., et al. (2023). Efficient memory management for large language model serving with PagedAttention. SOSP 2023.">5</a>]</sup>. Lo demás se perdía en cachés reservadas para la respuesta más larga posible.

PagedAttention guarda la caché en bloques de tamaño fijo, como las páginas de un sistema operativo, y cuando varias solicitudes empiezan igual, comparten los bloques de ese comienzo. Es la caché de prefijos de la lección 6, solo que de ella se encarga el servidor.

En la industria se usa todo a la vez. Character.AI cuenta que redujo su caché «más de 20 veces» con atención multiconsulta (una sola clave y un solo valor para todas las cabezas), una capa global de cada seis, claves y valores compartidos entre capas vecinas y números de 8 bits: «Usamos cuantización int8 en los pesos del modelo, en las activaciones y en la caché KV de la atención»<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Character.AI, 2024. web.archive.org.">6</a>]</sup>.

Compartir la caché entre capas da para una línea de investigación entera, desde la atención entre capas<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Brandon, W., Mishra, M., Nrusimha, A., et al. (2024). Reducing Transformer key-value cache size with cross-layer attention. arXiv:2405.12981.">7</a>]</sup> hasta YOCO, que tiene una única caché para todo el modelo<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Sun, Y., Dong, L., Zhu, Y., et al. (2024). You only cache once: decoder-decoder architectures for language models. NeurIPS 2024.">8</a>]</sup>. Y cuando ya no queda de dónde recortar, todavía se puede olvidar. H2O conserva los pocos tokens que acaparan la mayor parte de la atención y descarta los demás<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Zhang, Z., Sheng, Y., Zhou, T., et al. (2023). H2O: heavy-hitter oracle for efficient generative inference of large language models. NeurIPS 2023.">9</a>]</sup>.

Para una T4 la respuesta práctica está en la tabla de la sección 1, una vez descontados los pesos. Un modelo de 3 mil millones de parámetros en 16 bits deja sitio para un puñado de conversaciones largas si la caché es de consultas agrupadas, para varias veces más si es latente, y para el doble de esas si además es de 8 bits.

Este es el pasaporte de DeepSeek-V2, el modelo que estrenó la atención latente:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/08/es/passport-light.png" width="760" alt="Pasaporte de DeepSeek-V2. Publicado en mayo de 2024 por DeepSeek-AI, con los pesos abiertos. Tipo: decodificador con mezcla de expertos, 236 mil millones de parámetros, 21 mil millones por token, 160 expertos elegibles y 2 compartidos, 6 elegidos para cada token. Preentrenamiento: 8,1 billones de tokens. Atención: latente multicabeza, 128 cabezas, un latente de 512 números y una clave rotatoria de 64 por token y capa; las consultas se comprimen a 1536 números. Posiciones: dimensiones rotatorias desacopladas, 64 por cabeza. Caché: 576 números por token en cada capa, tanto como la atención de consultas agrupadas con 2,25 grupos. Vocabulario: 102 400 tokens. Sirve para: conversaciones largas con muchos usuarios a la vez. No sirve para: una sola GPU" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/08/es/passport-dark.png" width="760" alt="Pasaporte de DeepSeek-V2. Publicado en mayo de 2024 por DeepSeek-AI, con los pesos abiertos. Tipo: decodificador con mezcla de expertos, 236 mil millones de parámetros, 21 mil millones por token, 160 expertos elegibles y 2 compartidos, 6 elegidos para cada token. Preentrenamiento: 8,1 billones de tokens. Atención: latente multicabeza, 128 cabezas, un latente de 512 números y una clave rotatoria de 64 por token y capa; las consultas se comprimen a 1536 números. Posiciones: dimensiones rotatorias desacopladas, 64 por cabeza. Caché: 576 números por token en cada capa, tanto como la atención de consultas agrupadas con 2,25 grupos. Vocabulario: 102 400 tokens. Sirve para: conversaciones largas con muchos usuarios a la vez. No sirve para: una sola GPU" loading="lazy">

## Fuentes
{: id="references"}

1. {:#ref-1} DeepSeek-AI (2024). [DeepSeek-V2: a strong, economical, and efficient mixture-of-experts language model](https://arxiv.org/abs/2405.04434). arXiv:2405.04434. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Ji, T., Guo, B., Wu, Y., et al. (2025). [Towards economical inference: enabling DeepSeek's multi-head latent attention in any Transformer-based LLMs](https://arxiv.org/abs/2502.14837). arXiv:2502.14837. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Meng, F., Tang, P., Yao, Z., et al. (2025). [TransMLA: multi-head latent attention is all you need](https://arxiv.org/abs/2502.07864). arXiv:2502.07864. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Liu, Z., Yuan, J., Jin, H., et al. (2024). [KIVI: a tuning-free asymmetric 2bit quantization for KV cache](https://arxiv.org/abs/2402.02750). *ICML 2024*. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Kwon, W., Li, Z., Zhuang, S., et al. (2023). [Efficient memory management for large language model serving with PagedAttention](https://arxiv.org/abs/2309.06180). *SOSP 2023*. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Character.AI, 2024. [web.archive.org](https://web.archive.org/web/20240620140946/https://research.character.ai/optimizing-inference/). <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Brandon, W., Mishra, M., Nrusimha, A., et al. (2024). [Reducing Transformer key-value cache size with cross-layer attention](https://arxiv.org/abs/2405.12981). arXiv:2405.12981. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Sun, Y., Dong, L., Zhu, Y., et al. (2024). [You only cache once: decoder-decoder architectures for language models](https://arxiv.org/abs/2405.05254). *NeurIPS 2024*. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Zhang, Z., Sheng, Y., Zhou, T., et al. (2023). [H2O: heavy-hitter oracle for efficient generative inference of large language models](https://arxiv.org/abs/2306.14048). *NeurIPS 2023*. <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} DeepSeek-AI (2024). [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437). arXiv:2412.19437.
11. {:#ref-11} Kimi Team (2025). [Kimi K2: open agentic intelligence](https://arxiv.org/abs/2507.20534). arXiv:2507.20534.
12. {:#ref-12} Shazeer, N. (2019). [Fast Transformer decoding: one write-head is all you need](https://arxiv.org/abs/1911.02150). arXiv:1911.02150.
13. {:#ref-13} Ainslie, J., Lee-Thorp, J., de Jong, M., et al. (2023). [GQA: training generalized multi-query Transformer models from multi-head checkpoints](https://arxiv.org/abs/2305.13245). *EMNLP 2023*.
14. {:#ref-14} Hooper, C., Kim, S., Mohammadzadeh, H., et al. (2024). [KVQuant: towards 10 million context length LLM inference with KV cache quantization](https://arxiv.org/abs/2401.18079). *NeurIPS 2024*.
15. {:#ref-15} OpenBMB (2024). [MiniCPM3-4B](https://huggingface.co/openbmb/MiniCPM3-4B), model card and weights under the MiniCPM model licence.
{: .tfs-refs}

{% endraw %}
