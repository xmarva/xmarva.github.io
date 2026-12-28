---
layout: post
lang: es
permalink: /es/blog/2026/transformers-from-scratch-02-transformer/
title: "Un Transformer desde cero en PyTorch"
date: 2025-07-03 11:00:00
last_updated: 2026-11-02
description: "Escribimos línea por línea el modelo de 2017, de la atención y las máscaras al codificador y el decodificador, y lo comparamos con modelos reales."
tags: [transformers-from-scratch, attention, pytorch, nlp, deep-learning]
categories: machine-learning
thumbnail: /assets/posts/tfs/02/es/cover.png
og_image: https://modelsofmind.com/assets/posts/tfs/02/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Transformers desde cero hasta producción</strong> · lección 2 de 10 · <a href="/teaching/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformers-from-scratch-02-the-transformer">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformers-from-scratch/blob/main/notebooks/colab/02_transformer.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformers-from-scratch">código en GitHub</a></p>

GPT-4o, Llama 3 y DeepSeek-V3 son obra de empresas distintas, se entrenaron con datos distintos y sus tamaños difieren en varios órdenes de magnitud. Por dentro, los que se han publicado son iguales, un mismo bloque apilado muchas veces. Estos son cuatro modelos reales dibujados a escala, junto al que vamos a construir en esta lección:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/02/es/hero-light.png" width="760" alt="Cinco Transformers a la misma escala; el nuestro es el diminuto de la izquierda. El ancho es d_model y el alto, el número de capas. Al lado del nuestro están opus-mt-en-ru, GPT-2, Llama 3.1 8B y DeepSeek-V3" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/02/es/hero-dark.png" width="760" alt="Cinco Transformers a la misma escala; el nuestro es el diminuto de la izquierda. El ancho es d_model y el alto, el número de capas. Al lado del nuestro están opus-mt-en-ru, GPT-2, Llama 3.1 8B y DeepSeek-V3" loading="lazy">

El bloque viene de un artículo de 2017 con un título famoso, [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (Vaswani et al.). No decía una palabra de chatbots. Hablaba de traducir del inglés al alemán y al francés, y su modelo, el **Transformer**, superó a todos los sistemas de traducción publicados hasta entonces.

En la traducción del inglés al alemán lo consiguió incluso la menor de sus dos versiones, tras doce horas de entrenamiento en ocho GPU.

La traducción es además el mejor ejemplo para entender por qué el bloque está hecho como está. Esta es la frase que nos acompañará todo el curso:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/02/es/agreement-light.png" width="540" alt="Un solo «she» decide tres formas femeninas. Al traducir al ruso «The researcher said she was exhausted.», tres palabras van en femenino a causa de «she»: Исследовательница, сказала, вымоталась" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/02/es/agreement-dark.png" width="540" alt="Un solo «she» decide tres formas femeninas. Al traducir al ruso «The researcher said she was exhausted.», tres palabras van en femenino a causa de «she»: Исследовательница, сказала, вымоталась" loading="lazy">

El inglés no marca el género ni en *researcher*, ni en *said*, ni en *exhausted*. El ruso lo marca en las tres palabras, y el español en dos, «investigadora» y «agotada», porque «dijo» vale igual para él que para ella. Para escribir la primera palabra, *Исследовательница* («investigadora»), el traductor ya necesita ese *she* que en la frase inglesa viene más adelante, y del mismo *she* dependen las terminaciones de *сказала* («dijo») y *вымоталась* («quedó agotada»).

Los primeros traductores neuronales leían la frase palabra por palabra y comprimían en un solo vector de tamaño fijo todo lo que pudieran necesitar más tarde.

En el Transformer cada palabra puede mirar directamente a cualquier otra, por lejos que esté. El mecanismo se llama **atención**, y en esta lección vamos a construirlo línea por línea, junto con el Transformer que lo rodea.

**Qué vamos a hacer**

1. Leer los planos de modelos reales: GPT-2, Llama 3, DeepSeek-V3 y opus-mt-en-ru, el traductor con el que competiremos en la lección 4.
2. Construir la atención a partir de su fórmula, entender por qué se divide entre $$\sqrt{d_k}$$ y compararla con la de PyTorch.
3. Añadir lo que convierte la atención en un Transformer: máscaras, varias cabezas, el orden de las palabras, capas feed-forward, conexiones residuales y normalización.
4. Montar el modelo del artículo de 2017, con su codificador y su decodificador, y ponerlo a prueba. Antes de entrenarlo, su pérdida coincide con una fórmula (una vez que se entiende qué hace el modelo), y con un poco de entrenamiento se aprende de memoria un lote de frases.

**Qué hace falta**: el tokenizador y los datos de la lección 1, que el notebook descarga solo. Ayuda saber algo de PyTorch (tensores, `nn.Module`), aunque cada paso se explica. Basta con una CPU, y el notebook termina en unos minutos.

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
import collections
import json
import math
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from tfs.viz import bars, heatmap
from tokenizers import Tokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)
```

<pre class="tfs-printed" markdown="0"><code>device: cpu</code></pre>

En la lección 1 publicamos en el Hub de Hugging Face el tokenizador y los datos, ya repartidos en entrenamiento, validación y prueba. Ahora necesitamos el tokenizador y, para algunos experimentos, las frases de validación:

```python
tokenizer_path = hf_hub_download("xmarva/tfs-bpe-en-ru-16k", "tokenizer.json")
tokenizer = Tokenizer.from_file(tokenizer_path)

valid_path = hf_hub_download(
    "xmarva/tfs-tatoeba-en-ru", "data/validation.parquet", repo_type="dataset"
)
valid = pd.read_parquet(valid_path)

VOCAB_SIZE = tokenizer.get_vocab_size()
PAD = tokenizer.token_to_id("<pad>")
BOS = tokenizer.token_to_id("<bos>")
EOS = tokenizer.token_to_id("<eos>")
print("vocabulary:", VOCAB_SIZE, "validation pairs:", len(valid))
```

<pre class="tfs-printed" markdown="0"><code>vocabulary: 16000 validation pairs: 10370</code></pre>

## 1. Los planos de los modelos reales
{: id="1-the-blueprints-of-real-models"}

Cada modelo del Hub trae un `config.json`, un archivo de texto de alrededor de un kilobyte que describe su forma. Con él, una biblioteca sabe qué red tiene que construir antes de cargarle los pesos. Descargamos cuatro:

```python
BLUEPRINTS = {
    "GPT-2 (2019)": "openai-community/gpt2",
    "opus-mt-en-ru (2020)": "Helsinki-NLP/opus-mt-en-ru",
    "Llama 3.1 8B (2024)": "unsloth/Meta-Llama-3.1-8B",
    "DeepSeek-V3 (2024)": "deepseek-ai/DeepSeek-V3",
}

configs = {}
for name, repo in BLUEPRINTS.items():
    with open(hf_hub_download(repo, "config.json")) as f:
        configs[name] = json.load(f)

gpt2_config = configs["GPT-2 (2019)"]
for key in ["n_layer", "n_embd", "n_head", "vocab_size", "n_positions"]:
    print(key, "=", gpt2_config[key])
```

<pre class="tfs-printed" markdown="0"><code>n_layer = 12
n_embd = 768
n_head = 12
vocab_size = 50257
n_positions = 1024</code></pre>

Cada laboratorio nombra las cosas a su manera. Lo que en GPT-2 se llama `n_embd` es `hidden_size` en Llama y `d_model` en Marian. (Marian es el programa de traducción con el que se hizo opus-mt-en-ru.) Dos funciones cortas lo reúnen todo en una tabla con la notación del curso: `row` compone una fila y `blueprint` busca cada número en la configuración, sea cual sea el nombre que tenga allí.

```python
def row(model, layers, d_model, heads, d_ff, vocabulary, note=""):
    return {
        "model": model,
        "layers": layers,
        "d_model": d_model,
        "heads": heads,
        "d_ff": d_ff,
        "vocabulary": vocabulary,
        "note": note,
    }


def first_key(config, keys):
    for key in keys:
        if config.get(key) is not None:
            return config[key]
    return None


def blueprint(name, config):
    d_model = first_key(config, ["hidden_size", "d_model", "n_embd"])
    heads = first_key(config, ["num_attention_heads", "encoder_attention_heads", "n_head"])

    if "encoder_layers" in config:  # an encoder-decoder model has two stacks
        layers = f'{config["encoder_layers"]} + {config["decoder_layers"]}'
    else:
        layers = str(first_key(config, ["num_hidden_layers", "n_layer"]))

    d_ff = first_key(config, ["intermediate_size", "encoder_ffn_dim", "n_inner"])
    if d_ff is None:
        d_ff = 4 * d_model  # GPT-2 leaves it out; its default is four times d_model

    note = ""
    if "n_routed_experts" in config:
        n_experts, used = config["n_routed_experts"], config["num_experts_per_tok"]
        note = f"{n_experts} experts, {used} used per token"

    return row(name, layers, d_model, heads, d_ff, config["vocab_size"], note)
```

Nuestro modelo también tiene su fila, y sus dimensiones se fijan aquí, junto a la tabla que lo compara con los demás. `D_MODEL` es la anchura con la que en la lección 1 calculamos cuánto cuesta la tabla de embeddings. La primera fila es el modelo base del artículo de 2017, copiado de su tabla 3.

```python
D_MODEL = 256
N_HEADS = 4
D_FF = 1024
N_LAYERS = 3  # in the encoder, and as many in the decoder
DROPOUT = 0.1

rows = [row("Transformer, base (2017)", "6 + 6", 512, 8, 2048, 37_000, "from the paper")]
for name, config in configs.items():
    rows.append(blueprint(name, config))
ours = f"{N_LAYERS} + {N_LAYERS}"
rows.append(row("Ours (this lesson)", ours, D_MODEL, N_HEADS, D_FF, VOCAB_SIZE))

table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">layers</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">d_model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">heads</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">d_ff</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">vocabulary</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">note</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Transformer, base (2017)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">6 + 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">37,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">from the paper</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">GPT-2 (2019)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">768</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3,072</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50,257</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">opus-mt-en-ru (2020)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">6 + 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">62,518</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Llama 3.1 8B (2024)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14,336</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128,256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DeepSeek-V3 (2024)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7,168</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">18,432</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">129,280</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">256 experts, 8 used per token</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ours (this lesson)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3 + 3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td></tr></tbody></table></div>

Leamos la tabla columna por columna.

- **layers**, las capas: cuántos bloques hay apilados. Los traductores (el modelo de 2017, opus-mt-en-ru y el nuestro) tienen dos pilas, un **codificador** que lee la frase original y un **decodificador** que escribe la traducción. GPT-2, Llama y DeepSeek se quedan solo con el decodificador, porque su trabajo es continuar un texto.
- **d_model**: la longitud del vector que representa a cada token en su camino por el modelo.
- **heads** y **d_ff**: el número de cabezas de atención y la anchura de la capa feed-forward; las dos cosas se explican más abajo.
- **note**, la nota: DeepSeek-V3 sustituye la mayoría de las capas feed-forward por una *mezcla de expertos*, muchas capas de ese tipo de las que cada token usa solo unas pocas. La lección 5 trata de cambios como este; el esqueleto sigue siendo el mismo.

Compare las filas de los otros dos traductores. opus-mt-en-ru, el modelo que intentaremos superar, tiene exactamente la forma del modelo base de 2017. En tres años de progreso cambiaron los datos y la manera de entrenar, pero los planos quedaron como estaban. Nuestro modelo sigue esos planos con todas las dimensiones a la mitad, y así es lo bastante pequeño para entrenarlo en la lección 3 con una GPU gratuita.

## 2. El modelo entero, de un vistazo
{: id="2-the-plan"}

Aquí están todas las piezas. No hace falta que entienda ya cada caja. En el resto de la lección las construimos una a una, de abajo arriba, y al final volvemos a este dibujo.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/02/es/architecture-light.png" width="760" alt="El Transformer de 2017 a nuestro tamaño. El codificador, con capas de autoatención y feed-forward, lee los tokens ingleses; el decodificador, con autoatención enmascarada, atención cruzada y capas feed-forward, escribe los rusos; la matriz de embeddings, que es la misma en todas partes, convierte su salida en una puntuación para cada token" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/02/es/architecture-dark.png" width="760" alt="El Transformer de 2017 a nuestro tamaño. El codificador, con capas de autoatención y feed-forward, lee los tokens ingleses; el decodificador, con autoatención enmascarada, atención cruzada y capas feed-forward, escribe los rusos; la matriz de embeddings, que es la misma en todas partes, convierte su salida en una puntuación para cada token" loading="lazy">

El **codificador** (en verde azulado) lee la frase inglesa. Cada token se convierte en un vector, recibe una señal sobre su posición y atraviesa $$N$$ capas de dos partes: la *autoatención*, en la que los tokens se miran unos a otros, y una red *feed-forward*, que procesa cada token por separado.

El **decodificador** (en rosa) escribe la frase rusa token a token. Sus capas tienen una parte más, la *atención cruzada*, con la que lee la salida del codificador, llamada **memoria**.

Arriba del todo, la misma matriz de embeddings que convirtió los tokens en vectores hace el camino inverso y le da una puntuación a cada token del vocabulario. La puntuación más alta señala el token que, según el modelo, viene a continuación.

## 3. De los tokens a los vectores
{: id="3-from-tokens-to-vectors"}

Con los identificadores de los tokens (los *ids* del código) no se puede hacer aritmética. El 5000 no es «mayor» que el 50 en ningún sentido útil, y que dos números sean vecinos no significa que sus tokens se parezcan. Por eso a cada token se le asigna un vector de `D_MODEL` números, una fila de la **matriz de embeddings** $$E \in \mathbb{R}^{\lvert\mathcal{V}\rvert \times d_{\text{model}}}$$, que es la tabla de la lección anterior y tiene tantas filas como tokens hay en el vocabulario.

Al principio las filas son aleatorias. El entrenamiento las va moviendo, y los tokens que se usan de forma parecida acaban con vectores parecidos. Así puede llegar un modelo a relacionar *сказал* («dijo», de un hombre) con *сказала* («dijo», de una mujer), aunque para él no sean más que dos números distintos.

Nuestra frase convertida en identificadores, es decir, en números de fila de $$E$$:

```python
EN_EXAMPLE = "The researcher said she was exhausted."
RU_EXAMPLE = "Исследовательница сказала, что вымоталась."

encoding = tokenizer.encode(EN_EXAMPLE)
src_ids = torch.tensor([encoding.ids])  # a batch of one sentence: shape (1, T)
token_chips([encoding.tokens], ids=[encoding.ids])
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/02/output-01.png" alt="La frase del curso, partida en nueve tokens. Debajo de cada uno está su identificador: ▁The 385, ▁rese 9581, ar 310, cher 15272, ▁said 683, ▁she 713, ▁was 378, ▁exhausted 10890 y el punto, 17" loading="lazy">

`nn.Embedding` guarda $$E$$ y busca en ella las filas. Buscar una fila es lo mismo que multiplicar por $$E$$ un vector one-hot (todo ceros, menos un 1 en el lugar del token), y por eso un embedding se entrena como cualquier otra capa. No me crea a mí, compruébelo:

```python
embedding = nn.Embedding(VOCAB_SIZE, D_MODEL)
nn.init.normal_(embedding.weight, mean=0.0, std=D_MODEL**-0.5)

vectors = embedding(src_ids)
print("vectors:", tuple(vectors.shape))  # (B, T, d_model): one vector per token

one_hot = F.one_hot(src_ids, VOCAB_SIZE).float()  # (1, T, |V|)
assert torch.allclose(one_hot @ embedding.weight, vectors)
print("looking up rows = multiplying by one-hot vectors")
```

<pre class="tfs-printed" markdown="0"><code>vectors: (1, 9, 256)
looking up rows = multiplying by one-hot vectors</code></pre>

Fíjese en la inicialización, con números aleatorios de desviación estándar $$d_{\text{model}}^{-1/2}$$ en lugar de los que PyTorch usa por defecto. La razón está en el extremo superior de la arquitectura.

El artículo usa dos veces la misma matriz $$E$$, abajo como embedding y arriba como capa de salida, donde la puntuación del token $$j$$ es el producto escalar del vector final del decodificador, $$\mathbf{h}$$, por la fila $$\mathbf{e}_j$$:

$$z_j = \mathbf{h} \cdot \mathbf{e}_j = \sum_{i=1}^{d_{\text{model}}} h_i\, e_{ji}.$$

El vector final tiene $$d_{\text{model}}$$ componentes de tamaño cercano a 1. Si se suman $$d_{\text{model}}$$ términos aleatorios, cada uno con varianza $$1/d_{\text{model}}$$, la varianza de la suma queda cerca de 1, así que las puntuaciones empiezan siendo pequeñas y parecidas. Es lo que conviene, porque un modelo que no sabe nada debería dudar de todo. En la sección 11 pondremos a prueba esta predicción y nos llevaremos una sorpresa.

Abajo, a esas mismas filas de números pequeños se les suman las señales de posición de la sección 8, cuyos valores llegan hasta 1. La posición taparía el significado, y para evitarlo el artículo multiplica los embeddings por $$\sqrt{d_{\text{model}}}$$:

```python
entries = vectors.flatten().detach()  # every number of the sentence's 9 vectors
scaled = entries * math.sqrt(D_MODEL)

bins = np.linspace(-4, 4, 81)
fig, axes = plt.subplots(2, 1, figsize=(6.4, 3.8), sharex=True)
axes[0].hist(entries, bins=bins, color=COLORS["data"])
axes[0].set_title("Rows of E as initialized", fontsize=10)
axes[1].hist(scaled, bins=bins, color=COLORS["data"])
axes[1].axvspan(-1, 1, color=COLORS["att"], alpha=0.12)  # where position signals live
axes[1].set_title("Times √d_model: the size of the position signals (violet)", fontsize=10)
axes[1].set_xlabel("value of an entry")
plt.tight_layout()
plt.show()

print("std of the entries:", round(entries.std().item(), 3))
print("after scaling:     ", round(scaled.std().item(), 3))
```

<img class="tfs-output" src="/assets/posts/tfs/02/es/output-02.png" alt="Los valores de los embeddings antes y después de multiplicarlos. Arriba, las filas de E recién inicializadas, concentradas en torno a cero; abajo, multiplicadas por √d_model, se reparten casi todas entre −3 y 3, y una franja violeta entre −1 y 1 marca el tamaño de las señales de posición" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>std of the entries: 0.064
after scaling:      1.024</code></pre>

## 4. La atención
{: id="4-attention"}

La atención es una manera de buscar que no se queda con una sola respuesta. Un diccionario de Python compara la consulta con sus claves, encuentra la que coincide exactamente y devuelve su valor. La atención compara la consulta con *todas* las claves, asigna a cada una un peso según lo bien que encaje y devuelve una mezcla ponderada de todos los valores:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/02/es/lookup-light.png" width="760" alt="Cómo busca un diccionario y cómo busca la atención. El diccionario de Python devuelve el valor de la única clave que coincide con la consulta; la atención compara el vector de la consulta con el de cada clave, convierte las puntuaciones en los pesos 0,14, 0,28 y 0,58 y devuelve los valores mezclados en esa proporción" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/02/es/lookup-dark.png" width="760" alt="Cómo busca un diccionario y cómo busca la atención. El diccionario de Python devuelve el valor de la única clave que coincide con la consulta; la atención compara el vector de la consulta con el de cada clave, convierte las puntuaciones en los pesos 0,14, 0,28 y 0,58 y devuelve los valores mezclados en esa proporción" loading="lazy">

Una mezcla así se puede aprender. El diccionario encuentra la clave o no la encuentra, y entre una cosa y otra no hay nada que ajustar. Los pesos de la atención, en cambio, cambian de forma gradual cuando los vectores cambian un poco, y así el entrenamiento puede ajustar cada consulta, cada clave y cada valor en la dirección que mejora la traducción.

En un Transformer cada token hace los tres papeles a la vez. Su vector se multiplica por tres matrices aprendidas, y de ahí salen una **consulta** (qué busca), una **clave** (cómo se lo puede encontrar) y un **valor** (qué entrega a quien lo encuentra):

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/02/es/qkv-light.png" width="760" alt="Los tres papeles de cada token. El vector de cada token, una fila de X, se multiplica por tres matrices aprendidas, W^Q, W^K y W^V, y da las filas de Q, K y V, es decir, su consulta, su clave y su valor; la fila resaltada es la de ▁she" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/02/es/qkv-dark.png" width="760" alt="Los tres papeles de cada token. El vector de cada token, una fila de X, se multiplica por tres matrices aprendidas, W^Q, W^K y W^V, y da las filas de Q, K y V, es decir, su consulta, su clave y su valor; la fila resaltada es la de ▁she" loading="lazy">

¿Por qué tres vectores, si el token es uno? Porque una cosa es lo que *сказала* necesita (el sujeto, su género), otra lo que ofrece a los demás (un verbo en pasado) y otra lo que les entrega.

Con una matriz para cada papel, el modelo puede ajustar los tres por separado.

El cálculo entero cabe en un dibujo:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/02/es/attention-light.png" width="760" alt="Cómo se calcula la atención. Q por K transpuesta da las puntuaciones, que se dividen entre la raíz de d_k, reciben la máscara y pasan por un softmax fila a fila para convertirse en pesos; los pesos por V dan la salida" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/02/es/attention-dark.png" width="760" alt="Cómo se calcula la atención. Q por K transpuesta da las puntuaciones, que se dividen entre la raíz de d_k, reciben la máscara y pasan por un softmax fila a fila para convertirse en pesos; los pesos por V dan la salida" loading="lazy">

Y así se escribe en la notación del curso, con cada consulta, cada clave y cada valor en una fila de su matriz:

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$$

- $$Q$$, de forma $$(T_q, d_k)$$: una consulta por cada posición que pregunta.
- $$K$$, de forma $$(T_k, d_k)$$, y $$V$$, de forma $$(T_k, d_v)$$: una clave y un valor por cada posición a la que se puede mirar.
- $$Q K^\top$$, de forma $$(T_q, T_k)$$: el producto escalar de cada consulta con cada clave, todos de una vez. Si sale grande, los dos vectores apuntan hacia el mismo lado, o sea, encajan bien.
- $$\sqrt{d_k}$$ mantiene las puntuaciones en un rango donde el softmax todavía funciona bien; la sección 5 explica por qué.
- $$M$$, la **máscara**, vale $$0$$ donde está permitido mirar y $$-\infty$$ donde no lo está (sección 6).
- $$\operatorname{softmax}$$, aplicado a cada fila, convierte las puntuaciones en pesos. Primero calcula la exponencial de cada una, con lo que todas quedan positivas y las diferencias se amplían, y luego divide entre la suma para que cada fila sume 1:
  $$\operatorname{softmax}(\mathbf{s})_i = e^{s_i} / \sum_j e^{s_j}$$.
- El resultado, de forma $$(T_q, d_v)$$: para cada consulta, una media ponderada de los valores.

Empecemos con los números del dibujo de la búsqueda, tan pequeños que se pueden comprobar a mano. Hay una consulta, tres claves y tres valores one-hot, para que en la salida se vean los pesos tal cual.

```python
q = torch.tensor([[1.0, 2.0]])  # one query, d_k = 2
k = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])  # three keys
v = torch.eye(3)  # three one-hot values

scores = q @ k.T / math.sqrt(2)
weights = scores.softmax(dim=-1)
print("scores: ", scores)
print("weights:", weights)
print("output: ", weights @ v)
```

<pre class="tfs-printed" markdown="0"><code>scores:  tensor([[0.7071, 1.4142, 2.1213]])
weights: tensor([[0.1400, 0.2840, 0.5760]])
output:  tensor([[0.1400, 0.2840, 0.5760]])</code></pre>

Los productos escalares son $$1$$, $$2$$ y $$3$$; divididos entre $$\sqrt 2$$ dan las puntuaciones, y el softmax las convierte en pesos que suman 1. La tercera clave es la que mejor encaja con la consulta y se lleva la parte más grande, aunque no toda.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

La atención mezcla. Hasta la clave que peor encaja aporta al resultado algo de su valor.
</div>

La función general es la fórmula escrita línea por línea. Las entradas pueden llevar delante cualquier número de dimensiones (un lote de frases, varias cabezas); las dos últimas son siempre las posiciones y los componentes del vector, y por eso la transposición intercambia justo esas dos, `-2` y `-1`.

```python
def attention(q, k, v, mask=None):
    d_k = q.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)  # (..., T_q, T_k): all pairs at once
    if mask is not None:
        scores = scores + mask  # -inf where looking is forbidden
    weights = scores.softmax(dim=-1)  # each row sums to 1
    return weights @ v, weights  # (..., T_q, d_v), and the weights for plotting
```

PyTorch trae su propia versión, `F.scaled_dot_product_attention`, que es más rápida y gasta menos memoria (la usaremos a partir de la lección 5). El resultado es el mismo. Para comprobarlo, comparamos las dos con tensores aleatorios de un tamaño realista y una máscara que oculta algunas posiciones:

```python
q = torch.randn(2, 4, 7, 64)  # (batch, heads, positions, d_k)
k = torch.randn(2, 4, 7, 64)
v = torch.randn(2, 4, 7, 64)
mask = torch.zeros(7, 7)
mask[:, 5:] = float("-inf")  # nobody may look at the last two positions

ours, _ = attention(q, k, v, mask)
theirs = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
assert torch.allclose(ours, theirs, atol=1e-5)
print("same output as torch's scaled_dot_product_attention")
```

<pre class="tfs-printed" markdown="0"><code>same output as torch&#x27;s scaled_dot_product_attention</code></pre>

En el Transformer esta función hace dos trabajos distintos, según de dónde vengan las consultas, las claves y los valores.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/02/es/self-cross-light.png" width="760" alt="Un mecanismo con dos usos. Dos cuadrículas de pesos de atención con tokens reales: en la autoatención del codificador, cada token inglés es una consulta y también una clave; en la atención cruzada del decodificador, las consultas son los tokens rusos y las claves, los ingleses" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/02/es/self-cross-dark.png" width="760" alt="Un mecanismo con dos usos. Dos cuadrículas de pesos de atención con tokens reales: en la autoatención del codificador, cada token inglés es una consulta y también una clave; en la atención cruzada del decodificador, las consultas son los tokens rusos y las claves, los ingleses" loading="lazy">

En la **autoatención** las tres cosas vienen de la misma frase. Cada token inglés mira a todos los tokens ingleses, y el resultado es una versión de la frase en la que cada uno sabe algo de los demás, estén cerca o lejos.

En la **atención cruzada** las consultas vienen del lado ruso, y las claves y los valores, del inglés. Aquí es donde la traducción lee el original. El decodificador tiene además su propia autoatención, sobre los tokens rusos ya escritos, y en la sección 6 veremos qué es lo que no debe mirar.

## 5. Por qué se divide entre $$\sqrt{d_k}$$
{: id="5-why-divide-by-sqrtd_k"}

Supongamos que los componentes de una consulta $$\mathbf{q}$$ y de una clave $$\mathbf{k}$$ son independientes, con media 0 y varianza 1. (En un modelo de verdad lo son solo a grandes rasgos, pero lo que nos interesa es cómo crecen los valores con $$d_k$$.) El producto escalar de los dos vectores es una suma de $$d_k$$ términos independientes, y las varianzas de términos independientes se suman:

$$\operatorname{Var}(\mathbf{q} \cdot \mathbf{k}) = \sum_{i=1}^{d_k} \operatorname{Var}(q_i k_i)
= \sum_{i=1}^{d_k} \mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = d_k.$$

Las puntuaciones, por tanto, tienen una dispersión que crece como $$\sqrt{d_k}$$, y son más grandes cuanto más ancha es la cabeza. El softmax las pasa por una exponencial, que agranda todavía más las diferencias, y casi todo el peso acaba en una sola clave. Entonces el aprendizaje se atasca, porque la derivada de la salida $$p_i$$ del softmax respecto a una puntuación $$s_j$$ es

$$\frac{\partial p_i}{\partial s_j} = p_i\,(\delta_{ij} - p_j),$$

donde $$\delta_{ij}$$ vale 1 cuando $$i = j$$ y 0 en los demás casos. Si una $$p$$ está cerca de 1 y las demás cerca de 0, todas estas derivadas quedan cerca de 0. El gradiente deja de llegar a las puntuaciones, y las consultas y las claves dejan de aprender. Al dividir entre $$\sqrt{d_k}$$, la varianza vuelve a ser 1, sea cual sea la anchura de la cabeza.

Comprobemos las dos afirmaciones. Para cinco anchuras de cabeza tomamos 2000 consultas aleatorias con 16 claves aleatorias cada una, medimos la varianza de las puntuaciones y miramos cómo reparte el softmax el peso entre las claves, con la división y sin ella. Para ver la forma típica, ordenamos de mayor a menor los 16 pesos de cada consulta y calculamos la media de todas las consultas:

```python
def sorted_weights(scores):
    weights = scores.softmax(dim=-1)  # (queries, 16)
    largest_first = weights.sort(dim=-1, descending=True).values
    return largest_first.mean(dim=0)  # the typical shape over all queries


results = {}
for d_k in [4, 16, 64, 256, 1024]:
    q = torch.randn(2_000, 1, d_k)  # 2 000 random queries
    k = torch.randn(2_000, 16, d_k)  # 16 random keys for each
    scores = (q @ k.transpose(-2, -1)).squeeze(1)  # (2 000, 16)
    results[d_k] = {
        "variance": scores.var().item(),
        "raw": sorted_weights(scores),
        "scaled": sorted_weights(scores / math.sqrt(d_k)),
    }

fig, axes = plt.subplots(2, 3, figsize=(9, 4.2), sharey=True)
for col, d_k in enumerate([4, 64, 1024]):
    for row_index, version in enumerate(["raw", "scaled"]):
        ax = axes[row_index, col]
        ax.bar(range(16), results[d_k][version], color=COLORS["att"])
        ax.set_xticks([])
        label = "raw" if version == "raw" else "÷ √d_k"
        ax.set_title(f"d_k = {d_k}, {label}", fontsize=10)
axes[0, 0].set_ylabel("weight")
axes[1, 0].set_ylabel("weight")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/02/es/output-03.png" alt="Los pesos de la atención, con la división y sin ella. Arriba, sin dividir: con d_k = 4 el peso mayor pasa un poco de 0,4, con 64 supera 0,8 y con 1024 se lo lleva casi todo. Abajo, divididos entre √d_k: la misma bajada suave en las tres anchuras" loading="lazy">

Sin la división (arriba), cuanto más ancha es la cabeza, más peso se lleva la puntuación mayor, hasta que la atención deja de mezclar y se queda con una sola clave. Con ella (abajo), los pesos conservan la misma forma en todas las anchuras. En números:

```python
rows = []
for d_k, result in results.items():
    rows.append(
        {
            "d_k": d_k,
            "variance of q·k": result["variance"],
            "top weight, raw": result["raw"][0].item(),
            "top weight, ÷ √d_k": result["scaled"][0].item(),
        }
    )
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">d_k</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">variance of q·k</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">top weight, raw</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">top weight, ÷ √d_k</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.35</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">63.05</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">253.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.92</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">998.28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td></tr></tbody></table></div>

<p class="takeaway" markdown="1">Cuando $$d_k$$ pasa de 4 a 1024, la varianza de las puntuaciones crece en la misma proporción, como predecía el cálculo. El peso mayor, si no se divide, sube de 0,43 a 0,96; si se divide, se queda entre 0,23 y 0,25.</p>

Nuestras cabezas tienen $$d_k = 64$$, igual que las del artículo de 2017.

## 6. Las máscaras
{: id="6-masks"}

La atención deja que cada posición mire a todas las demás. Hay dos tipos de miradas que debemos prohibir.

**El relleno.** Las frases de un lote tienen longitudes distintas y un tensor tiene que ser rectangular, así que las más cortas se completan con el token `<pad>`.

Ese relleno no es texto, y ninguna posición debería prestarle atención. Formemos un lote con tres frases, una corta, una larga y la nuestra:

```python
def pad_batch(sequences):
    longest = max(len(ids) for ids in sequences)
    batch = torch.full((len(sequences), longest), PAD)  # start with all <pad>
    for row_index, ids in enumerate(sequences):
        batch[row_index, : len(ids)] = torch.tensor(ids)  # then each sentence from the left
    return batch


word_counts = valid.en.str.split().str.len()
short_sentence = valid.en[word_counts == 2].iloc[0]
long_sentence = valid.en[word_counts == 10].iloc[0]
sentences = [EN_EXAMPLE, short_sentence, long_sentence]

src = pad_batch([tokenizer.encode(sentence).ids for sentence in sentences])
for ids in src.tolist():
    print(ids)  # the ids the model receives; <pad> is 0
```

<pre class="tfs-printed" markdown="0"><code>[385, 9581, 310, 15272, 683, 713, 378, 10890, 17, 0, 0]
[256, 10, 78, 10890, 17, 0, 0, 0, 0, 0, 0]
[402, 496, 462, 1157, 1894, 265, 389, 4293, 879, 1995, 17]</code></pre>

**El futuro.** El decodificador se entrena con frases rusas enteras (la sección 10 muestra cómo), pero cuando traduce escribe token a token y no puede ver los que todavía no ha escrito.

Por eso, durante el entrenamiento, la posición $$t$$ solo puede mirar las posiciones hasta $$t$$. Si viera más allá, el modelo aprendería a copiar la palabra siguiente en lugar de predecirla.

Las dos reglas se escriben en la máscara $$M$$ de la fórmula, que se suma a las puntuaciones antes del softmax. Donde está permitido mirar, $$M$$ vale $$0$$ y no cambia nada. Donde está prohibido, $$M$$ vale $$-\infty$$, y como $$e^{-\infty} = 0$$, el softmax le da a esa posición un peso exactamente igual a cero y reparte todo el peso entre las demás:

```python
scores = torch.tensor([2.0, 0.5, 1.0, 1.0])
mask = torch.tensor([0.0, 0.0, float("-inf"), float("-inf")])  # the last two are forbidden
print("without the mask:", scores.softmax(dim=0))
print("with the mask:   ", (scores + mask).softmax(dim=0))
```

<pre class="tfs-printed" markdown="0"><code>without the mask: tensor([0.5105, 0.1139, 0.1878, 0.1878])
with the mask:    tensor([0.8176, 0.1824, 0.0000, 0.0000])</code></pre>

Las dos funciones de máscara hacen justo eso con lotes enteros. Devuelven tensores de formas algo raras, `(B, 1, 1, T)` y `(1, 1, T, T)`, pensadas para el **broadcasting**. Las puntuaciones de la atención con varias cabezas tienen la forma `(B, h, T_q, T_k)`, y PyTorch estira cada dimensión de tamaño 1 hasta que las dos formas encajan.

Así, la máscara de relleno de una frase vale para todas las cabezas y todas las consultas, y con una sola máscara causal basta para todas las frases y todas las cabezas.

```python
def padding_mask(ids, pad_id):
    mask = torch.zeros(ids.shape, device=ids.device)
    mask[ids == pad_id] = float("-inf")
    return mask[:, None, None, :]  # (B, 1, 1, T)


def causal_mask(length, device=None):
    upper = torch.full((length, length), float("-inf"), device=device).triu(diagonal=1)
    return upper[None, None, :, :]  # (1, 1, T, T): row t may look at columns 0..t
```

Esta es la máscara de relleno de nuestro lote. Cualquier consulta puede mirar las claves en violeta intenso, y ninguna puede mirar las pálidas, que son `<pad>`.

```python
batch_tokens = []
for ids in src.tolist():
    batch_tokens.append([tokenizer.id_to_token(token_id) for token_id in ids])

allowed = padding_mask(src, PAD)[:, 0, 0, :] == 0  # (3, T): True where looking is allowed
token_chips(
    batch_tokens,
    labels=["sentence 1", "sentence 2", "sentence 3"],
    strong=lambda row_index, col, token: bool(allowed[row_index, col]),
    role="att",
    size=10,
)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/02/es/output-04.png" alt="La máscara de relleno de tres frases. En violeta intenso, los tokens que se pueden mirar; en violeta pálido, los de relleno, dos en la primera frase y seis en la segunda; la tercera, la más larga, no lleva ninguno" loading="lazy">

Y esta es la máscara causal de la frase rusa, con una fila por consulta. La fila $$t$$ puede mirar las columnas violetas, que son las posiciones hasta la $$t$$ incluida.

```python
ru_tokens = tokenizer.encode(RU_EXAMPLE).tokens
may_look = causal_mask(len(ru_tokens))[0, 0] == 0  # (T, T): True where looking is allowed

heatmap(
    may_look,
    rows=ru_tokens,
    cols=ru_tokens,
    low="grid",  # masked cells grey
    title="Causal mask: no looking ahead",
    xlabel="keys",
    ylabel="queries",
)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/02/es/output-05.png" alt="La máscara causal prohíbe mirar adelante. Una escalera violeta: cada token ruso, en su fila, ve los tokens anteriores y se ve a sí mismo; los que vienen después están en gris" loading="lazy">

Para saber si las máscaras cumplen su función, hacemos dos comprobaciones con una atención que todavía no tiene proyecciones ni cabezas. Las consultas, las claves y los valores son los propios embeddings escalados, y a las máscaras les quitamos la dimensión de las cabezas. Con la máscara de relleno, la frase corta da exactamente la misma salida dentro del lote, con todo su relleno, que a solas y sin él:

```python
x = embedding(src) * math.sqrt(D_MODEL)  # (3, T, d_model)
no_heads_mask = padding_mask(src, PAD)[:, 0]  # (3, 1, T)
out_batch, _ = attention(x, x, x, no_heads_mask)

alone_ids = torch.tensor([tokenizer.encode(short_sentence).ids])
x_alone = embedding(alone_ids) * math.sqrt(D_MODEL)
out_alone, _ = attention(x_alone, x_alone, x_alone)

n = alone_ids.shape[1]
assert torch.allclose(out_batch[1, :n], out_alone[0], atol=1e-5)
print("padding changes nothing for the real tokens")
```

<pre class="tfs-printed" markdown="0"><code>padding changes nothing for the real tokens</code></pre>

Y con la máscara causal podemos cambiar el último token de la frase rusa sin que varíe nada de lo que va antes:

```python
ru_ids = torch.tensor([tokenizer.encode(RU_EXAMPLE).ids])
changed_ids = ru_ids.clone()
changed_ids[0, -1] = tokenizer.token_to_id("!")  # replace the final "." with "!"

outputs = []
for ids in [ru_ids, changed_ids]:
    x = embedding(ids) * math.sqrt(D_MODEL)
    out, _ = attention(x, x, x, causal_mask(ids.shape[1])[0])  # (1, T, T) without the heads
    outputs.append(out)

assert torch.allclose(outputs[0][0, :-1], outputs[1][0, :-1])
assert not torch.allclose(outputs[0][0, -1], outputs[1][0, -1])
print("earlier positions can't see the change; the last one can")
```

<pre class="tfs-printed" markdown="0"><code>earlier positions can&#x27;t see the change; the last one can</code></pre>

## 7. Varias cabezas
{: id="7-several-heads"}

Con una sola atención, cada posición recibe una sola media ponderada, es decir, reparte su atención de una sola manera. Pero una palabra suele necesitar varias cosas a la vez. El verbo *сказала* necesita el sujeto y su género, el tiempo verbal de *said* y la palabra que está traduciendo, y todo eso puede encontrarse en sitios distintos de la frase.

El artículo lo resuelve con la **atención multicabeza**, $$h$$ atenciones en paralelo, cada una con proyecciones propias para que pueda aprender su manera de mirar:

$$\operatorname{head}_i = \operatorname{Attention}(X W_i^Q,\ X W_i^K,\ X W_i^V), \qquad
\operatorname{MultiHead}(X) = \operatorname{Concat}(\operatorname{head}_1, \dots, \operatorname{head}_h)\, W^O.$$

- $$X$$, de forma $$(T, d_{\text{model}})$$: los vectores de las posiciones.
- $$W_i^Q, W_i^K, W_i^V$$, cada una de forma $$(d_{\text{model}}, d_k)$$: lo que la cabeza $$i$$ pide, ofrece y entrega.
- $$W^O$$, de forma $$(d_{\text{model}}, d_{\text{model}})$$: vuelve a mezclar los resultados de las cabezas en un solo vector por posición.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

Cada cabeza trabaja en un espacio más pequeño, de $$d_k = d_{\text{model}} / h$$ componentes, y todas juntas cuestan más o menos lo mismo que una sola atención con la anchura completa. El modelo obtiene varios patrones por el precio de uno.
</div>

En el código nadie guarda $$h$$ matrices pequeñas por separado. Una sola proyección grande calcula las consultas de todas las cabezas a la vez, y el resultado se corta en $$h$$ rebanadas de $$d_k$$ componentes:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/02/es/heads-light.png" width="760" alt="Atención con cuatro cabezas. Los 256 números de cada posición se reparten entre 4 cabezas de 64; cada cabeza calcula la atención sobre su rebanada, y los resultados se concatenan y se mezclan con W^O" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/02/es/heads-dark.png" width="760" alt="Atención con cuatro cabezas. Los 256 números de cada posición se reparten entre 4 cabezas de 64; cada cabeza calcula la atención sobre su rebanada, y los resultados se concatenan y se mezclan con W^O" loading="lazy">

El corte solo cambia la forma del tensor, pero es la línea menos intuitiva de todo el modelo. Conviene verlo con números que se puedan seguir. Tomamos dos tokens de ocho componentes cada uno, numerados del 0 al 15, y los repartimos entre dos cabezas de cuatro.

```python
tiny = torch.arange(16.0).reshape(1, 2, 8)  # (B=1, T=2, d_model=8)
print(tiny)

split = tiny.view(1, 2, 2, 4)  # (B, T, h, d_k): each vector cut into 2 pieces of 4
heads_first = split.transpose(1, 2)  # (B, h, T, d_k): heads become a batch dimension
print(heads_first)
```

<pre class="tfs-printed" markdown="0"><code>tensor([[[ 0.,  1.,  2.,  3.,  4.,  5.,  6.,  7.],
         [ 8.,  9., 10., 11., 12., 13., 14., 15.]]])
tensor([[[[ 0.,  1.,  2.,  3.],
          [ 8.,  9., 10., 11.]],

         [[ 4.,  5.,  6.,  7.],
          [12., 13., 14., 15.]]]])</code></pre>

La cabeza 0 se queda con los cuatro primeros componentes de cada token (0–3 y 8–11), y la cabeza 1, con los cuatro últimos.

Después de `transpose`, las cabezas pasan a ser una dimensión más del lote, y `attention` trabaja con todas a la vez sin saber que existen. Para volver a unirlas se hace lo mismo al revés, `transpose` y luego `reshape`. La clase queda así:

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)  # the queries of all heads at once
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)  # mixes the heads back together
        self.weights = None  # the last attention weights, kept for plotting

    def split_heads(self, x):
        batch, length, _ = x.shape
        x = x.view(batch, length, self.n_heads, self.d_k)  # (B, T, h, d_k)
        return x.transpose(1, 2)  # (B, h, T, d_k)

    def forward(self, x_query, x_key_value, mask=None):
        q = self.split_heads(self.w_q(x_query))
        k = self.split_heads(self.w_k(x_key_value))
        v = self.split_heads(self.w_v(x_key_value))
        out, self.weights = attention(q, k, v, mask)  # (B, h, T, d_k)
        batch, _, length, _ = out.shape
        out = out.transpose(1, 2).reshape(batch, length, -1)  # concatenate: (B, T, d_model)
        return self.w_o(out)
```

Las consultas salen de `x_query`, y las claves y los valores, de `x_key_value`. En la autoatención los dos argumentos son la misma secuencia; en la atención cruzada, el lado ruso y la memoria del codificador.

PyTorch también trae una clase ya hecha, `nn.MultiheadAttention`, que guarda las tres proyecciones de entrada en una sola matriz. Copiamos en ella nuestros pesos y comparamos las salidas:

```python
ours = MultiHeadAttention(D_MODEL, N_HEADS)
theirs = nn.MultiheadAttention(D_MODEL, N_HEADS, batch_first=True)

with torch.no_grad():
    in_weights = [ours.w_q.weight, ours.w_k.weight, ours.w_v.weight]
    in_biases = [ours.w_q.bias, ours.w_k.bias, ours.w_v.bias]
    theirs.in_proj_weight.copy_(torch.cat(in_weights))
    theirs.in_proj_bias.copy_(torch.cat(in_biases))
    theirs.out_proj.weight.copy_(ours.w_o.weight)
    theirs.out_proj.bias.copy_(ours.w_o.bias)

x = torch.randn(2, 9, D_MODEL)
mask = causal_mask(9)
out_ours = ours(x, x, mask)
out_theirs, _ = theirs(x, x, x, attn_mask=mask[0, 0])
assert torch.allclose(out_ours, out_theirs, atol=1e-5)

n_params = sum(p.numel() for p in ours.parameters())
print("same output as nn.MultiheadAttention;", n_params, "parameters = 4 × (d² + d)")
```

<pre class="tfs-printed" markdown="0"><code>same output as nn.MultiheadAttention; 263168 parameters = 4 × (d² + d)</code></pre>

## 8. El orden de las palabras
{: id="8-word-order"}

La atención tiene un punto ciego. No sabe en qué lugar está cada palabra. Cada salida es una media ponderada de todas las posiciones, y una media no depende del orden de los sumandos. Si barajamos las palabras de la frase, las salidas se barajan igual y no cambia nada más:

```python
x = embedding(src_ids) * math.sqrt(D_MODEL)  # (1, T, d_model)
shuffle = torch.randperm(x.shape[1])

out = ours(x, x)
out_shuffled = ours(x[:, shuffle], x[:, shuffle])
assert torch.allclose(out[:, shuffle], out_shuffled, atol=1e-5)

shuffled_tokens = [encoding.tokens[i] for i in shuffle.tolist()]
token_chips([encoding.tokens, shuffled_tokens], labels=["sentence", "shuffled"])
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/02/es/output-06.png" alt="La frase en su orden y barajada. Arriba, los nueve tokens tal como venían; abajo, los mismos en otro orden, desde ▁said hasta ▁The" loading="lazy">

Para la atención por sí sola, estas dos filas son la misma frase. Un traductor así no sirve, porque *she said the researcher was exhausted* y *the researcher said she was exhausted* no dicen lo mismo ni se traducen igual. Hay que escribir la posición en el propio vector, y el artículo lo hace sumándole una **codificación posicional**. Para la posición $$pos$$ y el par de componentes $$2i$$ y $$2i+1$$,

$$PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \qquad
PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right).$$

- $$pos$$ es la posición, $$0, 1, 2, \dots$$
- Cada par de componentes son el seno y el coseno de una misma frecuencia $$\omega_i = 10000^{-2i/d_{\text{model}}}$$. Las frecuencias bajan en progresión geométrica desde 1 hasta $$1/10000$$. Los primeros pares giran deprisa de una posición a la siguiente, como el segundero de un reloj; los últimos apenas se mueven en toda una frase, como la aguja de las horas. Juntos le dan a cada posición un patrón propio, igual que las agujas de un reloj distinguen entre sí todos los minutos de sus doce horas.
- Los valores quedan entre $$-1$$ y $$1$$, un tamaño parecido al de los embeddings escalados a los que se suman (sección 3).

```python
def positional_encoding(max_len, d_model):
    positions = torch.arange(max_len).unsqueeze(1)  # (max_len, 1)
    frequencies = 10_000 ** (-torch.arange(0, d_model, 2) / d_model)  # (d_model / 2,)
    angles = positions * frequencies  # (max_len, d_model / 2)
    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = torch.sin(angles)  # even entries
    pe[:, 1::2] = torch.cos(angles)  # odd entries
    return pe


pe = positional_encoding(256, D_MODEL)
```

¿Por qué senos y cosenos, en vez de, por ejemplo, el número de la posición tal cual? Por la identidad $$\sin a \sin b + \cos a \cos b = \cos(a - b)$$. Si se aplica a cada par de componentes, el producto escalar de las codificaciones de las posiciones $$p$$ y $$p + k$$ es

$$PE_p \cdot PE_{p+k} = \sum_i \cos(k\,\omega_i),$$

que depende solo de la distancia $$k$$, esté donde esté el par dentro de la frase. La atención compara posiciones mediante productos escalares, así que «la palabra de dos posiciones atrás» le parece igual al principio de la frase que al final. Lo comprobamos desde tres posiciones de partida:

```python
offsets = range(64)
curves = {}
for start in [0, 20, 100]:
    curves[start] = [(pe[start] @ pe[start + offset]).item() for offset in offsets]

assert np.allclose(curves[0], curves[20], atol=1e-3)
assert np.allclose(curves[0], curves[100], atol=1e-3)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.4, 1]})
axes[0].imshow(pe[:64].T, cmap="PuOr", aspect="auto", vmin=-1, vmax=1)
axes[0].set_xlabel("position")
axes[0].set_ylabel("entry of the vector")
axes[0].set_title("Positional encoding: fast hands at the top")
axes[0].grid(False)
styles = {0: "-", 20: "--", 100: ":"}  # the curves overlap; line styles tell them apart
for start, dots in curves.items():
    axes[1].plot(offsets, dots, linestyle=styles[start], label=f"from position {start}")
axes[1].set_xlabel("distance k")
axes[1].set_ylabel("PE(p) · PE(p + k)")
axes[1].set_title("Similarity depends only on distance")
axes[1].legend()
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/02/es/output-07.png" alt="La codificación posicional y el parecido entre posiciones. A la izquierda, un mapa de 64 posiciones por 256 componentes, con bandas que arriba alternan deprisa y abajo casi no cambian. A la derecha, el producto escalar de dos posiciones según la distancia: las tres curvas, medidas desde las posiciones 0, 20 y 100, coinciden y bajan de casi 130 a poco más de 60" loading="lazy">

A la izquierda, cada columna es el vector de una posición; las filas de arriba alternan deprisa y las de abajo apenas cambian. A la derecha, las tres curvas se superponen, y el parecido disminuye según se alejan las posiciones.

Llama y DeepSeek usan una descendiente de esta idea, la codificación posicional rotatoria (RoPE), que aplica el giro dentro de la propia atención; la construiremos en la lección 5.

## 9. El resto de la capa
{: id="9-the-rest-of-a-layer"}

La atención es una de las dos subcapas que forman una capa del Transformer; la otra es una red feed-forward. Las dos llevan el mismo envoltorio:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/02/es/add-norm-light.png" width="760" alt="El envoltorio de cada subcapa en el Transformer de 2017. La entrada x pasa por la subcapa y el dropout, la conexión residual vuelve a sumarle x y el resultado se normaliza: LayerNorm(x + Dropout(Sublayer(x)))" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/02/es/add-norm-dark.png" width="760" alt="El envoltorio de cada subcapa en el Transformer de 2017. La entrada x pasa por la subcapa y el dropout, la conexión residual vuelve a sumarle x y el resultado se normaliza: LayerNorm(x + Dropout(Sublayer(x)))" loading="lazy">

**La red feed-forward.** La atención mueve información entre posiciones; la red feed-forward trabaja después con lo que ha reunido cada posición, por separado y con los mismos pesos para todas:

$$\operatorname{FFN}(\mathbf{x}) = \max(0,\ \mathbf{x} W_1 + \mathbf{b}_1)\, W_2 + \mathbf{b}_2,$$

donde $$W_1$$ tiene la forma $$(d_{\text{model}}, d_{\text{ff}})$$ y $$W_2$$, la forma $$(d_{\text{ff}}, d_{\text{model}})$$. El vector se ensancha cuatro veces, pasa por una ReLU, $$\max(0, \cdot)$$, que pone a cero los componentes negativos, y se vuelve a estrechar. Sin la ReLU todo se quedaría en una multiplicación de matrices corriente, porque $$W_1 W_2$$ se reduce a una sola matriz.

Según los estudios de modelos ya entrenados, estas capas parecen funcionar como una especie de memoria, en la que la primera matriz reconoce patrones en el vector y la segunda añade lo que va asociado a ellos<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Geva, M., Schuster, R., Berant, J., Levy, O. (2021). Transformer Feed-Forward Layers Are Key-Value Memories. EMNLP.">1</a>]</sup>.

```python
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)  # widen
        self.linear2 = nn.Linear(d_ff, d_model)  # and narrow back

    def forward(self, x):
        return self.linear2(torch.relu(self.linear1(x)))


feed_forward = FeedForward(D_MODEL, D_FF)
print("feed-forward:", sum(p.numel() for p in feed_forward.parameters()), "parameters")
print("attention:   ", sum(p.numel() for p in ours.parameters()), "parameters")
```

<pre class="tfs-printed" markdown="0"><code>feed-forward: 525568 parameters
attention:    263168 parameters</code></pre>

<p class="takeaway" markdown="1">Dos de cada tres parámetros de una capa del codificador están en la red feed-forward, el doble de los que tiene la atención.</p>

**La conexión residual.** La salida de cada subcapa *se suma* a su entrada, $$\mathbf{x} + \operatorname{Sublayer}(\mathbf{x})$$<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR.">2</a>]</sup>. Así la subcapa solo tiene que aprender una corrección de lo que ya hay, en vez de rehacer el vector entero. Además, durante el entrenamiento, el gradiente que se propaga hacia atrás atraviesa cada «+» sin perder nada, por muchas capas que haya apiladas. El resultado se puede imaginar como un **flujo residual**<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Elhage, N. et al. (2021). A Mathematical Framework for Transformer Circuits. Where the &quot;residual stream&quot; comes from.">3</a>]</sup>, un vector por token que va desde el embedding hasta la salida; cada subcapa lee de él y le suma su aportación. Entre otras cosas, el flujo lleva el embedding de entrada hasta la última capa, y en la sección 11 veremos que eso importa más de lo que parece.

**La normalización de capa**<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Ba, J. L., Kiros, J. R., Hinton, G. E. (2016). Layer Normalization.">4</a>]</sup> (LayerNorm) mantiene los números del flujo en un rango estable, sumen lo que sumen las subcapas. Lleva cada vector a media 0 y varianza 1 y luego deja que el modelo elija su propia escala y su propio desplazamiento:

$$\operatorname{LayerNorm}(\mathbf{x}) = \boldsymbol{\gamma} \odot \frac{\mathbf{x} - \mu}{\sqrt{\sigma^2 +
\epsilon}} + \boldsymbol{\beta}, \qquad \mu = \frac{1}{d}\sum_i x_i, \quad \sigma^2 = \frac{1}{d}\sum_i (x_i -
\mu)^2.$$

Aquí $$\mu$$ y $$\sigma^2$$ son la media y la varianza de los componentes del propio vector; $$\boldsymbol{\gamma}$$ y $$\boldsymbol{\beta}$$ son vectores aprendidos de longitud $$d_{\text{model}}$$ que empiezan en 1 y en 0; $$\epsilon$$ evita dividir entre cero, y $$\odot$$ multiplica componente a componente. Escribimos la fórmula y la comparamos con la versión de PyTorch:

```python
def layer_norm(x, gamma, beta, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    variance = x.var(dim=-1, keepdim=True, unbiased=False)
    return gamma * (x - mean) / torch.sqrt(variance + eps) + beta


norm = nn.LayerNorm(D_MODEL)
x = torch.randn(2, 9, D_MODEL) * 3 + 1  # vectors with mean 1 and standard deviation 3
normalized = layer_norm(x, norm.weight, norm.bias)
assert torch.allclose(normalized, norm(x), atol=1e-5)

before, after = x[0, 0], normalized[0, 0]  # one vector
print("before: mean", round(before.mean().item(), 2), "std", round(before.std().item(), 2))
print("after:  mean", round(after.mean().item(), 2), "std", round(after.std().item(), 2))
print("same as nn.LayerNorm; from here on we use PyTorch's")
```

<pre class="tfs-printed" markdown="0"><code>before: mean 1.22 std 2.85
after:  mean 0.0 std 1.0
same as nn.LayerNorm; from here on we use PyTorch&#x27;s</code></pre>

El artículo de 2017 normaliza después de sumar, $$\operatorname{LayerNorm}(\mathbf{x} + \operatorname{Sublayer}(\mathbf{x}))$$; son las cajas «suma y normalización» del esquema. Desde entonces, la mayoría de los modelos normaliza antes de la subcapa, y en la lección 5 mediremos la diferencia.

Queda el **dropout**, con probabilidad $$0{,}1$$, en la salida de cada subcapa y en los embeddings. Durante el entrenamiento pone a cero algunos componentes al azar (y aumenta los demás para compensar), y así el modelo no puede acostumbrarse a depender de ninguno en particular.

## 10. El modelo completo
{: id="10-the-whole-model"}

Una capa del codificador se compone de autoatención y una red feed-forward, cada una en el envoltorio que acabamos de ver. Las dos líneas de `forward` son una sola fórmula, $$\operatorname{LayerNorm}(\mathbf{x} + \operatorname{Dropout}(
\operatorname{Sublayer}(\mathbf{x})))$$, aplicada dos veces:

```python
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, n_heads)
        self.feed_forward = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        x = self.norm1(x + self.dropout(self.self_attention(x, x, src_mask)))
        x = self.norm2(x + self.dropout(self.feed_forward(x)))
        return x
```

La capa del decodificador lleva entre las dos una subcapa más, la atención cruzada, que toma las consultas del lado ruso, y las claves y los valores, de la memoria del codificador. Aquí la autoatención recibe la máscara causal, y la atención cruzada, la máscara de relleno de la frase inglesa, para que ningún token ruso preste atención al relleno.

```python
class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, n_heads)
        self.cross_attention = MultiHeadAttention(d_model, n_heads)
        self.feed_forward = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.norm1(x + self.dropout(self.self_attention(x, x, tgt_mask)))
        x = self.norm2(x + self.dropout(self.cross_attention(x, memory, src_mask)))
        x = self.norm3(x + self.dropout(self.feed_forward(x)))
        return x
```

El decodificador se entrena con **teacher forcing**, es decir, leyendo siempre la traducción correcta aunque él hubiera escrito otra cosa. Recibe la frase rusa desplazada una posición a la derecha, detrás de un token `<bos>` (*beginning of sentence*, principio de frase), y en cada posición predice el token siguiente. Gracias a la máscara causal, con una sola pasada por la frase se entrenan todas las posiciones a la vez, y ninguna puede espiar su respuesta.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/02/es/shift-right-light.png" width="760" alt="El decodificador lee la traducción desplazada a la derecha. Recibe &lt;bos&gt; y los tokens rusos, y en cada posición aprende a predecir el token siguiente, hasta llegar a &lt;eos&gt;" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/02/es/shift-right-dark.png" width="760" alt="El decodificador lee la traducción desplazada a la derecha. Recibe &lt;bos&gt; y los tokens rusos, y en cada posición aprende a predecir el token siguiente, hasta llegar a &lt;eos&gt;" loading="lazy">

El modelo completo lo junta todo. La misma matriz $$E$$ cumple tres funciones, como embedding del original, como embedding de la traducción (en la lección 1 construimos un solo vocabulario para los dos idiomas) y como capa de salida. Que la salida y el embedding compartan matriz ahorra parámetros y además suele mejorar los modelos de lenguaje<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Press, O., Wolf, L. (2017). Using the Output Embedding to Improve Language Models. EACL.">5</a>]</sup>.

Aparte de `forward`, la clase tiene tres métodos. `embed` convierte los identificadores en vectores con su posición, `encode` ejecuta el codificador, y `decode` ejecuta el decodificador y devuelve las puntuaciones. Van separados para que, al traducir, podamos llamar una vez al codificador y muchas al decodificador.

```python
class Transformer(nn.Module):
    def __init__(
        self, vocab_size, d_model, n_heads, d_ff, n_layers, dropout, pad_id, max_len=256
    ):
        super().__init__()
        self.d_model = d_model
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=d_model**-0.5)
        # the positional encoding is fixed, not trained: a buffer, not a parameter
        self.register_buffer("pe", positional_encoding(max_len, d_model))
        self.encoder = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.decoder = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.dropout = nn.Dropout(dropout)

    def embed(self, ids):
        x = self.embedding(ids) * math.sqrt(self.d_model) + self.pe[: ids.shape[1]]
        return self.dropout(x)

    def encode(self, src):
        src_mask = padding_mask(src, self.pad_id)
        x = self.embed(src)
        for layer in self.encoder:
            x = layer(x, src_mask)
        return x  # the memory: (B, T_src, d_model)

    def decode(self, tgt, memory, src):
        src_mask = padding_mask(src, self.pad_id)
        tgt_mask = padding_mask(tgt, self.pad_id) + causal_mask(tgt.shape[1], tgt.device)
        x = self.embed(tgt)
        for layer in self.decoder:
            x = layer(x, memory, src_mask, tgt_mask)
        return x @ self.embedding.weight.T  # scores for every token: (B, T_tgt, |V|)

    def forward(self, src, tgt):
        return self.decode(tgt, self.encode(src), src)


model = Transformer(VOCAB_SIZE, D_MODEL, N_HEADS, D_FF, N_LAYERS, DROPOUT, PAD).to(device)
print(sum(p.numel() for p in model.parameters()), "parameters")
```

<pre class="tfs-printed" markdown="0"><code>9625600 parameters</code></pre>

Antes de usar el modelo, pasemos por él una frase a mano, método por método, para ver qué forma tienen los tensores en cada paso. Es el esquema de la sección 2 puesto en marcha con nuestra frase:

```python
src = torch.tensor([tokenizer.encode(EN_EXAMPLE).ids], device=device)
tgt = torch.tensor([[BOS] + tokenizer.encode(RU_EXAMPLE).ids], device=device)

steps = []
model.eval()
with torch.no_grad():
    x = model.embed(src)
    steps.append(("English ids → vectors + positions", tuple(x.shape)))
    for i, layer in enumerate(model.encoder):
        x = layer(x, padding_mask(src, PAD))
        steps.append((f"encoder layer {i + 1}", tuple(x.shape)))
    memory = x

    y = model.embed(tgt)
    steps.append(("Russian ids → vectors + positions", tuple(y.shape)))
    tgt_mask = padding_mask(tgt, PAD) + causal_mask(tgt.shape[1], device)
    for i, layer in enumerate(model.decoder):
        y = layer(y, memory, padding_mask(src, PAD), tgt_mask)
        steps.append((f"decoder layer {i + 1}, reading the memory", tuple(y.shape)))
    scores = y @ model.embedding.weight.T
    steps.append(("× Eᵀ: a score for every token", tuple(scores.shape)))

table(pd.DataFrame(steps, columns=["step", "shape (B, T, ·)"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">step</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">shape (B, T, ·)</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">English ids → vectors + positions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1, 9, 256)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">encoder layer 1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1, 9, 256)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">encoder layer 2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1, 9, 256)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">encoder layer 3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1, 9, 256)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Russian ids → vectors + positions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1, 13, 256)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">decoder layer 1, reading the memory</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1, 13, 256)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">decoder layer 2, reading the memory</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1, 13, 256)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">decoder layer 3, reading the memory</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1, 13, 256)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">× Eᵀ: a score for every token</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1, 13, 16000)</td></tr></tbody></table></div>

Cada capa conserva la forma que recibe, un vector de 256 números por token. El codificador nunca ve el ruso, y el decodificador solo conoce el inglés por la memoria. La anchura no cambia hasta el último paso, donde cada posición rusa recibe una puntuación para cada uno de los dieciséis mil tokens.

Contemos ahora los parámetros, agrupados según la parte del modelo a la que pertenecen:

```python
parts = collections.Counter()
for name, parameter in model.named_parameters():
    if name.startswith("embedding"):
        part = "embedding E, shared"
    elif "norm" in name:
        part = "layer norms"
    else:
        stack = name.split(".")[0]  # "encoder" or "decoder"
        sub_layer = name.split(".")[2]  # self_attention, cross_attention or feed_forward
        part = stack + ": " + sub_layer.replace("_", "-")
    parts[part] += parameter.numel()

colors = []  # the course's concept colors: amber embedding, teal encoder, rose decoder
for part in parts:
    if part.startswith("embedding"):
        colors.append(COLORS["data"])
    elif part.startswith("encoder"):
        colors.append(COLORS["enc"])
    elif part.startswith("decoder"):
        colors.append(COLORS["dec"])
    else:
        colors.append(COLORS["muted"])

bars(dict(parts), colors=colors, title="Where the parameters live")
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/02/es/output-08.png" alt="Dónde están los parámetros. El embedding compartido E tiene 4 096 000; en el codificador, la autoatención tiene 789 504 y la red feed-forward, 1 576 704; en el decodificador, la autoatención y la atención cruzada tienen 789 504 cada una, y la red feed-forward, 1 576 704; las normalizaciones suman 7680" loading="lazy">

La pieza más grande es el embedding compartido, y por eso en la lección 1 comparamos lo que ahorra cada token de más con lo que cuesta su fila. Todos estos números dependen solo de la forma de las matrices, así que el total es una fórmula, con $$d = d_{\text{model}}$$:

$$\underbrace{\lvert\mathcal{V}\rvert\, d}_{\text{embedding}}
+ N\big(\underbrace{4(d^2 + d)}_{\text{atención}} + \underbrace{2 d d_{\text{ff}} + d_{\text{ff}} + d}_{\text{feed-forward}} + \underbrace{2 \cdot 2d}_{\text{normalizaciones}}\big)
+ N\big(2 \cdot 4(d^2 + d) + 2 d d_{\text{ff}} + d_{\text{ff}} + d + 3 \cdot 2d\big):$$

el embedding, $$N$$ capas de codificador y $$N$$ capas de decodificador con sus dos atenciones y sus tres normalizaciones. Cada atención tiene cuatro matrices de $$d \times d$$ con términos de sesgo; cada red feed-forward, dos matrices de $$d \times d_{\text{ff}}$$, también con términos de sesgo; cada normalización, los vectores $$\boldsymbol{\gamma}$$ y $$\boldsymbol{\beta}$$.

```python
def count_parameters(vocab_size, d, d_ff, n_layers):
    attention_params = 4 * (d * d + d)
    feed_forward_params = 2 * d * d_ff + d_ff + d
    encoder_layer = attention_params + feed_forward_params + 2 * 2 * d
    decoder_layer = 2 * attention_params + feed_forward_params + 3 * 2 * d
    return vocab_size * d + n_layers * encoder_layer + n_layers * decoder_layer


by_formula = count_parameters(VOCAB_SIZE, D_MODEL, D_FF, N_LAYERS)
assert by_formula == sum(p.numel() for p in model.parameters())
print("the formula matches the model:", by_formula)
```

<pre class="tfs-printed" markdown="0"><code>the formula matches the model: 9625600</code></pre>

## 11. La primera ejecución y un loro
{: id="11-a-first-run-and-a-parrot"}

Formemos un lote con pares de frases de verdad y pasémoslo por el modelo. El codificador recibe los identificadores ingleses; el decodificador lee `<bos>` y los identificadores rusos, y el objetivo son esos mismos identificadores rusos seguidos de `<eos>` (*end of sentence*, fin de frase).

```python
def make_batch(pairs):
    src = pad_batch([tokenizer.encode(en).ids for en, _ in pairs])
    tgt_in = pad_batch([[BOS] + tokenizer.encode(ru).ids for _, ru in pairs])
    tgt_out = pad_batch([tokenizer.encode(ru).ids + [EOS] for _, ru in pairs])
    return src.to(device), tgt_in.to(device), tgt_out.to(device)


pairs = list(zip(valid.en[:64], valid.ru[:64]))
src, tgt_in, tgt_out = make_batch(pairs)

model.eval()  # no dropout while we measure
with torch.no_grad():
    logits = model(src, tgt_in)
print("source:", tuple(src.shape))
print("decoder input:", tuple(tgt_in.shape))
print("scores:", tuple(logits.shape))
```

<pre class="tfs-printed" markdown="0"><code>source: (64, 38)
decoder input: (64, 42)
scores: (64, 42, 16000)</code></pre>

Entrenaremos el modelo para que el token siguiente correcto le parezca probable. La pérdida, como en todo el curso, es la entropía cruzada, la media de $$-\log$$ de la probabilidad que el modelo le da al token correcto:

$$\mathcal{L}(\theta) = -\frac{1}{m} \sum_{t=1}^{m} \log p_\theta(y_t \mid y_{<t}, \mathbf{x}),$$

donde las probabilidades salen de las puntuaciones mediante el softmax. Escrita con las puntuaciones $$z_j$$ de una posición, la pérdida en ella es $$\log \sum_j e^{z_j} - z_{\text{objetivo}}$$.

Podemos predecir cuánto valdrá la pérdida antes de entrenar. En la sección 3 preparamos las puntuaciones para que fueran más o menos independientes, con media 0 y una varianza $$\sigma^2$$ de alrededor de 1.

La puntuación del objetivo, el token correcto, es entonces 0 en promedio, y una suma sobre dieciséis mil tokens queda cerca de su valor esperado, $$\lvert\mathcal{V}\rvert\,\mathbb{E}[e^{z}] = \lvert\mathcal{V}\rvert\, e^{\sigma^2/2}$$ (la media de $$e^z$$ cuando $$z$$ es normal). De ahí sale que

$$\mathcal{L}_{\text{inicial}} \approx \log\lvert\mathcal{V}\rvert + \frac{\sigma^2}{2}.$$

El término $$\log\lvert\mathcal{V}\rvert$$ es la pérdida de un modelo que da a todos los tokens la misma probabilidad, lo más honesto que puede hacer un modelo que todavía no ha aprendido nada. Midamos la pérdida del nuestro:

```python
real = tgt_out != PAD  # positions that hold real target tokens
loss = F.cross_entropy(logits[real], tgt_out[real]).item()
sigma2 = logits[real].var().item()

print("measured loss:     ", round(loss, 3))
print("log|V| + sigma²/2: ", round(math.log(VOCAB_SIZE) + sigma2 / 2, 3))
```

<pre class="tfs-printed" markdown="0"><code>measured loss:      11.603
log|V| + sigma²/2:  10.186</code></pre>

La pérdida supera la predicción en más de una unidad. Una diferencia como esa suele delatar un error en el código, así que veamos qué predice el modelo. Debajo de cada token leído aparecerá el que considera más probable.

```python
predicted = logits.argmax(dim=-1)
same_as_input = (predicted[real] == tgt_in[real]).float().mean().item()
print(f"top prediction = the token the decoder just read: {same_as_input:.1%} of positions")

n = int(real[0].sum())  # the first sentence of the batch
read = [tokenizer.id_to_token(i) for i in tgt_in[0, :n].tolist()]
guessed = [tokenizer.id_to_token(i) for i in predicted[0, :n].tolist()]
token_chips([read, guessed], labels=["reads", "predicts"])
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>top prediction = the token the decoder just read: 100.0% of positions</code></pre>

<img class="tfs-output" src="/assets/posts/tfs/02/es/output-09.png" alt="El modelo sin entrenar repite lo que lee. Las dos filas, lo que lee y lo que predice, son idénticas: &lt;bos&gt;, ▁Ты, ▁недостаточно, ▁большая, la coma, ▁чтобы, ▁идти, ▁плавать, ▁одной y el punto" loading="lazy">

El modelo sin entrenar es un loro que en cada posición predice el token que acaba de leer. El código está bien, y la explicación une dos secciones de esta lección. El flujo residual sube el embedding de entrada $$\sqrt{d_{\text{model}}}\,\mathbf{e}_t$$ por todas las capas, con lo que el vector final sigue apuntando en parte hacia $$\mathbf{e}_t$$. Y la capa de salida es la misma matriz $$E$$, de modo que la puntuación del token $$t$$ es el producto escalar de ese vector por el propio $$\mathbf{e}_t$$.

<p class="flow"><span>el flujo residual sube el embedding</span><span>la capa de salida es la misma matriz</span><span>gana el token recién leído</span></p>

Estas son las dieciséis mil puntuaciones de una posición:

```python
position = 3  # the fourth position of the first sentence
scores_here = logits[0, position].cpu()
just_read = tgt_in[0, position].item()

fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.hist(scores_here, bins=80, color=COLORS["muted"])
ax.set_yscale("log")
ax.axvline(scores_here[just_read], color=COLORS["data"], linewidth=2)
label_height = ax.get_ylim()[1] / 4
ax.text(scores_here[just_read], label_height, " " + tokenizer.id_to_token(just_read))
ax.set_xlabel("score")
ax.set_ylabel("tokens")
ax.set_title("One score far from all the others: the token just read")
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/02/es/output-10.png" alt="La puntuación del token recién leído, lejos de todas las demás. Histograma de las puntuaciones: casi todas están entre −4 y 4, y una sola, la de ▁большая, pasa de 10" loading="lazy">

El grueso de las puntuaciones está alrededor de 0, como preveía la sección 3, y una sola, la del token recién leído, queda muy a la derecha. En el lote entero pasa lo mismo:

```python
is_just_read = F.one_hot(tgt_in, VOCAB_SIZE).bool()  # (B, T, |V|): True at the token read
own_scores = logits[is_just_read & real.unsqueeze(-1)]
print("score of the token just read, on average:", round(own_scores.mean().item(), 2))
print("spread of all scores, std:", round(logits[real].std().item(), 2))
```

<pre class="tfs-printed" markdown="0"><code>score of the token just read, on average: 10.98
spread of all scores, std: 1.01</code></pre>

Basta una puntuación así entre dieciséis mil, tan por encima del resto, para que $$\log\sum_j e^{z_j}$$ suba.

Vamos a quitarla en todas las posiciones, como si ese token no estuviera en el vocabulario, y a comprobar por separado las dos partes de la pérdida. Una es el logaritmo de la suma, para el que la fórmula predice ahora $$\log(\lvert\mathcal{V}\rvert - 1) + \sigma^2/2$$, y la otra, la puntuación del token correcto, que la fórmula supone igual a 0 en promedio.

```python
# drop the score of the token just read; skip the rare positions whose answer is that token
without_own = logits.masked_fill(is_just_read, float("-inf"))
keep = real & (tgt_in != tgt_out)

others = without_own[keep]  # (positions, |V|)
log_sum = torch.logsumexp(others, dim=-1).mean().item()
rows_index = torch.arange(len(others))
right_score = others[rows_index, tgt_out[keep]].mean().item()  # each row's right token
sigma2_others = others[torch.isfinite(others)].var().item()
expected = math.log(VOCAB_SIZE - 1) + sigma2_others / 2

print("log of the sum, measured:   ", round(log_sum, 4))
print("log(|V| - 1) + sigma²/2:    ", round(expected, 4))
print("score of the right token:   ", round(right_score, 3))
assert abs(log_sum - expected) < 0.02
```

<pre class="tfs-printed" markdown="0"><code>log of the sum, measured:    10.1796
log(|V| - 1) + sigma²/2:     10.1818
score of the right token:    -0.204</code></pre>

Ahora la fórmula se cumple hasta el segundo decimal. La puntuación del token correcto queda cerca de 0, aunque no es exactamente 0. Con otra inicialización aleatoria sube o baja un poco, y la pérdida con ella.

El efecto grande es el del loro. Los primeros pasos del entrenamiento le quitan la costumbre de repetir, porque con ella se equivoca casi siempre: una traducción rara vez repite un token dos veces seguidas.

## 12. ¿Es capaz de aprender?
{: id="12-can-it-learn"}

Antes de gastar una hora de GPU en entrenarlo (lección 3), conviene asegurarse de que el modelo puede aprender algo.

<div class="callout" markdown="1">
<p class="callout-label">En la práctica</p>

La prueba más barata es pedirle que se aprenda de memoria un puñado de pares de frases. Si un modelo no logra memorizar dieciséis pares, hay un error en alguna parte. [Karpathy (2019)](https://karpathy.github.io/2019/04/25/recipe/) llama a este paso «overfit one batch», sobreajustar un solo lote.
</div>

Hay un detalle. En la lección 1 repartimos las frases enlazadas por grupos enteros, y por eso los datos de validación traen varias traducciones de algunas frases inglesas. Nadie puede aprenderse dos respuestas a la misma pregunta, de modo que tomamos un solo par por frase inglesa y añadimos el nuestro.

El bucle de entrenamiento es el más sencillo posible; la lección 3 explica cada una de sus partes y añade las que hacen falta para un entrenamiento de verdad.

```python
distinct = valid.drop_duplicates("en")
lesson_pairs = [(EN_EXAMPLE, RU_EXAMPLE)] + list(zip(distinct.en[:15], distinct.ru[:15]))
src, tgt_in, tgt_out = make_batch(lesson_pairs)

model.train()  # dropout on, as in real training
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

losses = []
start = time.perf_counter()
for _ in range(200):
    logits = model(src, tgt_in)
    flat_logits = logits.reshape(-1, VOCAB_SIZE)  # every position of every sentence
    loss = F.cross_entropy(flat_logits, tgt_out.reshape(-1), ignore_index=PAD)
    optimizer.zero_grad()  # forget the previous step's gradients
    loss.backward()  # compute new ones, through every layer
    optimizer.step()  # move every parameter a little against its gradient
    losses.append(loss.item())

seconds = round(time.perf_counter() - start, 1)
print(len(losses), "steps in", seconds, "s")
print("loss:", round(losses[0], 2), "->", round(losses[-1], 4))
```

<pre class="tfs-printed" markdown="0"><code>200 steps in 12.9 s
loss: 11.05 -&gt; 0.0017</code></pre>

```python
fig, ax = plt.subplots()
ax.plot(losses, color=COLORS["enc"])
ax.axhline(math.log(VOCAB_SIZE), color=COLORS["muted"], linestyle=(0, (3, 3)), linewidth=1)
ax.text(len(losses) - 1, math.log(VOCAB_SIZE) + 0.3, "log|V|", ha="right")
ax.set_xlabel("step")
ax.set_ylabel("loss")
ax.set_title("Sixteen pairs, learned by heart")
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/02/es/output-11.png" alt="Dieciséis pares aprendidos de memoria. La pérdida empieza por encima de 11, cruza en los primeros pasos la línea discontinua de log|V| y hacia el paso 30 ya está casi en cero, donde sigue hasta el paso 200" loading="lazy">

Para traducir, el modelo escribe token a token. Codificamos una vez la frase inglesa; luego le damos al decodificador todo lo escrito hasta el momento, añadimos el token que le parece más probable y repetimos hasta que prediga `<eos>`. Esto se llama **decodificación voraz**. En la lección 3 veremos por qué no es la mejor manera de decodificar y usaremos otra mejor.

```python
def translate_greedy(model, sentence, max_tokens=60):
    model.eval()
    src = torch.tensor([tokenizer.encode(sentence).ids], device=device)
    written = [BOS]
    with torch.no_grad():
        memory = model.encode(src)  # the English side, once
        for _ in range(max_tokens):
            tgt = torch.tensor([written], device=device)
            scores = model.decode(tgt, memory, src)[0, -1]  # scores for the next token
            next_id = scores.argmax().item()
            if next_id == EOS:
                break
            written.append(next_id)
    return tokenizer.decode(written[1:])


rows = []
for en, ru in lesson_pairs:
    output = translate_greedy(model, en)
    rows.append({"English": en, "model's Russian": output, "exact": output == ru})
memorized = pd.DataFrame(rows)
print(memorized.exact.sum(), "of", len(memorized), "translations reproduced exactly")
assert memorized.exact.all()
table(memorized.head(6))
```

<pre class="tfs-printed" markdown="0"><code>16 of 16 translations reproduced exactly</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model&#x27;s Russian</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">exact</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The researcher said she was exhausted.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследовательница сказала, что вымоталась.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">You are not old enough to go swimming by yourself.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты недостаточно большая, чтобы идти плавать одной.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">You are made to be a poet.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты прирождённый поэт.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">You are the next in line for promotion.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Вы — следующий в очереди на повышение.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">You are the master of your own destiny.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты хозяин своей собственной судьбы.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">You are wearing your socks inside out.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У тебя носки наизнанку.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td></tr></tbody></table></div>

Todos los pares salen exactos, incluida nuestra frase con sus tres formas femeninas. Pero el modelo los ha memorizado, y todavía no sabe traducir nada que no haya visto. Se nota en su atención.

Esta es la atención cruzada de la última capa del decodificador mientras escribe nuestra frase, promediada sobre las cuatro cabezas. Cada fila es un token ruso, y en sus celdas se ve cuánto tomó de cada token inglés.

```python
src = torch.tensor([tokenizer.encode(EN_EXAMPLE).ids], device=device)
tgt = torch.tensor([[BOS] + tokenizer.encode(RU_EXAMPLE).ids], device=device)
with torch.no_grad():
    model(src, tgt)  # the attention modules keep their last weights

cross = model.decoder[-1].cross_attention.weights[0].mean(dim=0).cpu()  # (T_ru, T_en)
en_tokens = tokenizer.encode(EN_EXAMPLE).tokens
ru_read = ["<bos>"] + tokenizer.encode(RU_EXAMPLE).tokens

heatmap(
    cross,
    rows=ru_read,
    cols=en_tokens,
    vmax=1,
    title="Cross-attention after memorizing: nearly flat",
    xlabel="English (keys)",
    ylabel="Russian (queries)",
)
plt.show()

print("uniform weight over the English tokens:", round(1 / len(en_tokens), 3))
print("largest weight in the map:", round(cross.max().item(), 3))
```

<img class="tfs-output" src="/assets/posts/tfs/02/es/output-12.png" alt="La atención cruzada después de memorizar es casi plana. Una fila por token ruso y una columna por token inglés; casi todas las celdas son del mismo violeta pálido, y apenas destacan dos o tres, en la fila de &lt;bos&gt; y en la de алась" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>uniform weight over the English tokens: 0.111
largest weight in the map: 0.259</code></pre>

Casi todos los tokens rusos reparten la atención por igual entre toda la frase inglesa. Para memorizar dieciséis pares no hace falta saber qué palabra rusa corresponde a cada palabra inglesa; al modelo puede bastarle con el aspecto general de la frase.

En la lección 3 entrenaremos con medio millón de pares, y con tantos ese atajo ya no sirve. Entonces volveremos a este dibujo para ver si *сказала* ha aprendido a mirar a *she*.

## 13. Nuestro código, al tamaño de un modelo real
{: id="13-our-code-at-the-size-of-a-real-model"}

Volvamos a la tabla de la sección 1. opus-mt-en-ru tiene la forma del modelo base de 2017, y nuestra clase implementa esa arquitectura. Basta con darle los números de opus-mt-en-ru en lugar de los nuestros y contar:

```python
opus = configs["opus-mt-en-ru (2020)"]
opus_sized = Transformer(
    vocab_size=opus["vocab_size"],
    d_model=opus["d_model"],
    n_heads=opus["encoder_attention_heads"],
    d_ff=opus["encoder_ffn_dim"],
    n_layers=opus["encoder_layers"],
    dropout=0.1,
    pad_id=opus["pad_token_id"],
)
opus_sized_params = sum(p.numel() for p in opus_sized.parameters())
print("our class at opus-mt-en-ru's size:", opus_sized_params, "parameters")
print(round(opus_sized_params / by_formula, 1), "times the size of our model")
```

<pre class="tfs-printed" markdown="0"><code>our class at opus-mt-en-ru&#x27;s size: 76147712 parameters
7.9 times the size of our model</code></pre>

Los pesos del modelo real ocupan un archivo de unos 300 MB. El Hub nos dice su tamaño sin necesidad de descargarlo, y a cuatro bytes por número podemos explicar casi todos los bytes del archivo.

Dos diferencias con nuestro modelo se conocen de antemano. Marian guarda en el archivo las tablas sinusoidales de posiciones (una para el codificador y otra para el decodificador), que nosotros calculamos, y suma un término de sesgo a las puntuaciones de salida.

```python
info = HfApi().model_info("Helsinki-NLP/opus-mt-en-ru", files_metadata=True)
file_size = [f.size for f in info.siblings if f.rfilename == "pytorch_model.bin"][0]

position_tables = 2 * opus["max_position_embeddings"] * opus["d_model"]
output_bias = opus["vocab_size"]
accounted = 4 * (opus_sized_params + position_tables + output_bias)

print("the real file:             ", file_size, "bytes")
print("our parameters and extras: ", accounted, "bytes")
left_over = file_size - accounted
print(f"left over: {left_over} bytes, {left_over / file_size:.3%} of the file")
```

<pre class="tfs-printed" markdown="0"><code>the real file:              306991893 bytes
our parameters and extras:  306938072 bytes
left over: 53821 bytes, 0.018% of the file</code></pre>

El resto es el propio formato del archivo, con los nombres y los encabezados de los tensores.

<p class="takeaway" markdown="1">El traductor con el que vamos a competir es, número por número, el modelo que acaba de escribir, solo que 7,9 veces mayor que el nuestro.</p>

El código del modelo está también en el paquete del curso, en `tfs.model`, para que las lecciones siguientes lo importen en vez de repetirlo. Comprobamos que es el mismo modelo, peso por peso:

```python
from tfs.model import Transformer as PackagedTransformer

packaged = PackagedTransformer(VOCAB_SIZE, D_MODEL, N_HEADS, D_FF, N_LAYERS, DROPOUT, PAD)
packaged = packaged.to(device)
packaged.load_state_dict(model.state_dict())

src, tgt_in, _ = make_batch(lesson_pairs[:4])
model.eval()
packaged.eval()
with torch.no_grad():
    assert torch.allclose(packaged(src, tgt_in), model(src, tgt_in), atol=1e-5)
print("tfs.model.Transformer is the model of this lesson")
```

<pre class="tfs-printed" markdown="0"><code>tfs.model.Transformer is the model of this lesson</code></pre>

## Fuentes
{: id="references"}

1. {:#ref-1} Geva, M., Schuster, R., Berant, J., Levy, O. (2021). [Transformer Feed-Forward Layers Are Key-Value Memories](https://arxiv.org/abs/2012.14913). EMNLP. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} He, K., Zhang, X., Ren, S., Sun, J. (2016). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). CVPR. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Elhage, N. et al. (2021). [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html). *De aquí viene el «flujo residual».* <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Ba, J. L., Kiros, J. R., Hinton, G. E. (2016). [Layer Normalization](https://arxiv.org/abs/1607.06450). <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Press, O., Wolf, L. (2017). [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859). EACL. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., Polosukhin, I. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS.
7. {:#ref-7} Bahdanau, D., Cho, K., Bengio, Y. (2015). [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473). ICLR. *La atención misma se inventó para traducir, tres años antes del Transformer.*
8. {:#ref-8} Rush, A. (2018). [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/). *El artículo, línea por línea, en PyTorch.*
9. {:#ref-9} Junczys-Dowmunt, M. et al. (2018). [Marian: Fast Neural Machine Translation in C++](https://arxiv.org/abs/1804.00344). ACL.
10. {:#ref-10} Tiedemann, J., Thottingal, S. (2020). [OPUS-MT: Building open translation services for the World](https://aclanthology.org/2020.eamt-1.61/). EAMT.
11. {:#ref-11} Karpathy, A. (2019). [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/).
12. {:#ref-12} Configuraciones de los modelos: [GPT-2](https://huggingface.co/openai-community/gpt2), [opus-mt-en-ru](https://huggingface.co/Helsinki-NLP/opus-mt-en-ru), [Llama 3.1 8B](https://huggingface.co/meta-llama/Llama-3.1-8B), [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3).
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformers-from-scratch-01-tokenization/">← Lección 1. Tokenización y BPE desde cero</a> <a href="/blog/2026/transformers-from-scratch-03-training/">Lección 3. Enseñamos a traducir a un Transformer →</a></p>

{% endraw %}
