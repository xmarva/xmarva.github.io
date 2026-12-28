---
layout: post
lang: es
permalink: /es/blog/2026/transformer-architectures-05-t5/
title: "T5 y BART desde cero, y un T5 que escribe SQL"
date: 2026-05-15 14:00:00
last_updated: 2026-11-08
description: "Escribimos T5 en PyTorch, cargamos los pesos de Google, le enseñamos a traducir preguntas a SQL y ejecutamos en SQLite cada consulta que escribe."
tags: [transformer-architectures, t5, bart, encoder-decoder, text-to-sql, spider, nlp]
categories: machine-learning
thumbnail: /assets/posts/arch/05/es/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/05/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Arquitecturas Transformer, de BERT a la difusión</strong> · lección 5 de 15 · <a href="/teaching/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-05-t5-bart">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a05_t5.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">código en GitHub</a></p>

En 1961 cuatro investigadores del Laboratorio Lincoln del MIT le pasaban a una computadora preguntas en tarjetas perforadas, del estilo de «¿Dónde jugaron los Red Sox el 7 de julio?». Su programa, BASEBALL, convertía cada una en una lista, `Place = ? Team = Red Sox Month = July Day = 7`, buscaba la respuesta en los resultados de una temporada de la Liga Americana y la imprimía<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Green, B. F., Wolf, A. K., Chomsky, C., &amp; Laughery, K. (1961). Baseball: an automatic question-answerer. Western Joint IRE-AIEE-ACM Computer Conference, 219–224.">1</a>]</sup>.

Los autores pensaban en grande: «el ejecutivo, el comandante militar y el científico necesitan hacerle preguntas a la computadora en inglés corriente».

Sesenta y cinco años después, hacerle preguntas en inglés a una base de datos es algo habitual. En Spider, la prueba de referencia del campo, el mejor modelo de 2018 daba con la consulta exacta el 12,4% de las veces; en 2023, GPT-4 con prompts muy trabajados obtenía el resultado correcto en el 86,6%.

Entonces llegó Spider 2.0, construido con bases de datos de empresas de verdad, «que a menudo tienen más de 1000 columnas», y o1-preview resolvió el 21,3% de sus tareas<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Lei, F., Chen, J., Ye, Y., et al. (2025). Spider 2.0: evaluating language models on real-world enterprise text-to-SQL workflows. ICLR 2025.">2</a>]</sup>.

El inglés de la pregunta y el SQL de la consulta son dos idiomas, y para traducir de un idioma a otro se inventó la arquitectura codificador-decodificador. Su representante más influyente es T5, el modelo de Google que en 2019 redujo todas las tareas a una sola, texto que entra y texto que sale.

Durante un tiempo esta arquitectura estuvo a la cabeza en Spider. En 2021 T5-3B, con una decodificación sujeta a las reglas de SQL, alcanzó el 75,1% en el conjunto de prueba. Después se impusieron los modelos de solo decodificador, pero T5 no desapareció. Su codificador es el que lee el prompt en Stable Diffusion 3 y FLUX, y en 2025 Google convirtió a Gemma en un codificador-decodificador.

En esta lección escribiremos T5, le cargaremos los pesos de Google, veremos en qué se distingue de BERT y de GPT y lo ajustaremos con Spider durante 20 minutos en una GPU gratuita. Al final ejecutaremos todas las consultas que escriba, una por una, para saber cuáles son correctas.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/05/es/hero-light.png" width="760" alt="Entra una pregunta, sale una consulta y SQLite dice si es correcta. La pregunta y el esquema de la base de datos llegan al codificador de T5, que lo lee todo de una vez. El decodificador escribe la consulta SQL token a token y mira la salida del codificador mediante la atención cruzada. Después la consulta se ejecuta en la base de datos SQLite y su resultado se compara con el de la consulta correcta" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/05/es/hero-dark.png" width="760" alt="Entra una pregunta, sale una consulta y SQLite dice si es correcta. La pregunta y el esquema de la base de datos llegan al codificador de T5, que lo lee todo de una vez. El decodificador escribe la consulta SQL token a token y mira la salida del codificador mediante la atención cruzada. Después la consulta se ejecuta en la base de datos SQLite y su resultado se compara con el de la consulta correcta" loading="lazy">

**Qué vamos a hacer**

1. Ver cómo T5 convierte cualquier tarea en texto que entra y texto que sale, y pedirle al más pequeño de la familia, con solo cambiar el prefijo, que traduzca, que juzgue la gramática y que diga cuánto se parecen dos frases.
2. Desmontar el codificador-decodificador en un codificador que lee toda la entrada, un decodificador que escribe y la atención cruzada que los une.
3. Escribir T5 en PyTorch con sus particularidades (una normalización que no resta la media, una atención sin escalar y unas posiciones representadas con 32 sesgos aprendidos), cargarle los pesos de Google y obtener las mismas salidas que Hugging Face.
4. Ver qué aprendieron las cubetas de posiciones y cómo el decodificador encuentra las palabras del original mientras traduce.
5. Estropear un texto como se hacía en el preentrenamiento de T5 y de BART, y dejar que los dos modelos lo reparen.
6. Enseñar a T5 a escribir SQL para bases de datos que nunca ha visto, comprobar cada consulta ejecutándola y dejar que SQLite escoja entre varios intentos.

**Qué hace falta**: una GPU. En Kaggle, *Settings → Accelerator → GPU*; en Colab, *Runtime → Change runtime type → T4 GPU*. El notebook descarga t5-small y t5-base (1,1 GB), BART (560 MB) y las bases de datos de Spider (200 MB), y ajusta T5 durante 20 minutos. En una T4 termina en unos 45 minutos.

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
import re
import sqlite3
import time
import zipfile
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from matplotlib.colors import LinearSegmentedColormap
from safetensors.torch import load_file
from tfs.viz import heatmap
from transformers import AutoTokenizer
# the reference implementations, for the checks
from transformers import BartForConditionalGeneration, T5ForConditionalGeneration

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda" or SMOKE, "This lesson fine-tunes a model for 20 minutes: use a GPU"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Cualquier tarea es texto
{: id="1-every-task-as-text"}

En octubre de 2019 un equipo de Google publicó un estudio de 67 páginas basado en una sola idea: «Cada tarea que consideramos, incluidas la traducción, la respuesta a preguntas y la clasificación, se plantea dándole al modelo un texto de entrada y entrenándolo para que genere un texto de salida»<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S., Matena, M., Zhou, Y., Li, W., &amp; Liu, P. J. (2020). Exploring the limits of transfer learning with a unified text-to-text transformer. Journal of Machine Learning Research, 21(140), 1–67.">3</a>]</sup>. Al modelo lo llamaron Text-to-Text Transfer Transformer, T5.

La tarea se elige con un prefijo en inglés corriente, `translate English to German:` para traducir o `cola sentence:` para juzgar si una frase es gramatical, y las clases son palabras, *acceptable* o *not acceptable*. Incluso la regresión se convirtió en texto.

En STS-B hay que decir cuánto se parecen dos frases en una escala que llega hasta 5. T5 redondeó las notas de 0,2 en 0,2 y las escribió como cadenas de texto, por ejemplo «3.8», con lo que la regresión quedó convertida en «un problema de clasificación con 21 clases».

El artículo se recuerda tanto por el método como por la idea. Con un mismo montaje experimental comparó casi todo lo que se discutía en 2019, las arquitecturas, los objetivos, los datos, el entrenamiento multitarea y la escala. Y el conjunto de datos que prepararon los autores se convirtió también en un estándar.

C4, el Colossal Clean Crawled Corpus, son unos 750 GB de texto en inglés extraídos de un mes de Common Crawl, el de abril de 2019, con reglas muy toscas. Se conservan solo las líneas que terminan en punto o un signo parecido. Se descartan las páginas con menos de tres frases, las que contienen alguna palabra de una lista de «palabras sucias, groseras, obscenas o malas por cualquier otro motivo», las que dicen «lorem ipsum» y todas las que llevan una llave, porque «la llave “{” aparece en muchos lenguajes de programación […], pero no en el texto natural».

C4 no se hizo pensando en el código, y en la sección 8 veremos una de las consecuencias.

Los checkpoints originales de T5 se preentrenaron con una mezcla de C4 y las tareas supervisadas del artículo, entre ellas la traducción y el resumen, y por eso hasta el más pequeño reconoce todavía los prefijos de esas tareas. Probemos cuatro en cinco prompts, con un solo modelo y sin ninguna capa hecha para una tarea concreta:

```python
T5_SMALL = "google-t5/t5-small"
tokenizer = AutoTokenizer.from_pretrained(T5_SMALL)
reference = T5ForConditionalGeneration.from_pretrained(T5_SMALL).to(device).eval()

prompts = [
    "translate English to German: The guards arrive at the museum at seven in the morning.",
    "translate English to French: The night train to Vienna leaves at eleven.",
    "cola sentence: The guards arrives at the museum at seven.",
    "stsb sentence1: The night train leaves at eleven. "
    "sentence2: At eleven the night train departs.",
    "stsb sentence1: The night train leaves at eleven. "
    "sentence2: The museum opens at nine.",
]
batch = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
with torch.no_grad():
    answers = reference.generate(**batch, max_new_tokens=40, num_beams=1, do_sample=False)
answers = tokenizer.batch_decode(answers, skip_special_tokens=True)
table(pd.DataFrame({"prompt": prompts, "answer": answers}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">prompt</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">answer</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">translate English to German: The guards arrive at the museum at seven in the morning.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Die Wachen kommen morgens um sieben Uhr im Museum an.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">translate English to French: The night train to Vienna leaves at eleven.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Le train de nuit à Vienne quitte à 11 heures.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">cola sentence: The guards arrives at the museum at seven.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">acceptable</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">stsb sentence1: The night train leaves at eleven. sentence2: At eleven the night train departs.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5.0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">stsb sentence1: The night train leaves at eleven. sentence2: The museum opens at nine.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.0</td></tr></tbody></table></div>

La traducción alemana es correcta. La francesa se entiende, aunque para un tren lo correcto es *part* en lugar de *quitte*, y para el destino iría mejor *pour Vienne*. Las notas de parecido vuelven como texto, 5.0 para una paráfrasis y 0.0 para dos frases que no tienen nada que ver. El juicio gramatical, en cambio, falla.

Al modelo le parece aceptable «The guards arrives at the museum at seven», con los guardias en plural y el verbo en singular. El prefijo pide una tarea, pero no garantiza que el modelo sepa hacerla. Y este es el T5 más pequeño, de 60 millones de parámetros.

## 2. Dos pilas de capas y un puente
{: id="2-two-stacks-and-a-bridge"}

BERT, en la lección 1, era un codificador. Leía el texto entero de una vez, con cada token atento a todos los demás, y lo convertía en vectores. GPT, en la lección 4, era un decodificador, que escribía token a token y en cada uno miraba solo los anteriores.

El Transformer original, el de 2017, era las dos cosas, porque nació para traducir y en una traducción la entrada y la salida son textos distintos. T5 y BART volvieron a ese diseño.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/05/es/encdec-light.png" width="760" alt="El codificador lee una sola vez y el decodificador lo consulta en cada capa. A la izquierda, el codificador, una pila de capas con autoatención que ve toda la entrada en las dos direcciones y una red feed-forward; se ejecuta una vez y convierte la entrada en una secuencia de vectores. A la derecha, el decodificador. Cada una de sus capas tiene una autoatención causal sobre lo que ya se ha escrito, una atención cruzada, cuyas consultas vienen del decodificador y cuyas claves y valores vienen de la salida del codificador, y una red feed-forward. Por cada token generado se ejecuta solo el decodificador" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/05/es/encdec-dark.png" width="760" alt="El codificador lee una sola vez y el decodificador lo consulta en cada capa. A la izquierda, el codificador, una pila de capas con autoatención que ve toda la entrada en las dos direcciones y una red feed-forward; se ejecuta una vez y convierte la entrada en una secuencia de vectores. A la derecha, el decodificador. Cada una de sus capas tiene una autoatención causal sobre lo que ya se ha escrito, una atención cruzada, cuyas consultas vienen del decodificador y cuyas claves y valores vienen de la salida del codificador, y una red feed-forward. Por cada token generado se ejecuta solo el decodificador" loading="lazy">

El codificador convierte los $$S$$ tokens de entrada en una matriz $$H \in \mathbb{R}^{S \times d}$$, una sola vez. El decodificador tiene en cada capa una pieza que no estaba ni en BERT ni en GPT, la *atención cruzada*. Es la atención de siempre, salvo que las consultas salen de los vectores del propio decodificador, $$Y \in \mathbb{R}^{T \times d}$$, y las claves y los valores, de la salida del codificador:

$$\begin{aligned} &\text{CrossAttention}(Y, H) \\ &\quad = \text{softmax}\!\left(\frac{(Y W_Q)(H W_K)^\top}{\sqrt{d_k}}
\right) H W_V. \end{aligned}$$

La matriz de puntuaciones mide $$T \times S$$. Cada una de las $$T$$ posiciones que se escriben mira las $$S$$ posiciones de la entrada, y no hace falta máscara, porque la entrada está completa antes de que se escriba la primera palabra. La autoatención del decodificador sigue siendo causal, como en GPT.

De aquí salen dos consecuencias importantes para el resto de la lección. La primera es que la entrada se lee con todo el contexto, en las dos direcciones, como en BERT, y se lee una sola vez. Para generar $$T$$ tokens, el codificador se ejecuta una vez y el decodificador, $$T$$ veces. La segunda es que los parámetros se reparten entre las dos pilas. t5-small tiene 6 capas de codificador y 6 de decodificador, de modo que un token de la salida atraviesa solo la mitad del modelo.

## 3. T5 en PyTorch
{: id="3-t5-in-pytorch"}

La capa de T5 tiene la forma conocida, con la normalización delante y una conexión residual alrededor de cada parte, como en GPT-2. Se aparta de GPT-2 en cuatro detalles, y los cuatro son decisiones que los autores tomaron a propósito.

**Una normalización que no resta la media.** LayerNorm resta la media del vector, divide entre la desviación estándar, escala y desplaza. La normalización de T5 solo cambia la escala:

$$\text{RMSNorm}(x) = g \odot \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}.$$

Aquí $$g$$ es un vector de escalas que se aprende y $$\varepsilon = 10^{-6}$$ evita que se divida entre cero. Tampoco se suma ningún término de sesgo.

La idea tiene nombre y artículo propios, RMSNorm<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Zhang, B., &amp; Sennrich, R. (2019). Root mean square layer normalization. NeurIPS 2019.">4</a>]</sup>. Allí se argumenta que LayerNorm funciona gracias al cambio de escala y que el centrado sobra. Es la normalización de Llama, de Qwen y de casi todos los modelos que vinieron después. PyTorch ya la trae hecha, así que es fácil comprobar la nuestra:

```python
class Norm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        x = x.float() * torch.rsqrt(variance + self.eps)
        return self.weight * x.to(self.weight.dtype)


x = torch.randn(2, 5, 8)
mine, builtin = Norm(8, 1e-6), nn.RMSNorm(8, eps=1e-6)
print("largest difference from nn.RMSNorm:", (mine(x) - builtin(x)).abs().max().item())
```

<pre class="tfs-printed" markdown="0"><code>largest difference from nn.RMSNorm: 0.0</code></pre>

**Una atención sin $$\sqrt{d_k}$$.** T5 no divide las puntuaciones entre $$\sqrt{d_k}$$, y no pierde nada por ello. Google inicializa la matriz de las consultas con una desviación estándar $$\sqrt{d_k}$$ veces menor que la de las claves. Al empezar el entrenamiento eso tiene el mismo efecto que la división, y a partir de ahí el propio entrenamiento ajusta la escala.

Al trasplantar los pesos tampoco hay que dividir. Si se divide, todas las puntuaciones salen ocho veces más pequeñas de lo debido.

**Las posiciones como un sesgo.** T5 no tiene embeddings de posición de ninguna clase. En su lugar, cada cabeza de atención le suma a cada puntuación un número aprendido, un sesgo, que depende solo de la distancia entre la clave y la consulta:

$$s_{ij} = q_i \cdot k_j + b_h\big(\text{bucket}(j - i)\big).$$

Las distancias se reparten en 32 cubetas (buckets). En el codificador, que mira hacia los dos lados, la mitad de las cubetas son para las claves de la izquierda y la otra mitad para las de la derecha.

Dentro de cada mitad, las 8 primeras distancias tienen cubeta propia y las demás comparten las 8 restantes en una escala logarítmica que llega hasta 128. Las distancias mayores caen en la última.

Así, de las palabras cercanas se sabe la posición exacta; de las lejanas, solo que están lejos. El decodificador solo mira hacia atrás y dedica las 32 cubetas a las distancias hacia la izquierda.

En el codificador, si $$n = \lvert j - i \rvert$$ es la distancia entre la clave y la consulta, la cubeta dentro de cada mitad es

$$b(n) = \begin{cases} n, & n < 8, \\ \min\big(15,\; f(n)\big), & n \ge 8, \end{cases}$$

donde

$$f(n) = 8 + \left\lfloor 8 \cdot \dfrac{\ln(n/8)}{\ln(128/8)} \right\rfloor,$$

y a las claves que están a la derecha de la consulta les corresponde $$b(n) + 16$$. El logaritmo reparte las ocho cubetas lejanas de manera que cada una abarca un tramo unas 1,4 veces más ancho que la anterior. Las distancias de 8 a 11 comparten cubeta, luego las de 12 a 15, las de 16 a 22, y la última empieza en 91 y abarca todas las distancias mayores.

El decodificador sigue la misma regla con 16 distancias exactas y 16 cubetas lejanas, $$16 + \lfloor 16 \cdot \ln(n/16) / \ln(128/16) \rfloor$$, con 31 como tope.

```python
def position_bucket(relative, bidirectional, buckets=32, max_distance=128):
    bucket = torch.zeros_like(relative)
    if bidirectional:
        buckets = buckets // 2
        # keys to the right of the query get the upper half of the buckets
        bucket = bucket + (relative > 0).long() * buckets
        distance = relative.abs()
    else:
        distance = (-relative).clamp(min=0)  # the decoder only looks back
    exact = buckets // 2
    log_distance = torch.log(distance.clamp(min=1).float() / exact)
    scaled = log_distance / math.log(max_distance / exact)
    far = exact + (scaled * (buckets - exact)).long()
    far = far.clamp(max=buckets - 1)
    return bucket + torch.where(distance < exact, distance, far)


relative = torch.tensor([-300, -128, -64, -20, -9, -8, -7, -1,
                         0, 1, 7, 8, 20, 64, 128, 300])
table(pd.DataFrame({"key minus query": relative.tolist(),
                    "encoder bucket": position_bucket(relative, True).tolist(),
                    "decoder bucket": position_bucket(relative, False).tolist()}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">key minus query</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">encoder bucket</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">decoder bucket</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-300</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">300</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr></tbody></table></div>

En el codificador las distancias 1 y 7 van a cubetas distintas, mientras que la 100 y la 128 comparten una. En el decodificador, todas las claves que quedan a la derecha de la consulta caen en la cubeta 0, junto con la propia consulta, aunque da igual, porque la máscara causal las tapa. Este es el mapa completo, para distancias de hasta 150 en cada sentido:

```python
distances = torch.arange(-150, 151)
fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.step(distances, position_bucket(distances, True), where="mid", color=COLORS["enc"],
        label="encoder: both directions")
ax.step(distances, position_bucket(distances, False), where="mid", color=COLORS["dec"],
        label="decoder: only back")
ax.axvspan(-7.5, 7.5, color=COLORS["grid"], zorder=0)
ax.text(0, 33.5, "one bucket per distance", ha="center", color=COLORS["muted"], fontsize=9)
ax.set_xlabel("key position minus query position")
ax.set_ylabel("bucket")
ax.set_ylim(-1, 36)
ax.legend(loc="lower right", frameon=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/05/es/output-01.png" alt="Qué cubeta le toca a cada distancia. En horizontal, la posición de la clave menos la de la consulta, de −150 a 150; en vertical, el número de cubeta. La línea del codificador baja a escalones de 15 a 0 por la izquierda y, a la derecha del cero, salta a 17 y sube hasta 31. La del decodificador baja de 31 a 0 por la izquierda y a la derecha se queda en 0. Una franja gris marca el centro, donde cada distancia tiene su propia cubeta" loading="lazy">

La tabla de sesgos, de 32 cubetas por el número de cabezas, está en la primera capa del codificador y en la primera del decodificador. Las demás capas reutilizan esos sesgos, y así un modelo de seis capas aprende las posiciones con $$2 \times 32 \times 8 = 512$$ números. GPT-2 gastaba 786 432 en sus embeddings de posición.

**La capa de salida.** El decodificador de T5 puntúa el vocabulario con la misma matriz de los embeddings de entrada, compartida como en GPT-2, pero antes multiplica el estado oculto por $$d^{-1/2}$$.

El código de Google para Mesh TensorFlow lo hace siempre que los embeddings de entrada y de salida se comparten, y el de Hugging Face lo copia. Si se omite esa multiplicación, en t5-small todos los logits salen $$\sqrt{512} \approx 23$$ veces más grandes de lo debido.

La capa de atención que sigue acepta un `source` opcional. Sin él hace autoatención; con él, las claves y los valores vienen del codificador y la atención es cruzada.

El `cache`, también opcional, es la caché KV de la lección 4 con un añadido. En la atención cruzada las claves y los valores vienen del codificador, que no cambia mientras el decodificador escribe, así que se calculan una sola vez para toda la respuesta. La capa puede devolver además los pesos de atención, que harán falta para las imágenes de la sección 5.

```python
class Attention(nn.Module):
    def __init__(self, config, relative=False, bidirectional=True):
        super().__init__()
        d = config["d_model"]
        self.heads, self.head_dim = config["num_heads"], config["d_kv"]
        inner = self.heads * self.head_dim
        self.q = nn.Linear(d, inner, bias=False)
        self.k = nn.Linear(d, inner, bias=False)
        self.v = nn.Linear(d, inner, bias=False)
        self.o = nn.Linear(inner, d, bias=False)
        self.buckets = config["relative_attention_num_buckets"]
        self.bidirectional = bidirectional
        if relative:  # only the first layer has the table; the others reuse its biases
            self.relative_bias = nn.Embedding(self.buckets, self.heads)

    def position_bias(self, queries, keys):
        relative = keys[None, :] - queries[:, None]
        buckets = position_bucket(relative, self.bidirectional, self.buckets)
        return self.relative_bias(buckets).permute(2, 0, 1).unsqueeze(0)  # 1, heads, q, k

    def split(self, x):
        batch, length, _ = x.shape
        return x.view(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x, source=None, bias=None, cache=None, keep_weights=False):
        q = self.split(self.q(x))
        if source is not None and cache is not None and "k" in cache:
            # cross-attention: the encoder's keys and values never change
            k, v = cache["k"], cache["v"]
        else:
            k = self.split(self.k(x if source is None else source))
            v = self.split(self.v(x if source is None else source))
            if source is None and cache is not None and "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
        if cache is not None:
            cache["k"], cache["v"] = k, v
        weights = None
        if keep_weights:
            scores = q @ k.transpose(-2, -1) + bias  # no division by the square root of d_k
            weights = scores.float().softmax(dim=-1).to(q.dtype)
            y = weights @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=1.0)
        y = y.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)
        return self.o(y), weights
```

La red feed-forward del T5 original son dos matrices con una ReLU en medio y sin términos de sesgo, que en T5 no aparecen en ninguna capa. El dropout solo cuenta durante el entrenamiento, en la sección 8.

```python
class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.wi = nn.Linear(config["d_model"], config["d_ff"], bias=False)
        self.wo = nn.Linear(config["d_ff"], config["d_model"], bias=False)
        self.drop = nn.Dropout(config["dropout_rate"])

    def forward(self, x):
        return self.wo(self.drop(F.relu(self.wi(x))))


class EncoderLayer(nn.Module):
    def __init__(self, config, first):
        super().__init__()
        d, eps = config["d_model"], config["layer_norm_epsilon"]
        self.norm1, self.attention = Norm(d, eps), Attention(config, relative=first)
        self.norm2, self.ff = Norm(d, eps), FeedForward(config)
        self.drop = nn.Dropout(config["dropout_rate"])

    def forward(self, x, bias):
        x = x + self.drop(self.attention(self.norm1(x), bias=bias)[0])
        return x + self.drop(self.ff(self.norm2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, config, first):
        super().__init__()
        d, eps = config["d_model"], config["layer_norm_epsilon"]
        self.norm1 = Norm(d, eps)
        self.attention = Attention(config, relative=first, bidirectional=False)
        self.norm2, self.cross = Norm(d, eps), Attention(config)
        self.norm3, self.ff = Norm(d, eps), FeedForward(config)
        self.drop = nn.Dropout(config["dropout_rate"])

    def forward(self, y, memory, self_bias, cross_bias, cache=None, keep_weights=False):
        own = cache["self"] if cache is not None else None
        other = cache["cross"] if cache is not None else None
        y = y + self.drop(self.attention(self.norm1(y), bias=self_bias, cache=own)[0])
        out, weights = self.cross(self.norm2(y), source=memory, bias=cross_bias,
                                  cache=other, keep_weights=keep_weights)
        y = y + self.drop(out)
        return y + self.drop(self.ff(self.norm3(y))), weights
```

La clase del modelo junta las dos pilas. El relleno del codificador se esconde con un sesgo de $$-\infty$$, en la práctica el número más negativo que admite el formato, sobre las claves de relleno, tanto en el codificador como en la atención cruzada. El decodificador añade la máscara causal a sus sesgos de posición.

`decode` recibe en `past` cuántos tokens están ya escritos, para que un token nuevo tenga los sesgos de posición que le corresponden cuando los anteriores están en la caché.

```python
def padding_bias(mask):
    blocked = torch.finfo(torch.float32).min
    return (1.0 - mask[:, None, None, :].float()) * blocked  # batch, 1, 1, keys


class T5(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, eps = config["d_model"], config["layer_norm_epsilon"]
        self.d = d
        self.embed = nn.Embedding(config["vocab_size"], d)
        layers = config["num_layers"]
        self.encoder = nn.ModuleList(EncoderLayer(config, i == 0) for i in range(layers))
        self.encoder_norm = Norm(d, eps)
        layers = config.get("num_decoder_layers", config["num_layers"])
        self.decoder = nn.ModuleList(DecoderLayer(config, i == 0) for i in range(layers))
        self.decoder_norm = Norm(d, eps)
        self.drop = nn.Dropout(config["dropout_rate"])

    def encode(self, ids, mask):
        positions = torch.arange(ids.shape[1], device=ids.device)
        bias = self.encoder[0].attention.position_bias(positions, positions)
        bias = bias + padding_bias(mask)
        x = self.drop(self.embed(ids))
        for layer in self.encoder:
            x = layer(x, bias)
        return self.drop(self.encoder_norm(x))

    def decode(self, targets, memory, mask, caches=None, past=0, keep_weights=False):
        length = targets.shape[1]
        queries = torch.arange(past, past + length, device=targets.device)
        keys = torch.arange(past + length, device=targets.device)
        self_bias = self.decoder[0].attention.position_bias(queries, keys)
        future = keys[None, :] > queries[:, None]
        self_bias = self_bias.masked_fill(future, torch.finfo(torch.float32).min)
        cross_bias = padding_bias(mask)
        y = self.drop(self.embed(targets))
        cross = []
        for i, layer in enumerate(self.decoder):
            cache = caches[i] if caches is not None else None
            y, weights = layer(y, memory, self_bias, cross_bias, cache, keep_weights)
            cross.append(weights)
        y = self.drop(self.decoder_norm(y))
        logits = (y * self.d ** -0.5) @ self.embed.weight.T  # tied, and rescaled first
        return (logits, cross) if keep_weights else logits
```

## 4. Los pesos de Google en nuestro código
{: id="4-googles-weights-in-our-code"}

Los nombres del checkpoint siguen la estructura del código de Google, `block.{i}.layer.{j}`, donde las partes de cada capa van numeradas. En el decodificador, la 0 es la autoatención, la 1 la atención cruzada y la 2 la red feed-forward. Escribimos qué va en cada sitio, y `load_state_dict` dará un error si algo falta o sobra.

```python
def transplant(model, state):
    mine = {"embed.weight": state["shared.weight"],
            "encoder_norm.weight": state["encoder.final_layer_norm.weight"],
            "decoder_norm.weight": state["decoder.final_layer_norm.weight"]}
    for i in range(len(model.encoder)):
        old, new = f"encoder.block.{i}.layer.", f"encoder.{i}."
        for name in "qkvo":
            weight = state[old + f"0.SelfAttention.{name}.weight"]
            mine[new + f"attention.{name}.weight"] = weight
        mine[new + "norm1.weight"] = state[old + "0.layer_norm.weight"]
        mine[new + "ff.wi.weight"] = state[old + "1.DenseReluDense.wi.weight"]
        mine[new + "ff.wo.weight"] = state[old + "1.DenseReluDense.wo.weight"]
        mine[new + "norm2.weight"] = state[old + "1.layer_norm.weight"]
    for i in range(len(model.decoder)):
        old, new = f"decoder.block.{i}.layer.", f"decoder.{i}."
        for name in "qkvo":
            weight = state[old + f"0.SelfAttention.{name}.weight"]
            mine[new + f"attention.{name}.weight"] = weight
            weight = state[old + f"1.EncDecAttention.{name}.weight"]
            mine[new + f"cross.{name}.weight"] = weight
        for part in range(3):
            mine[new + f"norm{part + 1}.weight"] = state[old + f"{part}.layer_norm.weight"]
        mine[new + "ff.wi.weight"] = state[old + "2.DenseReluDense.wi.weight"]
        mine[new + "ff.wo.weight"] = state[old + "2.DenseReluDense.wo.weight"]
    for side in ["encoder", "decoder"]:
        key = f"{side}.block.0.layer.0.SelfAttention.relative_attention_bias.weight"
        mine[f"{side}.0.attention.relative_bias.weight"] = state[key]
    model.load_state_dict(mine)
    return model


def load_t5(repo):
    with open(hf_hub_download(repo, "config.json")) as f:
        config = json.load(f)
    state = load_file(hf_hub_download(repo, "model.safetensors"))
    return transplant(T5(config), state), config


t5, t5_config = load_t5(T5_SMALL)
t5 = t5.to(device).eval()
print(f"t5-small: {sum(p.numel() for p in t5.parameters()) / 1e6:.1f} million parameters")
```

<pre class="tfs-printed" markdown="0"><code>t5-small: 60.5 million parameters</code></pre>

Para comprobarlo les damos a los dos modelos la misma entrada y la misma respuesta ya escrita, que es lo que se llama teacher forcing, y así comparamos todas las posiciones a la vez. Lo primero que recibe el decodificador es el token de relleno, que en T5 marca el principio de la respuesta.

```python
batch = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
written = tokenizer(answers, return_tensors="pt", padding=True).input_ids.to(device)
# the padding token is also T5's start token
start = torch.zeros(len(prompts), 1, dtype=torch.long, device=device)
decoder_input = torch.cat([start, written[:, :-1]], dim=1)
with torch.no_grad():
    ours = t5.decode(decoder_input, t5.encode(batch.input_ids, batch.attention_mask),
                     batch.attention_mask)
    theirs = reference(**batch, decoder_input_ids=decoder_input).logits
print("largest difference in logits:", (ours - theirs).abs().max().item())
```

<pre class="tfs-printed" markdown="0"><code>largest difference in logits: 3.814697265625e-05</code></pre>

La generación es el bucle de la lección 4 con un codificador por delante. La entrada se codifica una vez, el decodificador arranca con el token de relleno y se le va devolviendo el token más probable, hasta que todas las filas han escrito `</s>`, el token de fin de texto.

```python
@torch.no_grad()
def generate(model, ids, mask, max_new_tokens=64, eos=1, pad=0, temperature=0.0,
             generator=None):
    memory = model.encode(ids, mask)
    caches = [{"self": {}, "cross": {}} for _ in model.decoder]
    token = torch.full((ids.shape[0], 1), pad, device=ids.device)
    written = []
    done = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
    for step in range(max_new_tokens):
        logits = model.decode(token, memory, mask, caches, past=step)[:, -1].float()
        if temperature == 0:
            token = logits.argmax(dim=-1, keepdim=True)  # greedy
        else:
            probs = (logits / temperature).softmax(dim=-1)
            token = torch.multinomial(probs, 1, generator=generator)
        token = token.masked_fill(done[:, None], pad)  # finished rows write padding
        written.append(token)
        done = done | (token[:, 0] == eos)
        if done.all():
            break
    return torch.cat(written, dim=1)


ours = tokenizer.batch_decode(generate(t5, batch.input_ids, batch.attention_mask),
                              skip_special_tokens=True)
print("our generation matches Hugging Face's:", ours == answers)
for text in ours[:2]:
    print(" ", text)
```

<pre class="tfs-printed" markdown="0"><code>our generation matches Hugging Face&#x27;s: True
  Die Wachen kommen morgens um sieben Uhr im Museum an.
  Le train de nuit à Vienne quitte à 11 heures.</code></pre>

## 5. Qué aprendieron las posiciones y adónde mira el decodificador
{: id="5-what-the-positions-learned-and-where-the-decoder-looks"}

Los 32 sesgos de cada cabeza son todo lo que T5 sabe del orden de las palabras. Vamos a dibujarlos.

Cada fila de la imagen es una de las ocho cabezas del codificador de t5-small, y cada columna, una distancia a la consulta, desde 20 tokens a la izquierda hasta 20 a la derecha. El color es el sesgo que la cabeza suma a la puntuación de una clave situada a esa distancia.

```python
def bias_by_distance(attention, distances):
    zero = torch.zeros(1, dtype=torch.long, device=device)
    with torch.no_grad():
        bias = attention.position_bias(zero, distances.to(device))
    return bias[0, :, 0].cpu()  # heads, distances


distances = torch.arange(-20, 21)
encoder_bias = bias_by_distance(t5.encoder[0].attention, distances)
limit = encoder_bias.abs().max().item()
# negative biases in teal, positive in rose, zero white
ends = [COLORS["enc"], COLORS["card"], COLORS["dec"]]
diverging = LinearSegmentedColormap.from_list("bias", ends)
fig, ax = plt.subplots(figsize=(6.4, 2.6))
image = ax.imshow(encoder_bias, cmap=diverging, vmin=-limit, vmax=limit, aspect="auto")
ax.set_xticks(range(0, 41, 5), [str(d) for d in range(-20, 21, 5)])
ax.set_yticks(range(8), [f"head {h}" for h in range(8)])
ax.set_xlabel("key position minus query position")
ax.grid(False)
fig.colorbar(image, ax=ax, label="bias added to the score")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/05/es/output-02.png" alt="Cada cabeza de t5-small tiene sus preferencias sobre la distancia. Ocho filas, una por cabeza, y distancias de −20 a 20; el rosa es un sesgo positivo y el verde, negativo. Las cabezas 0, 4 y 5 favorecen los tokens que están justo a la izquierda; las 1, 6 y 7, los que están justo a la derecha; la 2 tiene un valor muy negativo en el cero, y la 3 apenas cambia de color" loading="lazy">

Las cabezas se han repartido el trabajo. Unas prefieren la izquierda y otras, la derecha. En una, el sesgo sube de golpe en el token inmediatamente anterior a la consulta; en otra, en el inmediatamente posterior. Una evita la posición de la propia consulta y trata casi por igual a todas las demás. Y hay una a la que apenas le importa la distancia y que atiende según el contenido.

Al modelo no se le dice nada más sobre el orden, y aun así esos 32 números por cabeza le bastan para distinguir la izquierda, la derecha y lo que está al lado. Más allá de unos diez tokens los sesgos se aplanan, porque allí las cubetas son anchas y todo lo lejano cuenta igual.

La atención cruzada es la pieza que hace del modelo un codificador-decodificador, y además se puede observar. Traducimos otra vez con nuestro modelo la frase de la sección 1, guardamos los pesos de la atención cruzada de todas las capas del decodificador y promediamos las ocho cabezas de una de ellas. Cada fila es un token alemán que se está escribiendo; cada columna, un token inglés de la entrada.

```python
source = tokenizer([prompts[0]], return_tensors="pt").to(device)
german = generate(t5, source.input_ids, source.attention_mask)
start = torch.zeros(1, 1, dtype=torch.long, device=device)
decoder_input = torch.cat([start, german[:, :-1]], dim=1)
with torch.no_grad():
    memory = t5.encode(source.input_ids, source.attention_mask)
    _, cross = t5.decode(decoder_input, memory, source.attention_mask, keep_weights=True)
# SentencePiece marks a word's start with "▁"; we show it as a space
def readable(ids):
    return [t.replace("▁", " ") for t in tokenizer.convert_ids_to_tokens(ids)]


source_tokens, german_tokens = readable(source.input_ids[0]), readable(german[0])
LAYER = 4
weights = cross[LAYER][0].mean(dim=0).cpu()  # rows: German tokens, columns: English tokens
heatmap(weights, rows=german_tokens, cols=source_tokens, cell=0.3)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/05/output-03.png" alt="Mientras traduce, el decodificador mira las palabras inglesas que le hacen falta. Mapa de calor de la atención cruzada, con los tokens alemanes en las filas y los ingleses en las columnas. Entre las casillas más oscuras están las que unen Wach con guard, kommen con arrive, sieben con seven y Museum con museum; en casi todas las filas hay además color en las columnas de to y de los dos puntos" loading="lazy">

La mayoría de los tokens alemanes encuentra la palabra inglesa de la que viene. *Wach* mira a *guard*, *kommen* a *arrive*, *sieben* a *seven*, *Museum* a *museum*. El alemán deja la partícula del verbo *ankommen* para el final de la frase, y la última palabra, *an*, vuelve a mirar a *arrive*. Nadie le dio al modelo una tabla de correspondencias. La aprendió solo, porque sin ella no se puede traducir.

Sin embargo, en casi todas las filas buena parte de la atención va al prefijo de la tarea, a *to* y a los dos puntos. Una cabeza que no tiene nada útil que leer deja su peso en un token sin contenido, el mismo comportamiento que encontraremos en los sumideros de atención de la lección 9.

## 6. T5 y BART se preentrenan reparando textos
{: id="6-pre-training-by-repair-t5-and-bart"}

Un codificador-decodificador necesita una tarea con entrada y salida, y un texto suelto no tiene ni la una ni la otra. T5 y BART se la inventan de la misma manera. Estropean el texto, le dan al codificador la versión estropeada y entrenan al decodificador para que la repare. La diferencia está en cómo lo estropean.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/05/es/objectives-light.png" width="760" alt="T5 y BART aprenden a reparar textos, pero cada uno los estropea a su modo. En T5, unos tramos de la frase se sustituyen por tokens centinela, extra_id_0 y extra_id_1, y el decodificador escribe solo los tramos que faltan, cada uno detrás de su centinela, así que su texto es corto. En BART, cada tramo se sustituye por una sola máscara, que puede ocultar cualquier número de palabras, y el decodificador escribe la frase original entera" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/05/es/objectives-dark.png" width="760" alt="T5 y BART aprenden a reparar textos, pero cada uno los estropea a su modo. En T5, unos tramos de la frase se sustituyen por tokens centinela, extra_id_0 y extra_id_1, y el decodificador escribe solo los tramos que faltan, cada uno detrás de su centinela, así que su texto es corto. En BART, cada tramo se sustituye por una sola máscara, que puede ocultar cualquier número de palabras, y el decodificador escribe la frase original entera" loading="lazy">

La versión de T5 se llama *borrado de tramos* (span corruption). Quita el 15% de los tokens, en tramos que miden 3 en promedio, y pone en el lugar de cada tramo un token centinela, `<extra_id_0>`, `<extra_id_1>` y así sucesivamente. Al decodificador le pide solo los tramos borrados, cada uno detrás de su centinela, y un centinela más para cerrar.

El texto que hay que escribir es corto, y esa era la intención, porque la decisión «se tomó para reducir el costo computacional del preentrenamiento». Entre las muchas variantes que probó el artículo, los detalles de cómo se estropeaba el texto importaban poco. Lo que sí contaba era el tipo de tarea, porque «los objetivos de quitar ruido superaron al modelado del lenguaje».

BART, que Facebook AI publicó ese mismo mes, es el mismo diseño visto desde el otro lado. Sus autores lo presentan como «un autocodificador que quita ruido, pensado para preentrenar modelos de secuencia a secuencia», con un codificador que lee en ambas direcciones y un decodificador que escribe de izquierda a derecha, y añaden que «puede verse como una generalización de BERT […], de GPT […] y de otros esquemas de preentrenamiento recientes»<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Lewis, M., Liu, Y., Goyal, N., Ghazvininejad, M., Mohamed, A., Levy, O., Stoyanov, V., &amp; Zettlemoyer, L. (2020). BART: denoising sequence-to-sequence pre-training for natural language generation, translation, and comprehension. ACL 2020.">5</a>]</sup>.

De todas las formas de estropear el texto, la que mejor funcionó en BART fue el *completado de huecos* (text infilling). La longitud de cada tramo se saca de una distribución de Poisson de media 3, y cada tramo, aunque mida cero, se convierte en una sola máscara, de modo que el modelo tiene que «predecir cuántos tokens faltan en un tramo».

En el modelo grande, además, se barajaba el orden de las frases. El decodificador de BART reescribe el documento entero, y eso lo convirtió en un generador muy bueno. En XSum, un conjunto de datos de resúmenes que el artículo de BART califica de muy abstractivo (los resúmenes se escriben con palabras nuevas), superó al mejor modelo anterior en «unos 3,5 puntos en todas las métricas ROUGE».

Por dentro, BART es el Transformer de 2017 con la GELU de GPT en lugar de ReLU, y sus capas se parecen más a las de BERT que a las de T5. Tiene embeddings de posición aprendidos para un máximo de 1024 posiciones, una LayerNorm con media y sesgo detrás de cada parte de la capa, términos de sesgo en todas las capas lineales y el vocabulario de bytes de GPT-2, en el que `<` y cualquier otro carácter tienen su token.

El modelo que cargaremos más adelante, bart-base, tiene 6 capas a cada lado y una anchura de 768.

La receta de T5 se resume en dos números. Se borra el 15% de los tokens, en tramos de 3 en promedio, y los lugares se eligen al azar.

El código de Google decide primero cuántos tokens borrar y en cuántos tramos repartirlos, después corta en ese número de trozos de longitud aleatoria tanto lo que se borra como lo que se queda, y por último los intercala. Así queda la frase de ejemplo del artículo de T5:

```python
def random_split(total, parts, rng):
    # a random way to write `total` as a sum of `parts` positive whole numbers
    cuts = sorted(rng.sample(range(1, total), parts - 1))
    edges = [0] + cuts + [total]
    return [edges[i + 1] - edges[i] for i in range(parts)]


def span_corruption(tokens, rng, density=0.15, mean_span=3):
    n = len(tokens)
    dropped = min(max(round(n * density), 1), n - 1)
    spans = max(round(dropped / mean_span), 1)
    dropped_lengths = random_split(dropped, spans, rng)
    kept_lengths = random_split(n - dropped, spans, rng)
    source, target, i = [], [], 0
    for k in range(spans):
        source += tokens[i:i + kept_lengths[k]]
        i += kept_lengths[k]
        sentinel = f"<extra_id_{k}>"
        source.append(sentinel)
        target.append(sentinel)
        target += tokens[i:i + dropped_lengths[k]]
        i += dropped_lengths[k]
    target.append(f"<extra_id_{spans}>")  # the last sentinel says: nothing more
    return source, target


paper_sentence = tokenizer.tokenize("Thank you for inviting me to your party last week.")
paper_sentence = [t.replace("▁", " ") for t in paper_sentence]
source, target = span_corruption(paper_sentence, random.Random(3), density=0.3, mean_span=2)
token_chips([source, target], labels=["encoder reads", "decoder writes"],
            strong=lambda row, col, token: token.startswith("<extra"))
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/05/es/output-04.png" alt="La frase con huecos que lee el codificador y lo que tiene que escribir el decodificador. Arriba, «Thank you for inviting me», el centinela extra_id_0, «your party last» y el centinela extra_id_1. Abajo, extra_id_0 y «to», extra_id_1 y «week.», y al final extra_id_2" loading="lazy">

El codificador ve la frase con huecos, y en cada hueco un solo centinela, por muchos tokens que falten. El decodificador tiene que dar la lista de lo que falta, por orden, y cerrarla con un centinela más.

A una frase de 11 tokens T5 le quitaría solo dos, y por eso en esta celda hemos doblado la proporción. En un pasaje de C4 de 512 tokens, la receta auténtica abre unas dos docenas de huecos en toda clase de lugares.

¿Sabe entonces reparar textos un T5 preentrenado? Pidámosle que rellene los tramos que borra el artículo. Aquí usamos t5-base, que también hará falta en la sección 8; el modelo más pequeño los rellena con menos acierto.

```python
T5_BASE = "google-t5/t5-base"
base_reference = T5ForConditionalGeneration.from_pretrained(T5_BASE).to(device).eval()
damaged = ["Thank you <extra_id_0> me to your party <extra_id_1> week.",
           "The guards <extra_id_0> at the museum at <extra_id_1> in the morning.",
           "The night train to <extra_id_0> leaves at eleven and arrives in <extra_id_1> "
           "the next morning."]
batch = tokenizer(damaged, return_tensors="pt", padding=True).to(device)
with torch.no_grad():
    repaired = base_reference.generate(**batch, max_new_tokens=16, num_beams=1,
                                       do_sample=False)
def fill_spans(damaged_text, written):
    # the output is "<extra_id_0> span <extra_id_1> span …"; each span goes back in place
    pieces = re.split(r"<extra_id_\d+>", written.replace("<pad>", "").replace("</s>", ""))
    filled = damaged_text
    for k in range(damaged_text.count("<extra_id_")):
        span = pieces[k + 1].strip() if k + 1 < len(pieces) else "?"
        filled = filled.replace(f"<extra_id_{k}>", f"[{span}]")
    return filled


rows = []
for text, ids in zip(damaged, repaired):
    written = tokenizer.decode(ids, skip_special_tokens=False)
    shown = written.replace("<pad>", "")[:48] + "…"
    rows.append({"damaged": text, "t5-base writes": shown,
                 "the spans put back": fill_spans(text, written)})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">damaged</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">t5-base writes</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">the spans put back</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Thank you &lt;extra_id_0&gt; me to your party &lt;extra_id_1&gt; week.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">&lt;extra_id_0&gt; for inviting&lt;extra_id_1&gt; this&lt;extra…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Thank you [for inviting] me to your party [this] week.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The guards &lt;extra_id_0&gt; at the museum at &lt;extra_id_1&gt; in the morning.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">&lt;extra_id_0&gt; arrive&lt;extra_id_1&gt; 8&lt;extra_id_2&gt; ar…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The guards [arrive] at the museum at [8] in the morning.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The night train to &lt;extra_id_0&gt; leaves at eleven and arrives in &lt;extra_id_1&gt; the next morning.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">&lt;extra_id_0&gt; London&lt;extra_id_1&gt; London&lt;extra_id_…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The night train to [London] leaves at eleven and arrives in [London] the next morning.</td></tr></tbody></table></div>

t5-base completa los huecos con sensatez. En la frase del artículo pone *for inviting* y *this*; a los guardias les da un verbo y una hora, y al tren, una ciudad.

La columna del medio muestra lo que escribe en realidad. Después del último hueco no se detiene. En el borrado de tramos la respuesta termina con un centinela más, pero este modelo sigue adelante, inventa otros huecos y se repite. Por eso leemos solo tantos tramos como huecos hay.

Lo más probable es que el t5-base publicado, entrenado con pasajes largos de C4 mezclados con tareas supervisadas, no hubiera visto nunca una frase corta y suelta con dos huecos.

La versión de BART se acerca más al modelo de lenguaje enmascarado de BERT y a lo que hace el decodificador de la lección 4. Cada tramo se convierte en un solo `<mask>`, mida lo que mida, y el decodificador reescribe el texto entero, con lo que también tiene que decidir cuántas palabras tapaba cada máscara:

```python
BART = "facebook/bart-base"
bart_tokenizer = AutoTokenizer.from_pretrained(BART)
bart = BartForConditionalGeneration.from_pretrained(BART).to(device).eval()
masked = ["Thank you <mask> me to your party <mask> week.",
          "The guards <mask> at the museum at <mask> in the morning.",
          "The night train to <mask> leaves at eleven and arrives in <mask> "
          "the next morning."]
batch = bart_tokenizer(masked, return_tensors="pt", padding=True).to(device)
with torch.no_grad():
    repaired = bart.generate(**batch, max_new_tokens=32, num_beams=1, do_sample=False)
written = bart_tokenizer.batch_decode(repaired, skip_special_tokens=True)
table(pd.DataFrame({"masked": masked, "BART writes": written}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">masked</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">BART writes</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Thank you &lt;mask&gt; me to your party &lt;mask&gt; week.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Thank you for inviting me to your party this week.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The guards &lt;mask&gt; at the museum at &lt;mask&gt; in the morning.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The guards were at the museum at about 2:30 in the morning.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The night train to &lt;mask&gt; leaves at eleven and arrives in &lt;mask&gt; the next morning.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The night train to the airport leaves at eleven and arrives in New York the next morning.</td></tr></tbody></table></div>

BART devuelve las frases completas y decide por su cuenta cuánto mide cada hueco. Una máscara se convierte en una palabra y otra, en dos. Al tren nocturno le inventa la ruta entera.

Las reparaciones suenan bien y son verosímiles, aunque no acierten con el original. A un objetivo de preentrenamiento no se le puede pedir más, porque nada en el texto estropeado dice qué palabras se quitaron. Con millones de conjeturas así, el modelo aprende cómo se construye un texto coherente, y ese es el conocimiento que aprovecha después el ajuste fino.

## 7. Spider pregunta por bases de datos nunca vistas
{: id="7-spider-questions-about-databases-the-model-has-never-seen"}

Spider se hizo en Yale en 2018. Once estudiantes dedicaron «un total de 1000 horas de trabajo» a escribir «10 181 preguntas y 5693 consultas SQL complejas y distintas sobre 200 bases de datos con varias tablas, de 138 ámbitos diferentes»<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Yu, T., Zhang, R., Yang, K., et al. (2018). Spider: a large-scale human-labeled dataset for complex and cross-domain semantic parsing and text-to-SQL task. EMNLP 2018. Data: yale-lily.github.io/spider, CC BY-SA 4.0.">6</a>]</sup>.

La dificultad está en cómo se repartieron los datos. Las bases de datos de la prueba no aparecen nunca en el entrenamiento, y el modelo tiene que leer un esquema que no ha visto jamás.

El mejor modelo del artículo dio con la consulta exacta en el 12,4% de las preguntas de prueba. En 2021, T5-3B alcanzó en el conjunto de prueba un 75,1% de resultados correctos con ayuda de PICARD, un decodificador que rechaza cualquier token con el que la consulta dejaría de ser válida.

Sin PICARD, según sus autores, «el 12% de las consultas SQL que genera el modelo T5-3B en el conjunto de validación de Spider dan un error al ejecutarse»<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Scholak, T., Schucher, N., &amp; Bahdanau, D. (2021). PICARD: parsing incrementally for constrained auto-regressive decoding from language models. EMNLP 2021.">7</a>]</sup>. GPT-4 con prompts muy trabajados subió la marca hasta el 85,3% y luego hasta el 86,6% en 2023, y en febrero de 2024 los autores de Spider cerraron la clasificación.

Las bases de datos de Spider se distribuyen como archivos de SQLite. La copia de Hugging Face que usamos es una réplica del archivo oficial, fijada en una revisión concreta y con la misma licencia, CC BY-SA 4.0.

```python
SPIDER = "HAL-9001/spider-databases"
SPIDER_REVISION = "4a01bbac6520cd35b216db9e1724e5e1ada60aa4"
archive = hf_hub_download(SPIDER, "spider_data.zip", repo_type="dataset",
                          revision=SPIDER_REVISION)
with zipfile.ZipFile(archive) as z:
    z.extractall(WORK_DIR)
SPIDER_DIR = WORK_DIR / "spider_data"

with open(SPIDER_DIR / "train_spider.json") as f:
    train_set = json.load(f)
with open(SPIDER_DIR / "dev.json") as f:
    dev_set = json.load(f)
with open(SPIDER_DIR / "tables.json") as f:
    schemas = {db["db_id"]: db for db in json.load(f)}
train_dbs = {e["db_id"] for e in train_set}
dev_dbs = {e["db_id"] for e in dev_set}
print(f"training: {len(train_set):,} questions on {len(train_dbs)} databases")
print(f"development: {len(dev_set):,} questions on {len(dev_dbs)} databases")
print("databases in both:", len(train_dbs & dev_dbs))
```

<pre class="tfs-printed" markdown="0"><code>training: 7,000 questions on 140 databases
development: 1,034 questions on 20 databases
databases in both: 0</code></pre>

Los dos conjuntos no comparten ninguna base de datos, como se lee en la última línea. Esta es la primera pregunta de validación (`development`, en la salida), sobre la base `concert_singer`, y la tabla a la que se refiere:

```python
example = dev_set[0]
print("question:", example["question"])
print("query:   ", example["query"])
database = SPIDER_DIR / "database" / example["db_id"] / (example["db_id"] + ".sqlite")
with sqlite3.connect(database) as connection:
    singers = pd.read_sql_query("SELECT * FROM singer", connection)
table(singers)
```

<pre class="tfs-printed" markdown="0"><code>question: How many singers do we have?
query:    SELECT count(*) FROM singer</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Singer_ID</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Name</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Country</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Song_Name</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Song_release_year</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Age</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Is_male</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Joe Sharp</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Netherlands</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">You</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1992</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">F</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Timbaland</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">United States</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Dangerous</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2008</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">T</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Justin Brown</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">France</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Hey Oh</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2013</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">T</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Rose White</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">France</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sun</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2003</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">F</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">John Nizinik</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">France</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Gentleman</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2014</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">T</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tribal King</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">France</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Love</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2016</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">T</td></tr></tbody></table></div>

Al modelo le damos la pregunta y el esquema en una sola línea de texto. Va primero el nombre de la base de datos y luego cada tabla con sus columnas, con los nombres tal como hay que escribirlos en SQL.

Y nada más, ni filas, ni tipos, ni claves. Así la entrada es corta, pero el modelo tiene que adivinar, solo por los nombres, que `Singer_ID` en `singer_in_concert` apunta a `singer`.

```python
def schema_text(db_id, only=None):
    db = schemas[db_id]
    columns = {}
    for table_index, column in db["column_names_original"][1:]:  # the first is "*"
        columns.setdefault(table_index, []).append(column)
    parts = []
    for i, name in enumerate(db["table_names_original"]):
        if only is None or name.lower() in only:
            parts.append(name + " : " + " , ".join(columns.get(i, [])))
    return db_id + " | " + " | ".join(parts)


def model_input(example, only=None):
    return example["question"] + " | " + schema_text(example["db_id"], only)


def model_target(example):
    # Spider's queries have stray spaces and line breaks
    return " ".join(example["query"].split())


print(model_input(example))
print(model_target(example))
lengths = [len(tokenizer(model_input(e)).input_ids) for e in train_set]
print("input tokens: median", int(np.median(lengths)), "longest", max(lengths))
print("training inputs longer than 512 tokens:", sum(n > 512 for n in lengths))
dev_lengths = [len(tokenizer(model_input(e)).input_ids) for e in dev_set]
print("development inputs longer than 512 tokens:", sum(n > 512 for n in dev_lengths))

# a schema cut at 512 tokens would teach the model about tables it was never shown,
# so a long one keeps only the tables its query uses
shortened = 0
for e, n in zip(train_set, lengths):
    e["input"] = model_input(e)
    if n > 512:
        words = set(re.findall(r"[a-z_][a-z0-9_]*", e["query"].lower()))
        e["input"] = model_input(e, only=words)
        shortened += 1
for e in dev_set:
    e["input"] = model_input(e)
lengths = [len(tokenizer(e["input"]).input_ids) for e in train_set]
print("training schemas shortened to the tables of their query:", shortened)
print("training inputs still longer than 512 tokens:", sum(n > 512 for n in lengths))
```

<pre class="tfs-printed" markdown="0"><code>How many singers do we have? | concert_singer | stadium : Stadium_ID , Location , Name , Capacity , Highest , Lowest , Average | singer : Singer_ID , Name , Country , Song_Name , Song_release_year , Age , Is_male | concert : concert_ID , concert_Name , Theme , Stadium_ID , Year | singer_in_concert : concert_ID , Singer_ID
SELECT count(*) FROM singer
input tokens: median 140 longest 1892
training inputs longer than 512 tokens: 323
development inputs longer than 512 tokens: 0
training schemas shortened to the tables of their query: 323
training inputs still longer than 512 tokens: 0</code></pre>

Algunas bases de datos de entrenamiento tienen esquemas que no caben en 512 tokens. Si los cortáramos ahí, le enseñaríamos al modelo a escribir sobre tablas que nadie le ha mostrado, justo el error que menos queremos que aprenda. Y si descartáramos sus preguntas, perderíamos algunos de los joins más difíciles del conjunto.

Por eso en esas preguntas, y solo en ellas, el esquema conserva únicamente las tablas que usa la consulta de referencia. En validación todos los esquemas caben enteros, así que la evaluación no depende nunca de este arreglo.

La omisión más costosa es la de las claves. El `tables.json` de Spider dice qué columna apunta a cuál, justo lo que hace falta para un join. Pero si las incluyéramos, cientos de entradas de entrenamiento y decenas de las de validación pasarían de 512 tokens, así que las claves se quedan fuera. En la sección 9 veremos cuánto cuesta.

## 8. Un T5 que escribe SQL
{: id="8-a-t5-that-writes-sql"}

Antes de entrenar hay que resolver un problema. Démosle al tokenizador una consulta con una comparación:

```python
query = "SELECT count(*) FROM singer WHERE Age < 30"
ids = tokenizer(query).input_ids
print(tokenizer.convert_ids_to_tokens(ids))
print("back to text:", tokenizer.decode(ids, skip_special_tokens=True))
with_less = sum("<" in model_target(e) for e in train_set)
print(f"training queries with '<': {with_less} of {len(train_set):,}")
```

<pre class="tfs-printed" markdown="0"><code>[&#x27;▁&#x27;, &#x27;SEL&#x27;, &#x27;ECT&#x27;, &#x27;▁count&#x27;, &#x27;(&#x27;, &#x27;*&#x27;, &#x27;)&#x27;, &#x27;▁FROM&#x27;, &#x27;▁singer&#x27;, &#x27;▁W&#x27;, &#x27;HER&#x27;, &#x27;E&#x27;, &#x27;▁Age&#x27;, &#x27;▁&#x27;, &#x27;&lt;unk&gt;&#x27;, &#x27;▁30&#x27;, &#x27;&lt;/s&gt;&#x27;]
back to text: SELECT count(*) FROM singer WHERE Age  30
training queries with &#x27;&lt;&#x27;: 320 of 7,000</code></pre>

T5 no sabe escribir «menor que». Su vocabulario se aprendió con prosa y `<` no está en él, de modo que el tokenizador lo convierte en `<unk>`, el token de lo desconocido, y al decodificar se pierde.

La consulta se queda sin comparación y no aparece ningún error. `Age < 30` pasa a ser `Age 30`. Un modelo ajustado con ejemplos así aprendería a escribir consultas imposibles de ejecutar para todas las preguntas que pidieran un «menor que».

El arreglo no cuesta nada. La matriz de embeddings tiene más filas que tokens conoce el tokenizador, porque el tamaño del vocabulario se redondeó hacia arriba hasta un múltiplo de 128, y las últimas filas no se han usado nunca. Añadimos `<` al tokenizador, le toca el primer número libre y el modelo ya tiene una fila para él:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/05/es/vocab-light.png" width="760" alt="En la matriz de embeddings de T5 quedaban 28 filas libres. Las filas de la matriz de t5-small, sin respetar la escala. De la 0 a la 31 999 está el vocabulario de SentencePiece, desde los tokens de relleno, de fin y de lo desconocido hasta la última pieza. De la 32 000 a la 32 099, los 100 centinelas, de extra_id_99 a extra_id_0. De la 32 100 a la 32 127 hay 28 filas que ningún token usa, porque la matriz se redondeó hasta un múltiplo de 128. El token nuevo para «menor que» ocupa la fila 32 100" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/05/es/vocab-dark.png" width="760" alt="En la matriz de embeddings de T5 quedaban 28 filas libres. Las filas de la matriz de t5-small, sin respetar la escala. De la 0 a la 31 999 está el vocabulario de SentencePiece, desde los tokens de relleno, de fin y de lo desconocido hasta la última pieza. De la 32 000 a la 32 099, los 100 centinelas, de extra_id_99 a extra_id_0. De la 32 100 a la 32 127 hay 28 filas que ningún token usa, porque la matriz se redondeó hasta un múltiplo de 128. El token nuevo para «menor que» ocupa la fila 32 100" loading="lazy">

```python
print("vocabulary rows in the model:", t5.embed.weight.shape[0])
print("tokens the tokenizer knows:  ", len(tokenizer))
sql_tokenizer = AutoTokenizer.from_pretrained(T5_SMALL)
sql_tokenizer.add_tokens(["<"])
print("id of the new token '<':     ", sql_tokenizer.convert_tokens_to_ids("<"))
ids = sql_tokenizer(query).input_ids
print(sql_tokenizer.convert_ids_to_tokens(ids))
```

<pre class="tfs-printed" markdown="0"><code>vocabulary rows in the model: 32128
tokens the tokenizer knows:   32100
id of the new token &#x27;&lt;&#x27;:      32100
[&#x27;▁&#x27;, &#x27;SEL&#x27;, &#x27;ECT&#x27;, &#x27;▁count&#x27;, &#x27;(&#x27;, &#x27;*&#x27;, &#x27;)&#x27;, &#x27;▁FROM&#x27;, &#x27;▁singer&#x27;, &#x27;▁W&#x27;, &#x27;HER&#x27;, &#x27;E&#x27;, &#x27;▁Age&#x27;, &#x27;&lt;&#x27;, &#x27;▁30&#x27;, &#x27;&lt;/s&gt;&#x27;]</code></pre>

El token nuevo cae en una fila que el modelo nunca entrenó, y al principio es puro ruido. El ajuste fino le dará un significado, porque unos cientos de consultas de entrenamiento lo usan. El tokenizador es el mismo para todos los tamaños de T5, de modo que `sql_tokenizer` sirve también para t5-base.

Ahora, el entrenamiento. Ajustaremos t5-base, que tiene la misma arquitectura que t5-small, pero con 12 capas a cada lado y una anchura de 768. Lo cargamos en nuestra clase `T5`, y el trasplante funciona sin cambiar nada.

En cada paso se toma un lote de preguntas elegidas al azar, el codificador procesa las entradas, el decodificador recibe las consultas desplazadas una posición a la derecha, detrás del token de inicio, y se minimiza la entropía cruzada de cada token de la consulta sin contar el relleno, igual que en la lección 4.

```python
del base_reference, bart  # the reference models have done their job
if device == "cuda":
    torch.cuda.empty_cache()
model, model_config = load_t5(T5_BASE)
model = model.to(device)
print(f"t5-base: {sum(p.numel() for p in model.parameters()) / 1e6:.0f} million parameters")


def make_batch(examples):
    inputs = sql_tokenizer([e["input"] for e in examples], max_length=512,
                           truncation=True, padding=True, return_tensors="pt")
    targets = sql_tokenizer([model_target(e) for e in examples], max_length=256,
                            truncation=True, padding=True, return_tensors="pt").input_ids
    start = torch.zeros(len(examples), 1, dtype=torch.long)  # the start token
    decoder_input = torch.cat([start, targets[:, :-1]], dim=1)
    labels = targets.masked_fill(targets == sql_tokenizer.pad_token_id, -100)
    return inputs.input_ids, inputs.attention_mask, decoder_input, labels


def loss_on(model, batch):
    ids, mask, decoder_input, labels = [t.to(device) for t in batch]
    logits = model.decode(decoder_input, model.encode(ids, mask), mask)
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100)


held_out = random.Random(SEED).sample(dev_set, 256 if not SMOKE else 16)
with torch.no_grad():
    model.eval()
    before = loss_on(model, make_batch(held_out[:32])).item()
print(f"loss on development queries before training: {before:.2f}")
```

<pre class="tfs-printed" markdown="0"><code>t5-base: 223 million parameters
loss on development queries before training: 4.94</code></pre>

Serán 1100 pasos, unos 20 minutos en una T4. Cada lote reúne hasta 16 preguntas de longitud parecida y como mucho 4096 tokens de entrada, para que también los esquemas más largos quepan en la memoria.

El optimizador es AdamW, con un calentamiento corto, una tasa de aprendizaje constante después y los gradientes recortados a 1. Cada 200 pasos medimos la pérdida en 256 preguntas de validación.

Entrenamos en float32. T5 se entrenó en TPU con activaciones en bfloat16, que tiene el mismo rango que float32, y en float16 las salidas de sus capas feed-forward se desbordan. En 2021, «t5-small era el único modelo T5 que funcionaba en fp16»<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Hugging Face forum (2021). T5 fp16 issue is fixed.">8</a>]</sup>. La T4 no tiene un bfloat16 rápido, y por eso nos quedamos con float32.

```python
STEPS = 3 if SMOKE else 1100  # about 20 minutes on a T4
BATCH = 16
LR = 3e-4
WARMUP = 100
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)


TOKEN_BUDGET = 4096  # input tokens per batch: 16 questions of 256 tokens, or 8 of 512
input_tokens = {}
for e, n in zip(train_set, lengths):
    input_tokens[e["question"] + e["query"]] = min(n, 512)


def batches_by_length(examples, size, rng):
    shuffled = examples[:]
    rng.shuffle(shuffled)
    batches = []
    for i in range(0, len(shuffled), size * 50):
        pool = sorted(shuffled[i:i + size * 50],
                      key=lambda e: input_tokens[e["question"] + e["query"]])
        batch = []
        for e in pool:
            longest = input_tokens[e["question"] + e["query"]]  # the pool is sorted
            if len(batch) == size or (len(batch) + 1) * longest > TOKEN_BUDGET:
                batches.append(batch)
                batch = []
            batch.append(e)
        batches.append(batch)
    rng.shuffle(batches)  # similar lengths within a batch, random order of batches
    return batches


def dev_loss(model):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for i in range(0, len(held_out), 32):
            chunk = held_out[i:i + 32]
            total += loss_on(model, make_batch(chunk)).item() * len(chunk)
    model.train()
    return total / len(held_out)


rng = random.Random(SEED)
history = []
model.train()
started, step = time.time(), 0
while step < STEPS:
    for examples in batches_by_length(train_set, BATCH, rng):
        if step == STEPS:
            break
        for group in optimizer.param_groups:
            group["lr"] = LR * min(1.0, (step + 1) / WARMUP)
        loss = loss_on(model, make_batch(examples))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        if step % 200 == 0:
            history.append({"step": step, "minutes": (time.time() - started) / 60,
                            "train loss": loss.item(), "dev loss": dev_loss(model)})
        step += 1
history.append({"step": step, "minutes": (time.time() - started) / 60,
                "train loss": loss.item(), "dev loss": dev_loss(model)})
model.eval()
history = pd.DataFrame(history)
minutes = (time.time() - started) / 60
passes = step * BATCH / len(train_set)
print(f"{step:,} steps in {minutes:.0f} minutes, about {passes:.1f} passes over the data")
```

<pre class="tfs-printed" markdown="0"><code>1,100 steps in 21 minutes, about 2.5 passes over the data</code></pre>

```python
fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.plot(history["step"], history["train loss"], color=COLORS["enc"], label="training batch")
ax.plot(history["step"], history["dev loss"], color=COLORS["dec"],
        label="development questions")
ax.set_xlabel("step")
ax.set_ylabel("cross-entropy per token")
ax.set_ylim(0, None)
ax.legend(frameon=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/05/es/output-05.png" alt="En los primeros 200 pasos se gana casi todo. Entropía cruzada por token según el paso, de 0 a 1100. Las dos curvas empiezan en torno a 4,5 y caen casi juntas hasta 0,5 y 0,6 en el paso 200; después la de las preguntas de validación se queda casi plana y la del lote de entrenamiento sigue bajando hasta menos de 0,2" loading="lazy">

La pérdida cae deprisa. En los primeros 200 pasos la de validación se reduce a una pequeña parte de lo que era, y a partir de ahí apenas se mueve, mientras la de entrenamiento sigue bajando. Desde ese momento el modelo mejora más en las preguntas del entrenamiento que en el SQL en general, y así empieza el sobreajuste.

## 9. Comprobamos las consultas ejecutándolas
{: id="9-checking-by-running"}

La pérdida dice lo probable que le parece al modelo la consulta de referencia, token por token, pero no dice si es correcta la consulta que él escribe. Una consulta redactada de otra manera puede parecerle improbable y aun así devolver las filas correctas.

Para el SQL hay un juez mejor que la comparación de textos, la propia ejecución. Las bases de datos de Spider son archivos de SQLite de verdad, así que ejecutamos la consulta del modelo y la correcta en la misma base y comparamos lo que devuelven.

Esta medida se llama *exactitud por ejecución* (execution accuracy). Los dos jueces se equivocan, cada uno en una dirección. La comparación de textos subestima a los modelos, porque dos consultas correctas pueden escribirse de forma distinta, como `AGE > 34` y `AGE >= 35`.

La ejecución, en cambio, es demasiado generosa, porque una consulta equivocada puede devolver por casualidad las filas correctas en una base de datos concreta. Por eso la métrica oficial de Spider ejecuta desde 2020 cada consulta en una batería de bases preparadas para distinguir esos casos<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Zhong, R., Yu, T., &amp; Klein, D. (2020). Semantic evaluation for text-to-SQL with distilled test suites. EMNLP 2020.">9</a>]</sup>. Nosotros usamos solo la base de datos que viene con Spider.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/05/es/execmatch-light.png" width="760" alt="Una consulta se puede corregir comparando el texto o ejecutándola. El ejemplo es una tabla con cuatro personas de 41, 29, 35 y 52 años, y la referencia es AGE mayor que 34. La primera consulta, AGE mayor o igual que 35, es una cadena distinta y la comparación de textos la da por mala, pero devuelve las mismas tres personas y es correcta. La segunda, AGE mayor que 30, también devuelve esas tres personas en esta tabla, y la ejecución la da por buena aunque esté mal. Una segunda tabla con alguien de 32 años las distingue, y para eso sirve una batería de pruebas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/05/es/execmatch-dark.png" width="760" alt="Una consulta se puede corregir comparando el texto o ejecutándola. El ejemplo es una tabla con cuatro personas de 41, 29, 35 y 52 años, y la referencia es AGE mayor que 34. La primera consulta, AGE mayor o igual que 35, es una cadena distinta y la comparación de textos la da por mala, pero devuelve las mismas tres personas y es correcta. La segunda, AGE mayor que 30, también devuelve esas tres personas en esta tabla, y la ejecución la da por buena aunque esté mal. Una segunda tabla con alguien de 32 años las distingue, y para eso sirve una batería de pruebas" loading="lazy">

Dos resultados son iguales si contienen las mismas filas. El orden importa solo cuando la consulta correcta pide uno con `ORDER BY`; si no, comparamos las filas ordenadas. Una consulta que tarda más de cinco segundos se detiene y cuenta como incorrecta, igual que una que falla.

```python
def run_query(db_id, query, seconds=5.0):
    path = SPIDER_DIR / "database" / db_id / (db_id + ".sqlite")
    connection = sqlite3.connect(path)
    # a few databases hold text that isn't valid UTF-8
    connection.text_factory = lambda raw: raw.decode(errors="replace")
    deadline = time.time() + seconds
    # SQLite calls the handler every 10,000 steps; returning True stops the query
    connection.set_progress_handler(lambda: time.time() > deadline, 10_000)
    try:
        return connection.execute(query).fetchall()
    finally:
        connection.close()


def same_result(db_id, predicted, gold):
    expected = run_query(db_id, gold)
    try:
        got = run_query(db_id, predicted)
    except Exception as error:
        return False, str(error)  # SQLite's message
    if "order by" in gold.lower():
        return got == expected, "ran"
    return sorted(map(repr, got)) == sorted(map(repr, expected)), "ran"


print(same_result("concert_singer", "SELECT count(*) FROM singer WHERE Age < 30",
                  "SELECT count(*) FROM singer WHERE age < 30"))
print(same_result("concert_singer", "SELECT count(*) FROM singer WHERE Age <= 30",
                  "SELECT count(*) FROM singer WHERE age < 30"))
print(same_result("concert_singer", "SELECT count(*) FROM singers",
                  "SELECT count(*) FROM singer WHERE age < 30"))
```

<pre class="tfs-printed" markdown="0"><code>(True, &#x27;ran&#x27;)
(True, &#x27;ran&#x27;)
(False, &#x27;no such table: singers&#x27;)</code></pre>

Evaluamos ahora el conjunto de validación entero, 1034 preguntas sobre 20 bases de datos que el modelo no ha visto nunca. Nuestro propio `generate` escribe las consultas por lotes, con la caché KV:

```python
evaluated = dev_set if not SMOKE else dev_set[:24]
predictions = []
started = time.time()
for i in range(0, len(evaluated), 64):
    chunk = evaluated[i:i + 64]
    batch = sql_tokenizer([e["input"] for e in chunk], max_length=512, truncation=True,
                          padding=True, return_tensors="pt").to(device)
    written = generate(model, batch.input_ids, batch.attention_mask, max_new_tokens=192)
    predictions += sql_tokenizer.batch_decode(written, skip_special_tokens=True)
print(f"{len(predictions):,} queries written in {time.time() - started:.0f} s")

def normalized(query):
    query = " ".join(query.lower().replace('"', "'").split())
    return re.sub(r"\s*([,()<>=!])\s*", r"\1", query)  # spaces around , ( ) and < > = !


results = []
for e, predicted in zip(evaluated, predictions):
    correct, status = same_result(e["db_id"], predicted, model_target(e))
    results.append({"db_id": e["db_id"], "question": e["question"], "gold": model_target(e),
                    "predicted": predicted, "correct": correct, "status": status,
                    "as written": predicted == model_target(e),
                    "exact": normalized(predicted) == normalized(model_target(e)),
                    "no rows": len(run_query(e["db_id"], model_target(e))) == 0})
results = pd.DataFrame(results)
print(f"execution accuracy:                     {results['correct'].mean():.1%}")
print(f"the same string as the reference:       {results['as written'].mean():.1%}")
print(f"the same up to spaces, quotes and case: {results['exact'].mean():.1%}")
print("queries that failed to run:", (results["status"] != "ran").sum())
lucky = results["correct"] & results["no rows"] & ~results["exact"]
print("right only in that both return no rows:", lucky.sum())
```

<pre class="tfs-printed" markdown="0"><code>1,034 queries written in 87 s
execution accuracy:                     42.6%
the same string as the reference:       11.2%
the same up to spaces, quotes and case: 32.0%
queries that failed to run: 406
right only in that both return no rows: 7</code></pre>

Algo más de dos consultas de cada cinco devuelven las filas correctas, y eso con un modelo de 220 millones de parámetros, 20 minutos de ajuste fino y veinte bases de datos desconocidas.

Las tres maneras de contar cuentan tres historias distintas. Si se comparan las consultas carácter por carácter, solo coincide con la referencia alrededor de una de cada nueve, y casi toda la diferencia es de formato. El tokenizador de T5 elimina el espacio que hay delante de las comas, y quienes anotaron Spider mezclaban las comillas y las mayúsculas.

Una vez igualado todo eso, coincide cerca de un tercio. La ejecución acepta más o menos otra décima parte del total, consultas que están escritas de otra manera y significan lo mismo.

Unas pocas aciertan solo por suerte, porque ni la consulta del modelo ni la de referencia devuelven filas en esta base de datos. Es el falso acierto de la figura anterior. Y casi dos de cada cinco consultas ni siquiera se ejecutan.

¿Dónde falla? Los scripts de Spider clasifican las consultas en cuatro niveles de dificultad según cuántas piezas tienen. Hay una manera más tosca y más transparente, que es mirar qué contiene la consulta correcta: un join, un `SELECT` anidado, un `GROUP BY`, un `ORDER BY` o nada de esto.

```python
def query_parts(query):
    q = " " + query.lower() + " "
    return {"join": " join " in q, "nested select": q.count("select ") > 1,
            "group by": " group by " in q, "order by": " order by " in q}


rows = []
for name in ["join", "nested select", "group by", "order by", "none of these"]:
    if name == "none of these":
        chosen = [not any(query_parts(g).values()) for g in results["gold"]]
    else:
        chosen = [query_parts(g)[name] for g in results["gold"]]
    part = results[chosen]
    rows.append({"correct query has": name, "questions": len(part),
                 "execution accuracy": part["correct"].mean()})
parts = pd.DataFrame(rows)
table(parts)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">correct query has</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">questions</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">execution accuracy</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">join</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">408</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.19</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">nested select</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">159</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.28</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">group by</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">277</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.39</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">order by</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">237</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">none of these</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">333</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.63</td></tr></tbody></table></div>

```python
fig, ax = plt.subplots(figsize=(6.4, 2.6))
ax.barh(parts["correct query has"], parts["execution accuracy"], color=COLORS["enc"])
for k in range(len(parts)):
    accuracy, count = parts["execution accuracy"][k], parts["questions"][k]
    ax.text(accuracy + 0.01, k, f"{accuracy:.0%} of {count}", va="center",
            color=COLORS["muted"])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("execution accuracy")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/05/es/output-06.png" alt="Los joins son lo más difícil para el modelo. Exactitud por ejecución según lo que contiene la consulta correcta: con join, 19% de 408; con un select anidado, 28% de 159; con group by, 39% de 277; con order by, 40% de 237; sin nada de esto, 63% de 333" loading="lazy">

Es justo la dificultad que Spider se propuso mostrar. Las consultas que no llevan ninguna de esas piezas, una sola tabla con un filtro o un recuento, salen bien casi dos veces de cada tres.

Cada cláusula añadida reduce los aciertos, y los joins son lo que más los reduce. Cuando hay un join, el modelo acierta menos de una consulta de cada cinco. Para unir dos tablas tiene que saber qué columna de una apunta a qué columna de la otra. Nuestra entrada no lo dice, así que lo adivina por los nombres.

Vale la pena mirar de cerca tres clases de respuestas: las que son correctas aunque no coincidan con la referencia, las que no se ejecutan y las que se ejecutan y devuelven otra cosa.

```python
right_but_different = results[results["correct"] & ~results["exact"]]  # really different
failed = results[results["status"] != "ran"]
wrong = results[(results["status"] == "ran") & ~results["correct"]]
for title, frame in [("right, but not the reference string", right_but_different),
                     ("does not run", failed), ("runs, wrong result", wrong)]:
    print(f"== {title}: {len(frame)}")
    for row in frame.head(3).itertuples():
        print("  question: ", row.question)
        print("  reference:", row.gold)
        note = "" if row.status == "ran" else f"({row.status})"
        print("  model:    ", row.predicted, note)
        print()
```

<pre class="tfs-printed" markdown="0"><code>== right, but not the reference string: 117
  question:  Show the stadium name and capacity with most number of concerts in year 2014 or after.
  reference: SELECT T2.name , T2.capacity FROM concert AS T1 JOIN stadium AS T2 ON T1.stadium_id = T2.stadium_id WHERE T1.year &gt;= 2014 GROUP BY T2.stadium_id ORDER BY count(*) DESC LIMIT 1
  model:     SELECT T1.name, max(T1.capacity) FROM stadium AS T1 JOIN concert AS T2 ON T1.stadium_id = T2.stadium_id WHERE T2.year &gt;= 2014 GROUP BY T2.stadium_id ORDER BY count(*) DESC LIMIT 1 

  question:  What is the name and capacity of the stadium with the most concerts after 2013 ?
  reference: select t2.name , t2.capacity from concert as t1 join stadium as t2 on t1.stadium_id = t2.stadium_id where t1.year &gt; 2013 group by t2.stadium_id order by count(*) desc limit 1
  model:     SELECT T1.name, T1.capacity FROM stadium AS T1 JOIN concert AS T2 ON T1.stadium_id = T2.stadium_id WHERE T2.year &gt; 2013 GROUP BY T1.name ORDER BY count(*) DESC LIMIT 1 

  question:  Show names for all stadiums except for stadiums having a concert in year 2014.
  reference: SELECT name FROM stadium EXCEPT SELECT T2.name FROM concert AS T1 JOIN stadium AS T2 ON T1.stadium_id = T2.stadium_id WHERE T1.year = 2014
  model:     SELECT name FROM stadium EXCEPT SELECT T1.name FROM stadium AS T1 JOIN concert AS T2 ON T1.stadium_id = T2.stadium_id WHERE T2.year = 2014 

== does not run: 406
  question:  Show the name and the release year of the song by the youngest singer.
  reference: SELECT song_name , song_release_year FROM singer ORDER BY age LIMIT 1
  model:     SELECT T1.name, T1.song_release_year FROM singer AS T1 JOIN concert AS T2 ON T1.singer_id = T2.singer_id ORDER BY T2.age LIMIT 1 (no such column: T2.singer_id)

  question:  What are the names and release years for all the songs of the youngest singer?
  reference: SELECT song_name , song_release_year FROM singer ORDER BY age LIMIT 1
  model:     SELECT T1.name, T1.song_release_year FROM singer AS T1 JOIN concert AS T2 ON T1.singer_id = T2.singer_id ORDER BY T2.age LIMIT 1 (no such column: T2.singer_id)

  question:  Show location and name for all stadiums with a capacity between 5000 and 10000.
  reference: SELECT LOCATION , name FROM stadium WHERE capacity BETWEEN 5000 AND 10000
  model:     SELECT T1.location, T1.name FROM stadium AS T1 JOIN concert AS T2 ON T1.stadium_id = T2.stadium_id WHERE T2.capacity BETWEEN 5000 AND 10000 (no such column: T2.capacity)

== runs, wrong result: 187
  question:  Show name, country, age for all singers ordered by age from the oldest to the youngest.
  reference: SELECT name , country , age FROM singer ORDER BY age DESC
  model:     SELECT name, country FROM singer ORDER BY age 

  question:  How many singers are from each country?
  reference: SELECT country , count(*) FROM singer GROUP BY country
  model:     SELECT count(*), Country FROM singer GROUP BY Country 

  question:  What is the maximum capacity and the average of all stadiums ?
  reference: select max(capacity), average from stadium
  model:     SELECT max(capacity), avg(capacity) FROM stadium </code></pre>

El primer grupo explica por qué existe la exactitud por ejecución. El modelo agrupa por el nombre en vez de por el identificador, une las tablas en el orden contrario o escribe una función de agregación donde la referencia no la necesita, y las filas salen iguales. Algunas de estas consultas son correctas solo en esta base de datos, y una batería de pruebas detectaría unas cuantas.

El segundo grupo es el fallo principal del modelo, y es ajeno al SQL en sí. Las consultas están bien formadas, pero piden una columna o una tabla que no existe, a menudo a través de un join que la pregunta no necesitaba.

En el tercer grupo se ven los límites de nuestra propia comprobación. A «How many singers are from each country?» el modelo contesta con `SELECT count(*), Country`, y está bien. Son los mismos números con las columnas en otro orden, pero nuestra comparación es estricta con el orden de las columnas y lo cuenta como error.

El último ejemplo depende de cómo se anotó. La referencia entiende que «the average» es una columna llamada `Average`, el modelo escribe `avg(capacity)`, y una persona podría leer la pregunta de las dos maneras. Ninguna métrica para el paso de texto a SQL está libre de casos así, y lo importante es saber en qué dirección se equivoca cada una.

Estas son las consultas que no se ejecutan, clasificadas por lo que dijo SQLite de ellas:

```python
def error_kind(message):
    for kind in ["no such column", "syntax error", "no such table", "ambiguous column",
                 "interrupted"]:
        if kind in message:
            return kind
    return "other"


kinds = Counter(error_kind(message) for message in failed["status"])
table(pd.DataFrame(kinds.most_common(), columns=["SQLite says", "queries"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">SQLite says</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">queries</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no such column</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">343</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no such table</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">syntax error</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ambiguous column</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">other</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td></tr></tbody></table></div>

Cinco de cada seis fallos son del mismo tipo, una consulta que nombra una columna que la tabla no tiene. Los errores de sintaxis son raros. En 20 minutos el modelo ha aprendido a escribir un SQL gramatical, pero todavía no lee el esquema de forma fiable.

En los artículos sobre el paso de texto a SQL, acertar con las tablas y las columnas se llama *enlazar con el esquema* (schema linking), y por eso los mejores sistemas con T5 en Spider le daban al modelo, además de los nombres, algo del contenido de cada base de datos. Este es uno de los fallos, dibujado junto al esquema de verdad:

```python
invented = failed[failed["status"].str.startswith("no such column")]
if len(invented) > 0:
    case = invented.iloc[0]
    db = schemas[case["db_id"]]
    print("question:", case["question"])
    print("model:   ", case["predicted"])
    print("SQLite:  ", case["status"])
    rows, labels = [], []
    for i, name in enumerate(db["table_names_original"]):
        rows.append([c for t, c in db["column_names_original"][1:] if t == i])
        labels.append(name)
    rows.append([case["status"].split(": ", 1)[1]])
    labels.append("the model wrote")
    token_chips(rows, labels=labels, mark_spaces=False,
                strong=lambda row, col, token: row == len(rows) - 1)
    plt.show()
```

<pre class="tfs-printed" markdown="0"><code>question: Show the name and the release year of the song by the youngest singer.
model:    SELECT T1.name, T1.song_release_year FROM singer AS T1 JOIN concert AS T2 ON T1.singer_id = T2.singer_id ORDER BY T2.age LIMIT 1
SQLite:   no such column: T2.singer_id</code></pre>

<img class="tfs-output" src="/assets/posts/arch/05/es/output-07.png" alt="El modelo pidió una columna que no está en la tabla. Las tablas de la base de datos con sus columnas: stadium, singer, concert y singer_in_concert. Debajo, en color fuerte, lo que escribió el modelo, T2.singer_id. En concert no hay ninguna columna con ese nombre; sí la hay en singer y en singer_in_concert" loading="lazy">

El modelo sabe que los cantantes tienen un identificador y que en los conciertos hay cantantes, así que une `singer` con `concert` por `singer_id`. Pero en `concert` esa columna no existe. Los cantantes y los conciertos se relacionan en una tercera tabla, `singer_in_concert`, y nada en nuestra entrada lo dice.

Lo habrían dicho las claves foráneas que dejamos fuera. Y la pregunta ni siquiera necesitaba un join, porque la canción del cantante más joven está en la propia tabla `singer`.

## 10. Que elija SQLite
{: id="10-letting-sqlite-choose"}

Una consulta que no se ejecuta es el error más barato de detectar. SQLite lo avisa en un milisegundo y sin conocer la respuesta correcta. PICARD lo aprovechaba dentro del decodificador, donde rechazaba cualquier token que hiciera inválida la sintaxis de la consulta.

Antes, Wang et al. habían ejecutado consultas a medio escribir durante la búsqueda en haz y descartado los haces que fallaban, y lo llamaron *decodificación guiada por la ejecución* (execution-guided decoding)<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Referencia 10: Wang, C., Tatwawadi, K., Brockschmidt, M., Huang, P.-S., Mao, Y., Polozov, O., &amp; Singh, R. (2018). Robust text-to-SQL generation with execution-guided decoding. arXiv:1807.03100.">10</a>]</sup>.

Nosotros haremos la versión más sencilla de la idea. Para cada pregunta generamos por muestreo cuatro consultas más con temperatura 0,7, ponemos delante la de la decodificación voraz y nos quedamos con la primera que SQLite ejecute sin errores. En la elección se mira solo la base de datos, nunca la respuesta de referencia, así que la prueba es justa.

La última línea, *at least one of 5 is right* («al menos una de las cinco es correcta»), no cuenta como método, porque hace trampa y mira la referencia. Sirve para saber cuánto conseguiría un juez perfecto con esas mismas cinco candidatas.

```python
SAMPLES = 4
generator = torch.Generator(device=device).manual_seed(SEED)
candidates = [[query] for query in predictions]  # the greedy query comes first
started = time.time()
for i in range(0, len(evaluated), 64):
    chunk = evaluated[i:i + 64]
    batch = sql_tokenizer([e["input"] for e in chunk], max_length=512, truncation=True,
                          padding=True, return_tensors="pt").to(device)
    for _ in range(SAMPLES):
        written = generate(model, batch.input_ids, batch.attention_mask, max_new_tokens=192,
                           temperature=0.7, generator=generator)
        queries = sql_tokenizer.batch_decode(written, skip_special_tokens=True)
        for j, query in enumerate(queries):
            candidates[i + j].append(query)
print(f"{SAMPLES} more queries per question in {time.time() - started:.0f} s")


def first_that_runs(db_id, queries):
    for query in queries:
        try:
            run_query(db_id, query)
            return query
        except Exception:
            continue
    return queries[0]  # none runs: keep the greedy one


chosen, any_right = [], []
for e, queries in zip(evaluated, candidates):
    chosen.append(first_that_runs(e["db_id"], queries))
    any_right.append(any(same_result(e["db_id"], q, model_target(e))[0] for q in queries))
results["chosen"] = chosen
results["chosen correct"] = [same_result(e["db_id"], q, model_target(e))[0]
                             for e, q in zip(evaluated, chosen)]
results["any of 5 correct"] = any_right
still_failing = 0
for e, q in zip(evaluated, chosen):
    try:
        run_query(e["db_id"], q)
    except Exception:
        still_failing += 1
print(f"greedy:                      {results['correct'].mean():.1%}")
print(f"first of 5 that runs:        {results['chosen correct'].mean():.1%}")
print(f"at least one of 5 is right:  {results['any of 5 correct'].mean():.1%}")
print("queries that still fail to run:", still_failing)
```

<pre class="tfs-printed" markdown="0"><code>4 more queries per question in 348 s
greedy:                      42.6%
first of 5 that runs:        48.8%
at least one of 5 is right:  52.8%
queries that still fail to run: 260</code></pre>

```python
labels = ["greedy", "first of 5\nthat runs", "any of 5\nis right"]
values = [results["correct"].mean(), results["chosen correct"].mean(),
          results["any of 5 correct"].mean()]
fig, ax = plt.subplots(figsize=(6.4, 2.4))
ax.barh(labels, values, color=[COLORS["enc"], COLORS["enc"], COLORS["line"]])
for k, value in enumerate(values):
    ax.text(value + 0.01, k, f"{value:.1%}", va="center", color=COLORS["muted"])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("execution accuracy on 1,034 development questions")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/05/es/output-08.png" alt="SQLite sube la exactitud del 42,6% al 48,8% con solo descartar lo que no se ejecuta. Exactitud por ejecución en 1034 preguntas de validación: decodificación voraz, 42,6%; la primera de cinco que se ejecuta, 48,8%; alguna de las cinco es correcta, 52,8%" loading="lazy">

Con dejar que SQLite rechace las consultas que fallan, la exactitud por ejecución sube unos seis puntos, sin volver a entrenar nada. La única información nueva es la que da la base de datos, que dice si la consulta se ejecuta.

Más de un tercio de las preguntas que se habían quedado sin una consulta ejecutable encuentra una entre las cuatro muestras. La última barra muestra el margen que queda para un juez mejor. Una elección perfecta entre las mismas cinco candidatas añadiría solo unos cuatro puntos más.

En casi la mitad de las preguntas ninguna de las cinco es correcta. Eso no se arregla eligiendo mejor. Harían falta un modelo más grande, un entrenamiento más largo o una entrada que incluyera las claves del esquema y algunos de sus valores.

## 11. Por qué ganaron los modelos de solo decodificador
{: id="11-why-decoder-only-models-won-anyway"}

En la comparación de los propios autores de T5 quedó primero el codificador-decodificador: «En todas las tareas, los mejores resultados fueron los de la arquitectura codificador-decodificador con el objetivo de quitar ruido». Tres años después los modelos más grandes eran todos decodificadores. Las razones merecen conocerse, porque ninguna es que el codificador-decodificador sea peor.

La primera es qué se medía. El artículo de T5 medía el aprendizaje por transferencia, es decir, preentrenar y luego hacer un ajuste fino para cada tarea. Los modelos que cambiaron el campo se usaron de otra manera, con un prompt y sin ajuste alguno.

BigScience comparó los dos usos antes de elegir la arquitectura de BLOOM. Entrenó modelos de 5 mil millones de parámetros con 170 mil millones de tokens y encontró que «el mejor objetivo y la mejor arquitectura son los opuestos en estas dos situaciones». Entre los modelos recién preentrenados ganaba un decodificador causal entrenado como simple modelo de lenguaje; en cuanto se añadía un ajuste fino multitarea, ganaba un codificador-decodificador entrenado para completar texto enmascarado<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Referencia 11: Wang, T., Roberts, A., Hesslow, D., Le Scao, T., et al. (2022). What language model architecture and pretraining objective work best for zero-shot generalization? ICML 2022.">11</a>]</sup>.

El informe de BLOOM<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Referencia 12: BigScience Workshop (2022). BLOOM: a 176B-parameter open-access multilingual language model. arXiv:2211.05100.">12</a>]</sup> dejó escrito el veredicto del mercado: «todos los modelos de lenguaje punteros de más de 100 mil millones de parámetros son causales y de solo decodificador».

La segunda es la memoria. Cada token atraviesa una sola pila, así que un codificador-decodificador requiere más o menos el mismo cálculo que un modelo de solo decodificador con la mitad de parámetros. Pero tiene «el doble de parámetros que el modelo de solo decodificador y, por tanto, ocupa el doble de memoria», y eso importa cuando el límite es lo que cabe en las GPU.

La tercera es cuánto enseña el objetivo con cada token. Quitar ruido enseña solo con el 15% de los tokens, los que se ocultan; predecir el token siguiente, con casi todos. Yi Tay, el primer autor de [UL2](https://arxiv.org/abs/2205.05131), dice que el primer objetivo tiene menos «exposición a la pérdida»<sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Referencia 13: Tay, Y. (2024). What happened to BERT &amp; T5? On Transformer encoders, PrefixLM and denoising objectives.">13</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/05/es/cost-light.png" width="760" alt="El mismo trabajo por token y el doble de pesos en la memoria. El modelo de solo decodificador es una pila con P parámetros, y por ella pasan todos los tokens, los de la entrada y los de la salida. El codificador-decodificador tiene dos pilas de P parámetros cada una; los tokens de entrada pasan por el codificador y los de salida, por el decodificador. En los dos casos cada token pasa por P parámetros, de modo que el cálculo es más o menos el mismo, pero el codificador-decodificador tiene que guardar en la memoria el doble de parámetros" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/05/es/cost-dark.png" width="760" alt="El mismo trabajo por token y el doble de pesos en la memoria. El modelo de solo decodificador es una pila con P parámetros, y por ella pasan todos los tokens, los de la entrada y los de la salida. El codificador-decodificador tiene dos pilas de P parámetros cada una; los tokens de entrada pasan por el codificador y los de salida, por el decodificador. En los dos casos cada token pasa por P parámetros, de modo que el cálculo es más o menos el mismo, pero el codificador-decodificador tiene que guardar en la memoria el doble de parámetros" loading="lazy">

Hay además un argumento de ingeniería, que es nuestro y no sale de ningún artículo. Una sola pila es más sencilla. Una conversación es una secuencia que crece, y cada respuesta pasa a formar parte de la entrada siguiente.

Un decodificador la lee con una sola caché KV. Un codificador-decodificador tiene que decidir qué cuenta como entrada y volver a codificarla a medida que la conversación crece. Luego los kernels, los servidores y las herramientas de ajuste fino se construyeron para el diseño que había ganado, y eso lo abarató todavía más.

El veredicto no es definitivo. En 2025 Google convirtió unos decodificadores Gemma 2 ya preentrenados en codificadores-decodificadores e informó de que, «con un presupuesto de inferencia parecido, los LLM de codificador-decodificador alcanzan un rendimiento comparable (a menudo mejor) tras el preentrenamiento y bastante mejor tras el ajuste fino que sus equivalentes de solo decodificador»<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Referencia 14: Zhang, B., Moiseev, F., Ainslie, J., et al. (2025). Encoder-decoder Gemma: improving the quality-efficiency trade-off via adaptation. arXiv:2504.06225.">14</a>]</sup>.

Google añade en su anuncio que un modelo con un codificador de 9B y un decodificador de 2B responde casi con la latencia del modelo de 2B<sup class="cite">[<a href="#ref-15" id="cite-15" data-ref="15" aria-label="Referencia 15: Google (2025). T5Gemma: a new collection of encoder-decoder Gemma models. Google Developers Blog.">15</a>]</sup>. En diciembre de 2025 llegó [T5Gemma 2](https://arxiv.org/abs/2512.14856), multimodal y en tamaños que van de 270M-270M a 4B-4B.

## 12. Dónde conviene hoy un codificador-decodificador
{: id="12-where-the-encoderdecoder-is-the-right-tool-today"}

Conviene cuando la salida es corta y la entrada es larga o de otra naturaleza. En el reconocimiento de voz, por ejemplo, Whisper es un codificador-decodificador, elegido porque «se ha comprobado de sobra que esta arquitectura escala de forma fiable»<sup class="cite">[<a href="#ref-16" id="cite-16" data-ref="16" aria-label="Referencia 16: Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., &amp; Sutskever, I. (2022). Robust speech recognition via large-scale weak supervision. arXiv:2212.04356.">16</a>]</sup>.

En traducción están [NLLB-200](https://arxiv.org/abs/2207.04672), de Meta, y los modelos MarianMT de Helsinki-NLP. En la generación de imágenes, el codificador de un T5-XXL, con los pesos congelados, convierte el prompt en vectores para Imagen, Stable Diffusion 3 y [FLUX.1](https://github.com/black-forest-labs/flux).

Los autores de Imagen encontraron que «aumentar el tamaño del codificador de texto influye bastante más que aumentar el de la U-Net»<sup class="cite">[<a href="#ref-17" id="cite-17" data-ref="17" aria-label="Referencia 17: Saharia, C., Chan, W., Saxena, S., et al. (2022). Photorealistic text-to-image diffusion models with deep language understanding. NeurIPS 2022.">17</a>]</sup>, y los de Stable Diffusion 3, que prescindir de T5 cuesta poco, salvo cuando el prompt pide que en la imagen haya texto escrito<sup class="cite">[<a href="#ref-18" id="cite-18" data-ref="18" aria-label="Referencia 18: Esser, P., Kulal, S., Blattmann, A., et al. (2024). Scaling rectified flow transformers for high-resolution image synthesis. ICML 2024.">18</a>]</sup>.

Y están las tareas con una salida estructurada, como la nuestra, en las que una pregunta se convierte en SQL, un documento en campos o un ticket de soporte en una categoría con su explicación. Para algo así, un codificador-decodificador pequeño, ajustado con unos miles de ejemplos, es barato de ejecutar y, según nuestra experiencia, difícil de superar con ese tamaño.

No sirve, en cambio, para la conversación abierta ni para aprender de ejemplos puestos en el prompt. Los modelos con los que la gente conversa son decodificadores, y la lección 6 trata de lo que ha cambiado dentro de ellos desde GPT-2.

El pasaporte de T5:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/05/es/passport-light.png" width="760" alt="Pasaporte de T5. Publicado en octubre de 2019 por Google. Tipo: codificador-decodificador. Preentrenamiento: borrado de tramos en C4 y, en la versión 1.0, además una mezcla de tareas supervisadas. Atención: en ambas direcciones en el codificador; autoatención causal y atención cruzada en el decodificador. Posiciones: sin embeddings de posición, un sesgo aprendido por cabeza para 32 cubetas de distancia en escala logarítmica. Normalización: delante de cada parte y solo de escala, sin media ni sesgo. Activación: ReLU en la versión 1.0, GELU con compuerta desde la 1.1. Vocabulario: SentencePiece, 32 128 filas, sin los caracteres «menor que» ni las llaves. Tamaños: 60, 220 y 770 millones, 3 mil y 11 mil millones de parámetros. Sirve para: tareas de entrada y salida, como la traducción, la extracción de datos y el SQL, y como codificador de texto. No sirve para: la conversación abierta, la generación libre y larga, el aprendizaje con ejemplos en el prompt" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/05/es/passport-dark.png" width="760" alt="Pasaporte de T5. Publicado en octubre de 2019 por Google. Tipo: codificador-decodificador. Preentrenamiento: borrado de tramos en C4 y, en la versión 1.0, además una mezcla de tareas supervisadas. Atención: en ambas direcciones en el codificador; autoatención causal y atención cruzada en el decodificador. Posiciones: sin embeddings de posición, un sesgo aprendido por cabeza para 32 cubetas de distancia en escala logarítmica. Normalización: delante de cada parte y solo de escala, sin media ni sesgo. Activación: ReLU en la versión 1.0, GELU con compuerta desde la 1.1. Vocabulario: SentencePiece, 32 128 filas, sin los caracteres «menor que» ni las llaves. Tamaños: 60, 220 y 770 millones, 3 mil y 11 mil millones de parámetros. Sirve para: tareas de entrada y salida, como la traducción, la extracción de datos y el SQL, y como codificador de texto. No sirve para: la conversación abierta, la generación libre y larga, el aprendizaje con ejemplos en el prompt" loading="lazy">

## Fuentes
{: id="references"}

1. {:#ref-1} Green, B. F., Wolf, A. K., Chomsky, C., & Laughery, K. (1961). [Baseball: an automatic question-answerer](https://doi.org/10.1145/1460690.1460714). *Western Joint IRE-AIEE-ACM Computer Conference*, 219–224. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Lei, F., Chen, J., Ye, Y., et al. (2025). [Spider 2.0: evaluating language models on real-world enterprise text-to-SQL workflows](https://arxiv.org/abs/2411.07763). *ICLR 2025*. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S., Matena, M., Zhou, Y., Li, W., & Liu, P. J. (2020). [Exploring the limits of transfer learning with a unified text-to-text transformer](https://arxiv.org/abs/1910.10683). *Journal of Machine Learning Research*, 21(140), 1–67. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Zhang, B., & Sennrich, R. (2019). [Root mean square layer normalization](https://arxiv.org/abs/1910.07467). *NeurIPS 2019*. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Lewis, M., Liu, Y., Goyal, N., Ghazvininejad, M., Mohamed, A., Levy, O., Stoyanov, V., & Zettlemoyer, L. (2020). [BART: denoising sequence-to-sequence pre-training for natural language generation, translation, and comprehension](https://aclanthology.org/2020.acl-main.703/). *ACL 2020*. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Yu, T., Zhang, R., Yang, K., et al. (2018). [Spider: a large-scale human-labeled dataset for complex and cross-domain semantic parsing and text-to-SQL task](https://aclanthology.org/D18-1425/). *EMNLP 2018*. Data: [yale-lily.github.io/spider](https://yale-lily.github.io/spider), CC BY-SA 4.0. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Scholak, T., Schucher, N., & Bahdanau, D. (2021). [PICARD: parsing incrementally for constrained auto-regressive decoding from language models](https://arxiv.org/abs/2109.05093). *EMNLP 2021*. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Hugging Face forum (2021). [T5 fp16 issue is fixed](https://discuss.huggingface.co/t/t5-fp16-issue-is-fixed/3139). <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Zhong, R., Yu, T., & Klein, D. (2020). [Semantic evaluation for text-to-SQL with distilled test suites](https://arxiv.org/abs/2010.02840). *EMNLP 2020*. <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Wang, C., Tatwawadi, K., Brockschmidt, M., Huang, P.-S., Mao, Y., Polozov, O., & Singh, R. (2018). [Robust text-to-SQL generation with execution-guided decoding](https://arxiv.org/abs/1807.03100). arXiv:1807.03100. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Wang, T., Roberts, A., Hesslow, D., Le Scao, T., et al. (2022). [What language model architecture and pretraining objective work best for zero-shot generalization?](https://arxiv.org/abs/2204.05832) *ICML 2022*. <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} BigScience Workshop (2022). [BLOOM: a 176B-parameter open-access multilingual language model](https://arxiv.org/abs/2211.05100). arXiv:2211.05100. <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Tay, Y. (2024). [What happened to BERT & T5? On Transformer encoders, PrefixLM and denoising objectives](https://www.yitay.net/blog/model-architecture-blogpost-encoders-prefixlm-denoising). <a class="ref-back" href="#cite-13" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Zhang, B., Moiseev, F., Ainslie, J., et al. (2025). [Encoder-decoder Gemma: improving the quality-efficiency trade-off via adaptation](https://arxiv.org/abs/2504.06225). arXiv:2504.06225. <a class="ref-back" href="#cite-14" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Google (2025). [T5Gemma: a new collection of encoder-decoder Gemma models](https://developers.googleblog.com/en/t5gemma/). Google Developers Blog. <a class="ref-back" href="#cite-15" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2022). [Robust speech recognition via large-scale weak supervision](https://arxiv.org/abs/2212.04356). arXiv:2212.04356. <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Saharia, C., Chan, W., Saxena, S., et al. (2022). [Photorealistic text-to-image diffusion models with deep language understanding](https://arxiv.org/abs/2205.11487). *NeurIPS 2022*. <a class="ref-back" href="#cite-17" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Esser, P., Kulal, S., Blattmann, A., et al. (2024). [Scaling rectified flow transformers for high-resolution image synthesis](https://arxiv.org/abs/2403.03206). *ICML 2024*. <a class="ref-back" href="#cite-18" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} Tay, Y., Dehghani, M., Tran, V. Q., et al. (2023). [UL2: unifying language learning paradigms](https://arxiv.org/abs/2205.05131). *ICLR 2023*.
20. {:#ref-20} Zhang, B., Suganthan, P., Liu, G., et al. (2025). [T5Gemma 2: seeing, reading, and understanding longer](https://arxiv.org/abs/2512.14856). arXiv:2512.14856.
21. {:#ref-21} NLLB Team (2022). [No language left behind: scaling human-centered machine translation](https://arxiv.org/abs/2207.04672). arXiv:2207.04672.
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformer-architectures-06-modern/">Lección 6. Un LLM moderno por dentro, con Qwen3 como ejemplo →</a></p>

{% endraw %}
