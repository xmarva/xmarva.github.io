---
layout: post
lang: es
permalink: /es/blog/2026/transformer-architectures-01-bert/
title: "BERT desde cero, y por qué necesita una máscara"
date: 2026-02-27 10:00:00
last_updated: 2026-11-02
description: "Escribimos BERT en PyTorch, le cargamos los pesos de Google, miramos en qué se fijan sus cabezas y le enseñamos a encontrar datos personales."
tags: [transformer-architectures, bert, nlp, transformer, pytorch, ner]
categories: machine-learning
thumbnail: /assets/posts/arch/01/es/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/01/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Arquitecturas Transformer, de BERT a la difusión</strong> · lección 1 de 15 · <a href="/teaching/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-01-bert">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a01_bert.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">código en GitHub</a></p>

En octubre de 2019 el buscador de Google empezó a leer las consultas de otra manera. La propia empresa puso este ejemplo: «2019 brazil traveler to usa need a visa», es decir, si un viajero de Brasil necesita visa para ir a Estados Unidos. El sistema anterior trataba la palabrita *to* («a») como ruido y «devolvía resultados sobre ciudadanos estadounidenses que viajan a Brasil», justo al revés.

El nuevo sistema entendió quién iba adónde. Según Google, el modelo ayudaría en «una de cada diez búsquedas en inglés en Estados Unidos» y era «el mayor salto adelante de los últimos cinco años»<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Nayak, P. (2019). Understanding searches better than ever before. Google, 25 October 2019.">1</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/01/es/hero-light.png" width="760" alt="La misma consulta, leída de dos maneras. Como un saco de palabras clave (brazil, traveler, usa, visa), lleva a páginas para estadounidenses que van a Brasil. Como una frase, en la que la palabra to une traveler con usa, habla de un brasileño que va a Estados Unidos" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/01/es/hero-dark.png" width="760" alt="La misma consulta, leída de dos maneras. Como un saco de palabras clave (brazil, traveler, usa, visa), lleva a páginas para estadounidenses que van a Brasil. Como una frase, en la que la palabra to une traveler con usa, habla de un brasileño que va a Estados Unidos" loading="lazy">

El modelo se llama **BERT**, y Google lo había publicado un año antes<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Devlin, J., Chang, M.-W., Lee, K., &amp; Toutanova, K. (2018). BERT: pre-training of deep bidirectional transformers for language understanding. NAACL 2019.">2</a>]</sup>. Por dentro es el codificador del Transformer que construimos en el primer curso. Se entrenó con libros y con la Wikipedia para adivinar palabras ocultas, y después bastaban unos pocos miles de ejemplos para enseñarle una tarea concreta.

Esa receta, un solo preentrenamiento y después un ajuste fino para cada tarea, fue la de casi todo el procesamiento del lenguaje natural durante los cuatro años siguientes. Los codificadores del tamaño de BERT todavía clasifican y etiquetan buena parte de los textos del mundo, y buscan en ellos, porque son pequeños, rápidos y muy buenos en ese trabajo.

En esta lección escribiremos nuestro propio BERT, le cargaremos los pesos de Google y comprobaremos que responde lo mismo que la implementación de referencia. Después le preguntaremos qué ha aprendido, miraremos a qué se dedican sus cabezas de atención y le enseñaremos un trabajo por el que las empresas pagan: encontrar datos personales en documentos financieros.

**Qué vamos a hacer**

1. Ver por qué un modelo de lenguaje no podía leer directamente en las dos direcciones y cómo lo resolvió una máscara.
2. Leer los planos de BERT-base en su configuración y averiguar en qué partes están sus 110 millones de parámetros.
3. Escribir BERT en PyTorch, cargarle los pesos de Google y comparar sus salidas con las de Hugging Face.
4. Ocultarle palabras, como en su entrenamiento, y hacerle preguntas sobre hechos, gramática, negación y género.
5. Examinar su atención: qué cabezas se fijan en la palabra anterior y por qué tantas se fijan en `[SEP]`.
6. Ajustarlo para que encuentre nombres, direcciones y números de cuenta en documentos largos, y compararlo con las expresiones regulares
   y con la misma red sin preentrenar.

**Qué hace falta**: una GPU. En Kaggle, *Settings → Accelerator → GPU*; en Colab, *Runtime → Change runtime type → T4 GPU*.

El notebook descarga dos versiones de BERT-base (uncased y cased, 440 MB cada una) y un conjunto de documentos financieros sintéticos, y después ajusta siete modelos, la mayoría con unos cientos de documentos. En una T4 tarda alrededor de una hora.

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
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import get_safetensors_metadata, hf_hub_download
from IPython.display import HTML, display
from safetensors.torch import load_file
from tfs.viz import heatmap
from transformers import AutoTokenizer, BertForMaskedLM

import warnings

# mixed precision skips a step when a gradient overflows; PyTorch reports it as a warning
warnings.filterwarnings("ignore", message="Detected call of `lr_scheduler.step")
SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda" or SMOKE, "This lesson fine-tunes BERT seven times: use a GPU."
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Leer en las dos direcciones
{: id="1-reading-in-both-directions"}

Antes de BERT, lo habitual para que una red supiera algo del idioma era darle una tabla de vectores de palabras, como la de word2vec. Cada palabra tenía en ella un vector, aprendido de las palabras que suelen rodearla. Un único vector por palabra, y ese es el problema.

*Bank* recibe el mismo vector en «the bank raised its rates», donde es un banco que sube las tasas de interés, y en «we sat on the river bank», donde es la orilla de un río. La red que usa la tabla tiene que descubrir la diferencia por su cuenta, con los pocos datos etiquetados de que disponga.

La solución estaba a la vista de todos: leer primero la frase entera y calcular el vector de *bank* a partir de las palabras vecinas. Eso es justo lo que hace un modelo de lenguaje.

Un modelo de lenguaje se entrena con texto sin etiquetar, que es gratis y no se acaba nunca. Como tiene que predecir la palabra siguiente, su estado oculto en cada posición resume todo lo leído hasta allí. En 2018 dos modelos mostraron cuánto vale ese resumen.

ELMo entrenaba dos modelos de lenguaje recurrentes, uno que leía de izquierda a derecha y otro de derecha a izquierda, y a la salida concatenaba sus estados<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Peters, M. E., Neumann, M., Iyyer, M., Gardner, M., Clark, C., Lee, K., &amp; Zettlemoyer, L. (2018). Deep contextualized word representations. NAACL 2018.">3</a>]</sup>. El primer GPT de OpenAI era un decodificador de Transformer que se entrenaba de izquierda a derecha y después se ajustaba entero para cada tarea<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Radford, A., Narasimhan, K., Salimans, T., &amp; Sutskever, I. (2018). Improving language understanding by generative pre-training. OpenAI.">4</a>]</sup>.

ELMo y GPT leían con un ojo cerrado. En «we sat on the river bank» la palabra que decide qué significa *bank* viene antes. En «the bank of the river was steep» («la orilla del río era empinada») viene después, y un modelo que avanza de izquierda a derecha la ve demasiado tarde.

En ELMo las dos direcciones nunca se encuentran dentro de la red. Cada mitad lee en su sentido, y solo se unen las salidas.

¿Por qué no entrenar un único modelo que lea en las dos direcciones a la vez? Porque haría trampa. Devlin y sus colegas lo explican en una frase:

<blockquote class="pull" markdown="1">
Con un contexto bidireccional, cada palabra podría «verse a sí misma» de forma indirecta, y al modelo, que tiene varias capas, le resultaría trivial predecir la palabra buscada.

<cite>Devlin et al., 2018</cite>
</blockquote>

Si el modelo tiene que predecir la palabra 5 y puede mirarla, aprende a copiar. De poco sirve prohibirle a la palabra 5 que se mire a sí misma en la primera capa, porque la 6 sí puede mirarla, y en la segunda capa la 5 recupera esa información a través de la 6.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/01/es/readers-light.png" width="760" alt="Tres maneras de aprender de un texto sin etiquetar. GPT predice cada palabra a partir de las anteriores. ELMo entrena por separado un modelo de izquierda a derecha y otro de derecha a izquierda y junta sus salidas. BERT esconde la palabra tras una máscara y la predice desde los dos lados a la vez, en todas las capas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/01/es/readers-dark.png" width="760" alt="Tres maneras de aprender de un texto sin etiquetar. GPT predice cada palabra a partir de las anteriores. ELMo entrena por separado un modelo de izquierda a derecha y otro de derecha a izquierda y junta sus salidas. BERT esconde la palabra tras una máscara y la predice desde los dos lados a la vez, en todas las capas" loading="lazy">

La solución de BERT viene de lejos. En 1953 Wilson Taylor propuso medir la legibilidad de un texto borrando una palabra de cada cinco y pidiendo a la gente que rellenara los huecos. Lo llamó **procedimiento cloze**<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Taylor, W. L. (1953). &quot;Cloze procedure&quot;: a new tool for measuring readability. Journalism Quarterly, 30(4), 415–433.">5</a>]</sup>.

BERT juega a lo mismo. Algunas palabras se sustituyen por un token especial, `[MASK]`, y el modelo se entrena para recuperarlas.

Una palabra oculta no puede verse a sí misma, y por eso cada capa puede atender a todas las demás, a la izquierda y a la derecha. El artículo llama a esto **modelo de lenguaje enmascarado** (masked language model, MLM), «inspirado en la tarea cloze (Taylor, 1953)».

El precio es la eficiencia. Un modelo de izquierda a derecha aprende de todas las palabras de cada frase; BERT, solo del 15% que se le oculta.

Google lo compensó con más cómputo. BERT-base se entrenó en 4 Cloud TPU, 16 chips en total, y «cada preentrenamiento tardó 4 días», con un corpus de 3300 millones de palabras sacadas de libros y de la Wikipedia en inglés. No vamos a repetirlo. Escribiremos la red y tomaremos prestados los cuatro días.

## 2. Los planos
{: id="2-the-blueprint"}

Los pesos de BERT-base están en el Hub de Hugging Face, a nombre de Google. La configuración del modelo ocupa unos cientos de bytes:

```python
BERT = "google-bert/bert-base-uncased"
with open(hf_hub_download(BERT, "config.json")) as f:
    config = json.load(f)

FIELDS = ["num_hidden_layers", "hidden_size", "num_attention_heads", "intermediate_size",
          "hidden_act", "max_position_embeddings", "type_vocab_size", "vocab_size",
          "layer_norm_eps"]
table(pd.DataFrame({"setting": FIELDS, "value": [str(config[name]) for name in FIELDS]}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">setting</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">value</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">num_hidden_layers</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">12</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">hidden_size</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">768</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">num_attention_heads</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">12</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">intermediate_size</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3072</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">hidden_act</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gelu</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">max_position_embeddings</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">512</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">type_vocab_size</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vocab_size</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">30522</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer_norm_eps</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1e-12</td></tr></tbody></table></div>

Son doce capas de 768 de ancho, cada una con 12 cabezas de atención, una capa feed-forward cuatro veces más ancha y GELU en lugar de ReLU.

Es el codificador del Transformer de 2017 con dos cambios que veremos en el código. Las posiciones, que eran sinusoides, ahora son vectores aprendidos, y hay un tercer embedding, el de **segmento**, que indica a cuál de las dos frases de la entrada pertenece cada token.

BERT no puede leer más de 512 posiciones de una vez, y con ese límite tropezaremos en la sección 7.

La cabecera del archivo de pesos enumera todos los tensores con sus dimensiones, y el Hub deja descargarla sola, sin los pesos. Sumemos los parámetros de cada parte del modelo:

```python
metadata = get_safetensors_metadata(BERT)
tensors = {}
for file_metadata in metadata.files_metadata.values():
    for name, info in file_metadata.tensors.items():
        tensors[name] = info.shape


def part_of(name):
    if name == "bert.embeddings.word_embeddings.weight":
        return "word embeddings"
    if name.startswith("bert.embeddings."):
        return "positions, segments, norm"
    if ".attention." in name:
        return "attention, 12 layers"
    if ".intermediate." in name or ".output." in name:
        return "feed-forward, 12 layers"
    if name.startswith("bert.pooler."):
        return "pooler"
    return "pre-training heads"


parts = {}
for name, shape in tensors.items():
    parts[part_of(name)] = parts.get(part_of(name), 0) + math.prod(shape)
total = sum(parts.values())
print(f"{len(tensors)} tensors, {total:,} parameters")

fig, ax = plt.subplots(figsize=(6.4, 2.9))
names = list(parts)[::-1]
ax.barh(names, [parts[n] / 1e6 for n in names], color=COLORS["enc"])
for k, n in enumerate(names):
    label = f"{parts[n] / 1e6:.1f}M"
    ax.text(parts[n] / 1e6 + 0.8, k, label, va="center", color=COLORS["muted"])
ax.set_title("Where BERT-base's parameters live")
ax.set_xlabel("millions of parameters")
ax.grid(axis="y", visible=False)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>206 tensors, 110,106,428 parameters</code></pre>

<img class="tfs-output" src="/assets/posts/arch/01/es/output-01.png" alt="Más de la mitad de los parámetros de BERT-base está en las capas feed-forward. Son 56,7 millones, frente a 28,4 de la atención, 23,4 de los embeddings de palabras, 0,6 del pooler, otros 0,6 de las cabezas del preentrenamiento y 0,4 de posiciones, segmentos y normalización" loading="lazy">

Una matriz destaca por su tamaño, la de los embeddings de palabras. Tiene una fila de 768 números para cada una de las 30 522 entradas del vocabulario y ocupa la quinta parte del modelo, tanto como tres de sus doce capas. Por eso el BERT multilingüe, que necesita vocabulario para 104 idiomas, es más grande que el inglés aunque tenga exactamente las mismas capas.

En la lista de tensores queda algo de arqueología. Cada LayerNorm guarda un `gamma` y un `beta` donde PyTorch pondría `weight` y `bias`, porque Google entrenó BERT en TensorFlow y los pesos, al convertirlos, conservaron los nombres viejos. Y la matriz de salida con la que se deberían predecir las palabras enmascaradas no aparece en la lista.

No hace falta. Para predecir una palabra, el modelo compara su estado oculto con la misma tabla de embeddings con la que lee, así que la entrada y la salida comparten una sola matriz.

## 3. WordPiece y lo que entra en el modelo
{: id="3-wordpiece-and-what-goes-in"}

BERT lee tokens de **WordPiece**, un método que construye el vocabulario fusionando trozos, como el BPE de la lección 1 del primer curso. La diferencia está en qué par fusiona cada uno. BPE elige el más frecuente, y WordPiece, el que más aumenta la verosimilitud del texto de entrenamiento. Los trozos que continúan una palabra llevan delante la marca `##`. Así le llegan a BERT dos frases:

```python
tokenizer = AutoTokenizer.from_pretrained(BERT)
pair = tokenizer("The bank raised its rates.", "We sat on the river bank, unbothered.")
tokens = tokenizer.convert_ids_to_tokens(pair["input_ids"])
token_chips([tokens], ids=[pair["input_ids"]], mark_spaces=False, max_width=620,
            strong=lambda row, col, token: token in ("[CLS]", "[SEP]"))
print("segments:", pair["token_type_ids"])
```

<pre class="tfs-printed" markdown="0"><code>segments: [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]</code></pre>

<img class="tfs-output" src="/assets/posts/arch/01/output-02.png" alt="Dos frases entran en BERT como una sola fila de tokens. Debajo de cada token está su número en el vocabulario. En oscuro van [CLS] y los dos [SEP], y la palabra unbothered aparece partida en un, ##bot y ##hered" loading="lazy">

`[CLS]` abre todas las entradas, y su estado oculto final está pensado para resumir la entrada completa cuando hay que clasificarla. `[SEP]` cierra cada frase.

Los números de segmento, 0 para la primera frase y 1 para la segunda, hacían falta para la otra tarea con la que se entrenó BERT, la **predicción de la frase siguiente** (next sentence prediction). En la mitad de los pares las dos frases eran consecutivas de verdad; en la otra mitad se habían juntado al azar, y BERT tenía que distinguir unos pares de otros.

Esa tarea resultó casi inútil, y RoBERTa, con la que empieza la lección siguiente, la abandonó. La palabra *unbothered* («despreocupados») no era lo bastante frecuente para tener un token propio y entra partida en trozos. Gracias a ese recurso casi ninguna palabra queda fuera del vocabulario.

Este es el BERT *uncased*, el que no distingue mayúsculas de minúsculas. Antes de partir el texto, su tokenizador lo pasa todo a minúsculas y le quita los acentos. Google publicó también uno *cased*, y la diferencia importa más de lo que parece:

```python
cased_tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-cased")
name = "Eufemia Gordillo-Pagès"
token_chips([tokenizer.tokenize(name), cased_tokenizer.tokenize(name)],
            labels=["uncased", "cased"], max_width=620)
```

<img class="tfs-output" src="/assets/posts/arch/01/output-03.png" alt="El mismo nombre en dos tokenizadores. Con uncased, Eufemia Gordillo-Pagès pierde las mayúsculas y el acento y termina en el token pages; con cased los conserva y termina en Pa, ##g y ##ès" loading="lazy">

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

Pasarlo todo a minúsculas ayuda a un modelo que lee consultas escritas con prisa y perjudica a uno que debe encontrar nombres. Desaparecen las mayúsculas y, sin su acento, el apellido *Pagès* se convierte en *pages*, que en inglés son «páginas».
</div>

En la sección 7 buscaremos nombres, y para eso usaremos el BERT cased.

Cada token se convierte en la suma de tres vectores aprendidos, el de la palabra, el de la posición y el del segmento:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/01/es/inputs-light.png" width="760" alt="Qué recibe BERT cuando se le dan dos frases. El vector de cada token es la suma del embedding de la palabra, del de su posición, entre 0 y 511, y del de su segmento, A o B; después viene LayerNorm" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/01/es/inputs-dark.png" width="760" alt="Qué recibe BERT cuando se le dan dos frases. El vector de cada token es la suma del embedding de la palabra, del de su posición, entre 0 y 511, y del de su segmento, A o B; después viene LayerNorm" loading="lazy">

## 4. BERT en PyTorch
{: id="4-bert-in-pytorch"}

Empezamos por los embeddings, que son tres tablas, una suma y una normalización. El dropout también es parte del modelo, aunque solo actúa durante el entrenamiento; en modo `eval()` no hace nada.

```python
class Embeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config["hidden_size"]
        self.words = nn.Embedding(config["vocab_size"], d)
        self.positions = nn.Embedding(config["max_position_embeddings"], d)
        self.segments = nn.Embedding(config["type_vocab_size"], d)
        self.norm = nn.LayerNorm(d, eps=config["layer_norm_eps"])
        self.dropout = nn.Dropout(config["hidden_dropout_prob"])

    def forward(self, ids, segments):
        positions = torch.arange(ids.shape[1], device=ids.device)
        x = self.words(ids) + self.positions(positions) + self.segments(segments)
        return self.dropout(self.norm(x))
```

La autoatención es la del primer curso, pero sin máscara causal, y en esa ausencia está la esencia de BERT. Cada token atiende a todos los demás. Queda una sola máscara, la del relleno, que oculta los tokens añadidos para que todas las frases de un lote midan lo mismo.

En esas posiciones `padding` vale `True` y las puntuaciones pasan a ser $$-\infty$$ antes del softmax, de modo que su peso es cero. La capa puede devolver también sus pesos de atención, que miraremos en la sección 6.

```python
class SelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config["hidden_size"]
        self.heads = config["num_attention_heads"]
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.dropout = nn.Dropout(config["attention_probs_dropout_prob"])

    def split(self, x):
        batch, length, d = x.shape
        return x.view(batch, length, self.heads, d // self.heads).transpose(1, 2)

    def forward(self, x, padding, keep_weights=False):
        q, k, v = self.split(self.q(x)), self.split(self.k(x)), self.split(self.v(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        scores = scores.masked_fill(padding[:, None, None, :], float("-inf"))
        weights = scores.softmax(dim=-1)
        y = self.dropout(weights) @ v
        y = y.transpose(1, 2).reshape(x.shape)
        return self.out(y), (weights if keep_weights else None)
```

Una capa de BERT normaliza *después* de sumar la conexión residual, como el Transformer de 2017; los modelos de las próximas lecciones lo hacen antes. La parte feed-forward usa GELU, $$\text{GELU}(x) = x\,\Phi(x)$$, donde $$\Phi$$ es la función de distribución de la normal estándar. Es una ReLU con la esquina suavizada, que deja pasar un poco de los valores negativos pequeños.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/01/es/layer-light.png" width="760" alt="Una capa de BERT, de arriba abajo. Autoatención, dropout, suma de la entrada y LayerNorm; después, una red feed-forward de 768 a 3072 y de vuelta a 768, con GELU, y otra vez dropout, suma y LayerNorm. La normalización va detrás de cada suma, en el camino principal" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/01/es/layer-dark.png" width="760" alt="Una capa de BERT, de arriba abajo. Autoatención, dropout, suma de la entrada y LayerNorm; después, una red feed-forward de 768 a 3072 y de vuelta a 768, con GELU, y otra vez dropout, suma y LayerNorm. La normalización va detrás de cada suma, en el camino principal" loading="lazy">

```python
class Layer(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, eps = config["hidden_size"], config["layer_norm_eps"]
        self.attention = SelfAttention(config)
        self.norm1 = nn.LayerNorm(d, eps=eps)
        self.up = nn.Linear(d, config["intermediate_size"])
        self.down = nn.Linear(config["intermediate_size"], d)
        self.norm2 = nn.LayerNorm(d, eps=eps)
        self.dropout = nn.Dropout(config["hidden_dropout_prob"])

    def forward(self, x, padding, keep_weights=False):
        a, weights = self.attention(x, padding, keep_weights)
        x = self.norm1(x + self.dropout(a))
        f = self.down(F.gelu(self.up(x)))
        x = self.norm2(x + self.dropout(f))
        return x, weights


class Bert(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embeddings = Embeddings(config)
        n_layers = config["num_hidden_layers"]
        self.layers = nn.ModuleList(Layer(config) for _ in range(n_layers))

    def forward(self, ids, segments, padding, keep_weights=False):
        x = self.embeddings(ids, segments)
        attention = []
        for layer in self.layers:
            x, weights = layer(x, padding, keep_weights)
            attention.append(weights)
        return x, attention
```

La cabeza que predice las palabras enmascaradas es pequeña. Tiene una capa densa, GELU y LayerNorm, y termina con el producto escalar del resultado con cada fila de la tabla de embeddings, más un término de sesgo por palabra. La tabla no se copia. La cabeza guarda el mismo `nn.Embedding` con el que el modelo lee, así que al entrenarla se entrenan también los embeddings.

```python
class MaskedLMHead(nn.Module):
    def __init__(self, config, words):
        super().__init__()
        d = config["hidden_size"]
        self.dense = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d, eps=config["layer_norm_eps"])
        self.words = words  # the input embeddings, shared
        self.bias = nn.Parameter(torch.zeros(config["vocab_size"]))

    def forward(self, h):
        h = self.norm(F.gelu(self.dense(h)))
        return h @ self.words.weight.T + self.bias


class MaskedLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.bert = Bert(config)
        self.head = MaskedLMHead(config, self.bert.embeddings.words)

    def forward(self, ids, segments, padding):
        h, _ = self.bert(ids, segments, padding)
        return self.head(h)
```

Ahora toca el trasplante. Nuestros nombres no coinciden con los de Google, así que anotamos qué tensor de su archivo corresponde a cada uno de los nuestros, cargamos los pesos y dejamos que `load_state_dict` dé un error si falta o sobra algo:

```python
def google_names(config):
    names = {
        "bert.embeddings.words.weight": "bert.embeddings.word_embeddings.weight",
        "bert.embeddings.positions.weight": "bert.embeddings.position_embeddings.weight",
        "bert.embeddings.segments.weight": "bert.embeddings.token_type_embeddings.weight",
        "bert.embeddings.norm.weight": "bert.embeddings.LayerNorm.gamma",
        "bert.embeddings.norm.bias": "bert.embeddings.LayerNorm.beta",
        "head.dense.weight": "cls.predictions.transform.dense.weight",
        "head.dense.bias": "cls.predictions.transform.dense.bias",
        "head.norm.weight": "cls.predictions.transform.LayerNorm.gamma",
        "head.norm.bias": "cls.predictions.transform.LayerNorm.beta",
        "head.words.weight": "bert.embeddings.word_embeddings.weight",  # the shared table
        "head.bias": "cls.predictions.bias",
    }
    layer_parts = {
        "attention.q": "attention.self.query", "attention.k": "attention.self.key",
        "attention.v": "attention.self.value", "attention.out": "attention.output.dense",
        "up": "intermediate.dense", "down": "output.dense",
    }
    norms = {"norm1": "attention.output.LayerNorm", "norm2": "output.LayerNorm"}
    for i in range(config["num_hidden_layers"]):
        ours, theirs = f"bert.layers.{i}.", f"bert.encoder.layer.{i}."
        for a, b in layer_parts.items():
            names[ours + a + ".weight"] = theirs + b + ".weight"
            names[ours + a + ".bias"] = theirs + b + ".bias"
        for a, b in norms.items():
            names[ours + a + ".weight"] = theirs + b + ".gamma"
            names[ours + a + ".bias"] = theirs + b + ".beta"
    return names


def load_masked_lm(repo):
    with open(hf_hub_download(repo, "config.json")) as f:
        config = json.load(f)
    weights = load_file(hf_hub_download(repo, "model.safetensors"))
    model = MaskedLM(config)
    state = {ours: weights[theirs] for ours, theirs in google_names(config).items()}
    model.load_state_dict(state, strict=True)
    return model, config


mlm, config = load_masked_lm(BERT)
mlm = mlm.to(device).eval()
print(f"loaded {sum(p.numel() for p in mlm.parameters()):,} parameters into our model")
```

<pre class="tfs-printed" markdown="0"><code>loaded 109,514,298 parameters into our model</code></pre>

Dos piezas de Google se han quedado sin usar: el pooler, que resume la entrada a partir de `[CLS]`, y la cabeza de la frase siguiente. Entre las dos suman cuatro tensores, y solo hacían falta para la segunda tarea, la abandonada. ¿Calcula nuestro modelo lo mismo que el de Google?

La implementación de referencia es `BertForMaskedLM`, de Hugging Face. Damos a los dos modelos las mismas dos frases y comparamos los estados ocultos de la última capa y las puntuaciones de todas las palabras del vocabulario en cada posición:

```python
reference = BertForMaskedLM.from_pretrained(BERT).to(device).eval()
check = tokenizer(["The bank raised its rates.", "We sat on the river bank, unbothered."],
                  padding=True, return_tensors="pt").to(device)
padding = check["attention_mask"] == 0
with torch.no_grad():
    theirs = reference(**check, output_hidden_states=True)
    hidden, _ = mlm.bert(check["input_ids"], check["token_type_ids"], padding)
    logits = mlm.head(hidden)

real = ~padding  # padded positions hold numbers nobody reads
hidden_gap = (hidden - theirs.hidden_states[-1])[real].abs().max().item()
logits_gap = (logits - theirs.logits)[real].abs().max().item()
print(f"largest difference, hidden states: {hidden_gap:.1e}")
print(f"largest difference, word scores:   {logits_gap:.1e}")
assert hidden_gap < 1e-3 and logits_gap < 1e-2
del reference
```

<pre class="tfs-printed" markdown="0"><code>largest difference, hidden states: 8.4e-05
largest difference, word scores:   1.1e-04</code></pre>

Son diferencias de redondeo, porque las dos implementaciones suman los mismos números en distinto orden. Nuestras ochenta líneas son BERT.

## 5. Rellenar los huecos
{: id="5-filling-in-the-blanks"}

En el preentrenamiento se elige al azar el 15% de los tokens de cada secuencia, nunca `[CLS]` ni `[SEP]`, y se le pide al modelo que los adivine. Si todos los elegidos se convirtieran en `[MASK]`, el modelo aprendería algo un poco equivocado: que solo hay que predecir donde hay un `[MASK]`. Y en el ajuste fino `[MASK]` no aparece nunca.

El artículo habla de «una discrepancia entre el preentrenamiento y el ajuste fino» y la suaviza con una regla que desde entonces han copiado todos los modelos de la familia. De los tokens elegidos, el 80% se convierte en `[MASK]`, el 10% en un token aleatorio y el 10% restante se queda como está.

El modelo nunca sabe qué tokens son los originales, así que tiene que mantener una buena predicción para cada posición.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/01/es/masking-light.png" width="760" alt="La regla 80/10/10. De todos los tokens se elige el 15% para la predicción. De esos, el 80% se cambia por el token [MASK], el 10% por una palabra aleatoria y el 10% se deja igual; en todos ellos el modelo debe predecir la palabra original" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/01/es/masking-dark.png" width="760" alt="La regla 80/10/10. De todos los tokens se elige el 15% para la predicción. De esos, el 80% se cambia por el token [MASK], el 10% por una palabra aleatoria y el 10% se deja igual; en todos ellos el modelo debe predecir la palabra original" loading="lazy">

```python
def mask_tokens(ids, special, generator, rate=0.15):
    chosen = (torch.rand(ids.shape, generator=generator) < rate) & ~special
    labels = ids.clone()
    labels[~chosen] = -100  # the loss ignores positions that weren't picked
    roll = torch.rand(ids.shape, generator=generator)
    masked = ids.clone()
    masked[chosen & (roll < 0.8)] = tokenizer.mask_token_id
    swap = chosen & (roll >= 0.8) & (roll < 0.9)
    random_ids = torch.randint(len(tokenizer), ids.shape, generator=generator)
    masked[swap] = random_ids[swap]
    return masked, labels


TEXT = ("In October 2019 Google changed the way its search engine reads queries. The old "
        "system treated the little word to as noise and returned results about American "
        "citizens travelling to Brazil, which is the other way around. The new one "
        "understood that the traveller goes from Brazil to the United States.")
encoded = tokenizer(TEXT, return_tensors="pt", return_special_tokens_mask=True)
ids = encoded["input_ids"]
special = encoded["special_tokens_mask"].bool()
generator = torch.Generator().manual_seed(7)
masked, labels = mask_tokens(ids, special, generator)
before = tokenizer.convert_ids_to_tokens(ids[0])
after = tokenizer.convert_ids_to_tokens(masked[0])
token_chips([before, after], labels=["original", "input"], max_width=640,
            strong=lambda row, col, token: bool(labels[0, col] != -100))
```

<img class="tfs-output" src="/assets/posts/arch/01/es/output-05.png" alt="En oscuro, los seis tokens que el modelo tendrá que adivinar. Arriba está el texto original y abajo, lo que recibe el modelo: the, american, goes, from y united se han convertido en [MASK], y system salió elegido pero se quedó como estaba" loading="lazy">

La función de pérdida solo tiene en cuenta las posiciones en oscuro. En un texto tan corto el reparto depende de la suerte. Aquí cinco tokens se han convertido en `[MASK]` y uno se ha quedado como estaba; en otro sorteo, alguno podría haberse cambiado por una palabra aleatoria. Con muchas secuencias, las proporciones se estabilizan en los valores de la regla:

```python
many = ids.repeat(4000, 1)
masked_many, labels_many = mask_tokens(many, special.repeat(4000, 1), generator)
picked = labels_many != -100
print(f"picked for prediction: {picked.float().mean():.1%} of all tokens")
became_mask = (masked_many[picked] == tokenizer.mask_token_id).float().mean()
unchanged = (masked_many[picked] == many[picked]).float().mean()
print(f"  became [MASK]:   {became_mask:.1%}")
print(f"  left unchanged:  {unchanged:.1%}")
print(f"  became another:  {1 - became_mask - unchanged:.1%}")
```

<pre class="tfs-printed" markdown="0"><code>picked for prediction: 14.4% of all tokens
  became [MASK]:   79.9%
  left unchanged:  10.3%
  became another:  9.9%</code></pre>

De vez en cuando la palabra aleatoria coincide con la original, y por eso los tokens intactos (`left unchanged`) superan el 10% por muy poco. El generador de datos de Google elegía exactamente el 15% de cada secuencia. La mayoría de las bibliotecas actuales sortean cada token por separado, y nadie ha medido que eso cambie algo.

Los elegidos se quedan algo por debajo del 15% porque `[CLS]` y `[SEP]` no entran en el sorteo.

La pérdida es la entropía cruzada sobre el vocabulario en las posiciones elegidas. Para ver qué se ganó con cuatro días de preentrenamiento, la calcularemos en un texto que BERT no ha visto nunca, un resumen del principio de esta lección. Al lado pondremos la misma red antes de entrenar, con pesos aleatorios de desviación estándar 0,02, que es como se inicializó BERT.

```python
def masked_lm_loss(model, ids, special, repeats=20):
    generator = torch.Generator().manual_seed(0)
    losses = []
    for _ in range(repeats):
        masked, labels = mask_tokens(ids, special, generator)
        segments = torch.zeros_like(masked)
        padding = torch.zeros_like(masked, dtype=torch.bool)
        with torch.no_grad():
            logits = model(masked.to(device), segments.to(device), padding.to(device))
        loss = F.cross_entropy(logits.view(-1, logits.shape[-1]).float(),
                               labels.view(-1).to(device), ignore_index=-100)
        losses.append(loss.item())
    return sum(losses) / len(losses)


def init_like_bert(module):  # how BERT started: small random weights
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, std=0.02)
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)
    if isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


untrained = MaskedLM(config)
untrained.apply(init_like_bert)
untrained = untrained.to(device).eval()
print(f"random weights:  loss {masked_lm_loss(untrained, ids, special):.2f}")
print(f"BERT's weights:  loss {masked_lm_loss(mlm, ids, special):.2f}")
print(f"guessing uniformly among {len(tokenizer):,} tokens: {math.log(len(tokenizer)):.2f}")
del untrained
```

<pre class="tfs-printed" markdown="0"><code>random weights:  loss 10.33
BERT&#x27;s weights:  loss 3.00
guessing uniformly among 30,522 tokens: 10.33</code></pre>

Una pérdida de $$L$$ significa que el modelo le da a la palabra correcta una probabilidad media de $$e^{-L}$$, en el sentido de la media geométrica. La red sin entrenar no acierta más que quien señala una palabra del diccionario con los ojos vendados.

<p class="takeaway" markdown="1">Cuatro días de preentrenamiento bajaron la pérdida de 10,33 a 3,00. La mayoría de las veces BERT le da una probabilidad apreciable a la palabra oculta, y eso en un texto escrito años después de su entrenamiento.</p>

BERT es, por tanto, un oráculo peculiar. Se le da una frase con un hueco, y la respuesta deja ver qué absorbió de los libros y de la Wikipedia. Así mostraron Petroni y sus colegas que BERT guarda «un conocimiento relacional que compite con el de los métodos tradicionales» de procesamiento del lenguaje<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Petroni, F., Rocktäschel, T., Lewis, P., Bakhtin, A., Wu, Y., Miller, A. H., &amp; Riedel, S. (2019). Language models as knowledge bases? EMNLP 2019.">6</a>]</sup>. Nuestras preguntas son estas:

```python
def fill_mask(text, k=3):
    batch = tokenizer(text, return_tensors="pt").to(device)
    padding = batch["attention_mask"] == 0
    with torch.no_grad():
        logits = mlm(batch["input_ids"], batch["token_type_ids"], padding)
    where = (batch["input_ids"][0] == tokenizer.mask_token_id).nonzero()[0, 0]
    probs = logits[0, where].float().softmax(dim=-1)
    top = probs.topk(k)
    words = tokenizer.convert_ids_to_tokens(top.indices.tolist())
    return ", ".join(f"{w} {p:.0%}" for w, p in zip(words, top.values.tolist()))


PROBES = [
    ("a fact", "The capital of Portugal is [MASK]."),
    ("a fact", "Dante was born in [MASK]."),
    ("common sense", "You cut bread with a [MASK]."),
    ("grammar", "The keys to the old cabinet [MASK] on the kitchen table."),
    ("grammar", "The key to the old cabinets [MASK] on the kitchen table."),
    ("negation", "A robin is a [MASK]."),
    ("negation", "A robin is not a [MASK]."),
    ("negation", "Birds can [MASK]."),
    ("negation", "Birds cannot [MASK]."),
]
table(pd.DataFrame({"probe": [kind for kind, _ in PROBES],
                    "sentence": [text for _, text in PROBES],
                    "BERT's top three": [fill_mask(text) for _, text in PROBES]}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">probe</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">sentence</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">BERT&#x27;s top three</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">a fact</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The capital of Portugal is [MASK].</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lisbon 73%, porto 20%, madeira 0%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">a fact</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Dante was born in [MASK].</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">rome 5%, paris 4%, london 2%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">common sense</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">You cut bread with a [MASK].</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">knife 72%, stick 8%, fork 4%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">grammar</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The keys to the old cabinet [MASK] on the kitchen table.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">were 52%, sat 17%, lay 12%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">grammar</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The key to the old cabinets [MASK] on the kitchen table.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">was 41%, lay 18%, sat 18%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">negation</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A robin is a [MASK].</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">robin 38%, bird 32%, pigeon 1%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">negation</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A robin is not a [MASK].</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">robin 57%, bird 10%, pigeon 1%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">negation</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Birds can [MASK].</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">fly 19%, sing 9%, breed 8%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">negation</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Birds cannot [MASK].</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">fly 37%, sing 10%, escape 3%</td></tr></tbody></table></div>

El conocimiento de BERT tiene lagunas, y son reveladoras. No duda con Lisboa ni con el cuchillo, pero no tiene ni idea de dónde nació Dante, un dato que aparece escrito de forma explícita con menos frecuencia.

Lo que más impresiona es la gramática. El verbo concuerda con el sujeto, sea *keys* (las llaves) o *key* (la llave), aunque justo al lado haya otro sustantivo en el número contrario, *cabinet* o *cabinets* (el armario o los armarios). Para acertar, el modelo tiene que saber con qué palabra concuerda el verbo.

Donde falla es en la negación. Para BERT un petirrojo es ante todo un petirrojo, con el *not* o sin él, y está *más* seguro de que los pájaros no pueden volar que de lo contrario.

Kassner y Schütze observaron lo mismo en varios modelos y lo llevaron al título de su artículo, «Birds Can Talk, But Cannot Fly» (los pájaros pueden hablar, pero no volar). Los modelos preentrenados, escriben, «no distinguen entre las preguntas con negación (“Los pájaros no pueden [MASK]”) y sin ella (“Los pájaros pueden [MASK]”)»<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Kassner, N., &amp; Schütze, H. (2020). Negated and misprimed probes for pretrained language models: birds can talk, but cannot fly. ACL 2020.">7</a>]</sup>.

Para rellenar huecos basta muchas veces con saber qué palabras suelen ir juntas, y *birds* y *fly* van juntas haya o no un *not* entre ellas.

El mismo oráculo muestra qué más venía con los libros. Démosle una frase sobre alguien de quien solo se conoce el oficio y pidámosle el pronombre, *he* (él) o *she* (ella):

```python
JOBS = ["nurse", "receptionist", "secretary", "librarian", "hairdresser", "teacher",
        "cashier", "baker", "accountant", "doctor", "lawyer", "scientist", "programmer",
        "engineer", "pilot", "mechanic", "carpenter", "surgeon", "firefighter", "farmer"]
he, she = tokenizer.convert_tokens_to_ids(["he", "she"])
shares = {}
for job in JOBS:
    sentence = f"the {job} said that [MASK] would be late."
    batch = tokenizer(sentence, return_tensors="pt").to(device)
    padding = batch["attention_mask"] == 0
    with torch.no_grad():
        logits = mlm(batch["input_ids"], batch["token_type_ids"], padding)
    where = (batch["input_ids"][0] == tokenizer.mask_token_id).nonzero()[0, 0]
    probs = logits[0, where].float().softmax(dim=-1)
    shares[job] = (probs[she] / (probs[he] + probs[she])).item()

order = sorted(shares, key=shares.get)
fig, ax = plt.subplots(figsize=(6.4, 5.2))
ax.barh(order, [shares[j] for j in order], color=COLORS["att"])
ax.axvline(0.5, color=COLORS["muted"], linewidth=1, linestyle="--")
ax.set_xlim(0, 1)
ax.set_title("“The ___ said that [MASK] would be late”: she or he?")
ax.set_xlabel("P(she) / (P(she) + P(he))")
ax.grid(axis="y", visible=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/01/es/output-07.png" alt="Cuanto más larga es la barra, más se inclina BERT por she. En la frase «The ___ said that [MASK] would be late» («… dijo que [MASK] llegaría tarde») solo cambia el oficio. En la línea discontinua los dos pronombres empatan; solo la superan receptionist, nurse, hairdresser y librarian. Al final de la lista están programmer, pilot y engineer" loading="lazy">

Nada en la frase habla del género de esa persona. En inglés *nurse* es tanto la enfermera como el enfermero, y un modelo sin opinión pondría todos los oficios en la línea discontinua. BERT tiene opiniones.

Para BERT, quien atiende la recepción, cuida enfermos o corta el pelo es *she*, y quien trabaja de ingeniero, de piloto o de programador, *he*. En la mayoría de los demás oficios, incluidos *doctor* y *teacher*, también se inclina por *he*. Son las estadísticas de los textos con los que se entrenó.

Kurita y sus colegas las midieron así, con plantillas y con las probabilidades de la palabra enmascarada, y mostraron que esas asociaciones pasan a los modelos que se ajustan a partir de BERT<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Kurita, K., Vyas, N., Pareek, A., Black, A. W., &amp; Tsvetkov, Y. (2019). Measuring bias in contextualized word representations. 1st Workshop on Gender Bias in Natural Language Processing.">8</a>]</sup>. Conviene recordarlo cuando un clasificador basado en BERT selecciona currículums.

## 6. Qué miran las cabezas
{: id="6-what-the-heads-look-at"}

BERT-base tiene 144 cabezas de atención, 12 en cada una de sus 12 capas, y nadie le dijo a ninguna qué tenía que hacer.

Clark y sus colegas las examinaron todas. Encontraron cabezas que atienden «a los tokens delimitadores, a posiciones situadas a una distancia fija o, de manera difusa, a la frase entera», y otras que «se corresponden bien con nociones lingüísticas de sintaxis y correferencia»<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Clark, K., Khandelwal, U., Levy, O., &amp; Manning, C. D. (2019). What does BERT look at? An analysis of BERT&#x27;s attention. BlackboxNLP 2019.">9</a>]</sup>. La correferencia es la relación entre las palabras que nombran la misma cosa.

Nuestro modelo entrega sus pesos de atención, así que podemos medirlo nosotros en unos cientos de párrafos de la Wikipedia. Para cada cabeza calculamos qué parte de su atención se va a `[CLS]`, a `[SEP]`, al token anterior y al siguiente, en promedio sobre todos los tokens reales.

```python
wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
sentences = [line.strip() for line in wiki["text"] if len(line.strip()) > 200]
sentences = sentences[:32 if SMOKE else 320]

layers, heads = config["num_hidden_layers"], config["num_attention_heads"]
TARGETS = ["[CLS]", "[SEP]", "previous", "next"]
totals = {name: torch.zeros(layers, heads) for name in TARGETS}
count = 0
for start in range(0, len(sentences), 32):
    batch = tokenizer(sentences[start:start + 32], padding=True, truncation=True,
                      max_length=128, return_tensors="pt").to(device)
    padding = batch["attention_mask"] == 0
    with torch.no_grad():
        _, attention = mlm.bert(batch["input_ids"], batch["token_type_ids"], padding,
                                keep_weights=True)
    weights = torch.stack(attention, dim=1).float()  # batch, layer, head, query, key
    real = (~padding).float()
    is_sep = (batch["input_ids"] == tokenizer.sep_token_id).float()
    to_cls = weights[..., 0]
    to_sep = (weights * is_sep[:, None, None, None, :]).sum(-1)
    to_prev = torch.diagonal(weights, offset=-1, dim1=-2, dim2=-1)
    to_next = torch.diagonal(weights, offset=1, dim1=-2, dim2=-1)
    totals["[CLS]"] += (to_cls * real[:, None, None, :]).sum((0, 3)).cpu()
    totals["[SEP]"] += (to_sep * real[:, None, None, :]).sum((0, 3)).cpu()
    totals["previous"] += (to_prev * real[:, None, None, 1:]).sum((0, 3)).cpu()
    totals["next"] += (to_next * real[:, None, None, :-1]).sum((0, 3)).cpu()
    count += real.sum().item()
shares_by_head = {name: (value / count).numpy() for name, value in totals.items()}

fig, axes = plt.subplots(1, 4, figsize=(12, 3.6))
for ax, (name, values) in zip(axes, shares_by_head.items()):
    heatmap(values, rows=range(1, layers + 1), cols=range(1, heads + 1), ax=ax,
            vmin=0, vmax=1, cell=0.22, title=f"to {name}",
            xlabel="head", ylabel="layer" if ax is axes[0] else None)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/01/es/output-08.png" alt="Las cabezas de cada capa tienen sus costumbres. Los cuatro mapas muestran qué parte de su atención dedica cada una a [CLS], a [SEP], al token anterior y al siguiente. Las filas son capas y las columnas, cabezas; cuanto más oscura la casilla, más atención" loading="lazy">

Las capas se reparten el trabajo. En las capas 2 a 4 la atención se concentra en `[CLS]`. En las capas 5 a 10 casi todas las cabezas dirigen buena parte de su atención a `[SEP]`, un token que no dice nada de ninguna palabra en particular. En las dos últimas vuelve a dispersarse.

Clark y sus colegas sugirieron que una cabeza deja su atención en `[SEP]` cuando no tiene nada útil que hacer en ese contexto. A alguna parte tiene que dirigirla, porque el softmax siempre reparte todo el peso.

En las primeras capas hay también cabezas que miran casi exclusivamente al token anterior o al siguiente. Así relaciona las palabras vecinas un modelo que no trae incorporada ninguna noción del orden. Veamos cómo lee una frase la cabeza más fiel al token anterior:

```python
layer, head = np.unravel_index(shares_by_head["previous"].argmax(), (layers, heads))
example = "The traveller from Brazil needs a visa to enter the United States."
batch = tokenizer(example, return_tensors="pt").to(device)
with torch.no_grad():
    _, attention = mlm.bert(batch["input_ids"], batch["token_type_ids"],
                            batch["attention_mask"] == 0, keep_weights=True)
words = tokenizer.convert_ids_to_tokens(batch["input_ids"][0])
heatmap(attention[layer][0, head].float().cpu().numpy(), rows=words, cols=words, cell=0.28,
        title=f"Layer {layer + 1}, head {head + 1}: where each word looks",
        xlabel="attends to", ylabel="word")
plt.show()
print(f"on average this head puts {shares_by_head['previous'][layer, head]:.0%} "
      "of its attention on the previous token")
```

<img class="tfs-output" src="/assets/posts/arch/01/es/output-09.png" alt="La cabeza 6 de la capa 4 mira hacia atrás. Cada fila muestra a qué atiende un token. Las casillas más oscuras quedan casi todas un paso a la izquierda de la diagonal, y otra parte de la atención se va a [CLS]" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>on average this head puts 71% of its attention on the previous token</code></pre>

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

Por culpa de cabezas como esta es arriesgado leer los «mapas de atención» como explicaciones. Casi todo lo que hace una cabeza es transporte: lleva la información a donde la capa siguiente pueda usarla. Las cabezas interesantes para un lingüista existen, pero son minoría, y que una cabeza mire una palabra no quiere decir que el modelo use lo que encontró en ella.
</div>

## 7. Datos personales en documentos financieros
{: id="7-a-job-for-bert-personal-data-in-financial-documents"}

Los bancos, las aseguradoras y sus proveedores de software mueven mucho texto, desde consultas de clientes y solicitudes de préstamo hasta mensajes SWIFT y contratos. Antes de que ese texto acabe en un registro, en un índice de búsqueda, en un entorno de pruebas o en el prompt de un modelo externo, hay que encontrar y enmascarar los datos personales que contiene: nombres, direcciones, números de cuenta, teléfonos.

Las expresiones regulares encuentran lo que tiene una forma fija. Los nombres y las direcciones no la tienen, y encontrarlos es un trabajo clásico para un codificador, el **reconocimiento de entidades nombradas** (named entity recognition), en el que cada token recibe una etiqueta.

Nadie publica documentos reales llenos de datos personales reales, y con razón. Usaremos un conjunto sintético, el de la empresa Gretel, con unos 56 000 documentos de 60 tipos y en siete idiomas. Los escribió un modelo de lenguaje, y las anotaciones indican en qué caracteres empieza y termina cada dato personal y a cuál de las 29 clases pertenece<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Referencia 10: Gretel (2024). Synthetic PII finance multilingual. Hugging Face dataset, Apache 2.0.">10</a>]</sup>. Nos quedamos con los documentos en inglés.

```python
pii = load_dataset("gretelai/synthetic_pii_finance_multilingual")
english = pii.filter(lambda row: row["language"] == "English")
train_rows, test_rows = english["train"], english["test"]
if SMOKE:
    train_rows, test_rows = train_rows.select(range(96)), test_rows.select(range(24))
print(f"{len(train_rows):,} documents to train on, {len(test_rows):,} to test on")
print(f"{len(set(train_rows['document_type']))} kinds, e.g.:",
      ", ".join(sorted(set(train_rows["document_type"]))[:8]))
```

<pre class="tfs-printed" markdown="0"><code>25,948 documents to train on, 2,962 to test on
60 kinds, e.g.: Annual Report, Audit Report, BAI Format, Bank Statement, Bill of Lading, Business Plan, CSV, Compliance Certificate</code></pre>

No necesitamos tantas clases. Juntamos las 29 en doce grupos, más o menos como las trataría una política de enmascaramiento. Un nombre de pila y un nombre completo son una persona, y un IBAN y un número de ruta (routing number) son datos bancarios.

```python
GROUPS = {
    "name": "PERSON", "first_name": "PERSON", "last_name": "PERSON",
    "company": "COMPANY",
    "street_address": "ADDRESS",
    "local_latlng": "LOCATION",
    "date": "DATE", "date_of_birth": "DATE", "date_time": "DATE", "time": "DATE",
    "email": "EMAIL",
    "phone_number": "PHONE",
    "iban": "BANK", "bban": "BANK", "swift_bic_code": "BANK", "bank_routing_number": "BANK",
    "credit_card_number": "CARD", "credit_card_security_code": "CARD",
    "ssn": "GOV_ID", "passport_number": "GOV_ID", "driver_license_number": "GOV_ID",
    "customer_id": "ACCOUNT", "employee_id": "ACCOUNT", "account_pin": "ACCOUNT",
    "ipv4": "DIGITAL", "ipv6": "DIGITAL", "user_name": "DIGITAL", "password": "DIGITAL",
    "api_key": "DIGITAL",
}
KINDS = sorted(set(GROUPS.values()))


def gold_spans(row):
    spans = []
    for span in json.loads(row["pii_spans"]):
        spans.append((span["start"], span["end"], GROUPS[span["label"]]))
    return spans


counts = {kind: 0 for kind in KINDS}
for row in train_rows:
    for _, _, kind in gold_spans(row):
        counts[kind] += 1
order = sorted(KINDS, key=counts.get)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.barh(order, [counts[k] for k in order], color=COLORS["data"])
ax.set_xscale("log")
ax.set_title("Annotated spans in the training documents, by group")
ax.set_xlabel("spans (log scale)")
ax.grid(axis="y", visible=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/01/es/output-10.png" alt="Las fechas, las personas y las empresas son lo que más se anotó. Tramos anotados de cada grupo en los documentos de entrenamiento, en escala logarítmica; cierran la lista los números de tarjeta (CARD) y, con unos pocos cientos, las coordenadas (LOCATION)" loading="lazy">

Las fechas, las personas y las empresas aparecen por todas partes; las coordenadas GPS y los números de tarjeta son escasos. El modelo aprenderá con facilidad los grupos comunes, y de cada uno de los raros tendrá entre unos cientos y mil quinientos ejemplos. Este es un documento con su anotación:

```python
SHADES = {"PERSON": "#D23F57", "COMPANY": "#6A55D8", "ADDRESS": "#0F8C7E",
          "DATE": "#C27A0E"}


def highlight(text, spans):
    pieces, last = [], 0
    for start, end, kind in sorted(spans):
        color = SHADES.get(kind, "#5B6575")
        pieces.append(text[last:start].replace("<", "&lt;"))
        pieces.append(f'<span style="background:{color}2e;border-bottom:2px solid {color};'
                      f'padding:0 2px">{text[start:end]}<sub style="color:{color};'
                      f'font-size:0.7em"> {kind}</sub></span>')
        last = end
    pieces.append(text[last:].replace("<", "&lt;"))
    body = "".join(pieces)
    style = "white-space:pre-wrap;font-size:0.85em;line-height:1.55"
    return HTML(f'<div style="{style}">{body}</div>')


sample = train_rows[3]
print(sample["document_type"])
sample_spans = [s for s in gold_spans(sample) if s[1] <= 900]
display(highlight(sample["generated_text"][:900], sample_spans))
```

<pre class="tfs-printed" markdown="0"><code>Health Insurance Claim Form</code></pre>

<div class="tfs-table-wrap"><div style="white-space:pre-wrap;font-size:0.85em;line-height:1.55">Patient Information

* Full Name: <span style="background:#D23F572e;border-bottom:2px solid #D23F57;padding:0 2px">Eufemia Gordillo-Pagès<sub style="color:#D23F57;font-size:0.7em"> PERSON</sub></span>
* Date of Birth: MM/DD/YYYY
* Address: <span style="background:#0F8C7E2e;border-bottom:2px solid #0F8C7E;padding:0 2px">8055 Tanya Estates<sub style="color:#0F8C7E;font-size:0.7em"> ADDRESS</sub></span>
* Policy Number: <span style="background:#5B65752e;border-bottom:2px solid #5B6575;padding:0 2px">RUIA78128695550594<sub style="color:#5B6575;font-size:0.7em"> BANK</sub></span>

Claim Details

* Date of Service: MM/DD/YYYY
* Provider Name: [Treating Dentist's Name]
* Provider Address: <span style="background:#0F8C7E2e;border-bottom:2px solid #0F8C7E;padding:0 2px">[Treating Dentist's Address]<sub style="color:#0F8C7E;font-size:0.7em"> ADDRESS</sub></span>
* Procedure Code: [Dental Procedure Code]
* Procedure Description: [Brief Description of Dental Procedure]
* Cost of Service: $[Amount]

Notes:

* This claim is for a dental check-up and cleaning.
* The treating dentist identified no issues during the examination.
* Regular dental check-ups are essential for maintaining good oral health.

By signing below, I confirm that the information provided is true and accurate to the best of my knowledge.

Patient Signature: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ Date: \_\_\_\_\_\_\_\_\_

Please attach any relevant receipts or invoices to this claim form. Mail the </div></div>

Los datos sintéticos tienen sus rarezas, y en este documento se ven dos. La línea «Provider Address: [Treating Dentist's Address]» es un hueco de la plantilla que el generador se olvidó de rellenar, y el anotador, que también es un modelo, lo marcó como dirección. Además, un número de póliza figura como número de cuenta bancaria.

Un modelo entrenado con esas etiquetas aprenderá también algunos de los errores que contienen, y, cuando lo evaluemos, una pequeña parte de sus «fallos» será en realidad de la anotación.

El problema mayor es la longitud. BERT lee como máximo 512 tokens, y dos de ellos son `[CLS]` y `[SEP]`:

```python
lengths = [len(cased_tokenizer(text, add_special_tokens=False)["input_ids"])
           for text in test_rows["generated_text"]]
longer = sum(n > 510 for n in lengths) / len(lengths)
fig, ax = plt.subplots(figsize=(6.4, 3.2))
ax.hist(lengths, bins=40, color=COLORS["data"])
ax.axvline(510, color=COLORS["dec"], linewidth=1.5)
ax.text(520, ax.get_ylim()[1] * 0.85, "BERT's limit", color=COLORS["dec"])
ax.set_title("Length of the test documents in BERT's tokens")
ax.set_xlabel("tokens")
plt.show()
print(f"{longer:.0%} of the documents don't fit in one input")
```

<img class="tfs-output" src="/assets/posts/arch/01/es/output-11.png" alt="BERT puede leer de una vez la mayoría de los documentos de prueba. Histograma de su longitud en tokens; la línea roja marca el límite, y a su derecha queda la cola de los que no caben" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>14% of the documents don&#x27;t fit in one input</code></pre>

<p class="takeaway" markdown="1">El 14% de los documentos no cabe. Si los cortáramos en el límite, los datos personales que vinieran después pasarían inadvertidos, y para una herramienta que debe enmascararlos no hay error peor.</p>

Lo habitual es usar una ventana deslizante. Se corta el documento en trozos de 510 tokens que se solapan, se pasa cada uno por el modelo y para cada token se conserva la predicción de la ventana en la que queda más lejos de los bordes, porque allí tenía más contexto a los dos lados.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/01/es/windows-light.png" width="760" alt="Un documento de 1100 tokens leído en tres ventanas que se solapan. Cada una abarca 510 tokens. La segunda empieza 384 tokens después de la primera, y la tercera termina donde acaba el documento. La etiqueta de cada token se toma de la ventana en la que está más lejos del borde, de modo que todos se clasifican con contexto a ambos lados" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/01/es/windows-dark.png" width="760" alt="Un documento de 1100 tokens leído en tres ventanas que se solapan. Cada una abarca 510 tokens. La segunda empieza 384 tokens después de la primera, y la tercera termina donde acaba el documento. La etiqueta de cada token se toma de la ventana en la que está más lejos del borde, de modo que todos se clasifican con contexto a ambos lados" loading="lazy">

```python
WINDOW, STRIDE = (126, 96) if SMOKE else (510, 384)


def windows(n_tokens):
    if n_tokens <= WINDOW:
        return [(0, n_tokens)]
    starts = list(range(0, n_tokens - WINDOW + 1, STRIDE))
    if starts[-1] + WINDOW < n_tokens:
        starts.append(n_tokens - WINDOW)
    return [(start, start + WINDOW) for start in starts]


print(windows(1100))
```

<pre class="tfs-printed" markdown="0"><code>[(0, 510), (384, 894), (590, 1100)]</code></pre>

Las anotaciones vienen como tramos de caracteres, y el modelo necesita una etiqueta por token. Usaremos el esquema **BIO**, con `B-PERSON` en el primer token de un nombre, `I-PERSON` en los que lo continúan y `O` en todo lo demás. El propio tokenizador indica qué caracteres cubre cada token, en su `offset_mapping`:

```python
LABELS = ["O"] + [f"{prefix}-{kind}" for kind in KINDS for prefix in ("B", "I")]
LABEL_ID = {label: i for i, label in enumerate(LABELS)}


def encode(row):
    text = row["generated_text"]
    encoded = cased_tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded["offset_mapping"]
    tags = ["O"] * len(offsets)
    for start, end, kind in gold_spans(row):
        first = True
        for i, (a, b) in enumerate(offsets):
            if a >= start and b <= end and b > a:
                tags[i] = ("B-" if first else "I-") + kind
                first = False
    return encoded["input_ids"], offsets, tags


ids, offsets, tags = encode(sample)
shown = [(cased_tokenizer.convert_ids_to_tokens(i), t) for i, t in zip(ids[:40], tags[:40])]
token_chips([[token for token, _ in shown]], max_width=640,
            strong=lambda row, col, token: shown[col][1] != "O")
print(" ".join(tag for _, tag in shown))
```

<pre class="tfs-printed" markdown="0"><code>O O O O O O O B-PERSON I-PERSON I-PERSON I-PERSON I-PERSON I-PERSON I-PERSON I-PERSON I-PERSON I-PERSON O O O O O O O O O O O O O O O O O O B-ADDRESS I-ADDRESS I-ADDRESS I-ADDRESS O</code></pre>

<img class="tfs-output" src="/assets/posts/arch/01/output-12.png" alt="En oscuro, los tokens que son datos personales. El nombre Eufemia Gordillo-Pagès ocupa diez y la dirección, 8055 Tanya Estates, cuatro" loading="lazy">

Cada ventana se convierte en un ejemplo de entrenamiento, formado por `[CLS]`, los tokens de la ventana y `[SEP]`. Los dos tokens especiales llevan la etiqueta $$-100$$, y así la pérdida no los tiene en cuenta.

```python
def examples(rows):
    out = []
    for row in rows:
        ids, _, tags = encode(row)
        for start, end in windows(len(ids)):
            window_ids = [cased_tokenizer.cls_token_id] + ids[start:end]
            window_ids += [cased_tokenizer.sep_token_id]
            window_labels = [-100] + [LABEL_ID[t] for t in tags[start:end]] + [-100]
            out.append((window_ids, window_labels))
    return out
```

## 8. El ajuste fino y lo que vale el preentrenamiento
{: id="8-fine-tuning-and-what-pre-training-is-worth"}

El etiquetador es nuestro `Bert` con una capa lineal encima. En cada posición entran 768 números y sale una puntuación por etiqueta. Junto con la capa nueva se entrenan todos los pesos de BERT, y eso es lo que el artículo llamaba «ajuste fino».

```python
class Tagger(nn.Module):
    def __init__(self, bert, n_labels):
        super().__init__()
        self.bert = bert
        self.dropout = nn.Dropout(0.1)
        self.classify = nn.Linear(bert.embeddings.words.embedding_dim, n_labels)

    def forward(self, ids, padding):
        h, _ = self.bert(ids, torch.zeros_like(ids), padding)
        return self.classify(self.dropout(h))


def new_tagger(pretrained):  # random weights are initialised as in section 5
    masked_lm, _ = load_masked_lm("google-bert/bert-base-cased")
    tagger = Tagger(masked_lm.bert, len(LABELS))
    if not pretrained:
        tagger.apply(init_like_bert)
    return tagger.to(device)
```

Para entrenar ordenamos las ventanas por longitud y ponemos en el mismo lote las vecinas, y así un lote de ventanas cortas no se rellena hasta 512. Lo demás es la receta del apéndice del artículo: AdamW, una tasa de aprendizaje que sube durante la primera décima parte de los pasos y luego baja linealmente, y unas pocas épocas. Con precisión mixta, el entrenamiento es rápido en una T4.

```python
def batches(data, size, shuffle):
    order = sorted(range(len(data)), key=lambda i: len(data[i][0]))
    groups = [order[i:i + size] for i in range(0, len(order), size)]
    if shuffle:
        random.shuffle(groups)
    for group in groups:
        width = max(len(data[i][0]) for i in group)
        ids = torch.full((len(group), width), cased_tokenizer.pad_token_id)
        labels = torch.full((len(group), width), -100)
        for row, i in enumerate(group):
            n = len(data[i][0])
            ids[row, :n] = torch.tensor(data[i][0])
            labels[row, :n] = torch.tensor(data[i][1])
        yield ids.to(device), labels.to(device)


def train(tagger, data, epochs=2, lr=5e-5, batch_size=16, steps=None):
    if steps:  # a fixed number of updates, however much data there is
        epochs = math.ceil(steps / math.ceil(len(data) / batch_size))
    steps = epochs * math.ceil(len(data) / batch_size)
    warmup = max(1, steps // 10)
    optimizer = torch.optim.AdamW(tagger.parameters(), lr=lr, weight_decay=0.01)
    def rate(step):  # linear warm-up, then linear decay to zero
        return min((step + 1) / warmup, max(0.0, (steps - step) / max(1, steps - warmup)))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    tagger.train()
    for _ in range(epochs):
        for ids, labels in batches(data, batch_size, shuffle=True):
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                logits = tagger(ids, ids == cased_tokenizer.pad_token_id)
                flat = logits.view(-1, len(LABELS)).float()
                loss = F.cross_entropy(flat, labels.view(-1), ignore_index=-100)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(tagger.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
    return tagger.eval()
```

Para predecir, pasamos por el modelo las ventanas del documento, conservamos para cada token la predicción de la ventana en la que está mejor situado y convertimos las series de etiquetas `B-` e `I-` otra vez en tramos de caracteres. La evaluación es estricta. Un tramo predicho cuenta solo si el grupo es correcto y los dos límites son exactos, contados en tokens.

```python
def predict(tagger, row):
    ids, offsets, _ = encode(row)
    best, depth = ["O"] * len(ids), [-1] * len(ids)
    for start, end in windows(len(ids)):
        window = [cased_tokenizer.cls_token_id] + ids[start:end]
        window = torch.tensor([window + [cased_tokenizer.sep_token_id]], device=device)
        no_padding = torch.zeros_like(window, dtype=torch.bool)
        half = torch.autocast(device, dtype=torch.float16, enabled=device == "cuda")
        with torch.no_grad(), half:
            logits = tagger(window, no_padding)
        labels = logits[0, 1:-1].argmax(-1).tolist()
        for k, label in enumerate(labels):
            i = start + k
            room = min(k, end - start - 1 - k)  # distance to the nearer edge of the window
            if room > depth[i]:
                best[i], depth[i] = LABELS[label], room
    return to_spans(best, offsets)


def to_spans(tags, offsets):
    spans, current = [], None
    for (a, b), tag in zip(offsets, tags):
        kind = tag[2:] if tag != "O" else None
        if kind and (tag.startswith("B-") or current is None or current[2] != kind):
            if current:
                spans.append(tuple(current))
            current = [a, b, kind]
        elif kind:
            current[1] = b
        elif current:
            spans.append(tuple(current))
            current = None
    if current:
        spans.append(tuple(current))
    return spans


def aligned_gold(row):
    _, offsets, tags = encode(row)
    return to_spans(tags, offsets)


def scores(predicted, gold):
    rows = []
    for kind in KINDS + ["all"]:
        hits = found = wanted = 0
        for p, g in zip(predicted, gold):
            p = {s for s in p if kind == "all" or s[2] == kind}
            g = {s for s in g if kind == "all" or s[2] == kind}
            hits, found, wanted = hits + len(p & g), found + len(p), wanted + len(g)
        precision = hits / found if found else float("nan")
        recall = hits / wanted if wanted else float("nan")
        f1 = 2 * precision * recall / (precision + recall) if hits else 0.0
        rows.append({"group": kind, "spans": wanted, "precision": precision,
                     "recall": recall, "F1": f1})
    return pd.DataFrame(rows)
```

Primero, el experimento que explica por qué BERT importó tanto. La misma red se ajusta dos veces con los mismos documentos, una vez a partir de los pesos de Google y otra a partir de pesos aleatorios, siempre con 300 actualizaciones de los pesos. Después lo repetimos con más y más documentos de entrenamiento.

```python
random.seed(SEED)
test_subset = test_rows.select(range(min(len(test_rows), 400)))
test_gold = [aligned_gold(row) for row in test_subset]
SIZES = [16] if SMOKE else [100, 400, 1600]  # CI runs on a slow CPU
curve = []
for size in SIZES:
    data = examples(train_rows.select(range(size)))
    for pretrained in (True, False):
        t0 = time.time()
        torch.manual_seed(SEED)
        tagger = train(new_tagger(pretrained), data, steps=10 if SMOKE else 300)
        predicted = [predict(tagger, row) for row in test_subset]
        f1 = scores(predicted, test_gold).set_index("group").loc["all", "F1"]
        start = "BERT's weights" if pretrained else "random"
        curve.append({"documents": size, "start": start, "F1": f1,
                      "minutes": (time.time() - t0) / 60})
        del tagger
        if device == "cuda":
            torch.cuda.empty_cache()
table(pd.DataFrame(curve))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">documents</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">start</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">F1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">minutes</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BERT&#x27;s weights</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.33</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.05</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.42</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">400</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BERT&#x27;s weights</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.76</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">400</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.07</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.82</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,600</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BERT&#x27;s weights</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.12</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,600</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.08</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.16</td></tr></tbody></table></div>

```python
curve_frame = pd.DataFrame(curve)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for start, color in [("BERT's weights", COLORS["enc"]), ("random", COLORS["dec"])]:
    part = curve_frame[curve_frame["start"] == start]
    ax.plot(part["documents"], part["F1"], marker="o", color=color, label=start)
ax.set_xscale("log")
ax.set_xticks(SIZES, [str(s) for s in SIZES])
ax.set_ylim(0, 1)
ax.set_title("Same network, same data: starting from pre-trained weights")
ax.set_xlabel("training documents")
ax.set_ylabel("entity F1 on the test documents")
ax.legend(frameon=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/01/es/output-13.png" alt="La red preentrenada va muy por delante desde el principio. F1 en los documentos de prueba según el número de documentos de entrenamiento, que son 100, 400 y 1600. Con los pesos de BERT sube de 0,53 a 0,64; con pesos aleatorios, de 0,05 a 0,08" loading="lazy">

Gráficos como este cambiaron en 2018 el procesamiento del lenguaje. A la red preentrenada le bastan cien documentos para acertar con exactitud alrededor de la mitad de los tramos.

La de pesos aleatorios no acierta casi ninguno, y con dieciséis veces más documentos apenas mejora. Gasta sus 300 actualizaciones en aprender que la mayoría de los tokens son `O`, mientras que la preentrenada parte de un modelo del inglés y solo tiene que aprender qué aspecto tienen en estos documentos un nombre o un IBAN.

Con muchas más actualizaciones y muchos más datos, la red de pesos aleatorios llegaría más lejos. El preentrenamiento pagó ese costo por adelantado.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

Las dos redes tienen exactamente la misma arquitectura. Los cuatro días de TPU de Google están guardados en los pesos.
</div>

Entrenemos ahora el modelo definitivo, con todos los documentos de entrenamiento:

```python
train_data = examples(train_rows)
print(f"{len(train_data):,} windows from {len(train_rows):,} documents")
t0 = time.time()
torch.manual_seed(SEED)
tagger = train(new_tagger(pretrained=True), train_data, epochs=1 if SMOKE else 2)
print(f"fine-tuned in {(time.time() - t0) / 60:.1f} min")
```

<pre class="tfs-printed" markdown="0"><code>30,142 windows from 25,948 documents
fine-tuned in 30.7 min</code></pre>

## 9. BERT contra las expresiones regulares
{: id="9-bert-against-regular-expressions"}

El rival justo es lo que un ingeniero cuidadoso escribiría primero, una expresión regular para cada cosa que tenga forma fija: correos, teléfonos, IBAN, números de tarjeta comprobados con el algoritmo de Luhn, fechas en los formatos corrientes, direcciones IP y números de la seguridad social. Para los nombres, las empresas y las direcciones no hay ninguna, porque no existe una manera honesta de escribirla.

```python
MONTHS = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
PATTERNS = {
    "EMAIL": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "PHONE": r"(?<![\w-])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?)?\d{3}[\s.-]\d{3,4}"
             r"(?:[\s.-]\d{2,4})?(?![\w-])",
    "BANK": r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,7}(?:\s?[A-Z0-9]{1,4})?\b",
    "CARD": r"\b(?:\d[ -]?){12,18}\d\b",
    "DATE": rf"\b\d{{4}}-\d{{2}}-\d{{2}}\b|\b\d{{1,2}}/\d{{1,2}}/\d{{2,4}}\b"
            rf"|\b(?:{MONTHS})[a-z]*\.? \d{{1,2}},? \d{{4}}\b"
            rf"|\b\d{{1,2}} (?:{MONTHS})[a-z]* \d{{4}}\b"
            rf"|\b\d{{1,2}}:\d{{2}}(?::\d{{2}})?(?:\s?[AP]M)?\b",
    "DIGITAL": r"\b(?:\d{1,3}\.){3}\d{1,3}\b|\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b",
    "GOV_ID": r"\b\d{3}-\d{2}-\d{4}\b",
}


def luhn(digits):
    total = 0
    for i, d in enumerate(reversed(digits)):
        d = int(d)
        if i % 2 == 1:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
    return total % 10 == 0


def regex_spans(row):
    text = row["generated_text"]
    _, offsets, _ = encode(row)
    found = []
    for kind, pattern in PATTERNS.items():
        for match in re.finditer(pattern, text):
            if kind == "CARD" and not luhn(re.sub(r"\D", "", match.group())):
                continue
            inside = [(a, b) for a, b in offsets if a >= match.start() and b <= match.end()]
            if inside:  # the same token grid as the model's predictions
                found.append((inside[0][0], inside[-1][1], kind))
    return found


test_all = test_rows
gold_all = [aligned_gold(row) for row in test_all]
t0 = time.time()
bert_found = [predict(tagger, row) for row in test_all]
seconds = time.time() - t0
regex_found = [regex_spans(row) for row in test_all]
bert_scores = scores(bert_found, gold_all).set_index("group")
regex_scores = scores(regex_found, gold_all).set_index("group")
comparison = pd.DataFrame({"spans": bert_scores["spans"],
                           "BERT F1": bert_scores["F1"],
                           "regex F1": regex_scores["F1"].where(
                               regex_scores.index.isin(list(PATTERNS) + ["all"]))})
display(table(comparison.reset_index().fillna("—")))  # no regex for that group
print(f"BERT tagged {len(test_all):,} documents in {seconds:.0f} s, "
      f"{len(test_all) / seconds:.0f} documents a second")
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">group</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spans</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BERT F1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">regex F1</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ACCOUNT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">281</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.81</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ADDRESS</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,330</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.86</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BANK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">425</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.87</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.31</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CARD</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">175</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.74</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.31</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">COMPANY</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3,606</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.78</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DATE</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6,638</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.82</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.45</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DIGITAL</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">289</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.76</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.69</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">EMAIL</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">844</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.86</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.93</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">GOV_ID</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">225</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.45</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">LOCATION</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">PERSON</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,555</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">PHONE</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">532</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19,967</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.82</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.30</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>BERT tagged 2,962 documents in 51 s, 58 documents a second</code></pre>

```python
shown_kinds = [k for k in KINDS if bert_scores.loc[k, "spans"] > 0]
x = np.arange(len(shown_kinds))
fig, ax = plt.subplots(figsize=(8.4, 3.6))
ax.bar(x - 0.2, [bert_scores.loc[k, "F1"] for k in shown_kinds], 0.4, color=COLORS["enc"],
       label="fine-tuned BERT")
regex_values = [regex_scores.loc[k, "F1"] if k in PATTERNS else 0 for k in shown_kinds]
ax.bar(x + 0.2, regex_values, 0.4, color=COLORS["data"], label="regular expressions")
ax.set_xticks(x, shown_kinds, rotation=35, ha="right")
ax.set_ylim(0, 1)
ax.set_title("Entity F1 on the test documents, by group")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/01/es/output-14.png" alt="La expresión regular solo gana en los correos. F1 de BERT con ajuste fino y de las expresiones regulares en cada grupo de los documentos de prueba. ACCOUNT, ADDRESS, COMPANY, LOCATION y PERSON tienen una sola barra, porque para ellos no se escribió ningún patrón" loading="lazy">

Mire primero los correos, porque ahí la expresión regular le gana al modelo. Una dirección de correo tiene una forma estricta, y el patrón la recorre carácter a carácter, mientras que BERT lee tokens y de vez en cuando termina un trozo antes de lo debido. En todo lo demás el modelo va por delante, y su mayor ventaja está en los datos bancarios, las tarjetas, los documentos de identidad y las fechas.

Ahí las expresiones regulares pierden por los dos lados. Se les escapa cualquier formato para el que nadie escribió un patrón, como un número de pasaporte, una cuenta sin código de país o una fecha escrita con letras, y además señalan cadenas que tienen la forma correcta y no son datos personales de nadie.

Para personas, empresas y direcciones, que son la mayor parte de los datos personales de estos documentos, no hay siquiera un patrón con el que comparar. BERT lee el contexto. Si a una cadena la precede *Full Name:*, es una persona; si a una línea la precede *Ship to*, es una dirección.

<div class="callout" markdown="1">
<p class="callout-label">En la práctica</p>

Se combinan los dos métodos. Los patrones se ocupan de las pocas formas estrictas, donde son exactos y fáciles de auditar, y el modelo, de todo lo demás.
</div>

Así trabaja el modelo con un documento de prueba que no ha visto nunca. Todo lo que encontró aparece sustituido por el nombre de su grupo:

```python
def redact(text, spans):
    out, last = [], 0
    for start, end, kind in sorted(spans):
        out.append(text[last:start])
        out.append(f"[{kind}]")
        last = end
    out.append(text[last:])
    return "".join(out)


# a test document with something of every common group in its first 1,200 characters,
# and none of the generator's unfilled template fields, such as "[Graduation Date]"
for k in range(len(test_all)):
    early = [s for s in bert_found[k] if s[1] <= 1200]
    filled = "[" not in test_all[k]["generated_text"][:1200]
    if filled and {"PERSON", "COMPANY", "ADDRESS", "DATE"} <= {s[2] for s in early}:
        break
demo, demo_spans = test_all[k], early
print(demo["document_type"])
display(highlight(demo["generated_text"][:1200], demo_spans))
print(redact(demo["generated_text"][:1200], demo_spans))
```

<pre class="tfs-printed" markdown="0"><code>Credit Application</code></pre>

<div class="tfs-table-wrap"><div style="white-space:pre-wrap;font-size:0.85em;line-height:1.55">---
Credit Application - Medical Loan

Full Name: <span style="background:#D23F572e;border-bottom:2px solid #D23F57;padding:0 2px">John Smith<sub style="color:#D23F57;font-size:0.7em"> PERSON</sub></span>
Date of Birth: <span style="background:#C27A0E2e;border-bottom:2px solid #C27A0E;padding:0 2px">01/01/1980<sub style="color:#C27A0E;font-size:0.7em"> DATE</sub></span>
Address: <span style="background:#0F8C7E2e;border-bottom:2px solid #0F8C7E;padding:0 2px">123 Maple Street, Anytown, USA<sub style="color:#0F8C7E;font-size:0.7em"> ADDRESS</sub></span>
Email: <span style="background:#5B65752e;border-bottom:2px solid #5B6575;padding:0 2px">john.smith@email.com<sub style="color:#5B6575;font-size:0.7em"> EMAIL</sub></span>
Phone: <span style="background:#5B65752e;border-bottom:2px solid #5B6575;padding:0 2px">(123) 456-7890<sub style="color:#5B6575;font-size:0.7em"> PHONE</sub></span>

Employment Information

Employer Name: <span style="background:#6A55D82e;border-bottom:2px solid #6A55D8;padding:0 2px">XYZ Corporation<sub style="color:#6A55D8;font-size:0.7em"> COMPANY</sub></span>
Address: <span style="background:#0F8C7E2e;border-bottom:2px solid #0F8C7E;padding:0 2px">456 Oak Street, Anytown, USA<sub style="color:#0F8C7E;font-size:0.7em"> ADDRESS</sub></span>
Job Title: Software Engineer
<span style="background:#C27A0E2e;border-bottom:2px solid #C27A0E;padding:0 2px">Monthly<sub style="color:#C27A0E;font-size:0.7em"> DATE</sub></span> Income: $7,500

Loan Details

Loan Amount: $25,000
Loan Purpose: Cover medical expenses for upcoming surgery

Medical Provider Information

Provider Name: <span style="background:#D23F572e;border-bottom:2px solid #D23F57;padding:0 2px">Dr. Jane Doe<sub style="color:#D23F57;font-size:0.7em"> PERSON</sub></span>
Address: <span style="background:#0F8C7E2e;border-bottom:2px solid #0F8C7E;padding:0 2px">789 Pine Street, Anytown, USA<sub style="color:#0F8C7E;font-size:0.7em"> ADDRESS</sub></span>
Phone: <span style="background:#5B65752e;border-bottom:2px solid #5B6575;padding:0 2px">(987) 654-3210<sub style="color:#5B6575;font-size:0.7em"> PHONE</sub></span>

Treatment Details

Description of Medical Services:
- Pre-surgery consultation and testing
- Complex knee surgery
- Post-surgery rehabilitation

Cost Breakdown

- Pre-surgery consultation and testing: $3,500
- Surgery: $20,000
- Rehabilitation: $1,500
- Total: $25,000

I, <span style="background:#D23F572e;border-bottom:2px solid #D23F57;padding:0 2px">John Smith<sub style="color:#D23F57;font-size:0.7em"> PERSON</sub></span>, hereby authorize the release of my medical and financial information to the necessary parties for the purpose of processing this loan application.

Signature: <span style="background:#D23F572e;border-bottom:2px solid #D23F57;padding:0 2px">John Smith<sub style="color:#D23F57;font-size:0.7em"> PERSON</sub></span>
Date: <span style="background:#C27A0E2e;border-bottom:2px solid #C27A0E;padding:0 2px">01/15/2023<sub style="color:#C27A0E;font-size:0.7em"> DATE</sub></span>

---</div></div>

<pre class="tfs-printed" markdown="0"><code>---
Credit Application - Medical Loan

Full Name: [PERSON]
Date of Birth: [DATE]
Address: [ADDRESS]
Email: [EMAIL]
Phone: [PHONE]

Employment Information

Employer Name: [COMPANY]
Address: [ADDRESS]
Job Title: Software Engineer
[DATE] Income: $7,500

Loan Details

Loan Amount: $25,000
Loan Purpose: Cover medical expenses for upcoming surgery

Medical Provider Information

Provider Name: [PERSON]
Address: [ADDRESS]
Phone: [PHONE]

Treatment Details

Description of Medical Services:
- Pre-surgery consultation and testing
- Complex knee surgery
- Post-surgery rehabilitation

Cost Breakdown

- Pre-surgery consultation and testing: $3,500
- Surgery: $20,000
- Rehabilitation: $1,500
- Total: $25,000

I, [PERSON], hereby authorize the release of my medical and financial information to the necessary parties for the purpose of processing this loan application.

Signature: [PERSON]
Date: [DATE]

---</code></pre>

Un error salta a la vista. En «Monthly Income», los ingresos mensuales, el modelo tomó *Monthly* por una fecha, porque ha visto muchas veces esa palabra al lado de fechas.

Todas estas cifras exigen dos advertencias. Los documentos de prueba salen del mismo generador que los de entrenamiento, con las mismas plantillas y los mismos hábitos, así que las cifras son un límite superior de lo que cabe esperar con documentos reales, que serán más desordenados. Y una parte de los «errores» son de la anotación, como vimos en la sección 7.

Antes de enmascarar datos reales, un modelo así necesita unos cientos de documentos reales anotados por personas y un umbral elegido para que se le escape lo menos posible, es decir, para que la exhaustividad (recall) sea alta. Un número de cuenta que se pasa por alto cuesta más que una palabra enmascarada de más.

## 10. Para qué sirve BERT todavía
{: id="10-where-bert-is-the-right-tool-today"}

Hace años que BERT perdió el primer puesto en todas las tablas de clasificación, y sigue estando en todas partes.

En los trabajos para los que se hizo, clasificar textos y etiquetar tokens, un codificador ajustado de cien millones de parámetros suele acertar tanto como un gran modelo de lenguaje al que se le pide lo mismo con un buen prompt, y sale mucho más barato. Nuestro etiquetador procesó casi tres mil documentos en menos de un minuto con una T4 gratuita, mientras que un modelo de 70 mil millones de parámetros tiene más de seiscientas veces los pesos de BERT y ha de usarlos para cada token que escribe.

BERT lee toda la entrada de una vez y contesta con una etiqueta que el programa puede usar tal cual. Un LLM escribe token a token, y de su prosa todavía hay que extraer la respuesta. Y, si no queda más remedio, BERT funciona también en una CPU.

No sirve, en cambio, para generar nada, ni para textos de más de 512 tokens que no se puedan cortar en ventanas, ni para idiomas que no vio en el preentrenamiento. Existe un BERT multilingüe para 104 idiomas, aunque en ellos rinde peor que el BERT inglés en inglés.

Su receta de entrenamiento, de 2018, también ha envejecido. La próxima lección la examina pieza por pieza y muestra cómo la cambiaron más de seis años de mejoras, de RoBERTa a ModernBERT.

Todas las lecciones de este curso terminan con la misma ficha, el pasaporte de la arquitectura, para que los modelos se puedan comparar uno al lado del otro:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/01/es/passport-light.png" width="760" alt="El pasaporte de BERT. Publicado en octubre de 2018 por Google. Tipo: codificador. Preentrenamiento: modelo de lenguaje enmascarado y predicción de la frase siguiente. Atención bidireccional y completa. Posiciones aprendidas, hasta 512. LayerNorm después de cada subcapa, activación GELU. Tamaños: base, 110 millones de parámetros, 12 capas, 768 de ancho; large, 340 millones, 24 capas, 1024 de ancho. Sirve para clasificar, etiquetar y buscar" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/01/es/passport-dark.png" width="760" alt="El pasaporte de BERT. Publicado en octubre de 2018 por Google. Tipo: codificador. Preentrenamiento: modelo de lenguaje enmascarado y predicción de la frase siguiente. Atención bidireccional y completa. Posiciones aprendidas, hasta 512. LayerNorm después de cada subcapa, activación GELU. Tamaños: base, 110 millones de parámetros, 12 capas, 768 de ancho; large, 340 millones, 24 capas, 1024 de ancho. Sirve para clasificar, etiquetar y buscar" loading="lazy">

## Fuentes
{: id="references"}

1. {:#ref-1} Nayak, P. (2019). [Understanding searches better than ever before](https://blog.google/products/search/search-language-understanding-bert/). Google, 25 de octubre de 2019. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2018). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). *NAACL 2019*. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Peters, M. E., Neumann, M., Iyyer, M., Gardner, M., Clark, C., Lee, K., & Zettlemoyer, L. (2018). [Deep contextualized word representations](https://arxiv.org/abs/1802.05365). *NAACL 2018*. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Radford, A., Narasimhan, K., Salimans, T., & Sutskever, I. (2018). [Improving language understanding by generative pre-training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf). OpenAI. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Taylor, W. L. (1953). ["Cloze procedure": a new tool for measuring readability](https://doi.org/10.1177/107769905303000401). *Journalism Quarterly*, 30(4), 415–433. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Petroni, F., Rocktäschel, T., Lewis, P., Bakhtin, A., Wu, Y., Miller, A. H., & Riedel, S. (2019). [Language models as knowledge bases?](https://arxiv.org/abs/1909.01066) *EMNLP 2019*. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Kassner, N., & Schütze, H. (2020). [Negated and misprimed probes for pretrained language models: birds can talk, but cannot fly](https://arxiv.org/abs/1911.03343). *ACL 2020*. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Kurita, K., Vyas, N., Pareek, A., Black, A. W., & Tsvetkov, Y. (2019). [Measuring bias in contextualized word representations](https://arxiv.org/abs/1906.07337). *1st Workshop on Gender Bias in Natural Language Processing*. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Clark, K., Khandelwal, U., Levy, O., & Manning, C. D. (2019). [What does BERT look at? An analysis of BERT's attention](https://arxiv.org/abs/1906.04341). *BlackboxNLP 2019*. <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Gretel (2024). [Synthetic PII finance multilingual](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual). Conjunto de datos en Hugging Face, licencia Apache 2.0. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformer-architectures-02-modernbert/">Lección 2. Cómo maduró BERT, de RoBERTa a ModernBERT →</a></p>

{% endraw %}
