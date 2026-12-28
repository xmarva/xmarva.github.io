---
layout: post
lang: es
permalink: /es/blog/2026/transformer-architectures-11-vit/
title: "Cómo lee una imagen el Vision Transformer, parche a parche"
date: 2026-11-09 20:00:00
last_updated: 2026-11-10
description: "El camino de una foto hasta sus 197 vectores, un ViT escrito desde cero, qué miran sus cabezas y una carrera contra una CNN con pocas etiquetas."
tags: [transformer-architectures, vision-transformer, vit, image-classification, dino, dinov2, eurosat, computer-vision]
categories: machine-learning
thumbnail: /assets/posts/arch/11/es/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/11/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Arquitecturas Transformer, de BERT a la difusión</strong> · lección 11 de 15 · <a href="/teaching/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-11-vision-transformer">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a11_vit.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">código en GitHub</a></p>

Durante ocho años, desde AlexNet (2012) hasta 2020, todos los clasificadores de imágenes serios fueron redes convolucionales, o CNN. La convolución lleva incorporados dos supuestos sobre las imágenes: que los píxeles vecinos están relacionados entre sí y que un patrón significa lo mismo aparezca donde aparezca. Los dos son ciertos, y gracias a ellos una CNN aprende con unos pocos miles de fotos.

En octubre de 2020 un equipo de Google Brain renunció a los dos. Tomó el codificador de la lección 1, el de BERT casi sin cambios, cortó cada imagen en cuadrados de 16×16 píxeles y se los dio a leer como si fueran palabras.

El título del artículo, *An image is worth 16x16 words*, corrige el refrán de las mil palabras y resume toda la idea. Funcionó, aunque con una condición. Para alcanzar a las CNN y después superarlas, el modelo tuvo que ver muchas más imágenes que ellas: los 303 millones de JFT-300M, una colección interna de Google.

Hoy ese mismo codificador, el *Vision Transformer* o ViT, es el ojo de casi todos los modelos que leen imágenes, desde DINOv2 hasta los modelos de visión y lenguaje de la lección 13.

Conviene aclarar una cosa antes de empezar, porque la comparación con las palabras se presta a malentendidos. Un ViT no produce *texto*. Convierte la imagen en una *secuencia de vectores*, lo mismo que una capa de embeddings obtiene de una frase, y el Transformer lee esa secuencia con la misma maquinaria que usa para las palabras, sin ningún cambio.

Un modelo de visión y lenguaje (lección 13) va un paso más allá y coloca esos vectores junto a los de los tokens de texto, a la entrada de un modelo de lenguaje. Generar imágenes a partir de un texto es el camino contrario y tiene su propia arquitectura, el Transformer de difusión de la lección 15.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/11/es/hero-light.png" width="760" alt="El camino de una foto hasta su clase dentro de un ViT. La foto de 224 por 224 se corta en una cuadrícula de 14 por 14 cuadrados de 16 píxeles; cada cuadrado se aplana en 768 números y se proyecta a un vector de 768; delante se pone un token de clase aprendido y a cada uno de los 197 vectores se le suma un vector de posición, también aprendido; la secuencia pasa por doce bloques de codificador, y el vector de salida del token de clase va a un clasificador lineal que dice qué hay en la foto" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/11/es/hero-dark.png" width="760" alt="El camino de una foto hasta su clase dentro de un ViT. La foto de 224 por 224 se corta en una cuadrícula de 14 por 14 cuadrados de 16 píxeles; cada cuadrado se aplana en 768 números y se proyecta a un vector de 768; delante se pone un token de clase aprendido y a cada uno de los 197 vectores se le suma un vector de posición, también aprendido; la secuencia pasa por doce bloques de codificador, y el vector de salida del token de clase va a un clasificador lineal que dice qué hay en la foto" loading="lazy">

**Qué vamos a hacer**

1. Llevar una foto desde los píxeles hasta la secuencia de 197 vectores que lee el codificador, paso a paso, con las dimensiones de cada tensor impresas y cada paso dibujado.
2. Escribir el ViT en PyTorch, cargarle los pesos de ViT-B/16, el de Google, y obtener lo mismo que Hugging Face.
3. Abrir el modelo entrenado y ver qué busca su primera capa en un parche, qué aprendieron sus posiciones, hasta dónde miran sus cabezas a cada profundidad y qué partes de una foto deciden la respuesta.
4. Darle imágenes de más resolución estirando los embeddings de posición, el truco de la lección 9 en dos dimensiones.
5. Mirar cómo DINO, un ViT entrenado sin una sola etiqueta, encuentra los objetos de las fotos con su atención.
6. Poner a competir, con imágenes de satélite de Europa, a un ViT preentrenado, a un ViT y una CNN entrenados desde cero y a un clasificador lineal sobre las características de DINOv2. Empezarán con cien imágenes etiquetadas y llegarán a unas quince mil.

**Qué hace falta**: una GPU para la última sección. En Kaggle, *Settings → Accelerator → GPU*; en Colab, *Runtime → Change runtime type → T4 GPU*. El notebook descarga dos versiones de ViT-B/16 (346 MB cada una), dos ViT pequeños autosupervisados (90 MB cada uno), cinco fotos de dominio público y el conjunto de datos EuroSAT (90 MB).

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
import io
import json
import math
import random
import time
import urllib.request

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Cinco fotografías
{: id="1-five-photographs"}

Las cinco salen de los archivos de la NASA, del Servicio Geológico de Estados Unidos, de la NOAA (la agencia que vigila el océano y la atmósfera) y del Servicio de Pesca y Vida Silvestre. Las hicieron empleados del Gobierno federal estadounidense, y por eso son de dominio público.

Un oso pardo atrapa un salmón en las cataratas Brooks, en Alaska; el transbordador Discovery despega; una fuente de lava brota en el Kīlauea; una orca salta frente a la costa del estado de Washington, y un colibrí rufo liba en Wyoming.

```python
PHOTOS = ["bear", "shuttle", "lava", "orca", "hummingbird"]
# 960-pixel copies of the Wikimedia Commons files listed in the References, kept in
# the course's repository because Commons limits how often one address may download
BASE = (
    "https://raw.githubusercontent.com/"
    "mlsamurai/transformer-architectures/main/assets/photos/a11"
)


def fetch_photo(name):
    data = urllib.request.urlopen(f"{BASE}/{name}.jpg").read()
    return Image.open(io.BytesIO(data)).convert("RGB")


photos = {}
for name in PHOTOS:
    photos[name] = fetch_photo(name)

fig, axes = plt.subplots(1, len(photos), figsize=(12, 2.8))
for ax, (key, photo) in zip(axes, photos.items()):
    ax.imshow(photo)
    ax.set_title(f"{key}, {photo.width}×{photo.height}", fontsize=10)
    ax.axis("off")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/es/output-01.png" alt="Las cinco fotos de la lección. Un oso pardo con un salmón en las fauces, el transbordador espacial en pleno despegue, una fuente de lava roja, una orca en el aire y un colibrí entre flores rosas; sobre cada foto, su nombre y su tamaño en píxeles" loading="lazy">

## 2. De los píxeles a la secuencia, paso a paso
{: id="2-from-pixels-to-a-sequence-step-by-step"}

El resto de la lección se apoya en esta sección. Tomamos la foto del oso y la seguimos hasta el tensor exacto que lee el codificador, con las dimensiones impresas en cada paso. Los números son los de ViT-B/16, el modelo de Google que cargaremos por el camino: parches de 16 píxeles y vectores de 768 números.

**Paso 1. Un tamaño fijo y una escala fija.** El modelo se entrenó con imágenes de 224×224, así que toda foto se lleva a ese tamaño, aunque pierda las proporciones.

Los tres canales de cada píxel, rojo, verde y azul, llegan como enteros de 0 a 255. Se dividen entre 255 y después se *normalizan*, es decir, se desplazan y se escalan para que cada canal quede más o menos entre −1 y 1. Este checkpoint usa en todos los canales una media de 0,5 y una desviación estándar de 0,5:

$$x_{c,i,j} = \frac{\text{píxel}_{c,i,j} / 255 - 0{,}5}{0{,}5}.$$

```python
SIZE, PATCH, MEAN, STD = 224, 16, 0.5, 0.5


def to_tensor(photo, size=SIZE, mean=MEAN, std=STD):
    small = photo.resize((size, size), Image.BILINEAR)
    pixels = torch.tensor(np.asarray(small), dtype=torch.float32)  # (height, width, 3)
    pixels = (
        pixels.permute(2, 0, 1) / 255
    )  # channels first: (3, height, width), from 0 to 1
    mean = torch.tensor(mean).reshape(-1, 1, 1)
    std = torch.tensor(std).reshape(-1, 1, 1)
    return (pixels - mean) / std


x = to_tensor(photos["bear"])
print("one photo as a tensor:", tuple(x.shape))
print(f"values from {x.min():.2f} to {x.max():.2f}")

fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), gridspec_kw={"width_ratios": [1, 1, 1.4]})
axes[0].imshow(photos["bear"])
axes[0].set_title(f"original, {photos['bear'].width}×{photos['bear'].height}", fontsize=10)
axes[1].imshow((x.permute(1, 2, 0) * STD + MEAN).clamp(0, 1))
axes[1].set_title("resized to 224×224", fontsize=10)
for channel, color in zip(range(3), [COLORS["dec"], COLORS["enc"], COLORS["att"]]):
    axes[2].hist(
        x[channel].flatten(), bins=60, color=color, alpha=0.6, label="RGB"[channel]
    )
axes[2].set_title("the 3 × 224 × 224 numbers after normalising", fontsize=10)
axes[2].legend(frameon=False)
axes[0].axis("off")
axes[1].axis("off")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>one photo as a tensor: (3, 224, 224)
values from -0.96 to 1.00</code></pre>

<img class="tfs-output" src="/assets/posts/arch/11/es/output-02.png" alt="La foto original, la misma aplastada hasta 224×224 y los números que recibe el modelo. El histograma de los tres canales después de normalizar va de −1 a 1 y se amontona a la derecha, en los valores claros" loading="lazy">

La foto era más ancha que alta, así que el oso adelgazó un poco. Al modelo no le importa, porque lo entrenaron con imágenes igual de aplastadas. El histograma muestra lo que recibe de verdad, 150 528 números, y la mayoría cae en el extremo claro, porque en la foto predomina el agua blanca.

**Paso 2. Cortar en parches.** En una imagen de 224×224 caben 14 × 14 = 196 cuadrados de 16×16 píxeles. Para cortarla basta con reordenar índices, sin ningún cálculo: el alto se divide en 14 filas de 16, el ancho en 14 columnas de 16, los índices de fila y de columna pasan al principio y cada cuadrado se aplana.

```python
def patchify(x, p=PATCH):
    channels, height, width = x.shape
    x = x.reshape(channels, height // p, p, width // p, p)  # (3, 14, 16, 14, 16)
    x = x.permute(
        1, 3, 0, 2, 4
    )  # (14, 14, 3, 16, 16): grid row, grid column, then the patch
    return x.reshape((height // p) * (width // p), channels * p * p)  # (196, 768)


patches = patchify(x)
print("patches:", tuple(patches.shape))
print("numbers in one patch: 3 × 16 × 16 =", 3 * PATCH * PATCH)
```

<pre class="tfs-printed" markdown="0"><code>patches: (196, 768)
numbers in one patch: 3 × 16 × 16 = 768</code></pre>

Los cuadrados van en el orden en que se lee una página, de izquierda a derecha por la fila de arriba y luego por la siguiente. Aquí está la cuadrícula sobre la foto y, a su lado, las dos primeras filas puestas en el orden en que las verá el modelo:

```python
grid = SIZE // PATCH
shown = (x.permute(1, 2, 0) * STD + MEAN).clamp(0, 1)
fig = plt.figure(figsize=(12, 4.2))
ax = fig.add_axes([0.0, 0.0, 0.32, 1.0])
ax.imshow(shown)
for k in range(1, grid):
    ax.axhline(k * PATCH - 0.5, color="white", linewidth=0.6)
    ax.axvline(k * PATCH - 0.5, color="white", linewidth=0.6)
red = COLORS["dec"]
first_rows = plt.Rectangle((-0.5, -0.5), SIZE, 2 * PATCH, fill=False, color=red, lw=2)
ax.add_patch(first_rows)
ax.set_title("a 14 × 14 grid of 16-pixel squares; the first two rows in red", fontsize=10)
ax.axis("off")
for k in range(2 * grid):
    row, col = divmod(k, grid)
    tile = shown[row * PATCH : (row + 1) * PATCH, col * PATCH : (col + 1) * PATCH]
    tile_ax = fig.add_axes(
        [0.35 + (k % grid) * 0.046, 0.62 - (k // grid) * 0.3, 0.042, 0.25]
    )
    tile_ax.imshow(tile)
    tile_ax.set_xticks([])
    tile_ax.set_yticks([])
    tile_ax.set_title(str(k), fontsize=7)
caption = "patches 0 to 27 of 196, in reading order; the sequence goes on row by row"
fig.text(0.35, 0.05, caption, fontsize=10, color=COLORS["muted"])
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/es/output-03.png" alt="La foto cortada en parches y los primeros 28 de la secuencia. A la izquierda, la cuadrícula de 14 × 14 cuadrados de 16 píxeles sobre el oso, con las dos primeras filas en rojo; a la derecha, los parches del 0 al 27 en orden de lectura" loading="lazy">

PyTorch ya trae este corte con el nombre de `unfold`, que desliza una ventana sobre la imagen y apila lo que va viendo. Si cada desplazamiento (stride) mide lo mismo que la ventana, no hay solapamientos y salen nuestros parches, en nuestro orden:

```python
unfolded = F.unfold(x[None], kernel_size=PATCH, stride=PATCH)[0].T  # (196, 768)
print("unfold against reshape, max difference:", (unfolded - patches).abs().max().item())
```

<pre class="tfs-printed" markdown="0"><code>unfold against reshape, max difference: 0.0</code></pre>

**Paso 3. Un parche son 768 números.** El parche es una imagen diminuta, 16×16 píxeles en tres canales, y el modelo la ve como un solo vector largo. Primero van los 256 valores del rojo, luego los 256 del verde y al final los 256 del azul.

Este es el parche 50, el del ojo del oso, y su vector dibujado como una tira en la que cada número es una barrita.

```python
k = 50  # row 3, column 8: the bear's eye
row, col = divmod(k, grid)
tile = shown[row * PATCH : (row + 1) * PATCH, col * PATCH : (col + 1) * PATCH]
fig = plt.figure(figsize=(12, 2.6))
ax = fig.add_axes([0.0, 0.05, 0.16, 0.85])
ax.imshow(tile, interpolation="nearest")
ax.set_title(f"patch {k}: row {row}, column {col}", fontsize=10)
ax.axis("off")
ax = fig.add_axes([0.2, 0.25, 0.79, 0.5])
greys = LinearSegmentedColormap.from_list("greys", [COLORS["ink"], COLORS["card"]])
ax.imshow(patches[k][None], aspect="auto", cmap=greys, interpolation="nearest")
for edge in [256, 512]:
    ax.axvline(edge - 0.5, color=COLORS["dec"], linewidth=1.5)
ax.set_yticks([])
ax.set_xticks([128, 384, 640], ["256 red values", "256 green values", "256 blue values"])
ax.set_title("the same patch as the 768-number vector the model reads", fontsize=10)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/es/output-04.png" alt="El parche del ojo del oso y el vector que el modelo ve en su lugar. A la izquierda, el parche 50, de la fila 3 y la columna 8, un cuadrado de 16×16 píxeles; a la derecha, sus 768 números como una tira de barras grises partida en tres, 256 valores del rojo, 256 del verde y 256 del azul" loading="lazy">

**Paso 4. El embedding del parche.** El texto entra en un Transformer a través de una tabla de embeddings. El token número 1723 selecciona la fila 1723 de una matriz.

Un parche no tiene número, pero ya *es* un vector, de 768 valores. El ViT lo multiplica por una matriz aprendida $$E$$ y le suma un término de sesgo:

$$z_i = E\,p_i + b, \qquad E \in \mathbb{R}^{D \times 768}.$$

Las dos operaciones se parecen más de lo que aparentan. Buscar la fila $$t$$ de una tabla equivale a multiplicar la tabla por un vector one-hot, todo ceros y un solo 1 en el lugar $$t$$. El ViT multiplica una matriz del mismo tipo, solo que por un vector de píxeles.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/11/es/embedding-light.png" width="760" alt="Una palabra y un parche se convierten en vectores de la misma manera. Arriba, el identificador de un token elige una fila de la tabla de embeddings, que es lo mismo que multiplicar la tabla por un vector one-hot. Abajo, un parche de 16 por 16 píxeles en tres canales se aplana en 768 números y se multiplica por una matriz aprendida, a lo que se suma un término de sesgo; sale un vector del mismo ancho que el embedding de una palabra. En los dos casos hay un vector por token, y el Transformer ya no puede saber de dónde vino" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/11/es/embedding-dark.png" width="760" alt="Una palabra y un parche se convierten en vectores de la misma manera. Arriba, el identificador de un token elige una fila de la tabla de embeddings, que es lo mismo que multiplicar la tabla por un vector one-hot. Abajo, un parche de 16 por 16 píxeles en tres canales se aplana en 768 números y se multiplica por una matriz aprendida, a lo que se suma un término de sesgo; sale un vector del mismo ancho que el embedding de una palabra. En los dos casos hay un vector por token, y el Transformer ya no puede saber de dónde vino" loading="lazy">

En el código publicado la matriz está guardada como una convolución de 768 filtros de 16×16 con desplazamiento 16. Deslizar un filtro de 16×16 a saltos de 16 es lo mismo que multiplicar cada parche por el filtro aplanado. Vamos a comprobarlo con los pesos reales.

```python
from transformers import ViTConfig, ViTForImageClassification

REPO = "google/vit-base-patch16-224"
if SMOKE:  # a small model with random weights stands in for Google's
    small = ViTConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4)
    small.intermediate_size, small.num_labels = 128, 1000
    torch.manual_seed(0)
    reference = ViTForImageClassification(small).eval()
    vit_config = small.to_dict()
    reference.save_pretrained(WORK_DIR / "vit-small")  # saved under the checkpoints' names
    hf_weights = load_file(str(WORK_DIR / "vit-small" / "model.safetensors"))
else:
    reference = ViTForImageClassification.from_pretrained(REPO).eval()
    vit_config = json.load(open(hf_hub_download(REPO, "config.json")))
    hf_weights = load_file(hf_hub_download(REPO, "model.safetensors"))
conv_weight = hf_weights[
    "vit.embeddings.patch_embeddings.projection.weight"
]  # (768, 3, 16, 16)
conv_bias = hf_weights["vit.embeddings.patch_embeddings.projection.bias"]
print("the convolution's weight:", tuple(conv_weight.shape))

E = conv_weight.reshape(
    conv_weight.shape[0], -1
)  # (768, 768): one flattened filter per row
as_matrix = patches @ E.T + conv_bias  # (196, 768)
as_conv = F.conv2d(x[None], conv_weight, conv_bias, stride=PATCH)  # (1, 768, 14, 14)
as_conv = as_conv.flatten(2)[0].T  # (196, 768)
print("patch vectors:", tuple(as_matrix.shape))
print(
    "matrix against convolution, max difference:",
    f"{(as_matrix - as_conv).abs().max():.1e}",
)
```

<pre class="tfs-printed" markdown="0"><code>the convolution&#x27;s weight: (768, 3, 16, 16)
patch vectors: (196, 768)
matrix against convolution, max difference: 9.5e-06</code></pre>

La convolución es aquí una manera rápida de escribir el producto de matrices y nada más. El ViT no tiene capas convolucionales en el sentido de una CNN, porque sus filtros nunca se solapan ni vuelven a pasar por donde ya pasaron.

**Paso 5. El token de clase y las posiciones.** Con dos añadidos, los dos aprendidos, los 196 vectores se convierten en la secuencia que lee el codificador.

Delante va un *token de clase*, un vector que el modelo aprendió y que es el mismo para todas las imágenes. No contiene ningún píxel. Su función es recoger mediante la atención, capa a capa, la información de toda la imagen, como hacía el [CLS] de BERT en la lección 1, y su salida es lo que lee el clasificador.

Después, a cada uno de los 197 vectores se le suma un *embedding de posición*, distinto para cada sitio de la cuadrícula y también aprendido, porque la atención por sí sola no tiene ninguna noción del orden.

```python
cls_token = hf_weights["vit.embeddings.cls_token"]  # (1, 1, 768)
positions = hf_weights["vit.embeddings.position_embeddings"]  # (1, 197, 768)
sequence = torch.cat([cls_token[0], as_matrix], dim=0)  # (197, 768)
sequence = sequence + positions[0]
print("class token:", tuple(cls_token.shape), " positions:", tuple(positions.shape))
print("the sequence the encoder reads:", tuple(sequence.shape))

# negative numbers in teal, positive in rose, zero white
ends = [COLORS["enc"], COLORS["card"], COLORS["dec"]]
signed = LinearSegmentedColormap.from_list("signed", ends)
fig, ax = plt.subplots(figsize=(11, 2.6))
ax.imshow(
    sequence.T[:96], aspect="auto", cmap=signed, vmin=-3, vmax=3, interpolation="nearest"
)
ax.set_xlabel("position in the sequence: 0 is the class token, 1 to 196 the patches")
ax.set_ylabel("first 96 of 768")
ax.set_title("The bear, as the encoder sees it: 197 columns of 768 numbers", fontsize=10)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>class token: (1, 1, 768)  positions: (1, 197, 768)
the sequence the encoder reads: (197, 768)</code></pre>

<img class="tfs-output" src="/assets/posts/arch/11/es/output-05.png" alt="El oso tal como lo ve el codificador. Un mapa de 197 columnas, el token de clase y los 196 parches, con los primeros 96 de los 768 números de cada vector; los positivos en rosa, los negativos en verde azulado" loading="lazy">

Ahí termina la conversión. De aquí en adelante un ViT es un codificador Transformer, el de la lección 1: doce bloques de atención y capa feed-forward (MLP), una última normalización de capa y una capa lineal sobre el vector de salida del token de clase.

¿De verdad hacen falta las posiciones? La atención compara cada vector con todos los demás y suma los resultados, así que sin posiciones el codificador no puede distinguir un parche de la esquina del mismo parche en el centro.

Se puede ver con un experimento. Barajamos los 196 parches, como si recortáramos la foto y echáramos los trozos en una bolsa, y lo hacemos dos veces, con las posiciones que aprendió el modelo y sin ninguna. Para eso necesitamos la función `encode`, que es el propio codificador, así que antes hay que escribirlo.

## 3. El ViT en PyTorch
{: id="3-the-vit-in-pytorch"}

En el bloque del codificador la normalización de capa va *antes* de la atención y antes de la capa feed-forward, como en GPT-2 y en casi todos los modelos posteriores; en BERT iba después. La capa feed-forward se ensancha hasta 3072 con una GELU, igual que en BERT. La atención guarda sus pesos si se le pide, porque nos harán falta para los dibujos de la sección 4.

```python
class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads, self.head_dim = heads, d // heads
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(d, d)
        self.value = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.keep = False
        self.weights = None

    def forward(self, x):
        b, n, d = x.shape
        q = self.query(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        if self.keep:  # the slow way, to see the weights
            weights = (q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)).softmax(-1)
            self.weights = weights.detach()
            out = weights @ v
        else:
            out = F.scaled_dot_product_attention(q, k, v)
        return self.out(out.transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    def __init__(self, d, heads, hidden, eps):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, eps=eps)
        self.attn = Attention(d, heads)
        self.norm2 = nn.LayerNorm(d, eps=eps)
        self.fc1 = nn.Linear(d, hidden)
        self.fc2 = nn.Linear(hidden, d)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
```

El modelo son los cinco pasos de la sección 2 seguidos de los bloques. `tokens` arma la secuencia y `encode` hace pasar por los bloques una secuencia cualquiera, que es lo que pide el experimento de los parches barajados.

```python
class ViT(nn.Module):
    def __init__(self, c, classes, image_size=None):
        super().__init__()
        d, p = c["hidden_size"], c["patch_size"]
        grid = (image_size or c["image_size"]) // p
        eps = c.get("layer_norm_eps", 1e-6)
        self.patch_embed = nn.Conv2d(3, d, kernel_size=p, stride=p)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, grid * grid + 1, d))
        heads, hidden = c["num_attention_heads"], c["intermediate_size"]
        self.blocks = nn.ModuleList(
            [Block(d, heads, hidden, eps) for _ in range(c["num_hidden_layers"])]
        )
        self.norm = nn.LayerNorm(d, eps=eps)
        self.head = nn.Linear(d, classes)

    def tokens(self, pixels):
        x = self.patch_embed(pixels).flatten(2).transpose(1, 2)  # (batch, 196, d)
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], dim=1)  # (batch, 197, d)
        return x + self.pos

    def encode(self, x):
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, pixels):
        return self.head(self.encode(self.tokens(pixels))[:, 0])
```

Google puso a los pesos otros nombres, y una función los cambia por los nuestros. Servirá para todos los checkpoints de ViT de esta lección.

```python
def rename(state):
    short = {
        "embeddings.patch_embeddings.projection": "patch_embed",
        "embeddings.cls_token": "cls",
        "embeddings.position_embeddings": "pos",
        "layernorm": "norm",
        "classifier": "head",
    }
    inside = {
        "attention.attention.": "attn.",
        "attention.output.dense": "attn.out",
        "layernorm_before": "norm1",
        "layernorm_after": "norm2",
        "intermediate.dense": "fc1",
        "output.dense": "fc2",
    }
    out = {}
    for key, value in state.items():
        key = key.removeprefix("vit.")
        if key.startswith("pooler."):
            continue  # a layer this checkpoint's classifier never used
        if key.startswith("encoder.layer."):
            number, rest = key.removeprefix("encoder.layer.").split(".", 1)
            for theirs, ours in inside.items():
                rest = rest.replace(theirs, ours)
            out[f"blocks.{number}.{rest}"] = value
            continue
        for theirs, ours in short.items():
            if key.startswith(theirs):
                key = ours + key[len(theirs) :]
        out[key] = value
    return out
```

Comparamos nuestro modelo con el de Hugging Face, que ya cargamos en la sección 2, y les damos a los dos las cinco fotos a la vez.

```python
labels = {int(k): v.split(",")[0] for k, v in vit_config["id2label"].items()}
vit = ViT(vit_config, len(labels))
vit.load_state_dict(rename(hf_weights), strict=True)
vit.eval()

batch = torch.stack([to_tensor(photo) for photo in photos.values()])
with torch.no_grad():
    ours = vit(batch)
    theirs = reference(pixel_values=batch).logits
print("batch:", tuple(batch.shape), " logits:", tuple(ours.shape))
print("max difference from Hugging Face:", f"{(ours - theirs).abs().max().item():.1e}")
```

<pre class="tfs-printed" markdown="0"><code>batch: (5, 3, 224, 224)  logits: (5, 1000)
max difference from Hugging Face: 0.0e+00</code></pre>

Coinciden hasta el último bit, porque son las mismas operaciones en el mismo orden. Ahora sí, el experimento de los parches barajados que dejamos pendiente en la sección 2.

```python
torch.manual_seed(SEED)
order = torch.randperm(grid * grid)


def predict(with_positions, shuffled):
    x = vit.patch_embed(batch).flatten(2).transpose(1, 2)
    if shuffled:
        x = x[:, order]
    x = torch.cat([vit.cls.expand(len(batch), -1, -1), x], dim=1)
    if with_positions:
        x = x + vit.pos
    with torch.no_grad():
        probs = vit.head(vit.encode(x)[:, 0]).softmax(-1)
    return probs


rows = []
for with_positions in [True, False]:
    for shuffled in [False, True]:
        probs = predict(with_positions, shuffled)
        row = {"positions": "learned" if with_positions else "removed"}
        row["patches"] = "shuffled" if shuffled else "in order"
        for name, p in zip(photos, probs):
            row[name] = f"{labels[p.argmax().item()]} {p.max().item():.0%}"
        rows.append(row)
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">positions</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">patches</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">bear</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">shuttle</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">lava</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">orca</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">hummingbird</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">learned</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">in order</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">brown bear 100%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">space shuttle 100%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">volcano 100%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">killer whale 100%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">hummingbird 100%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">learned</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">shuffled</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">brown bear 83%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">projectile 58%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">volcano 100%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">kite 26%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">hummingbird 28%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">removed</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">in order</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">golden retriever 50%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">honeycomb 65%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">volcano 43%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">black stork 14%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">bulbul 18%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">removed</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">shuffled</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">golden retriever 50%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">honeycomb 65%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">volcano 43%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">black stork 14%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">bulbul 18%</td></tr></tbody></table></div>

La tabla dice dos cosas. Sin posiciones, los parches ordenados y los barajados dan respuestas *idénticas* hasta la última cifra. Como nada indica dónde va cada parche, para el codificador la imagen es una bolsa de cuadrados, y en una bolsa no hay orden. Ese modelo, además, se equivoca con casi todas las fotos, porque aprendió a apoyarse en unas posiciones que le hemos quitado.

Con posiciones, barajar los parches perjudica a unas fotos y a otras no. El pelaje del oso y el rojo de la lava se reconocen en cualquier orden, mientras que un transbordador cortado en pedazos parece un proyectil cualquiera (`projectile`) y la orca barajada pasa a ser `kite`, que en ImageNet es un milano, el ave rapaz.

Naseer y sus colegas mostraron en 2021 que los ViT funcionan sorprendentemente bien aunque se baraje la imagen. El motivo se ve en la tabla. Buena parte de lo que identifica un objeto cabe dentro de los propios parches.

Y estas son las respuestas del modelo con las fotos intactas, las cinco primeras para cada una:

```python
probs = ours.softmax(-1)
fig, axes = plt.subplots(
    2, len(photos), figsize=(13, 4.8), gridspec_kw={"height_ratios": [1.2, 1]}
)
for k, photo in enumerate(photos.values()):
    axes[0, k].imshow(photo.resize((SIZE, SIZE)))
    axes[0, k].axis("off")
    top = probs[k].topk(5)
    names = [labels[i.item()][:18] for i in top.indices][::-1]
    axes[1, k].barh(names, top.values.flip(0).numpy(), color=COLORS["att"])
    axes[1, k].set_xlim(0, 1)
    axes[1, k].tick_params(labelsize=8)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/es/output-06.png" alt="El modelo acierta las cinco fotos y casi no duda. Oso pardo, transbordador, volcán, orca y colibrí reciben una probabilidad cercana a uno; las cuatro opciones siguientes, como el oso negro o el misil, se quedan casi en cero" loading="lazy">

## 4. Qué aprendió el modelo
{: id="4-what-the-model-learned"}

**La primera capa.** Los 768 filtros del embedding de parches son 768 imágenes diminutas, y cada una es un patrón con el que el modelo compara el parche.

Sus componentes principales, es decir, las direcciones en las que más varían los filtros, muestran qué clase de patrones son. En el artículo del ViT aparece este mismo dibujo, hecho con su modelo grande.

```python
filters = vit.patch_embed.weight.detach().reshape(vit.patch_embed.weight.shape[0], -1)
centered = filters - filters.mean(dim=0)
_, _, directions = torch.linalg.svd(centered, full_matrices=False)
n_show = min(28, directions.shape[0])
fig, axes = plt.subplots(4, 7, figsize=(8.4, 4.8))
for k, ax in enumerate(axes.flat):
    ax.axis("off")
    if k >= n_show:
        continue
    picture = directions[k].reshape(3, PATCH, PATCH).permute(1, 2, 0)
    picture = (picture - picture.min()) / (picture.max() - picture.min())
    ax.imshow(picture, interpolation="nearest")
fig.suptitle("The 28 main directions of ViT-B/16's patch filters", fontsize=11)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/es/output-07.png" alt="Las 28 direcciones principales de los filtros de parches de ViT-B/16. Hay manchas de color, pares de colores opuestos, como verde y magenta o azul y naranja, bordes y puntos en varias orientaciones y texturas más finas" loading="lazy">

Aparecen manchas de color, pares de colores opuestos, bordes y puntos en todas las orientaciones, y también texturas finas. Es casi el mismo repertorio que el de la primera capa de una CNN, que también aprende detectores de bordes y de colores. Nadie los puso ahí. Surgen en el entrenamiento, porque son útiles para describir un cuadrado de 16×16 de una imagen natural.

**Las posiciones.** Cada uno de los 196 embeddings de posición es un vector de 768 números que el modelo aprendió sin que nadie le insinuara que los parches forman una cuadrícula. Comparamos cada posición con todas las demás por similitud del coseno y dibujamos el resultado como un mapa pequeño, saltándonos una fila y una columna de cada dos para que sea legible:

```python
pos = vit.pos[0, 1:].detach()
similarity = F.cosine_similarity(pos[:, None], pos[None], dim=-1)
similarity = similarity.reshape(grid, grid, grid, grid)
step = 2  # every second row and column, so that the maps stay readable
picked = list(range(0, grid, step))
fig, axes = plt.subplots(len(picked), len(picked), figsize=(7.6, 7.6))
for a, i in enumerate(picked):
    for b, j in enumerate(picked):
        axes[a, b].imshow(
            similarity[i, j], cmap=signed, vmin=-1, vmax=1, interpolation="nearest"
        )
        axes[a, b].set_xticks([])
        axes[a, b].set_yticks([])
fig.suptitle(
    "Each map: one grid position against all 196, by cosine similarity", fontsize=11
)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/es/output-08.png" alt="Cada mapa compara una posición de la cuadrícula con las 196. Son 7 por 7 mapas pequeños; en cada uno, el rosa más intenso está en el lugar de esa posición, y de él salen una franja horizontal y otra vertical, la fila y la columna" loading="lazy">

Cada mapa es más intenso justo donde está su posición, con un halo alrededor y franjas rosas a lo largo de su fila y de su columna.

El modelo recibió una lista de 196 casillas, en una sola dimensión, y redescubrió la cuadrícula de dos dimensiones, porque saber qué parches son vecinos y cuáles comparten fila o columna ayuda a clasificar. Los autores del ViT probaron también embeddings de posición pensados para dos dimensiones y no ganaron nada. Este dibujo explica por qué.

**Hasta dónde miran las cabezas.** La *distancia media de atención* de una cabeza es la distancia en píxeles entre un parche y los parches a los que atiende, promediada con los pesos de atención. Si la cabeza mira a sus vecinos, la distancia es pequeña; si abarca la imagen entera, es grande.

```python
for block in vit.blocks:
    block.attn.keep = True
with torch.no_grad():
    vit(batch)
centres = (
    torch.stack(
        torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij"), dim=-1
    )
    .reshape(-1, 2)
    .float()
    * PATCH
)
pixels_apart = torch.cdist(centres, centres)  # (196, 196)
distance = []
for block in vit.blocks:
    w = block.attn.weights[:, :, 1:, 1:]  # patches to patches, without the class token
    w = w / w.sum(-1, keepdim=True)
    distance.append((w * pixels_apart).sum(-1).mean(dim=(0, 2)))  # one number per head
distance = torch.stack(distance)  # (layers, heads)

fig, ax = plt.subplots(figsize=(7, 3.6))
for layer in range(distance.shape[0]):
    ax.scatter(
        [layer] * distance.shape[1], distance[layer], s=18, color=COLORS["att"], alpha=0.8
    )
ax.set_xlabel("layer")
ax.set_ylabel("mean attention distance, pixels")
ax.set_title("Every dot is one head, averaged over the five photos")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/es/output-09.png" alt="Las cabezas de las primeras capas se reparten entre lo cercano y lo lejano, y las de las últimas miran todas lejos. Cada punto es una cabeza, promediada sobre las cinco fotos; en las primeras capas la distancia media va desde menos de 20 hasta más de 110 píxeles, y en la última todas están cerca de 120" loading="lazy">

En las primeras capas hay de todo. Unas cabezas miran sobre todo a su alrededor, a uno o dos parches de distancia, como una convolución. Otras cruzan ya la imagen de lado a lado, algo que una CNN solo consigue después de muchas capas.

En las últimas, todas miran lejos. El artículo del ViT describe el mismo reparto, que es la señal más clara de que el modelo aprendió por su cuenta la localidad que una CNN lleva incorporada, y de que aprendió también a prescindir de ella donde no ayuda.

**Qué decide la respuesta.** La atención del token de clase a los parches muestra qué información fue recogiendo, pero una sola capa dice poco, porque en cada una el token se mezcla con todo lo demás.

El *attention rollout* (Abnar y Zuidema, 2020) tiene en cuenta todas las capas. En cada una promedia las matrices de atención de las cabezas y mezcla el resultado a partes iguales con la matriz identidad, que representa la conexión residual. Después multiplica entre sí las matrices de todas las capas y lee en el producto la fila del token de clase.

```python
n = batch.shape[0]
rollout = torch.eye(grid * grid + 1).repeat(n, 1, 1)
for block in vit.blocks:
    a = block.attn.weights.mean(dim=1)  # (photos, 197, 197), averaged over heads
    a = 0.5 * a + 0.5 * torch.eye(grid * grid + 1)  # the residual path
    a = a / a.sum(-1, keepdim=True)
    rollout = a @ rollout
    block.attn.keep = False
maps = rollout[:, 0, 1:].reshape(n, grid, grid)

violet = to_rgb(COLORS["att"])
# from clear to violet, laid over the photo
glow = LinearSegmentedColormap.from_list("glow", [(*violet, 0.0), (*violet, 0.9)])
fig, axes = plt.subplots(1, n, figsize=(13, 2.9))
for k, photo in enumerate(photos.values()):
    heat = (maps[k] / maps[k].max()).numpy()
    axes[k].imshow(photo.resize((SIZE, SIZE)).convert("L"), cmap=greys, alpha=0.75)
    axes[k].imshow(
        heat, cmap=glow, extent=(0, SIZE, SIZE, 0), interpolation="bilinear"
    )
    axes[k].set_title(labels[ours[k].argmax().item()], fontsize=10)
    axes[k].axis("off")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/es/output-10.png" alt="La respuesta del modelo se apoya en el objeto de cada foto. Las cinco fotos en gris con el rollout en violeta; las zonas más intensas caen sobre la cabeza del oso y el salmón, el transbordador, el cuerpo de la orca y el colibrí, y en la foto del volcán se reparten más" loading="lazy">

El violeta señala la cabeza del oso y el salmón, el transbordador sin su estela, el cuerpo de la orca, el colibrí. Al modelo nunca le dijeron dónde están los objetos, y aun así su respuesta se apoya en ellos.

El rollout es una herramienta tosca, un producto de promedios que ignora las capas feed-forward, pero cuesta poco y a menudo acierta con el lugar donde hay que mirar.

## 5. Una imagen más grande y las posiciones estiradas
{: id="5-a-bigger-image-and-stretched-positions"}

Cuantos más píxeles tiene un objeto, mejor se reconoce, así que los autores del ViT hicieron el ajuste fino de sus modelos a 384×384. Con los mismos parches de 16 píxeles la cuadrícula pasa a ser de 24 × 24 y la secuencia, de 577 tokens.

Al embedding de parches y al codificador no les afecta, porque trabajan con cualquier número de tokens. Lo único que hay que cambiar son los embeddings de posición, que se aprendieron para una cuadrícula de 14 × 14.

El artículo hace lo mismo que la lección 9, solo que en dos dimensiones, y los *interpola*. Toma los 196 vectores como si fueran una imagen de 14 × 14 con 768 canales y le cambia el tamaño.

```python
def stretch_positions(pos, new_grid):
    cls_pos, grid_pos = pos[:, :1], pos[:, 1:]
    old_grid = int(grid_pos.shape[1] ** 0.5)
    d = grid_pos.shape[-1]
    grid_pos = grid_pos.reshape(1, old_grid, old_grid, d).permute(
        0, 3, 1, 2
    )  # (1, d, 14, 14)
    grid_pos = F.interpolate(
        grid_pos, size=(new_grid, new_grid), mode="bicubic", align_corners=False
    )
    grid_pos = grid_pos.permute(0, 2, 3, 1).reshape(1, new_grid * new_grid, d)
    return torch.cat([cls_pos, grid_pos], dim=1)


BIG = 384
big = ViT(vit_config, len(labels), image_size=BIG)
weights = rename(hf_weights)
weights["pos"] = stretch_positions(weights["pos"], BIG // PATCH)
big.load_state_dict(weights, strict=True)
big.eval()
big_batch = torch.stack([to_tensor(photo, size=BIG) for photo in photos.values()])
with torch.no_grad():
    big_probs = big(big_batch).softmax(-1)
print("tokens at 224:", grid * grid + 1, " at 384:", (BIG // PATCH) ** 2 + 1)
for k, name in enumerate(photos):
    small_answer = f"{labels[probs[k].argmax().item()]} {probs[k].max():.0%}"
    big_answer = f"{labels[big_probs[k].argmax().item()]} {big_probs[k].max():.0%}"
    print(f"{name:12} 224: {small_answer:28} 384: {big_answer}")
```

<pre class="tfs-printed" markdown="0"><code>tokens at 224: 197  at 384: 577
bear         224: brown bear 100%              384: brown bear 100%
shuttle      224: space shuttle 100%           384: space shuttle 100%
lava         224: volcano 100%                 384: volcano 100%
orca         224: killer whale 100%            384: killer whale 100%
hummingbird  224: hummingbird 100%             384: hummingbird 100%</code></pre>

Sin un solo paso de entrenamiento, el modelo lee casi el triple de parches y sigue reconociendo todas las fotos, tan seguro de sí mismo como antes.

Claro que estas fotos son fáciles. Las posiciones estiradas se parecen a las que el modelo conoció, pero no son iguales, y con imágenes más difíciles compensa un ajuste fino breve en el tamaño nuevo, que es lo que hicieron los autores del ViT.

La resolución se paga con una secuencia más larga, y el costo de la atención crece con el cuadrado de la longitud. El tamaño del parche fija el precio:

```python
cost = []
d, layers = vit_config["hidden_size"], vit_config["num_hidden_layers"]
for size in [224, 384, 512]:
    for p in [32, 16, 14, 8]:
        n_tokens = (size // p) ** 2 + 1
        linear = (
            layers * n_tokens * 12 * d * d * 2
        )  # projections and the MLP, two flops a weight
        attention = layers * 2 * n_tokens * n_tokens * d * 2  # scores and the weighted sum
        cost.append(
            {
                "image": size,
                "patch": p,
                "tokens": n_tokens,
                "GFLOPs": (linear + attention) / 1e9,
                "attention's share": attention / (linear + attention),
            }
        )
table(pd.DataFrame(cost), digits=2)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">image</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">patch</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">GFLOPs</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">attention&#x27;s share</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">224</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">224</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">197</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34.89</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.04</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">224</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">257</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">46.09</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.05</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">224</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">785</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">156.06</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">384</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">145</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25.41</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.03</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">384</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">577</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">110.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.11</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">384</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">730</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">143.65</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">384</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,305</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">587.41</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.33</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">257</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">46.09</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.05</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,025</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">212.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.18</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,297</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">282.33</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.22</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,097</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,314.73</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.47</td></tr></tbody></table></div>

Con 224 píxeles y parches de 16, la atención es una parte pequeña del trabajo. Con 512 píxeles y parches de 8 se acerca a la mitad, y su proporción sigue subiendo con cada aumento.

Por eso los codificadores de visión de los modelos de chat actuales cortan antes la imagen en trozos grandes, y por eso sus parches son de 14 o de 16 píxeles y no bajan de ahí. Cada vez que el lado del parche se reduce a la mitad, la secuencia se cuadruplica.

## 6. Una atención que encuentra objetos sin etiquetas
{: id="6-attention-that-finds-objects-without-labels"}

Todo lo que hemos visto hasta aquí se aprendió con etiquetas, las clases de ImageNet. En 2021 Mathilde Caron y sus colegas de Facebook AI entrenaron varios ViT *sin* ninguna, por autodestilación. El modelo alumno mira un recorte pequeño de una foto y aprende a responder lo mismo que responde el maestro ante un recorte grande. El maestro es una copia del propio alumno que se va actualizando despacio.

Llamaron DINO al método y observaron algo que nadie había buscado. La atención del token de clase en la última capa dibujaba el contorno de los objetos de la foto, es decir, el modelo había aprendido a segmentar sin ver jamás una segmentación.

El ViT pequeño de DINO, con parches de 8 píxeles, tiene la misma arquitectura que el nuestro con otras dimensiones, así que sus pesos se cargan en la clase que ya hemos escrito. Se entrenó con la normalización habitual de ImageNet, que tiene una media y una desviación distintas para cada canal.

```python
DINO = "facebook/dino-vits8"
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
if SMOKE:
    dino_config = {**vit_config, "patch_size": 8, "num_attention_heads": 4}
    dino = ViT(dino_config, 1)
else:
    dino_config = json.load(open(hf_hub_download(DINO, "config.json")))
    dino = ViT(dino_config, 1)
    dino_state = rename(load_file(hf_hub_download(DINO, "model.safetensors")))
    missing = dino.load_state_dict(dino_state, strict=False)
    print("only the classifier is missing:", missing.missing_keys)
dino.eval()

dino_batch = []
for photo in photos.values():
    dino_batch.append(to_tensor(photo, mean=IMAGENET_MEAN, std=IMAGENET_STD))
dino_batch = torch.stack(dino_batch)
last = dino.blocks[-1].attn
last.keep = True
with torch.no_grad():
    dino.encode(dino.tokens(dino_batch))
last.keep = False
side = SIZE // dino_config["patch_size"]
heads = last.weights[:, :, 0, 1:].reshape(
    len(photos), -1, side, side
)  # (photos, heads, 28, 28)
print("one map per head:", tuple(heads.shape))
```

<pre class="tfs-printed" markdown="0"><code>only the classifier is missing: [&#x27;head.weight&#x27;, &#x27;head.bias&#x27;]
one map per head: (5, 6, 28, 28)</code></pre>

```python
shades = LinearSegmentedColormap.from_list("shades", [COLORS["card"], COLORS["att"]])
show = ["bear", "shuttle", "orca", "hummingbird"]
fig, axes = plt.subplots(len(show), heads.shape[1] + 1, figsize=(13, 2.1 * len(show)))
for r, name in enumerate(show):
    k = list(photos).index(name)
    axes[r, 0].imshow(photos[name].resize((SIZE, SIZE)))
    for h in range(heads.shape[1]):
        axes[r, h + 1].imshow(heads[k, h], cmap=shades, interpolation="nearest")
        if r == 0:
            axes[r, h + 1].set_title(f"head {h}", fontsize=10)
    for ax in axes[r]:
        ax.axis("off")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/es/output-11.png" alt="Las seis cabezas de la última capa de DINO, cada una con su mapa de atención. En las filas, el oso, el transbordador, la orca y el colibrí; en las columnas, las cabezas de la 0 a la 5. Casi todas siguen la silueta del animal o de la nave, y la cabeza 1 se esparce por el fondo" loading="lazy">

La mayoría de las cabezas de la última capa encontró un objeto y trazó su contorno en una cuadrícula de celdas de 8 píxeles. Se distinguen el cuerpo y las aletas de la orca contra el mar, el transbordador y el borde de su estela, la cabeza del oso y el salmón.

Cada cabeza se ocupa de partes distintas, y una o dos miran más bien el fondo. Al modelo nunca le enseñaron una etiqueta, un recuadro ni una máscara. Separar una cosa de su fondo le resultó útil para emparejar recortes de la misma foto, y la atención aprendió a hacerlo.

DINOv2, que Meta entrenó en 2023 con 142 millones de imágenes escogidas, es la misma idea a gran escala, y hoy muchos sistemas de visión parten de sus características. En la sección siguiente las usaremos.

## 7. El uso del suelo visto desde la órbita, con pocas etiquetas
{: id="7-land-use-from-orbit-with-few-labels"}

EuroSAT reúne 27 000 imágenes de los satélites Sentinel-2, que la Agencia Espacial Europea opera para Copernicus, el programa de observación de la Tierra de la Unión Europea. Cada una tiene 64×64 píxeles, abarca un cuadrado de 640 metros de lado y pertenece a una de las diez clases de uso del suelo: cultivos, bosques, pastos, carreteras, industria, viviendas, ríos, lagos y dos más.

Helber y sus colegas publicaron la colección en 2019 con licencia MIT. Es una buena prueba para el punto débil del ViT, con imágenes que no se parecen en nada a las de ImageNet y una cantidad de etiquetas que podemos reducir a voluntad.

```python
EUROSAT = "hf://datasets/timm/eurosat-rgb/data/{}-00000-of-00001.parquet"


def load_split(split, limit=None):
    frame = pd.read_parquet(EUROSAT.format(split))
    if limit:
        frame = frame.groupby("label").head(limit)
    images = []
    for record in frame["image"]:
        images.append(np.asarray(Image.open(io.BytesIO(record["bytes"])).convert("RGB")))
    images = torch.tensor(np.stack(images)).permute(0, 3, 1, 2)  # (n, 3, 64, 64), uint8
    names = [i.split("_")[0] for i in frame["image_id"]]
    return images, torch.tensor(frame["label"].values), names


train_images, train_labels, train_names = load_split("train", 30 if SMOKE else None)
test_images, test_labels, _ = load_split("test", 10 if SMOKE else None)
classes = {}
for label, name in zip(train_labels.tolist(), train_names):
    classes[label] = name
classes = [classes[k] for k in sorted(classes)]
print("train:", tuple(train_images.shape), " test:", tuple(test_images.shape))
print("classes:", ", ".join(classes))

fig, axes = plt.subplots(2, 10, figsize=(13, 3))
for c in range(10):
    picks = (train_labels == c).nonzero()[:2, 0]
    for r, i in enumerate(picks.tolist()):
        axes[r, c].imshow(train_images[i].permute(1, 2, 0))
        axes[r, c].axis("off")
    axes[0, c].set_title(classes[c], fontsize=8)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>train: (16200, 3, 64, 64)  test: (5400, 3, 64, 64)
classes: AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake</code></pre>

<img class="tfs-output" src="/assets/posts/arch/11/es/output-12.png" alt="Dos imágenes de satélite de cada una de las diez clases de EuroSAT. De izquierda a derecha, cultivo anual, bosque, vegetación herbácea, carretera, industria, pasto, cultivo permanente, viviendas, río y mar o lago; varias clases son manchas verdes o azuladas casi iguales a simple vista" loading="lazy">

Los concursantes son cuatro, y cada uno se entrena con 10, con 100 y con 1620 imágenes etiquetadas por clase (la mitad de las clases no llega a tantas, y entonces se usan todas las que hay):

1. **ViT-B/16 preentrenado** con los 14 millones de imágenes de ImageNet-21k. Tomamos el checkpoint *anterior* a que aprendiera las 1000 clases de ImageNet y lo ajustamos entero. Las imágenes de 64 píxeles se amplían a 224.
2. **Un ViT pequeño desde cero**, con seis bloques de ancho 192 y parches de 8 píxeles, de modo que una imagen de 64 píxeles de lado da 64 parches.
3. **Una CNN pequeña desde cero**, con más o menos los mismos parámetros en cuatro bloques de convoluciones. Conserva el sesgo inductivo al que renunció el ViT, es decir, los dos supuestos del principio.
4. **Una sonda lineal (linear probe) sobre DINOv2.** El DINOv2 pequeño, congelado, convierte cada imagen en un vector, y encima se entrena solo un clasificador lineal. El entrenamiento no toca los píxeles.

Los tres primeros reciben el mismo aumento de datos, volteos aleatorios y giros de un cuarto de vuelta, que no cambian nada de lo que hay en la imagen. Visto desde el satélite, un bosque no tiene arriba ni abajo. Para DINOv2 las características se calculan una sola vez, con las imágenes tal cual.

```python
def augment(images):
    flip = torch.rand(len(images), device=images.device) < 0.5
    images = torch.where(flip[:, None, None, None], images.flip(-1), images)
    turns = random.randint(0, 3)
    return torch.rot90(images, turns, dims=(-2, -1))


def normalise(images, size, mean, std):
    x = images.float() / 255
    if size != x.shape[-1]:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    mean = torch.tensor(mean, device=x.device).reshape(1, -1, 1, 1)
    std = torch.tensor(std, device=x.device).reshape(1, -1, 1, 1)
    return (x - mean) / std


class SmallCNN(nn.Module):
    def __init__(self, classes, width=64):
        super().__init__()
        layers = []
        channels = 3
        for k in range(4):
            out = width * 2 ** min(k, 2)
            layers += [
                nn.Conv2d(channels, out, 3, padding=1),
                nn.BatchNorm2d(out),
                nn.GELU(),
            ]
            layers += [nn.Conv2d(out, out, 3, padding=1), nn.BatchNorm2d(out), nn.GELU()]
            layers += [nn.MaxPool2d(2)]
            channels = out
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(channels, classes)

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(-2, -1)))


SMALL_VIT = {
    "hidden_size": 192,
    "num_hidden_layers": 6,
    "num_attention_heads": 3,
    "intermediate_size": 768,
    "patch_size": 8,
    "image_size": 64,
}
for name, net in [("small ViT", ViT(SMALL_VIT, 10)), ("small CNN", SmallCNN(10))]:
    print(f"{name}: {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters")
```

<pre class="tfs-printed" markdown="0"><code>small ViT: 2.7M parameters
small CNN: 2.3M parameters</code></pre>

El mismo bucle entrena a los tres. Cuenta pasos en lugar de épocas, de modo que el conjunto más pequeño se ve muchísimas veces y el más grande bastantes menos. En la GPU trabaja con números de 16 bits y con un escalador de la pérdida (loss scaler), que evita que los gradientes pequeños se queden en cero.

```python
def train(model, images, labels, size, mean, std, steps, lr, batch_size=64):
    model = model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, lr, total_steps=steps, pct_start=0.1
    )
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    images, labels = images.to(device), labels.to(device)
    for _ in range(steps):
        pick = torch.randint(0, len(images), (batch_size,), device=device)
        x = normalise(augment(images[pick]), size, mean, std)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            loss = F.cross_entropy(model(x), labels[pick])
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
    return model


@torch.no_grad()
def predict_all(model, images, size, mean, std, batch_size=256):
    model.eval()
    out = []
    for a in range(0, len(images), batch_size):
        x = normalise(images[a : a + batch_size].to(device), size, mean, std)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            out.append(model(x).float().argmax(-1).cpu())
    return torch.cat(out)


def subset(per_class):
    keep = []
    for c in range(10):
        keep += (train_labels == c).nonzero()[:per_class, 0].tolist()
    return train_images[keep], train_labels[keep]
```

DINOv2 viene de la biblioteca transformers. Le añade a la receta del ViT algunos detalles, como *layer scale* y los parches de 14 píxeles, y aquí solo hace de extractor de características congelado. El vector de una imagen une el token de clase con la media de los tokens de sus parches, y la capa lineal que va encima se entrena con AdamW, que en cada paso ve todos los ejemplos a la vez.

```python
from transformers import AutoModel, Dinov2Config, Dinov2Model

if SMOKE:
    dinov2 = Dinov2Model(
        Dinov2Config(
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
            patch_size=14,
            image_size=56,
        )
    )
    dinov2_size = 56
else:
    dinov2 = AutoModel.from_pretrained("facebook/dinov2-small")
    dinov2_size = 224
dinov2 = dinov2.to(device).eval()


@torch.no_grad()
def dinov2_features(images, batch_size=256):
    out = []
    for a in range(0, len(images), batch_size):
        x = normalise(
            images[a : a + batch_size].to(device), dinov2_size, IMAGENET_MEAN, IMAGENET_STD
        )
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            hidden = dinov2(pixel_values=x).last_hidden_state.float()
        out.append(torch.cat([hidden[:, 0], hidden[:, 1:].mean(1)], dim=-1).cpu())
    return torch.cat(out)


train_features = dinov2_features(train_images)
test_features = dinov2_features(test_images)
print("one tile as a DINOv2 vector:", tuple(train_features.shape[1:]))


def linear_probe(features, labels, steps=500):
    mean, std = features.mean(0), features.std(0) + 1e-6
    probe = nn.Linear(features.shape[1], 10)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=1e-3)
    x = (features - mean) / std
    for _ in range(steps):
        loss = F.cross_entropy(probe(x), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return probe((test_features - mean) / std).argmax(-1)
```

<pre class="tfs-printed" markdown="0"><code>one tile as a DINOv2 vector: (768,)</code></pre>

Empieza la carrera. Todos reciben los mismos subconjuntos de imágenes etiquetadas y se examinan con las mismas 5400 de prueba.

```python
IN21K = "google/vit-base-patch16-224-in21k"
budgets = [3, 10] if SMOKE else [10, 100, 1620]
results = []
predictions = {}
for per_class in budgets:
    images, labels_ = subset(per_class)
    start = time.time()
    chosen = torch.cat([(train_labels == c).nonzero()[:per_class, 0] for c in range(10)])
    guess = linear_probe(train_features[chosen], train_labels[chosen])
    results.append(
        {
            "labels per class": per_class,
            "learner": "DINOv2 + linear probe",
            "accuracy": (guess == test_labels).float().mean().item(),
            "seconds": time.time() - start,
        }
    )
    predictions[("DINOv2 + linear probe", per_class)] = guess

    learners = [
        ("small CNN", lambda: SmallCNN(10), 64, IMAGENET_MEAN, IMAGENET_STD, 3e-3),
        ("small ViT", lambda: ViT(SMALL_VIT, 10), 64, IMAGENET_MEAN, IMAGENET_STD, 1e-3),
        ("ViT-B/16 pretrained", None, 224, [MEAN] * 3, [STD] * 3, 5e-5),
    ]
    for name, make, size, mean, std, lr in learners:
        start = time.time()
        if name == "ViT-B/16 pretrained":
            model = ViT(vit_config, 10)
            if not SMOKE:
                pretrained = rename(load_file(hf_hub_download(IN21K, "model.safetensors")))
                model.load_state_dict(pretrained, strict=False)  # a new head for 10 classes
            steps = 30 if SMOKE else max(300, 3 * len(images) // 32)
            model = train(model, images, labels_, size, mean, std, steps, lr, batch_size=32)
        else:
            steps = 30 if SMOKE else max(1500, 30 * len(images) // 64)
            model = train(make(), images, labels_, size, mean, std, steps, lr)
        guess = predict_all(model, test_images, size, mean, std)
        results.append(
            {
                "labels per class": per_class,
                "learner": name,
                "accuracy": (guess == test_labels).float().mean().item(),
                "seconds": time.time() - start,
            }
        )
        predictions[(name, per_class)] = guess
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
results = pd.DataFrame(results)
order = ["ViT-B/16 pretrained", "small ViT", "small CNN", "DINOv2 + linear probe"]
accuracy = results.pivot(index="learner", columns="labels per class", values="accuracy")
accuracy = accuracy.loc[order]
accuracy.columns = [f"{n:,} labels per class" for n in accuracy.columns]
table(accuracy.reset_index(), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">learner</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">10 labels per class</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">100 labels per class</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">1,620 labels per class</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ViT-B/16 pretrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.916</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.970</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.988</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small ViT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.586</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.815</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.932</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.740</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.920</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.979</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DINOv2 + linear probe</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.845</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.926</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.966</td></tr></tbody></table></div>

```python
fig, ax = plt.subplots(figsize=(7.2, 3.8))
for name, color in [
    ("ViT-B/16 pretrained", COLORS["att"]),
    ("DINOv2 + linear probe", COLORS["enc"]),
    ("small CNN", COLORS["data"]),
    ("small ViT", COLORS["dec"]),
]:
    part = results[results.learner == name]
    ax.plot(
        part["labels per class"] * 10,
        part.accuracy,
        marker="o",
        color=color,
        label=name,
        linewidth=2,
    )
ax.set_xscale("log")
ax.set_xlabel("labelled training tiles")
ax.set_ylabel("test accuracy")
ax.set_title("EuroSAT, ten classes: accuracy against the number of labels")
ax.legend(frameon=False, fontsize=9)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/es/output-13.png" alt="Con más etiquetas mejoran los cuatro, y el ViT preentrenado va siempre primero. En horizontal, el número de imágenes etiquetadas en escala logarítmica; en vertical, la exactitud en las de prueba. El ViT-B/16 preentrenado sube de 0,92 a 0,99, DINOv2 con la sonda lineal de 0,85 a 0,97, la CNN pequeña de 0,74 a 0,98 y el ViT pequeño, siempre el último, de 0,59 a 0,93" loading="lazy">

Las líneas de los dos que empezaron desde cero cuentan la historia de 2020. Con pocas etiquetas, la CNN supera con mucho al ViT de su mismo tamaño. Lleva incorporado el supuesto de que los patrones son locales y se repiten, y eso equivale a miles de ejemplos.

Cuando las etiquetas aumentan, el ViT recorta buena parte de la distancia, pero ni con 15 000 imágenes supera a la CNN. Para eso hicieron falta cientos de millones.

Los dos modelos preentrenados muestran la salida que encontró la visión por computadora. El aprendizaje que necesita muchos datos se hace una sola vez, con una colección enorme, y después se aprovecha en otras tareas. Un ViT que ya vio ImageNet-21k, o un DINOv2 congelado al que solo se le entrena una capa lineal encima, funciona bien con diez etiquetas por clase.

Con todas las etiquetas, eso sí, la CNN entrenada desde cero supera al DINOv2 congelado. Unas características que nadie adaptó a los colores del satélite tienen un techo. El ViT preentrenado, que en el ajuste fino lo adapta todo, sigue en primer lugar.

Hasta el mejor modelo se equivoca, y estos son sus errores:

```python
best = predictions[("ViT-B/16 pretrained", budgets[-1])]
confusion = torch.zeros(10, 10)
for t, p in zip(test_labels.tolist(), best.tolist()):
    confusion[t, p] += 1
confusion = confusion / confusion.sum(1, keepdim=True)
fig, ax = plt.subplots(figsize=(6.2, 5.4))
ax.imshow(confusion, cmap=shades, vmin=0, vmax=1)
ax.set_xticks(range(10), classes, rotation=60, fontsize=8)
ax.set_yticks(range(10), classes, fontsize=8)
ax.set_xlabel("predicted")
ax.set_ylabel("true")
for i in range(10):
    for j in range(10):
        if confusion[i, j] > 0.01:
            ink = "white" if confusion[i, j] > 0.5 else "black"
            ax.text(
                j,
                i,
                f"{confusion[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color=ink,
            )
plt.show()

short = {  # titles that fit under a tile
    "AnnualCrop": "annual crop",
    "HerbaceousVegetation": "herbaceous",
    "PermanentCrop": "permanent crop",
    "SeaLake": "sea or lake",
}
wrong = (best != test_labels).nonzero()[:, 0][:12]
fig, axes = plt.subplots(2, 6, figsize=(12, 4.6))
for ax, i in zip(axes.flat, wrong.tolist()):
    ax.imshow(test_images[i].permute(1, 2, 0))
    truth = short.get(classes[test_labels[i]], classes[test_labels[i]].lower())
    guess = short.get(classes[best[i]], classes[best[i]].lower())
    ax.set_title(f"{truth}\n→ {guess}", fontsize=8)
    ax.axis("off")
for ax in axes.flat[len(wrong) :]:
    ax.axis("off")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/11/es/output-14.png" alt="El ViT ajustado casi nunca confunde dos clases. En las filas, la clase verdadera; en las columnas, la respuesta del modelo. La diagonal va de 0,97 a 1,00, y fuera de ella solo dos casillas llevan número, las de los cultivos permanentes tomados por vegetación herbácea (0,02) y por cultivos anuales (0,01)" loading="lazy">

<img class="tfs-output" src="/assets/posts/arch/11/es/output-15.png" alt="Doce imágenes de prueba en las que el modelo se equivocó. Sobre cada una, la clase verdadera y, tras la flecha, la respuesta del modelo; en seis de las doce la verdadera era vegetación herbácea" loading="lazy">

Los errores son pocos, y muchos tienen que ver con la vegetación herbácea, que el modelo toma por pasto, por cultivo o por bosque. A esta escala, el matorral, el prado y los árboles jóvenes tienen la misma textura entre verde y parda.

También confunde los cultivos anuales con los permanentes y, de vez en cuando, clasifica como carretera un terreno que una carretera atraviesa. Mire las doce imágenes y usted también dudará. A 10 metros por píxel, un huerto de frutales y un campo de trigo pueden verse iguales.

## 8. Dónde está hoy el ViT
{: id="8-where-the-vit-is-today"}

**DeiT** (Touvron y colegas, Facebook AI, 2020) demostró que, con un aumento de datos y una regularización fuertes, a un ViT le basta con ImageNet. Se entrena en menos de tres días en una sola máquina y alcanza a las CNN. La dependencia de JFT se debía tanto a la receta de entrenamiento como a la arquitectura.

**Los ViT autosupervisados**, DINO y DINOv2, aprenden de imágenes sin etiquetas. Cuando hay pocos ejemplos etiquetados, lo habitual es partir de sus características, como hicimos en la sección 7.

**Los ViT contrastivos**, CLIP y SigLIP, aprenden de imágenes emparejadas con los textos que las describen. A ellos está dedicada la lección 12.

**Los ojos de los modelos de lenguaje.** Un modelo de visión y lenguaje toma los vectores de salida de un ViT, uno por parche, los proyecta al espacio de embeddings del modelo de lenguaje y los pone en el prompt junto a los tokens de texto. Lo veremos en la lección 13.

El pasaporte de ViT-B/16:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/11/es/passport-light.png" width="760" alt="El pasaporte de ViT-B/16. Publicado en octubre de 2020 por Google Research, Brain Team, con los pesos bajo licencia Apache 2.0. Tipo: Transformer solo codificador para imágenes, 86 millones de parámetros. Entrada: 224 por 224 píxeles cortados en 196 parches de 16 por 16, más un token de clase. Codificador: 12 bloques de ancho 768 con 12 cabezas y una capa feed-forward de 3072, con normalización de capa antes de cada parte. Posiciones: 197 vectores aprendidos. Entrenamiento: ImageNet-21k, 14 millones de imágenes, y después ImageNet-1k. Sirve para clasificar fotos y como base de otras tareas. No sirve para entrenarlo desde cero con pocos datos" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/11/es/passport-dark.png" width="760" alt="El pasaporte de ViT-B/16. Publicado en octubre de 2020 por Google Research, Brain Team, con los pesos bajo licencia Apache 2.0. Tipo: Transformer solo codificador para imágenes, 86 millones de parámetros. Entrada: 224 por 224 píxeles cortados en 196 parches de 16 por 16, más un token de clase. Codificador: 12 bloques de ancho 768 con 12 cabezas y una capa feed-forward de 3072, con normalización de capa antes de cada parte. Posiciones: 197 vectores aprendidos. Entrenamiento: ImageNet-21k, 14 millones de imágenes, y después ImageNet-1k. Sirve para clasificar fotos y como base de otras tareas. No sirve para entrenarlo desde cero con pocos datos" loading="lazy">

## Fuentes
{: id="references"}

1. {:#ref-1} Dosovitskiy, A., Beyer, L., Kolesnikov, A., et al. (2021). [An image is worth 16x16 words: Transformers for image recognition at scale](https://arxiv.org/abs/2010.11929). *ICLR 2021*.
2. {:#ref-2} Touvron, H., Cord, M., Douze, M., et al. (2021). [Training data-efficient image transformers & distillation through attention](https://arxiv.org/abs/2012.12877). *ICML 2021*.
3. {:#ref-3} Caron, M., Touvron, H., Misra, I., et al. (2021). [Emerging properties in self-supervised vision transformers](https://arxiv.org/abs/2104.14294). *ICCV 2021*.
4. {:#ref-4} Oquab, M., Darcet, T., Moutakanni, T., et al. (2024). [DINOv2: learning robust visual features without supervision](https://arxiv.org/abs/2304.07193). *Transactions on Machine Learning Research*.
5. {:#ref-5} Abnar, S., & Zuidema, W. (2020). [Quantifying attention flow in transformers](https://arxiv.org/abs/2005.00928). *ACL 2020*.
6. {:#ref-6} Naseer, M., Ranasinghe, K., Khan, S., et al. (2021). [Intriguing properties of vision transformers](https://arxiv.org/abs/2105.10497). *NeurIPS 2021*.
7. {:#ref-7} Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). [EuroSAT: a novel dataset and deep learning benchmark for land use and land cover classification](https://arxiv.org/abs/1709.00029). *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*.
8. {:#ref-8} Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). [ImageNet classification with deep convolutional neural networks](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html). *NeurIPS 2012*.
9. {:#ref-9} Fotografías, todas de dominio público: Peter Pearsall, U.S. Fish and Wildlife Service, [oso pardo en las cataratas Brooks](https://commons.wikimedia.org/wiki/File:A_brown_bear_at_Brooks_Falls_captures_a_salmon_in_its_jaws.jpg); NASA, [despegue del transbordador Discovery](https://commons.wikimedia.org/wiki/File:Space_Shuttle_Discovery_Lifts_Off_(2).jpg); J. D. Griggs, USGS, [fuente de lava pāhoehoe](https://commons.wikimedia.org/wiki/File:Pahoeoe_fountain_edit2.jpg); NOAA Olympic Coast National Marine Sanctuary, [salto de una orca](https://commons.wikimedia.org/wiki/File:OCNMS_Orca_breaching_(50040737978).jpg); U.S. Fish and Wildlife Service, [colibrí rufo en Seedskadee](https://commons.wikimedia.org/wiki/File:Rufous_hummingbird_at_Seedskadee_National_Wildlife_Refuge_(51349613347).jpg).
{: .tfs-refs}

{% endraw %}
