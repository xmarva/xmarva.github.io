---
layout: post
lang: es
permalink: /es/blog/2026/transformer-architectures-13-vlm/
title: "Los modelos de lenguaje aprenden a ver, de LLaVA a Qwen2-VL"
date: 2026-11-13 05:00:00
description: "Seguimos un recibo por dentro de LLaVA-OneVision, contamos cuántos tokens cuesta una imagen y medimos qué se pierde al gastar menos."
tags: [transformer-architectures, vision-language-models, llava, qwen2-vl, multimodal, ocr, document-ai, computer-vision]
categories: machine-learning
thumbnail: /assets/posts/arch/13/es/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/13/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Arquitecturas Transformer, de BERT a la difusión</strong> · lección 13 de 15 · <a href="/teaching/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-13-vision-language">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a13_vlm.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">código en GitHub</a></p>

Fotografíe un recibo, pregúntele a un asistente cuánto gastó y le responderá con el número que figura al final. El modelo de lenguaje que contesta aprendió todo lo que sabe leyendo textos.

Durante su entrenamiento no vio ni un píxel, y aun así lee el recibo. Algo convirtió la foto en una forma que el modelo puede leer, y de ese algo trata esta lección.

Hasta 2023, construir un buen modelo de visión y lenguaje era un gran proyecto. Había que insertar capas nuevas en un modelo de lenguaje y entrenarlas con decenas de millones de páginas web y cientos de millones de imágenes.

En abril de 2023, un artículo de Wisconsin y Microsoft redujo ese trabajo a una receta que un laboratorio universitario podía repetir en un día. Se toman un codificador visual y un modelo de lenguaje ya entrenados, y entre los dos se coloca una red pequeña que convierte las características de la imagen en vectores que el modelo de lenguaje acepta como si fueran palabras<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Liu, H., Li, C., Wu, Q., &amp; Lee, Y. J. (2023). Visual instruction tuning. NeurIPS 2023.">1</a>]</sup>.

El modelo se llamaba LLaVA, y de su receta salen, con variaciones, la mayoría de los modelos abiertos de visión y lenguaje que vinieron después, como Qwen2-VL, InternVL, Gemma 3 y SmolVLM.

Casi todas las variaciones tienen que ver con un número. Una imagen se convierte en cientos o miles de tokens, y cada uno le cuesta al modelo de lenguaje tantos cálculos y tanta memoria como una palabra.

Un recibo leído con todo detalle puede costar más tokens que esta introducción entera. Las teselas (tiles) en que se corta la imagen, los parches fusionados, las posiciones en tres dimensiones, los tokens que se descartan dentro del modelo… Todo lo que verá en esta lección se inventó para gastar bien ese presupuesto.

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

Un modelo de visión y lenguaje convierte la imagen en vectores que el modelo de lenguaje lee como tokens. La receta de LLaVA solo necesita un proyector entre un codificador preentrenado y un LLM preentrenado; todo lo demás es ingeniería para decidir cuántos tokens puede costar una imagen y con cuáles conviene quedarse.

<div class="stats">
<div class="stat"><span class="stat-value">576</span><span class="stat-label">tokens por imagen en LLaVA-1.5, mida lo que mida la imagen</span></div>
<div class="stat"><span class="stat-value">8721</span><span class="stat-label">tokens que gasta LLaVA-OneVision en la foto de un recibo del tamaño más común</span></div>
<div class="stat"><span class="stat-value">28 px</span><span class="stat-label">lado del cuadrado que cubre un token en Qwen2-VL</span></div>
</div>
</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/es/hero-light.png" width="760" alt="Un modelo de visión y lenguaje en una sola imagen. La foto pasa por un codificador visual, un Vision Transformer, y se convierte en una cuadrícula de vectores de parches; un proyector pequeño los lleva uno a uno al ancho del modelo de lenguaje; estos tokens visuales ocupan en el prompt el sitio reservado a la imagen, entre los tokens de texto, y el modelo de lenguaje lee la secuencia entera y contesta con palabras" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/es/hero-dark.png" width="760" alt="Un modelo de visión y lenguaje en una sola imagen. La foto pasa por un codificador visual, un Vision Transformer, y se convierte en una cuadrícula de vectores de parches; un proyector pequeño los lleva uno a uno al ancho del modelo de lenguaje; estos tokens visuales ocupan en el prompt el sitio reservado a la imagen, entre los tokens de texto, y el modelo de lenguaje lee la secuencia entera y contesta con palabras" loading="lazy">

**Qué vamos a hacer**

1. Tomar 95 recibos reales del conjunto CORD y 100 gráficos de barras dibujados aquí, con valores conocidos.
2. Seguir un recibo paso a paso por LLaVA-OneVision: la elección de las teselas, el codificador, el proyector,
   los tokens de salto de línea y la inserción en el prompt, todo escrito desde cero y comparado con los logits del
   propio modelo.
3. Ponernos en el lugar del modelo de lenguaje y averiguar a qué se parecen los tokens de imagen y en qué se van
   convirtiendo capa por capa.
4. Calcular el precio de una imagen: cuántos tokens gastan seis modelos en la misma imagen con cuatro tamaños,
   cuánto cuesta eso y qué ve de un recibo un modelo de tarifa plana.
5. Reconstruir las dos ideas de Qwen2-VL, la imagen que conserva su forma y las posiciones en tres dimensiones, y
   comprobarlas con el modelo.
6. Leer recibos y gráficos con Qwen2-VL y presupuestos de 64 a 2048 tokens.
7. Descartar tokens de imagen dentro del modelo, como hace FastV, comprobar si los que conserva son mejores que una
   selección al azar y comparar la poda de una imagen grande con el envío de una más pequeña.

**Qué hace falta**: una GPU. En Kaggle, *Settings → Accelerator → GPU*; en Colab, *Runtime → Change runtime type → T4
GPU*. El notebook descarga LLaVA-OneVision 0.5B (1,8 GB), Qwen2-VL 2B (4,4 GB) y el conjunto de prueba de CORD (234 MB).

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
import re
import time
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from IPython.display import display
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from transformers import AutoProcessor, DynamicCache
from transformers import (
    LlavaOnevisionForConditionalGeneration,
    Qwen2VLForConditionalGeneration,
)

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# images teal, text amber, the language model rose, the projector violet, as in the figures
heat = LinearSegmentedColormap.from_list("heat", ["#FFFFFF", COLORS["enc"]])
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Recibos y gráficos
{: id="1-receipts-and-charts"}

Con dos clases de imágenes veremos si un modelo sabe *leer*, que es más difícil que reconocer lo que aparece en una foto. Las primeras son reales. [CORD](https://huggingface.co/datasets/naver-clova-ix/cord-v2) reúne unos mil recibos fotografiados en tiendas y restaurantes de Indonesia, y Naver Clova lo publicó con un recuadro y una etiqueta para cada palabra<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Park, S., Shin, S., Lee, B., et al. (2019). CORD: a consolidated receipt dataset for post-OCR parsing. Document Intelligence Workshop at NeurIPS 2019. Data: naver-clova-ix/cord-v2, CC BY 4.0.">2</a>]</sup>.

En su conjunto de prueba hay 100 recibos, 95 de ellos con el total etiquetado, y la licencia, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), nos permite mostrarlos aquí.

La prueba de verdad son los recibos, con papel arrugado, letra pequeña, fotos torcidas y tamaños que van de una miniatura de teléfono a los cuatro mil píxeles de alto. La pregunta es siempre la misma, cuánto hay que pagar, y la respuesta es un número que se puede comprobar con exactitud.

```python
CORD = hf_hub_download(
    "naver-clova-ix/cord-v2",
    "data/test-00000-of-00001-9c204eb3f4e11791.parquet",
    repo_type="dataset",
)
receipts = []
for index, row in pd.read_parquet(CORD).iterrows():
    truth = json.loads(row["ground_truth"])
    total = (truth["gt_parse"].get("total") or {}).get("total_price")
    if isinstance(total, list):
        total = total[0]
    if not total:
        continue  # five receipts have no labelled total
    words = [w["text"] for line in truth["valid_line"] for w in line["words"]]
    image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
    labelled = truth["meta"]["image_size"]  # the boxes are in these pixels
    sx, sy = image.width / labelled["width"], image.height / labelled["height"]
    corners = [  # every corner of every word on the line with the total
        (w["quad"][f"x{k}"] * sx, w["quad"][f"y{k}"] * sy)
        for line in truth["valid_line"]
        if line["category"] == "total.total_price"
        for w in line["words"]
        for k in range(1, 5)
    ]
    box = None
    if corners:
        xs, ys = zip(*corners)
        box = (min(xs), min(ys), max(xs), max(ys))
    receipts.append(dict(id=index, image=image, total=total, words=words, box=box))
if SMOKE:
    receipts = receipts[:6]
sizes = [r["image"].size for r in receipts]
print(len(receipts), "receipts with a total")
print("width from", min(w for w, h in sizes), "to", max(w for w, h in sizes), "pixels")
print("height from", min(h for w, h in sizes), "to", max(h for w, h in sizes), "pixels")
common, how_many = Counter(sizes).most_common(1)[0]
typical = next(r for r in receipts if r["image"].size == common)  # our running example
print(f"the most common size: {common[0]}×{common[1]}, {how_many} receipts")
```

<pre class="tfs-printed" markdown="0"><code>95 receipts with a total
width from 228 to 3024 pixels
height from 336 to 4096 pixels
the most common size: 864×1296, 39 receipts</code></pre>

Las segundas imágenes las hacemos nosotros. Son gráficos de entre cinco y diez barras, con el valor de cada una escrito encima en letra pequeña, y preguntamos por una de ellas. Como los dibujamos aquí, conocemos todas las respuestas, podemos hacer cuantos queramos y ningún modelo los ha visto en su entrenamiento.

```python
CITIES = [
    "Lisbon",
    "Oslo",
    "Quito",
    "Hanoi",
    "Accra",
    "Lima",
    "Tbilisi",
    "Bergen",
    "Porto",
    "Kyoto",
    "Cusco",
    "Dakar",
]


def make_chart(seed):
    rng = random.Random(seed)
    labels = rng.sample(CITIES, rng.randint(5, 10))
    values = [rng.randint(12, 980) for _ in labels]
    with plt.style.context("default"):  # an ordinary chart, not the course's style
        fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
        bars = ax.bar(labels, values, color="#4c72b0")
        for bar, value in zip(bars, values):
            x = bar.get_x() + bar.get_width() / 2
            ax.text(
                x,
                value,
                str(value),
                ha="center",
                va="bottom",
                fontsize=rng.choice([7, 8, 9, 10]),
            )
        ax.set_title(f"Visitors per day, thousands (sample {seed})", fontsize=11)
        ax.tick_params(axis="x", labelsize=8, rotation=30)
        fig.tight_layout()
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png")
        plt.close(fig)
    target = rng.randrange(len(labels))
    image = Image.open(buffer).convert("RGB")
    return dict(image=image, label=labels[target], value=str(values[target]))


charts = [make_chart(seed) for seed in range(6 if SMOKE else 100)]
print(len(charts), "charts of", charts[0]["image"].size, "pixels")
```

<pre class="tfs-printed" markdown="0"><code>100 charts of (800, 500) pixels</code></pre>

```python
fig, axes = plt.subplots(
    1, 4, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1, 1, 2]}
)
for ax, rec in zip(axes[:3], receipts[:3]):
    ax.imshow(rec["image"])
    ax.set_title(f"total {rec['total']}", fontsize=10)
    ax.axis("off")
axes[3].imshow(charts[0]["image"])
axes[3].set_title(
    f"the value for {charts[0]['label']}: {charts[0]['value']}", fontsize=10
)
axes[3].axis("off")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/13/es/output-01.png" alt="Tres recibos y un gráfico de barras, cada uno con su respuesta correcta. Los recibos son fotos con los datos de la tienda difuminados y las líneas de la compra legibles; encima va el total de cada uno. El gráfico tiene ocho barras azules, una por ciudad, con el valor escrito en lo alto, y la pregunta es por Dakar, que tiene 300" loading="lazy">

*Recibos: CORD (Naver Clova), CC BY 4.0. Gráfico: dibujado en este notebook.*

## 2. Tres maneras de mostrarle una imagen a un modelo de lenguaje
{: id="2-three-ways-to-give-a-language-model-an-image"}

Todo modelo de visión y lenguaje tiene un codificador visual y un modelo de lenguaje, y hay que decidir en qué punto se juntan. Se han probado tres soluciones, en este orden.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/es/designs-light.png" width="760" alt="Tres maneras de conectar un codificador visual con un modelo de lenguaje. Con atención cruzada, como en Flamingo y Llama 3.2 Vision, la imagen no entra nunca en la secuencia de tokens, y unas capas añadidas al modelo de lenguaje atienden a las características de esa imagen. Con un remuestreador, como en BLIP-2 y el primer Qwen-VL, un grupo fijo de consultas aprendidas lee la imagen y le entrega al modelo de lenguaje un número fijo de tokens, 32 o 256. Con un proyector, como en LLaVA y en la mayoría de los modelos posteriores, cada vector de parche se convierte en un token de la secuencia" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/es/designs-dark.png" width="760" alt="Tres maneras de conectar un codificador visual con un modelo de lenguaje. Con atención cruzada, como en Flamingo y Llama 3.2 Vision, la imagen no entra nunca en la secuencia de tokens, y unas capas añadidas al modelo de lenguaje atienden a las características de esa imagen. Con un remuestreador, como en BLIP-2 y el primer Qwen-VL, un grupo fijo de consultas aprendidas lee la imagen y le entrega al modelo de lenguaje un número fijo de tokens, 32 o 256. Con un proyector, como en LLaVA y en la mayoría de los modelos posteriores, cada vector de parche se convierte en un token de la secuencia" loading="lazy">

**Atención cruzada.** En Flamingo, DeepMind dejó congelado un modelo de lenguaje de 70 mil millones de parámetros e intercaló entre sus bloques capas nuevas que atienden a las características de la imagen, igual que el decodificador de un traductor atiende a su codificador <sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Alayrac, J.-B., Donahue, J., Luc, P., et al. (2022). Flamingo: a visual language model for few-shot learning. NeurIPS 2022.">3</a>]</sup>.

La imagen no entra nunca en la secuencia y no cuesta tokens, pero cada capa nueva trae pesos nuevos, que hay que entrenar con una gran mezcla de páginas web y de pares de imagen y texto. Llama 3.2 Vision, de Meta, sigue funcionando así<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Llama Team, AI @ Meta (2024). The Llama 3 herd of models. arXiv.">4</a>]</sup>.

**Remuestreador** (resampler). BLIP-2, de Salesforce, puso un Transformer pequeño, el Q-Former, entre un codificador congelado y un modelo de lenguaje también congelado. Sus 32 vectores de consulta, aprendidos, atienden a la imagen y salen convertidos en 32 tokens para el modelo de lenguaje<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Li, J., Li, D., Savarese, S., &amp; Hoi, S. (2023). BLIP-2: bootstrapping language-image pre-training with frozen image encoders and large language models. ICML 2023.">5</a>]</sup>.

El primer Qwen-VL encargó ese trabajo a una sola capa de atención cruzada con 256 consultas<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Bai, J., Bai, S., Yang, S., et al. (2023). Qwen-VL: a versatile vision-language model for understanding, localization, text reading, and beyond. arXiv.">6</a>]</sup>. Así, el precio de una imagen es fijo y bajo, pero también es poco el detalle que sobrevive a la compresión.

**Proyector.** LLaVA hizo lo más sencillo. Cada vector de parche que sale del codificador pasa por una transformación lineal que lo lleva al ancho del modelo de lenguaje, y entra en la secuencia como un token más<sup class="cite">[<a href="#ref-1" id="cite-7" data-ref="1" aria-label="Referencia 1: Liu, H., Li, C., Wu, Q., &amp; Lee, Y. J. (2023). Visual instruction tuning. NeurIPS 2023.">1</a>]</sup>. La idea en sí no era nueva.

Los autores de Frozen ya habían entrenado un codificador de imágenes para alimentar a un modelo de lenguaje que seguía congelado <sup class="cite">[<a href="#ref-7" id="cite-8" data-ref="7" aria-label="Referencia 7: Tsimpoukelli, M., Menick, J., Cabi, S., Eslami, S. M. A., Vinyals, O., &amp; Hill, F. (2021). Multimodal few-shot learning with frozen language models. NeurIPS 2021.">7</a>]</sup>, y unos meses antes de LLaVA, Merullo y sus colegas demostraron que basta una transformación lineal para hacerle llegar a un modelo de lenguaje congelado lo que ve un codificador de imágenes<sup class="cite">[<a href="#ref-8" id="cite-9" data-ref="8" aria-label="Referencia 8: Merullo, J., Castricato, L., Eickhoff, C., &amp; Pavlick, E. (2022). Linearly mapping from image to text space. ICLR 2023.">8</a>]</sup>.

LLaVA aportó los datos con los que entrenar esa transformación. En la primera etapa solo se entrenaba el proyector, con 595 mil imágenes con descripción, filtradas del conjunto CC3M, para que pusiera las características de la imagen donde el modelo de lenguaje espera palabras.

Después, el proyector y el modelo de lenguaje se entrenaban juntos con 158 mil conversaciones sobre fotos de COCO. Las había escrito GPT-4 sin ver las imágenes, a partir de las descripciones y de los recuadros de los objetos <sup class="cite">[<a href="#ref-9" id="cite-10" data-ref="9" aria-label="Referencia 9: Datasets of the LLaVA line: LLaVA-Pretrain, LLaVA-Instruct-150K, LLaVA-OneVision-Data. PixMo: allenai/pixmo-cap, ODC-BY 1.0.">9</a>]</sup>. Con descripciones, un modelo aprende a nombrar lo que ve. Las conversaciones enseñaron a LLaVA a contestar preguntas sobre la imagen, y así lo convirtieron en un asistente.

Medio año más tarde, LLaVA-1.5 cambió la transformación lineal por un MLP de dos capas, le dio al codificador imágenes de 336 píxeles y se entrenó con 558 mil imágenes con descripción<sup class="cite">[<a href="#ref-9" id="cite-11" data-ref="9" aria-label="Referencia 9: Datasets of the LLaVA line: LLaVA-Pretrain, LLaVA-Instruct-150K, LLaVA-OneVision-Data. PixMo: allenai/pixmo-cap, ODC-BY 1.0.">9</a>]</sup> y luego con una mezcla de 665 mil ejemplos. En la mezcla entraban las conversaciones, tareas académicas como contestar preguntas sobre imágenes o leer textos en fotos, y unas 40 mil conversaciones sin imagen alguna, para que al modelo de lenguaje no se le olvidara hablar.

El entrenamiento completo duró más o menos un día en una máquina con ocho A100<sup class="cite">[<a href="#ref-10" id="cite-12" data-ref="10" aria-label="Referencia 10: Liu, H., Li, C., Li, Y., &amp; Lee, Y. J. (2024). Improved baselines with visual instruction tuning. CVPR 2024.">10</a>]</sup>. LLaVA-1.5 igualó o superó a modelos entrenados con muchísimos más datos, y el proyector se impuso.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

El proyector sale barato porque lo difícil ya está hecho. El codificador sabe qué hay en la imagen, el modelo de lenguaje sabe hablar de ello, y al proyector solo le queda traducir entre dos espacios que se entrenaron por separado.
</div>

El resto de la lección sigue las dos líneas principales de este diseño. La de LLaVA corta las imágenes grandes en teselas del tamaño con que se entrenó su codificador; la de Qwen cambió el codificador para que aceptara imágenes de cualquier forma.

## 3. El viaje de un recibo por LLaVA-OneVision
{: id="3-a-receipt-through-llava-onevision-step-by-step"}

LLaVA-OneVision es el modelo que la familia LLaVA publicó en agosto de 2024<sup class="cite">[<a href="#ref-11" id="cite-13" data-ref="11" aria-label="Referencia 11: Li, B., Zhang, Y., Guo, D., et al. (2024). LLaVA-OneVision: easy visual task transfer. arXiv.">11</a>]</sup>. Su versión más pequeña une, con un proyector de dos capas, el codificador So400m de SigLIP, hermano mayor del modelo de la lección 12, y el modelo de lenguaje Qwen2 de 500 millones de parámetros. En total son unos 900 millones. Vamos a seguir un recibo por todo el recorrido y a escribir cada paso nosotros mismos.

```python
OV = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"
ov_processor = AutoProcessor.from_pretrained(OV)
ov = LlavaOnevisionForConditionalGeneration.from_pretrained(OV, dtype=torch.float32)
ov = ov.to(device).eval()
ov_config = ov.config
vision_config, text_config = ov_config.vision_config, ov_config.text_config
side, patch = vision_config.image_size, vision_config.patch_size
grid = side // patch
print(
    "vision encoder:",
    vision_config.num_hidden_layers,
    "blocks of",
    vision_config.hidden_size,
)
print(
    f"one tile: {side}×{side} pixels in {grid}×{grid} = {grid * grid} patches of {patch}"
)
print(
    "language model:",
    text_config.num_hidden_layers,
    "blocks of",
    text_config.hidden_size,
)
print("candidate grids of tiles:", len(ov_config.image_grid_pinpoints))

rec = receipts[0]
question = (
    "What is the total amount to pay on this receipt? Answer with the number only."
)
conversation = [
    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}
]
ov_prompt = ov_processor.apply_chat_template(conversation, add_generation_prompt=True)
print("the receipt:", rec["image"].size, "pixels, total", rec["total"])
```

<pre class="tfs-printed" markdown="0"><code>vision encoder: 26 blocks of 1152
one tile: 384×384 pixels in 27×27 = 729 patches of 14
language model: 24 blocks of 896
candidate grids of tiles: 36
the receipt: (432, 648) pixels, total 60.000</code></pre>

**Paso 1. La cuadrícula de teselas.** SigLIP se entrenó con cuadrados de 384 píxeles de lado, y un recibo es un rectángulo alto que no suele caber en uno.

La familia LLaVA lo resuelve, desde LLaVA-NeXT, con *AnyRes*. Hay una lista de cuadrículas hechas con teselas de 384 píxeles, y se elige aquella en la que la imagen, una vez ajustada, conserva más píxeles. Si hay empate, gana la que desperdicia menos espacio en relleno<sup class="cite">[<a href="#ref-12" id="cite-14" data-ref="12" aria-label="Referencia 12: Liu, H., Li, C., Li, Y., et al. (2024). LLaVA-NeXT: improved reasoning, OCR, and world knowledge. Blog post.">12</a>]</sup>. La elección cabe en unas pocas líneas.

```python
def best_grid(height, width, pinpoints):
    best, best_kept, best_waste = None, 0, float("inf")
    for h, w in pinpoints:
        scale = min(w / width, h / height)
        kept = min(int(width * scale) * int(height * scale), width * height)
        waste = w * h - kept
        if kept > best_kept or (kept == best_kept and waste < best_waste):
            best, best_kept, best_waste = (h, w), kept, waste
    return best


best = best_grid(
    rec["image"].height, rec["image"].width, ov_config.image_grid_pinpoints
)
rows, cols = best[0] // side, best[1] // side
print(f"chosen canvas: {best[1]}×{best[0]} pixels, {cols} tiles wide and {rows} high")

ov_inputs = ov_processor(images=rec["image"], text=ov_prompt, return_tensors="pt").to(
    device
)
print(
    "pixel_values:",
    tuple(ov_inputs["pixel_values"].shape),
    "(image, tiles, channels, height, width)",
)
print("tiles: 1 thumbnail of the whole receipt +", rows * cols, "pieces of the grid")
```

<pre class="tfs-printed" markdown="0"><code>chosen canvas: 768×768 pixels, 2 tiles wide and 2 high
pixel_values: (1, 5, 3, 384, 384) (image, tiles, channels, height, width)
tiles: 1 thumbnail of the whole receipt + 4 pieces of the grid</code></pre>

El procesador ha hecho una tesela más de las que tiene la cuadrícula. La primera es una miniatura, el recibo entero reducido a un cuadrado de 384 píxeles, para que el modelo tenga también una vista de conjunto. Esto es lo que recibe el modelo.

```python
tiles = ov_inputs["pixel_values"][0][: 1 + rows * cols].float().cpu()
tiles = (tiles * 0.5 + 0.5).clamp(0, 1)  # undo the normalisation to (x - 0.5) / 0.5
fig = plt.figure(figsize=(1.6 * (rows + cols) + 0.4, 1.6 * rows + 0.5))
layout = fig.add_gridspec(rows, rows + cols, wspace=0.05, hspace=0.05)
ax = fig.add_subplot(layout[:, :rows])
ax.imshow(tiles[0].permute(1, 2, 0))
ax.set_title("thumbnail", fontsize=10)
ax.axis("off")
for k in range(rows * cols):
    r, c = divmod(k, cols)
    ax = fig.add_subplot(layout[r, rows + c])
    ax.imshow(tiles[1 + k].permute(1, 2, 0))
    ax.axis("off")
fig.suptitle(
    f"what SigLIP sees: a thumbnail and {rows * cols} tiles of {side} px", fontsize=11
)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/13/es/output-02.png" alt="El recibo tal como lo ve SigLIP, en una miniatura y cuatro teselas de 384 píxeles. A la izquierda, la miniatura con el recibo entero; a la derecha, el mismo recibo cortado en una cuadrícula de dos por dos, con franjas negras de relleno a los lados" loading="lazy">

**Paso 2. El codificador.** Las teselas pasan por SigLIP de una en una, como en la lección 12, y cada una sale convertida en una cuadrícula de vectores de parches. LLaVA-OneVision se queda con la salida del último bloque, y la toma entera, porque SigLIP no tiene un token de clase que haya que apartar.

Ese último bloque es aquí el 26, aunque SigLIP So400m tiene 27. El código de LLaVA elimina el bloque 27, porque sus características se adaptan más a la pérdida contrastiva de la lección 12 que a la descripción de los parches. Algo parecido hacía LLaVA-1.5, que leía la penúltima capa de CLIP.

```python
with torch.no_grad():
    hidden = ov.model.vision_tower(
        ov_inputs["pixel_values"][0][: 1 + rows * cols], output_hidden_states=True
    )
    features = hidden.hidden_states[ov_config.vision_feature_layer]
print("encoder output:", tuple(features.shape), "(tiles, patches, width)")
```

<pre class="tfs-printed" markdown="0"><code>encoder output: (5, 729, 1152) (tiles, patches, width)</code></pre>

**Paso 3. El proyector.** Dos capas lineales con una GELU en medio llevan cada vector de parche del ancho de SigLIP al del modelo de lenguaje. A eso se reduce toda la «traducción».

```python
projector = ov.model.multi_modal_projector
with torch.no_grad():
    projected = F.linear(
        F.gelu(F.linear(features, projector.linear_1.weight, projector.linear_1.bias)),
        projector.linear_2.weight,
        projector.linear_2.bias,
    )
    reference = projector(features)
print("projected:", tuple(projected.shape), "(tiles, patches, the LLM's width)")
print(
    "largest difference from the model's projector:",
    (projected - reference).abs().max().item(),
)
```

<pre class="tfs-printed" markdown="0"><code>projected: (5, 729, 896) (tiles, patches, the LLM&#x27;s width)
largest difference from the model&#x27;s projector: 0.0</code></pre>

**Paso 4. Un solo mapa, sin relleno y con un salto de línea por fila.** Las teselas de la cuadrícula vuelven a colocarse una junto a otra y forman un único mapa de vectores de parches. Después se hacen en el mapa tres cambios, los mismos con los que se entrenó el modelo.

Primero se recortan las filas o las columnas que solo cubren relleno. Si aun así quedan bastantes más vectores de los que darían nueve teselas (el código tolera hasta un 21% de más), el mapa se encoge por interpolación bilineal. A eso se refiere el `anyres_max_9` de la configuración.

Al final de cada fila se añade además un vector aprendido, el *salto de línea* (newline). El modelo de lenguaje lee una secuencia plana, y así sabe dónde acaba una fila de la imagen y dónde empieza la siguiente.

```python
H, W = rec["image"].height, rec["image"].width
with torch.no_grad():
    thumbnail, pieces = projected[0], projected[1:]
    mapped = pieces.view(rows, cols, grid, grid, -1).permute(4, 0, 2, 1, 3)
    mapped = mapped.flatten(1, 2).flatten(2, 3)  # (width, rows * grid, cols * grid)
    print("joined map:", tuple(mapped.shape[1:]), "patch positions")
    mh, mw = mapped.shape[1:]
    if W / H > mw / mh:  # the receipt is wider than the canvas: padding above and below
        pad = (mh - int(round(H * mw / W, 7))) // 2
        mapped = mapped[:, pad : mh - pad, :]
    else:  # taller: padding left and right
        pad = (mw - int(round(W * mh / H, 7))) // 2
        mapped = mapped[:, :, pad : mw - pad]
    print("without the padding:", tuple(mapped.shape[1:]))
    ratio = math.sqrt(mapped.shape[1] * mapped.shape[2] / (9 * grid * grid))
    if ratio > 1.1:
        size = [int(mapped.shape[1] // ratio), int(mapped.shape[2] // ratio)]
        mapped = F.interpolate(mapped[None], size, mode="bilinear")[0]
        print("shrunk to nine tiles' worth:", tuple(mapped.shape[1:]))
    newline = ov.model.image_newline[:, None, None].expand(
        mapped.shape[0], mapped.shape[1], 1
    )
    mapped = torch.cat([mapped, newline], dim=-1)
    image_tokens = torch.cat([thumbnail, mapped.flatten(1, 2).T], dim=0)
print(
    "image tokens:",
    image_tokens.shape[0],
    "=",
    grid * grid,
    "thumbnail +",
    mapped.shape[1],
    "rows ×",
    mapped.shape[2],
    "(with the newline)",
)
```

<pre class="tfs-printed" markdown="0"><code>joined map: (54, 54) patch positions
without the padding: (54, 36)
image tokens: 2727 = 729 thumbnail + 54 rows × 37 (with the newline)</code></pre>

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/es/anyres-light.png" width="760" alt="Así corta LLaVA-OneVision una imagen en teselas. Una imagen de 768 por 1024 píxeles se ajusta a la mejor de las cuadrículas disponibles, de 2 teselas de ancho y 3 de alto, cada una de 384 píxeles, y al lado va una miniatura de la imagen entera. Cada tesela da 27 por 27 vectores. Los de todas las teselas se juntan en un mapa, se recortan las filas y columnas que solo cubren relleno, el mapa se encoge si pasa bastante de lo que darían nueve teselas, y un vector aprendido de salto de línea cierra cada fila. La imagen cuesta 4744 tokens, que son 729 de la miniatura y 73 filas de 54 más un salto de línea" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/es/anyres-dark.png" width="760" alt="Así corta LLaVA-OneVision una imagen en teselas. Una imagen de 768 por 1024 píxeles se ajusta a la mejor de las cuadrículas disponibles, de 2 teselas de ancho y 3 de alto, cada una de 384 píxeles, y al lado va una miniatura de la imagen entera. Cada tesela da 27 por 27 vectores. Los de todas las teselas se juntan en un mapa, se recortan las filas y columnas que solo cubren relleno, el mapa se encoge si pasa bastante de lo que darían nueve teselas, y un vector aprendido de salto de línea cierra cada fila. La imagen cuesta 4744 tokens, que son 729 de la miniatura y 73 filas de 54 más un salto de línea" loading="lazy">

**Paso 5. La inserción en el prompt.** El procesador ya ha puesto en el prompt un token de reserva por cada token de imagen que hará falta, y su número tiene que coincidir exactamente con el nuestro.

Los tokens del prompt se convierten en embeddings como siempre, en los sitios reservados ponemos nuestros vectores de imagen y el modelo de lenguaje lee el resultado. Si todos los pasos anteriores están bien, los logits serán los del propio modelo.

```python
ids = ov_inputs["input_ids"]
image_token = getattr(ov_config, "image_token_id", None) or ov_config.image_token_index
print(
    "placeholders in the prompt:",
    int((ids == image_token).sum()),
    "| our image tokens:",
    image_tokens.shape[0],
)
print("text tokens around them:", int((ids != image_token).sum()))
with torch.no_grad():
    embedded = ov.get_input_embeddings()(ids).clone()
    embedded[ids == image_token] = image_tokens.to(embedded.dtype)
    out = ov.model.language_model(
        inputs_embeds=embedded, attention_mask=ov_inputs["attention_mask"]
    )
    ours = ov.lm_head(out.last_hidden_state)
    theirs = ov(**ov_inputs).logits
print(
    "largest difference from LLaVA-OneVision's logits:",
    (ours - theirs).abs().max().item(),
)
with torch.no_grad():
    generated = ov.generate(**ov_inputs, max_new_tokens=20, do_sample=False)
print(
    "answer:",
    ov_processor.decode(generated[0, ids.shape[1] :], skip_special_tokens=True),
)
print("truth: ", rec["total"])
```

<pre class="tfs-printed" markdown="0"><code>placeholders in the prompt: 2727 | our image tokens: 2727
text tokens around them: 25
largest difference from LLaVA-OneVision&#x27;s logits: 0.0
answer: 60.00
truth:  60.000</code></pre>

Las dos diferencias son cero. El proyector consiste en dos productos de matrices, y los tokens de imagen que hemos montado a mano, tesela a tesela, fila a fila y salto a salto, son exactamente los que produce el propio modelo. Entre el codificador y el modelo de lenguaje no hay nada más.

La respuesta merece una segunda mirada. El recibo dice *60.000*, que en Indonesia son sesenta mil rupias, con un punto para separar los miles.

El modelo contestó *60.00*. Leyó las cifras y las devolvió como un precio con centavos, el formato que domina en los textos de los que aprendió, y así el total quedó dividido por mil.

Más adelante compararemos las respuestas cifra por cifra. Esa comparación pasa por alto el separador, sea *60,000* o *60.000*, pero no un cero perdido. Leer un número y conocer la convención con que está escrito son dos habilidades distintas.

<p class="takeaway" markdown="1">Casi todo lo que lee aquí el modelo de lenguaje es imagen; el texto se queda en un par de docenas de tokens. La pregunta es una nota al pie de la foto, y la foto se paga, token por token, en todas las capas.</p>

## 4. Cómo ve el modelo de lenguaje un token de imagen
{: id="4-what-an-image-token-looks-like-to-the-language-model"}

El proyector se entrenó para colocar las características de la imagen donde el modelo de lenguaje pueda aprovecharlas. Lo natural es suponer que las convierte en algo parecido a palabras, y que el parche donde se lee *TOTAL* queda junto al embedding de «total».

Se puede comprobar. Los embeddings de entrada del modelo de lenguaje son una tabla de 152 mil vectores, uno por cada token del vocabulario, y con ellos vamos a comparar los tokens de imagen.

```python
with torch.no_grad():
    vocab = ov.get_input_embeddings().weight.float()
    text_ids = ids[0][ids[0] != image_token]
    words_in_prompt = vocab[text_ids]
    vocab_unit = F.normalize(vocab, dim=-1)
    image_nearest = (
        (F.normalize(image_tokens.float(), dim=-1) @ vocab_unit.T).max(-1).values
    )
    text_nearest = (
        (F.normalize(words_in_prompt, dim=-1) @ vocab_unit.T)
        .topk(2, dim=-1)
        .values[:, 1]
    )
rows_space = [
    {
        "vectors": "image tokens",
        "average length": image_tokens.float().norm(dim=-1).mean().item(),
        "cosine with the nearest vocabulary token": image_nearest.mean().item(),
    },
    {
        "vectors": "the prompt's word tokens",
        "average length": words_in_prompt.norm(dim=-1).mean().item(),
        "cosine with the nearest vocabulary token": text_nearest.mean().item(),
    },
]
table(pd.DataFrame(rows_space), digits=2)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">vectors</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">average length</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">cosine with the nearest vocabulary token</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">image tokens</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31.34</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the prompt&#x27;s word tokens</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.46</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.69</td></tr></tbody></table></div>

Las dos columnas dicen lo mismo. El vector de un token de imagen es unas setenta veces más largo que el de una palabra, y el embedding más cercano, entre 152 mil, apenas tiene que ver con él, con un coseno de 0,17. En cambio, una palabra del prompt encuentra una vecina próxima, con un coseno de 0,69.

Los tokens de imagen no viven entre las palabras. Ocupan una región propia del espacio, lejos del origen, como las imágenes y las leyendas de la lección 12, que formaban dos nubes separadas por la brecha entre modalidades (modality gap).

Schwettmann y sus colegas hicieron la misma prueba con un proyector conectado a GPT-J, y las palabras más cercanas a las imágenes proyectadas tenían tan poco sentido como las más cercanas a unos vectores aleatorios<sup class="cite">[<a href="#ref-13" id="cite-15" data-ref="13" aria-label="Referencia 13: Schwettmann, S., Chowdhury, N., Klein, S., Bau, D., &amp; Torralba, A. (2023). Multimodal neurons in pretrained text-only transformers. ICCV 2023 Workshops.">13</a>]</sup>. Shukor y Cord examinaron varios modelos multimodales y encontraron los tokens de imagen y los de texto en conos estrechos y distintos<sup class="cite">[<a href="#ref-14" id="cite-16" data-ref="14" aria-label="Referencia 14: Shukor, M., &amp; Cord, M. (2024). Implicit multimodal alignment: on the generalization of frozen LLMs to multimodal inputs. NeurIPS 2024.">14</a>]</sup>.

Eso no quiere decir que el modelo de lenguaje no sepa leerlos, solo que no los lee como palabras *de entrada*. La pregunta más precisa es en qué se va convirtiendo cada token de imagen a medida que sube por el modelo.

A eso responde la *lente de logits* (logit lens). Se toma el estado oculto de una capa cualquiera, se pasa por la normalización final y por la capa de salida como si esa capa fuera la última y se mira qué palabra predeciría<sup class="cite">[<a href="#ref-15" id="cite-17" data-ref="15" aria-label="Referencia 15: nostalgebraist (2020). Interpreting GPT: the logit lens. LessWrong.">15</a>]</sup>.

Neo y sus colegas lo hicieron con LLaVA y vieron aparecer nombres de objetos en las posiciones de la imagen, ya en las capas tardías<sup class="cite">[<a href="#ref-16" id="cite-18" data-ref="16" aria-label="Referencia 16: Neo, C., Ong, L., Torr, P., Geva, M., Krueger, D., &amp; Barez, F. (2024). Towards interpreting visual information processing in vision-language models. arXiv.">16</a>]</sup>. Con los recibos, la pregunta es si las palabras impresas en el papel aparecen en sus tokens de imagen.

Contamos, capa por capa, el porcentaje de tokens de imagen a los que la lente asigna una palabra de tres letras o más que está en el propio recibo (CORD trae anotadas todas las palabras). El nivel del azar es la proporción del vocabulario entero que representan esas palabras.

Para que las secuencias quepan en la memoria de una T4, cada recibo se reduce hasta caber en 864 píxeles, y aun así uno del tamaño más común ocupa unos cinco mil tokens de imagen.

```python
ov = ov.half()  # long sequences of hidden states: half precision is plenty for a lens
vocab_text = [
    ov_processor.tokenizer.decode([t]).strip().lower()
    for t in range(len(ov_processor.tokenizer))
]
lens_rows = []
for rec_lens in receipts[: 2 if SMOKE else 10]:
    small = rec_lens["image"].copy()
    small.thumbnail((864, 864))  # keeps the shape, fits both sides in 864 pixels
    inputs = ov_processor(images=small, text=ov_prompt, return_tensors="pt").to(device)
    inputs["pixel_values"] = inputs["pixel_values"].half()
    words = {w.lower().strip(".,:;()") for w in rec_lens["words"]}
    words = {
        w
        for w in words
        if len(w) >= 3 and not w.replace(".", "").replace(",", "").isdigit()
    }
    chance = sum(1 for v in vocab_text if len(v) >= 3 and v in words) / len(vocab_text)
    with torch.no_grad():
        out = ov.model(**inputs, output_hidden_states=True)
        states = (*out.hidden_states[:-1], out.last_hidden_state)  # the last one normed
        where = (inputs["input_ids"][0] == image_token).nonzero().flatten()
        for layer, state in enumerate(states):
            x = state[0, where]
            if (
                layer < len(states) - 1
            ):  # the lens: the final norm, then the output head
                x = ov.model.language_model.norm(x)
            top = [  # in chunks: 152 thousand logits per token add up
                t for c in x.split(1024) for t in ov.lm_head(c).argmax(-1).tolist()
            ]
            found = [
                vocab_text[t]
                for t in top
                if t < len(vocab_text) and vocab_text[t] in words
            ]
            lens_rows.append(
                dict(
                    receipt=rec_lens["id"],
                    layer=layer,
                    share=len(found) / len(top),
                    chance=chance,
                    found=sorted(set(found)),
                )
            )
    del out, states
    torch.cuda.empty_cache()
lens = pd.DataFrame(lens_rows)
by_layer = lens.groupby("layer")[["share", "chance"]].mean().reset_index()

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(
    by_layer["layer"],
    100 * by_layer["share"],
    color=COLORS["enc"],
    marker="o",
    ms=3,
    label="image tokens whose lens word is on the receipt",
)
ax.plot(
    by_layer["layer"],
    100 * by_layer["chance"],
    color=COLORS["muted"],
    ls="--",
    label="chance",
)
ax.set_xlabel("layer of the language model (0: the input)")
ax.set_ylabel("% of image tokens")
ax.set_title("The logit lens at a receipt's image tokens, layer by layer")
ax.legend(frameon=False, fontsize=9)
plt.show()
peak = by_layer.loc[by_layer["share"].idxmax()]
print(
    f"peak at layer {int(peak['layer'])}: {100 * peak['share']:.2f}% of image tokens, "
    f"{peak['share'] / max(peak['chance'], 1e-9):.0f} times the chance level"
)
print(
    "words found at the peak, first receipt:",
    lens[lens.layer == int(peak["layer"])]["found"].iloc[0][:15],
)
```

<img class="tfs-output" src="/assets/posts/arch/13/es/output-03.png" alt="La lente de logits en los tokens de imagen de los recibos, capa por capa. El porcentaje de tokens cuya palabra está en el recibo se mantiene en cero hasta la capa 11, sube a partir de la 12, llega a un 5,4% en la 22 y baja a un 2,3% en la 24; la línea discontinua, el nivel del azar, queda pegada al cero en todas las capas" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>peak at layer 22: 5.39% of image tokens, 320 times the chance level
words found at the peak, first receipt: [&#x27;tax&#x27;, &#x27;total&#x27;]</code></pre>

En la primera mitad del modelo no ocurre nada. Las palabras que la lente encuentra en las posiciones de la imagen coinciden con las del recibo tan poco como si salieran al azar.

Desde la capa 12 el porcentaje sube, y en la 22, de un total de 24, más o menos uno de cada veinte tokens de imagen se lee como una palabra impresa en su propio recibo, cientos de veces más de lo que daría el azar.

En las dos últimas capas vuelve a caer, porque los estados ocultos se orientan ya hacia el siguiente token de la respuesta. En el primer recibo, las palabras que aparecen en el punto más alto son *tax* («impuesto») y *total*, rótulos de la misma parte del papel por la que preguntamos.

Un cinco por ciento parece poco, pero el criterio es estricto. Un token solo cuenta si su palabra más probable es exactamente una del recibo, y la mayoría de los tokens de imagen cubren márgenes, sombras y la mesa que hay debajo del papel, donde no hay palabra que encontrar.

Neo y sus colegas, que contaban nombres de objetos en fotos de COCO, obtuvieron un 23,7% con LLaVA-1.5 y un 6,5% con Qwen2-VL 2B. Nuestro modelo de 500 millones de parámetros, con recibos indonesios, queda cerca de la segunda cifra.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

El proyector no traduce los píxeles a palabras. Deja sus vectores en una región del espacio del modelo de lenguaje donde no vive ninguna palabra, y son las capas profundas del modelo las que los convierten en algo que la capa de salida lee como las palabras del papel.
</div>

## 5. El precio de una imagen
{: id="5-the-price-of-a-picture"}

Un token de imagen cuesta lo mismo que una palabra: una fila en cada matriz de atención, un hueco en la caché KV de cada capa y su parte de los cálculos en cada bloque. Por eso lo primero que hay que preguntarle a un modelo de visión y lenguaje es cuántos tokens gasta en una imagen.

Los procesadores lo saben, y basta con preguntarles. Les damos imágenes en blanco de cuatro tamaños: el de una foto cuadrada pequeña, el de una captura de pantalla, el de una foto grande y el del recibo más común en CORD.

```python
PROCESSORS = {
    "LLaVA-1.5": "llava-hf/llava-1.5-7b-hf",
    "LLaVA-NeXT": "llava-hf/llava-v1.6-mistral-7b-hf",
    "LLaVA-OneVision": OV,
    "Qwen2-VL": "Qwen/Qwen2-VL-2B-Instruct",
    "Qwen2.5-VL": "Qwen/Qwen2.5-VL-3B-Instruct",
    "SmolVLM": "HuggingFaceTB/SmolVLM-256M-Instruct",
}
SIZES = [(448, 448), (768, 1024), (1536, 2048), common[::-1]]  # (height, width)
counts = []
for name, repo in PROCESSORS.items():
    processor = ov_processor if repo == OV else AutoProcessor.from_pretrained(repo)
    talk = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Hi"}]}
    ]
    prompt = processor.apply_chat_template(talk, add_generation_prompt=True)
    token = getattr(processor, "image_token_id", None)
    if token is None:
        token = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
    row = {"model": name}
    for h, w in SIZES:
        blank = Image.new("RGB", (w, h), (200, 200, 200))
        row[f"{w}×{h}"] = int(
            (
                processor(images=blank, text=prompt, return_tensors="pt")["input_ids"]
                == token
            ).sum()
        )
    counts.append(row)
counts = pd.DataFrame(counts)
display(table(counts, digits=0))

fig, ax = plt.subplots(figsize=(9, 3.8))
x = np.arange(len(counts))
for k, (h, w) in enumerate(SIZES):
    ax.bar(
        x + (k - 1.5) * 0.21,
        counts[f"{w}×{h}"],
        width=0.19,
        color=heat(0.3 + 0.7 * k / (len(SIZES) - 1)),
        label=f"{w}×{h} px" + (" (a receipt)" if (h, w) == common[::-1] else ""),
    )
ax.set_xticks(x, counts["model"], fontsize=9)
ax.set_ylabel("image tokens")
ax.set_title("The same image costs a different number of tokens in each model")
ax.legend(frameon=False, fontsize=9)
plt.show()
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">448×448</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">1024×768</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">2048×1536</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">864×1296</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">LLaVA-1.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">576</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">576</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">576</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">576</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">LLaVA-NeXT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,928</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,340</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,340</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,160</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">LLaVA-OneVision</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3,699</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,725</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7,309</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8,721</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen2-VL</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">999</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,015</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,426</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen2.5-VL</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">999</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,015</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,426</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">SmolVLM</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,088</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">832</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">832</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">832</td></tr></tbody></table></div>

<img class="tfs-output" src="/assets/posts/arch/13/es/output-04.png" alt="La misma imagen cuesta un número distinto de tokens en cada modelo. LLaVA-1.5 gasta siempre 576; LLaVA-NeXT, entre 2160 y 2928; LLaVA-OneVision tiene las barras más altas y llega a 8721 con el recibo; Qwen2-VL y Qwen2.5-VL van de 256 con el cuadrado pequeño a unos cuatro mil con la foto grande; SmolVLM se queda entre 832 y 1088" loading="lazy">

Aquí hay cuatro maneras de cobrar. LLaVA-1.5 aplica una tarifa plana de 576 tokens, sea la imagen una miniatura o un cartel.

LLaVA-NeXT y LLaVA-OneVision cortan la imagen en teselas, y OneVision es el más caro con cualquier tamaño. Hasta el cuadrado pequeño le cuesta 3699 tokens, porque el procesador lo amplía para llenar una cuadrícula de dos por dos teselas. Y la imagen que más le cuesta es el recibo, aunque la foto grande sea bastante mayor.

Un recibo alto encaja en una cuadrícula de cuatro teselas de alto y tres de ancho, y se queda justo por debajo del límite a partir del cual OneVision encoge el mapa. La foto grande sí supera ese límite, y acaba reducida a lo que darían nueve teselas.

Qwen2-VL y Qwen2.5-VL cobran por superficie, 256 tokens por el cuadrado pequeño y unos cuatro mil por la foto grande. SmolVLM es el caso raro. Cambia el tamaño de cada imagen para que su lado largo mida 2048 píxeles y la corta en teselas de 512, de modo que el cuadrado pequeño, ampliado hasta 2048 por 2048, le sale más caro que la foto grande.

La tarifa plana también tiene su costo. El procesador de LLaVA-1.5, tal como viene configurado en la versión de Hugging Face, ajusta la imagen para que el lado corto mida 336 píxeles y se queda con el cuadrado del centro. Sea cual sea la forma de la foto, el modelo no ve nada más.

CORD nos dice dónde está impreso el total de cada recibo, así que podemos contar cuántas veces queda fuera.

```python
def crop_square(image):
    """The middle square that a short-side resize and a centre crop keep: x, y, side."""
    w, h = image.size
    side = min(w, h)
    return (w - side) / 2, (h - side) / 2, side


def total_seen(rec):
    left, top, side = crop_square(rec["image"])
    x0, y0, x1, y1 = rec["box"]
    return left <= x0 and x1 <= left + side and top <= y0 and y1 <= top + side


boxed = [r for r in receipts if r["box"]]
lost = [r for r in boxed if not total_seen(r)]
print(
    f"totals wholly or partly outside the square: {len(lost)} of {len(boxed)} receipts"
)


def overshoot(rec):  # how far the total sticks out of the square, in pixels
    left, top, side = crop_square(rec["image"])
    x0, y0, x1, y1 = rec["box"]
    return max(left - x0, top - y0, x1 - left - side, y1 - top - side)


shown = max(lost, key=overshoot) if lost else typical
llava15 = AutoProcessor.from_pretrained(PROCESSORS["LLaVA-1.5"]).image_processor
seen = llava15(shown["image"], return_tensors="pt")["pixel_values"][0]
mean = torch.tensor(llava15.image_mean)[:, None, None]
std = torch.tensor(llava15.image_std)[:, None, None]
seen = (seen * std + mean).clamp(0, 1).permute(1, 2, 0)
w, h = shown["image"].size
left, top, side = crop_square(shown["image"])
x0, y0, x1, y1 = shown["box"]
fig, axes = plt.subplots(
    1, 2, figsize=(8, 4.6), gridspec_kw={"width_ratios": [w / h, 1]}
)
axes[0].imshow(shown["image"])
axes[0].add_patch(
    plt.Rectangle((left, top), side, side, fill=False, ec=COLORS["dec"], lw=2)
)
axes[0].add_patch(
    plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=COLORS["enc"], lw=2)
)
axes[0].set_title(f"the receipt, {w}×{h} px, total {shown['total']}", fontsize=10)
axes[1].imshow(seen)
axes[1].set_title(
    f"what LLaVA-1.5 gets: {seen.shape[1]}×{seen.shape[0]} px", fontsize=10
)
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>totals wholly or partly outside the square: 14 of 95 receipts</code></pre>

<img class="tfs-output" src="/assets/posts/arch/13/es/output-05.png" alt="Un recibo largo y lo que ve de él LLaVA-1.5. A la izquierda, la foto entera, de 3024 por 4032 píxeles, con el cuadrado central marcado en rojo y la línea del total en un recuadro verde azulado, justo debajo del borde; a la derecha, el cuadrado reducido a 336 por 336 píxeles, donde lo último que se lee es el subtotal" loading="lazy">

*Recibo: CORD (Naver Clova), CC BY 4.0.*

En este recibo, el cuadrado termina justo encima de la línea que importa. Al modelo le llegan todos los artículos y el subtotal, pero el total (en el recuadro verde azulado) se queda fuera. Lo mismo les ocurre, del todo o en parte, a 14 de los 95 recibos, más o menos uno de cada siete, y el total se pierde antes de que el modelo haya leído un solo token.

El LLaVA-1.5 original se entrenó con imágenes rellenadas hasta formar un cuadrado, donde el recibo cabe entero, aunque más pequeño; el procesador de la versión de Hugging Face recorta. La tarifa plana no deja más salidas que esas dos, y con un recibo largo cualquiera de ellas cuesta algo. Al recortar se pierden líneas; al rellenar, resolución.

¿Y cuánto cuesta un token? En memoria, lo que ocupa en la caché KV de la lección 8, donde cada token guarda una clave y un valor en cada capa. Para el modelo de lenguaje de Qwen2-VL 2B, la cuenta es esta.

```python
QV = "Qwen/Qwen2-VL-2B-Instruct"
qv_config = json.load(open(hf_hub_download(QV, "config.json")))
q_text = qv_config.get("text_config", qv_config)
head_dim = q_text["hidden_size"] // q_text["num_attention_heads"]
per_token = (
    2 * q_text["num_hidden_layers"] * q_text["num_key_value_heads"] * head_dim * 2
)  # K and V, fp16
layers, kv_heads = q_text["num_hidden_layers"], q_text["num_key_value_heads"]
print(
    f"KV cache per token: 2 × {layers} layers × {kv_heads} KV heads × {head_dim} × 2 bytes"
    f" = {per_token / 1024:.0f} KB"
)
for h, w in SIZES:
    n = int(counts.loc[counts.model == "Qwen2-VL", f"{w}×{h}"].iloc[0])
    print(f"  a {w}×{h} image: {n} tokens, {n * per_token / 2**20:.1f} MB of cache")
```

<pre class="tfs-printed" markdown="0"><code>KV cache per token: 2 × 28 layers × 2 KV heads × 128 × 2 bytes = 28 KB
  a 448×448 image: 256 tokens, 7.0 MB of cache
  a 1024×768 image: 999 tokens, 27.3 MB of cache
  a 2048×1536 image: 4015 tokens, 109.8 MB of cache
  a 864×1296 image: 1426 tokens, 39.0 MB of cache</code></pre>

Para una sola imagen es poco, 39 MB de caché por el recibo en una tarjeta de 16 GB. Deja de serlo cuando las imágenes se acumulan.

Piense en un chat con veinte fotos, en un PDF de cincuenta páginas escaneadas, en un minuto de video a dos cuadros por segundo. A mil tokens por imagen, las cincuenta páginas son cincuenta mil tokens, unos 1,4 GB de caché en este modelo de 2 mil millones de parámetros y muchas veces esa cantidad en uno grande. Y el trabajo de la atención crece con el cuadrado del número de tokens.

Cada diseño de esta lección responde a su manera a la pregunta de cuántos tokens merece una imagen, y también a la de cuáles.

## 6. Qwen2-VL y la imagen que conserva su forma
{: id="6-qwen2-vl-an-image-that-keeps-its-shape"}

Qwen2-VL tomó el otro camino<sup class="cite">[<a href="#ref-17" id="cite-19" data-ref="17" aria-label="Referencia 17: Wang, P., Bai, S., Tan, S., et al. (2024). Qwen2-VL: enhancing vision-language model&#x27;s perception of the world at any resolution. arXiv.">17</a>]</sup>. En vez de cortar la imagen en teselas para un codificador que solo admite cuadrados, sus autores entrenaron un Vision Transformer de 675 millones de parámetros que acepta imágenes de cualquier forma tal como vienen. Dos ideas lo hacen posible, y vamos a reconstruir las dos.

**La imagen conserva su forma.** El procesador redondea cada lado a un múltiplo de 28 píxeles y luego agranda o encoge la imagen entera hasta que su superficie quede entre dos límites, `min_pixels` y `max_pixels`.

El codificador la corta en parches de 14 píxeles y, después del último bloque, un *fusionador* (merger) junta cada grupo de 2×2 parches vecinos en un solo vector, con lo que un token cubre 28×28 píxeles. El número de tokens es la superficie dividida entre 28², y la superficie la elegimos nosotros.

En las versiones recientes de Transformers, los dos límites están en el `size` del procesador y se llaman `shortest_edge` y `longest_edge`, «lado más corto» y «lado más largo». Pese a los nombres, los dos son superficies en píxeles, y así los fija más abajo la función `qwen_inputs`.

```python
del ov  # LLaVA-OneVision's part is over: free the GPU for Qwen2-VL
torch.cuda.empty_cache()
qv_processor = AutoProcessor.from_pretrained(QV)
qv = Qwen2VLForConditionalGeneration.from_pretrained(
    QV, dtype=torch.float16, attn_implementation="sdpa"
)
qv = qv.to(device).eval()
limits = qv_processor.image_processor  # the defaults, before qwen_inputs changes them
default_min = getattr(limits, "min_pixels", None) or limits.size["shortest_edge"]
default_max = getattr(limits, "max_pixels", None) or limits.size["longest_edge"]
eos = qv.generation_config.eos_token_id
stop_ids = set(eos if isinstance(eos, list) else [eos])
stop_ids.add(qv_processor.tokenizer.convert_tokens_to_ids("<|im_end|>"))


def smart_resize(height, width, max_pixels, min_pixels=56 * 56, factor=28):
    h, w = (
        max(factor, round(height / factor) * factor),
        max(factor, round(width / factor) * factor),
    )
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h, w = (
            math.floor(height / beta / factor) * factor,
            math.floor(width / beta / factor) * factor,
        )
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h, w = (
            math.ceil(height * beta / factor) * factor,
            math.ceil(width * beta / factor) * factor,
        )
    return h, w


def qwen_inputs(image, text, budget):
    """Inputs for one image and a question, at most `budget` image tokens."""
    images = qv_processor.image_processor
    images.size = {
        "shortest_edge": min(budget, 16) * 28 * 28,
        "longest_edge": budget * 28 * 28,
    }
    talk = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}
    ]
    prompt = qv_processor.apply_chat_template(talk, add_generation_prompt=True)
    return qv_processor(images=image, text=prompt, return_tensors="pt").to(device)


budget = 1024
q_inputs = qwen_inputs(typical["image"], question, budget)
t, gh, gw = q_inputs["image_grid_thw"][0].tolist()
ours_h, ours_w = smart_resize(
    typical["image"].height,
    typical["image"].width,
    budget * 28 * 28,
    min(budget, 16) * 28 * 28,
)
print(
    "the receipt:",
    typical["image"].size,
    "→ ours:",
    (ours_w, ours_h),
    "| processor:",
    (gw * 14, gh * 14),
)
print(
    "patches of 14:",
    gh,
    "×",
    gw,
    "| after the 2×2 merger:",
    gh // 2,
    "×",
    gw // 2,
    "=",
    gh * gw // 4,
    "tokens",
)
print(
    "pixel_values:",
    tuple(q_inputs["pixel_values"].shape),
    "(patches, 3 channels × 2 frames × 14 × 14)",
)
cost = sorted(
    (h // 28) * (w // 28)
    for h, w in (
        smart_resize(r["image"].height, r["image"].width, default_max, default_min)
        for r in receipts
    )
)
print(
    f"with the default limits, {default_min:,} to {default_max:,} pixels, the receipts"
)
print(
    f"would cost {cost[0]:,} to {cost[-1]:,} tokens each, {cost[len(cost) // 2]:,} median"
)
```

<pre class="tfs-printed" markdown="0"><code>the receipt: (864, 1296) → ours: (728, 1092) | processor: (728, 1092)
patches of 14: 78 × 52 | after the 2×2 merger: 39 × 26 = 1014 tokens
pixel_values: (4056, 1176) (patches, 3 channels × 2 frames × 14 × 14)
with the default limits, 3,136 to 12,845,056 pixels, the receipts
would cost 96 to 15,552 tokens each, 1,426 median</code></pre>

Los parches llegan en una lista plana, cada uno desplegado en 1176 números, que salen de tres canales, 14×14 píxeles y dos cuadros (frames). Los cuadros son dos porque el mismo codificador lee también video, donde cada dos cuadros seguidos comparten parche; una imagen fija simplemente se repite.

Los límites importan más de lo que parece. Con los que el modelo trae por defecto, de 3136 a 12,8 millones de píxeles, nuestros recibos costarían entre 96 y 15 552 tokens cada uno, y el recibo mediano, 1426.

El más caro es la foto de 3024 por 4032 de la sección 5. A resolución completa, un solo recibo son quince mil tokens. Con un modelo de esta clase, el presupuesto es lo primero que se fija, y en lo que queda de lección lo fijaremos siempre.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/es/dynres-light.png" width="760" alt="Así ajusta Qwen2-VL el tamaño de una imagen. La imagen mantiene sus proporciones, con los lados redondeados a múltiplos de 28 píxeles y la superficie por debajo de un presupuesto. El codificador la corta en parches de 14 píxeles, y un fusionador junta cada grupo de 2 por 2 parches en un token, que cubre así 28 por 28 píxeles. Un recibo de 864 por 1296 se queda en 364 por 532 píxeles, 247 tokens, con un presupuesto de 256, y en 728 por 1092 píxeles, 1014 tokens, con uno de 1024" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/es/dynres-dark.png" width="760" alt="Así ajusta Qwen2-VL el tamaño de una imagen. La imagen mantiene sus proporciones, con los lados redondeados a múltiplos de 28 píxeles y la superficie por debajo de un presupuesto. El codificador la corta en parches de 14 píxeles, y un fusionador junta cada grupo de 2 por 2 parches en un token, que cubre así 28 por 28 píxeles. Un recibo de 864 por 1296 se queda en 364 por 532 píxeles, 247 tokens, con un presupuesto de 256, y en 728 por 1092 píxeles, 1014 tokens, con uno de 1024" loading="lazy">

**Posiciones en tres dimensiones.** Un Transformer con posiciones rotatorias (lección 6) sabe dónde está un token por un solo número. Para una imagen eso no funciona bien, porque dos tokens que se tocan, uno encima del otro, quedarían a una fila entera de tokens de distancia.

*M-RoPE*, la solución de Qwen2-VL, le da a cada token tres posiciones, un tiempo, una fila y una columna, y reparte las dimensiones rotatorias de cada cabeza de atención en tres grupos, para que cada grupo gire según una de ellas. Los tokens de texto llevan el mismo número en las tres, así que para el texto no cambia nada. La regla es corta y la podemos escribir entera.

```python
def mrope_positions(input_ids, image_token, grid_h, grid_w):
    """Three positions per token, (time, row, column), for one image of grid_h × grid_w."""
    n = len(input_ids)
    start = int((input_ids == image_token).nonzero()[0])
    positions = torch.zeros(3, n, dtype=torch.long)
    positions[:, :start] = torch.arange(
        start
    )  # text before the image: the same number three times
    image = torch.arange(grid_h * grid_w)
    positions[0, start : start + grid_h * grid_w] = start  # one frame: one time step
    positions[1, start : start + grid_h * grid_w] = start + image // grid_w  # rows
    positions[2, start : start + grid_h * grid_w] = start + image % grid_w  # columns
    resume = start + max(grid_h, grid_w)
    after = n - (start + grid_h * grid_w)
    positions[:, start + grid_h * grid_w :] = resume + torch.arange(after)
    return positions


q_ids = q_inputs["input_ids"][0].cpu()
ours_pos = mrope_positions(q_ids, qv.config.image_token_id, gh // 2, gw // 2)


def rope_index(inputs):
    """Qwen2-VL's own positions, through either of its two signatures across versions."""
    extra = {k: inputs[k] for k in ("mm_token_type_ids",) if k in inputs}
    try:
        return qv.model.get_rope_index(
            inputs["input_ids"],
            image_grid_thw=inputs["image_grid_thw"],
            attention_mask=inputs["attention_mask"],
            **extra,
        )[0]
    except TypeError:
        return qv.model.get_rope_index(
            inputs["input_ids"],
            inputs.get("mm_token_type_ids"),
            inputs["image_grid_thw"],
            None,
            inputs["attention_mask"],
        )[0]


theirs_pos = rope_index(q_inputs)
print("positions equal to Qwen2-VL's:", torch.equal(ours_pos, theirs_pos[:, 0].cpu()))
print("tokens in the sequence:", len(q_ids), "| largest position:", int(ours_pos.max()))
```

<pre class="tfs-printed" markdown="0"><code>positions equal to Qwen2-VL&#x27;s: True
tokens in the sequence: 1052 | largest position: 76</code></pre>

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/es/mrope-light.png" width="760" alt="Las posiciones de Qwen2-VL en tres números. Cada token tiene una posición de tiempo, una de altura y una de anchura. Los 4 tokens de texto anteriores a la imagen cuentan de 0 a 3 en las tres. Los tokens de la imagen, de 3 por 4, mantienen el tiempo en 4 y toman las alturas de 4 a 6 y las anchuras de 4 a 7, de modo que los vecinos en la imagen son vecinos también en posición. El texto que sigue continúa en 8, el inicio de la imagen más su lado mayor, aunque la imagen tenga 12 tokens" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/es/mrope-dark.png" width="760" alt="Las posiciones de Qwen2-VL en tres números. Cada token tiene una posición de tiempo, una de altura y una de anchura. Los 4 tokens de texto anteriores a la imagen cuentan de 0 a 3 en las tres. Los tokens de la imagen, de 3 por 4, mantienen el tiempo en 4 y toman las alturas de 4 a 6 y las anchuras de 4 a 7, de modo que los vecinos en la imagen son vecinos también en posición. El texto que sigue continúa en 8, el inicio de la imagen más su lado mayor, aunque la imagen tenga 12 tokens" loading="lazy">

Nuestras tres posiciones son las de Qwen2-VL, token por token. Lo interesante está en la última línea. La secuencia tiene 1052 tokens, y la posición más alta es 76.

Los 1014 tokens del recibo hicieron avanzar el contador de posiciones solo 39 pasos, tantos como filas tiene su cuadrícula, porque el texto que va detrás retoma la cuenta en la posición inicial de la imagen más su lado mayor.

Una imagen ocupa mil lugares en la atención y en la memoria del modelo de lenguaje, pero hace avanzar la cuenta de posiciones solo unas docenas de pasos. Gracias a eso, en un documento largo y lleno de imágenes el texto no acaba en posiciones que el modelo casi no vio mientras se entrenaba.

## 7. Leer con un presupuesto
{: id="7-reading-under-a-budget"}

Llegamos al experimento que toda la lección venía preparando. Con Qwen2-VL elegimos nosotros cuántos tokens puede costar una imagen, así que podemos hacerles a los recibos y a los gráficos las mismas preguntas con presupuestos de 64 a 2048 tokens y ver qué se gana con cada token de más.

Con 64 tokens, un recibo es una miniatura de un par de cientos de píxeles de lado; con 2048 se lee hasta la letra pequeña.

Las respuestas se comparan con la correcta cifra por cifra, de modo que «60,000», «60.000» y «Rp 60.000» valen todas por 60000.

```python
def digits(text):
    return re.sub(r"\D", "", text or "")


def answer(inputs, max_new_tokens=14):
    with torch.no_grad():
        out = qv.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return qv_processor.decode(
        out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )


def chart_question(chart):
    return f"What is the value shown for {chart['label']}? Answer with the number only."


BUDGETS = [64, 256] if SMOKE else [64, 128, 256, 512, 1024, 2048]
budget_rows, examples = [], []
for budget in BUDGETS:
    for kind, items in (("receipts", receipts), ("charts", charts)):
        right, tokens, seconds = 0, [], []
        for item in items:
            text = question if kind == "receipts" else chart_question(item)
            truth = item["total"] if kind == "receipts" else item["value"]
            inputs = qwen_inputs(item["image"], text, budget)
            start = time.time()
            said = answer(inputs)
            seconds.append(time.time() - start)
            right += digits(said) == digits(truth)
            tokens.append(int((inputs["input_ids"] == qv.config.image_token_id).sum()))
            if item is typical:
                examples.append((budget, said))
        budget_rows.append(
            dict(
                kind=kind,
                budget=budget,
                tokens=np.mean(tokens),
                accuracy=right / len(items),
                seconds=np.mean(seconds),
            )
        )
budgets = pd.DataFrame(budget_rows)
display(table(budgets, digits=2))

fig, ax = plt.subplots(figsize=(8, 3.8))
for kind, color in (("receipts", COLORS["enc"]), ("charts", COLORS["data"])):
    part = budgets[budgets.kind == kind]
    ax.plot(part["tokens"], 100 * part["accuracy"], marker="o", color=color, label=kind)
ax.set_xscale("log", base=2)
ax.set_xticks(BUDGETS[:-1], [f"{b:,}" for b in BUDGETS[:-1]], minor=False)
ax.minorticks_off()
ax.set_xlabel("image tokens actually used (log scale)")
ax.set_ylabel("% answered exactly")
ax.set_title("Qwen2-VL 2B reading receipts and charts under a token budget")
ax.legend(frameon=False)
plt.show()
print("our receipt, answer by budget:", examples, "| truth:", typical["total"])
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">kind</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">budget</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">accuracy</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">seconds</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">55.48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.36</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.19</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.21</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">117.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.74</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.36</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">112.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">245.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.82</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.44</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">240.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.30</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">470.35</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.86</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.63</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">476.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.48</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">888.16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.88</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.09</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">522.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,324.11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.88</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.83</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">522.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td></tr></tbody></table></div>

<img class="tfs-output" src="/assets/posts/arch/13/es/output-06.png" alt="Aciertos de Qwen2-VL 2B con recibos y gráficos según los tokens gastados. Los recibos suben de un 38% con unos 55 tokens a un 74% con 117 y un 82% con 246, y se estancan en un 88% a partir de unos 890; los gráficos pasan de un 19% con 60 tokens a un 100% con 240 y ahí se quedan. La escala de tokens es logarítmica" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>our receipt, answer by budget: [(64, &#x27;100&#x27;), (128, &#x27;20000&#x27;), (256, &#x27;100,000&#x27;), (512, &#x27;100,000&#x27;), (1024, &#x27;72,000&#x27;), (2048, &#x27;100,000&#x27;)] | truth: 28,000</code></pre>

Las dos curvas se parecen poco. Con los gráficos, el modelo pasa de adivinar a acertarlo todo entre los 64 y los 256 tokens, y de ahí no se mueve. Los números están impresos siempre con la misma tipografía en una imagen de 800 píxeles, y en cuanto cada token cubre el espacio de unos pocos caracteres, todos los rótulos se leen.

Los gráficos, además, se detienen en 522 tokens, los de su tamaño original, porque el procesador nunca agranda una imagen para llenar el presupuesto.

La curva de los recibos sube muy deprisa hasta los 256 tokens y luego se aplana, con un 82% de aciertos cerca de los 250 y un 88% cerca de los 900. Con 2048 el modelo no acierta ni uno más, y el recibo medio gasta solo 1324 tokens, porque muchos son tan pequeños que no agotan el presupuesto.

Los últimos puntos son los más caros. Contestar sobre un recibo lleva cerca de un tercio de segundo con el presupuesto más pequeño y casi dos segundos con el más grande.

<p class="takeaway" markdown="1">Con Qwen2-VL 2B, los recibos dejan de mejorar hacia los mil tokens de imagen, y los gráficos hacia los 250. Una vez que la letra se lee, un presupuesto mayor alarga la espera y deja los aciertos donde estaban.</p>

```python
W, H = typical["image"].size
x0, y0, x1, y1 = typical["box"]
line = y1 - y0  # one printed line, from CORD's box of the total
region = (0, max(0, round(y0 - 3.2 * line)), W, min(H, round(y1 + 4.6 * line)))
fig, axes = plt.subplots(3, 1, figsize=(9, 7.4))
for ax, b in zip(axes, [64, 256, 1024]):
    h, w = smart_resize(H, W, b * 28 * 28, min(b, 16) * 28 * 28)
    seen = typical["image"].resize((w, h), Image.BICUBIC).resize((W, H), Image.NEAREST)
    ax.imshow(seen.crop(region))
    tokens = (h // 28) * (w // 28)
    ax.set_title(f"budget {b}: the receipt at {w}×{h} px, {tokens} tokens", loc="left")
    ax.axis("off")
plt.suptitle("The lines around the total, as the encoder sees them", fontsize=11)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/13/es/output-07.png" alt="Las líneas cercanas al total, tal como las ve el codificador con tres presupuestos. Con 64 tokens, las cifras son manchas de píxeles; con 256 ya se leen los renglones de la venta, del efectivo y del cambio; con 1024, las mismas letras se ven un poco más nítidas" loading="lazy">

*Recibo: CORD (Naver Clova), CC BY 4.0, las líneas cercanas al total con la resolución que da cada presupuesto.*

Con 64 tokens, el recibo mide 168 por 252 píxeles y sus cifras son borrones. Con 256 se lee cada línea, también la de *TOTAL SALES* («ventas totales»), con sus 28 000, y sin embargo el modelo falla con este recibo en todos los presupuestos.

De 256 tokens en adelante contesta 100 000, el efectivo que entregó el cliente, salvo con 1024, donde contesta 72 000, el cambio. Lee los números y se equivoca de línea. Con más píxeles se lee mejor, pero ningún píxel le enseña al modelo cuál de esos números es el total.

## 8. Descartar tokens de imagen dentro del modelo
{: id="8-dropping-image-tokens-inside-the-model"}

Si una imagen cuesta mil tokens, quizá el modelo no los necesite todos después de haberla mirado.

Chen y sus colegas midieron adónde va la atención de LLaVA-1.5 y vieron que, pasada la segunda capa, los tokens de imagen reciben muy poca. Su método, FastV, los ordena en la capa 2 por la atención que reciben, descarta la mitad menos atendida y sigue por las demás capas con lo que queda<sup class="cite">[<a href="#ref-18" id="cite-20" data-ref="18" aria-label="Referencia 18: Chen, L., Zhao, H., Liu, T., et al. (2024). An image is worth 1/2 tokens after layer 2: plug-and-play inference acceleration for large vision-language models. ECCV 2024.">18</a>]</sup>.

Con LLaVA-1.5 13B, los autores informan de un 45% menos de operaciones (FLOP) sin ninguna pérdida en sus pruebas.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/es/pruning-light.png" width="760" alt="Así poda FastV los tokens de imagen dentro del modelo de lenguaje. Todos los tokens pasan por las dos primeras capas. En la capa 2, los de imagen se ordenan por la atención que reciben de los demás; solo los más atendidos, dibujados en color vivo, siguen hacia las capas posteriores junto con todos los tokens de texto, y el resto, en color apagado, se descarta. Las capas posteriores trabajan menos, y la cuestión es cuánto empeora la respuesta. Como control, se descarta al azar la misma cantidad de tokens de imagen" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/es/pruning-dark.png" width="760" alt="Así poda FastV los tokens de imagen dentro del modelo de lenguaje. Todos los tokens pasan por las dos primeras capas. En la capa 2, los de imagen se ordenan por la atención que reciben de los demás; solo los más atendidos, dibujados en color vivo, siguen hacia las capas posteriores junto con todos los tokens de texto, y el resto, en color apagado, se descarta. Las capas posteriores trabajan menos, y la cuestión es cuánto empeora la respuesta. Como control, se descarta al azar la misma cantidad de tokens de imagen" loading="lazy">

Sus pruebas preguntaban sobre todo por lo que se ve en una foto. Leer es otra cosa, porque el único parche donde está el total puede parecer poco importante en la capa 2. Para comprobarlo necesitamos un bucle propio sobre las capas de Qwen2-VL, ya que la poda ocurre en mitad de la pasada hacia adelante.

El bucle lleva la secuencia entera por las primeras capas, ordena los tokens de imagen en la capa 2 y descarta una parte, sigue por las capas restantes con la secuencia acortada y después escribe la respuesta token a token. En su caché, las primeras capas recuerdan todos los tokens, y las posteriores solo los conservados.

Comparamos tres reglas para decidir con qué tokens quedarse. La primera es la de FastV, la atención que cada token de imagen recibe, en promedio, de los tokens que pueden verlo. La segunda, más sencilla, mira solo la atención del último token del prompt. La tercera elige al azar la misma cantidad y sirve de control, porque cualquier método de este tipo tiene que superar al azar.

```python
from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_rotary_pos_emb


def attention_at(layer, hidden, positions, rotary):
    """The attention weights of one layer, averaged over heads: (queries, keys)."""
    attn = layer.self_attn
    x = layer.input_layernorm(hidden)
    n = x.shape[1]
    cos, sin = rotary(x, positions)
    q = attn.q_proj(x).view(1, n, -1, attn.head_dim).transpose(1, 2)
    k = attn.k_proj(x).view(1, n, -1, attn.head_dim).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    k = k.repeat_interleave(
        q.shape[1] // k.shape[1], dim=1
    )  # grouped-query attention, lesson 6
    scores = (q @ k.transpose(-1, -2)).float() * attn.scaling
    scores = scores + torch.full((n, n), float("-inf"), device=scores.device).triu(1)
    return torch.softmax(scores, -1)[0].mean(0)


def embed(inputs):
    """Prompt embeddings with the image spliced in, the 3D positions, the image mask."""
    ids = inputs["input_ids"]
    hidden = qv.get_input_embeddings()(ids).clone()
    image = qv.model.get_image_features(
        inputs["pixel_values"], inputs["image_grid_thw"]
    ).pooler_output
    is_image = ids[0] == qv.config.image_token_id
    hidden[0, is_image] = torch.cat(list(image), 0).to(hidden.dtype)
    return hidden, rope_index(inputs), is_image


def choose(rule, n_keep, where, layer, hidden, positions, seed=0):
    """The image tokens a rule keeps at this layer, as positions in the sequence."""
    if rule == "random":
        order = torch.randperm(
            len(where), generator=torch.Generator().manual_seed(seed)
        )
        return where[order[:n_keep].to(where.device)]
    att = attention_at(layer, hidden, positions, qv.model.language_model.rotary_emb)
    if rule == "fastv":  # received from all the tokens that can see it, on average
        received = att.sum(0) / torch.arange(att.shape[0], 0, -1, device=att.device)
    else:  # "last": received from the prompt's last token only
        received = att[-1]
    return where[received[where].topk(n_keep).indices]


def generate_pruned(
    inputs, keep=1.0, rule="fastv", layer_k=2, max_new_tokens=14, seed=0
):
    lm = qv.model.language_model
    with torch.no_grad():
        hidden, positions, is_image = embed(inputs)
        cache = (
            DynamicCache(config=lm.config)
            if "config" in DynamicCache.__init__.__code__.co_varnames
            else DynamicCache()
        )
        for index, layer in enumerate(lm.layers):
            if index == layer_k and keep < 1.0:
                where = is_image.nonzero().flatten()
                n_keep = max(1, round(len(where) * keep))
                chosen = choose(rule, n_keep, where, layer, hidden, positions, seed)
                kept = ~is_image.clone()
                kept[chosen] = True
                hidden, positions = hidden[:, kept], positions[:, :, kept]
            cos, sin = lm.rotary_emb(hidden, positions)
            hidden = layer(
                hidden,
                position_ids=positions,
                past_key_values=cache,
                use_cache=True,
                position_embeddings=(cos, sin),
            )
        logits = qv.lm_head(lm.norm(hidden[:, -1:]))
        out, nxt = [], int(positions.max()) + 1
        for step in range(max_new_tokens):
            token = int(logits[0, -1].argmax())
            if token in stop_ids:
                break
            out.append(token)
            x = qv.get_input_embeddings()(torch.tensor([[token]], device=device))
            p = torch.full((3, 1, 1), nxt + step, device=device, dtype=torch.long)
            cos, sin = lm.rotary_emb(x, p)
            for layer in lm.layers:
                x = layer(
                    x,
                    position_ids=p,
                    past_key_values=cache,
                    use_cache=True,
                    position_embeddings=(cos, sin),
                )
            logits = qv.lm_head(lm.norm(x))
    return qv_processor.tokenizer.decode(out, skip_special_tokens=True)


check = qwen_inputs(typical["image"], question, 1024)
print("our loop:          ", generate_pruned(check))
print("Qwen2-VL's generate:", answer(check))
```

<pre class="tfs-printed" markdown="0"><code>our loop:           72,000
Qwen2-VL&#x27;s generate: 72,000</code></pre>

Sin podar nada, nuestro bucle y el `generate` de la biblioteca dan la misma respuesta, así que el bucle está bien. Ahora viene el experimento, con un presupuesto de 1024 tokens, en el que conservamos la mitad, la cuarta parte o la décima parte de los tokens de imagen.

```python
KEEPS = [1.0, 0.25] if SMOKE else [1.0, 0.5, 0.25, 0.1]
prune_rows = []
for kind, items in (("receipts", receipts), ("charts", charts)):
    for rule in ("fastv", "last", "random"):
        for keep in KEEPS:
            if keep == 1.0 and rule != "fastv":
                continue  # nothing dropped: the same for every rule
            right, seconds, tokens = 0, [], []
            for j, item in enumerate(items):
                text = question if kind == "receipts" else chart_question(item)
                truth = item["total"] if kind == "receipts" else item["value"]
                inputs = qwen_inputs(item["image"], text, 1024)
                n_image = int((inputs["input_ids"] == qv.config.image_token_id).sum())
                tokens.append(max(1, round(n_image * keep)))
                start = time.time()
                said = generate_pruned(inputs, keep=keep, rule=rule, seed=j)
                seconds.append(time.time() - start)
                right += digits(said) == digits(truth)
            prune_rows.append(
                dict(
                    kind=kind,
                    rule="all kept" if keep == 1.0 else rule,
                    keep=keep,
                    tokens=np.mean(tokens),
                    accuracy=right / len(items),
                    seconds=np.mean(seconds),
                )
            )
pruned = pd.DataFrame(prune_rows)
display(table(pruned, digits=2))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, kind in zip(axes, ("receipts", "charts")):
    part = pruned[pruned.kind == kind]
    full = part[part.keep == 1.0]["accuracy"].iloc[0]
    for rule, color, label in (
        ("fastv", COLORS["att"], "FastV (average received)"),
        ("last", COLORS["dec"], "attention from the last token"),
        ("random", COLORS["muted"], "random"),
    ):
        r = part[part.rule == rule].sort_values("keep")
        ax.plot(
            [*r["keep"], 1.0],
            [*(100 * r["accuracy"]), 100 * full],
            marker="o",
            color=color,
            label=label,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(KEEPS, [f"{k:.0%}" for k in KEEPS])
    ax.minorticks_off()
    ax.set_xlabel("share of image tokens kept after layer 2")
    ax.set_title(kind)
axes[0].set_ylabel("% answered exactly")
axes[1].legend(frameon=False, fontsize=9)
plt.suptitle("Which image tokens can a reading model lose?", fontsize=12)
plt.tight_layout()
plt.show()
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">kind</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">rule</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">keep</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">accuracy</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">seconds</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all kept</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">888.16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.88</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.08</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">fastv</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">444.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.74</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.95</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">fastv</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">222.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.88</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">fastv</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.83</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">last</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">444.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.47</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.92</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">last</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">222.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.81</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">last</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.75</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">444.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.66</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.95</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">222.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.88</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.83</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all kept</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">522.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">fastv</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">261.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.49</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">fastv</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">130.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.41</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.46</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">fastv</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.02</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.41</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">last</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">261.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.49</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">last</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">130.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.45</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">last</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.42</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">261.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.75</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.48</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">130.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.46</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.45</td></tr></tbody></table></div>

<img class="tfs-output" src="/assets/posts/arch/13/es/output-08.png" alt="Aciertos con recibos y gráficos según la parte de los tokens de imagen que se conserva. En los recibos, FastV va algo por encima del azar con cada recorte; en los gráficos lo supera con la mitad de los tokens y cae por debajo con la cuarta parte y con la décima. La atención del último token queda la última en los dos paneles y baja hasta cero" loading="lazy">

Destacan tres resultados. La peor regla, siempre, es la atención del último token. Queda por detrás del azar, y con la décima parte de los tokens no acierta nada.

FastV, que promedia, elige bien mientras conserva la mitad, tal como vieron sus autores. Acierta con un 74% de los recibos, frente al 66% del azar, y con un 90% de los gráficos, frente al 75%. Pero cuanto más recorta, menos vale su orden. En los gráficos queda por debajo del azar con la cuarta parte y se hunde con la décima, un 2% frente a un 14%.

Y ninguna regla iguala al modelo sin podar, ni siquiera con la mitad de los tokens. FastV descartaba esa mitad sin perder nada cuando le preguntaban por lo que se ve en una foto, donde muchos parches repiten la misma información; un total impreso una sola vez en un recibo no tiene copia de respaldo.

El tiempo que se ahorra aquí es modesto, cerca de una octava parte con la mitad de los tokens. En un modelo de 2 mil millones de parámetros que contesta con unos pocos tokens, buena parte del tiempo se va en el codificador visual, que trabaja entero antes de que se pode nada, y en el bucle que escribe token a token.

Para entender por qué las reglas dan resultados tan distintos, miremos con qué tokens se queda cada una. Aquí están un gráfico y nuestro recibo con la cuarta parte de sus tokens de imagen; los descartados se ven atenuados.

```python
def kept_grid(inputs, rule, keep, layer_k=2):
    """Which image tokens a rule keeps, as a grid of the image's shape."""
    lm = qv.model.language_model
    with torch.no_grad():
        hidden, positions, is_image = embed(inputs)
        for layer in lm.layers[:layer_k]:
            cos, sin = lm.rotary_emb(hidden, positions)
            hidden = layer(
                hidden, position_ids=positions, position_embeddings=(cos, sin)
            )
        where = is_image.nonzero().flatten()
        n_keep = max(1, round(len(where) * keep))
        chosen = choose(rule, n_keep, where, lm.layers[layer_k], hidden, positions)
    mask = torch.zeros_like(is_image)
    mask[chosen] = True
    _, gh, gw = inputs["image_grid_thw"][0].tolist()
    return mask[where].view(gh // 2, gw // 2).cpu().numpy()


RULES = [("fastv", "FastV"), ("last", "the last token"), ("random", "random")]
shown = [
    (charts[0], qwen_inputs(charts[0]["image"], chart_question(charts[0]), 1024)),
    (typical, qwen_inputs(typical["image"], question, 1024)),
]
shapes = [inputs["image_grid_thw"][0].tolist() for _, inputs in shown]
fig, axes = plt.subplots(
    2,
    3,
    figsize=(11, 8.4),
    gridspec_kw={"height_ratios": [h / w for _, h, w in shapes]},
)
for row, (item, inputs) in enumerate(shown):
    _, gh, gw = inputs["image_grid_thw"][0].tolist()
    picture = item["image"].resize((gw * 14, gh * 14), Image.BICUBIC)
    for ax, (rule, name) in zip(axes[row], RULES):
        mask = kept_grid(inputs, rule, 0.25)
        veil = np.zeros((*mask.shape, 4))
        veil[~mask] = [1, 1, 1, 0.8]  # dropped tokens: faded
        ax.imshow(picture)
        ax.imshow(veil, extent=(0, gw * 14, gh * 14, 0), interpolation="nearest")
        ax.set_title(f"{name} keeps {int(mask.sum())} of {mask.size}", fontsize=10)
        ax.axis("off")
plt.suptitle(
    "A quarter of the image tokens, chosen at layer 2 by each rule", fontsize=12
)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/13/es/output-09.png" alt="La cuarta parte de los tokens de imagen que conserva cada regla en la capa 2. Arriba, un gráfico de barras, con 130 tokens de 522; abajo, el recibo, con 254 de 1014. FastV y la regla del último token gastan muchos en el borde negro de la foto, en la franja gris de abajo y dentro de las barras; los elegidos al azar se reparten por toda la imagen" loading="lazy">

*Recibo: CORD (Naver Clova), CC BY 4.0. Gráfico: dibujado en este notebook.*

Las imágenes explican las curvas. En la capa 2, la atención del último token se dirige a bloques donde no hay nada. En el recibo son los bordes negros de la foto y la franja gris lisa de abajo; en el gráfico, el interior macizo de las barras.

FastV reparte mejor su cuarta parte y recoge el extremo de las barras altas, con sus rótulos, y algo del texto del recibo, pero también gasta una buena parte en el borde oscuro y en la franja gris.

La selección al azar conserva una muestra escasa pero uniforme de todo, y una muestra uniforme de un recibo contiene un trocito de cada línea.

Que las zonas lisas y vacías acaparen atención es un hábito conocido de los Transformers. Los Vision Transformer guardan información global en unos pocos parches del fondo, cuyos vectores alcanzan una longitud inusual<sup class="cite">[<a href="#ref-19" id="cite-21" data-ref="19" aria-label="Referencia 19: Darcet, T., Oquab, M., Mairal, J., &amp; Bojanowski, P. (2024). Vision Transformers need registers. ICLR 2024.">19</a>]</sup>, y los modelos de lenguaje concentran la atención en unos pocos tokens que apenas significan nada, los *sumideros de atención* (attention sinks)<sup class="cite">[<a href="#ref-20" id="cite-22" data-ref="20" aria-label="Referencia 20: Xiao, G., Tian, Y., Chen, B., Han, S., &amp; Lewis, M. (2024). Efficient streaming language models with attention sinks. ICLR 2024.">20</a>]</sup>. Una regla que ordena los tokens por la atención que reciben encuentra primero esos.

Para gastar menos tokens en una imagen hay un recurso más sencillo, y ya lo hemos medido: enviar una imagen más pequeña. La tabla compara cada poda con la prueba de la sección 7 más parecida en número de tokens.

```python
pairs = []
for kind in ("receipts", "charts"):
    sized = budgets[budgets.kind == kind]
    for _, run in pruned[(pruned.kind == kind) & (pruned.rule == "fastv")].iterrows():
        if run["keep"] == 1.0:
            continue
        near = sized.iloc[(sized["tokens"] - run["tokens"]).abs().argmin()]
        pairs.append(
            {
                "images": kind,
                "FastV: tokens kept": run["tokens"],
                "FastV: accuracy": run["accuracy"],
                "smaller image: tokens": near["tokens"],
                "smaller image: accuracy": near["accuracy"],
            }
        )
display(table(pd.DataFrame(pairs), digits=2))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">images</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">FastV: tokens kept</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">FastV: accuracy</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">smaller image: tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">smaller image: accuracy</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">444.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.74</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">470.35</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.86</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">222.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">245.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.82</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">receipts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">117.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.74</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">261.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">240.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">130.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.41</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">112.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.67</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">charts</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.02</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.19</td></tr></tbody></table></div>

La imagen pequeña gana todas las comparaciones, y por más diferencia donde más importa. Con alrededor de cien tokens de imagen, un recibo encogido hasta caber en ellos se lee bien el 74% de las veces, y uno de tamaño completo, podado hasta un número parecido de tokens, el 23%.

Es verdad que, en la mayoría de las comparaciones, la imagen pequeña gastaba algunos tokens más, pero eso no explica una diferencia tan grande. Por encima de los 250 tokens, la curva de la sección 7 es casi plana, y por debajo, donde sube con fuerza, el recibo encogido se lee bien el 38% de las veces con solo 55 tokens.

Al encoger una imagen se pierde detalle en todas partes, pero no se pierde ninguna línea, y el codificador, que ha visto la imagen entera, condensa en cada token lo que puede.

La poda conserva todo el detalle en los tokens que deja y no guarda nada del resto, y la línea que descarta puede ser la única que importaba. Además, la imagen pequeña sale más barata, porque también le ahorra trabajo al codificador.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

Un método que descarta tokens tiene que superar dos referencias: una selección al azar del mismo tamaño y el mismo modelo con una imagen más pequeña. FastV superó la primera por unos puntos en los recibos y, en los gráficos, solo mientras conservó la mitad de los tokens. La segunda no la superó nunca.
</div>

## 9. Los modelos de visión y lenguaje de hoy
{: id="9-where-vision-language-models-are-today"}

**La línea Qwen.** Qwen2.5-VL mantuvo la resolución dinámica y la abarató. De los 32 bloques del codificador, todos menos cuatro atienden solo dentro de ventanas de 112×112 píxeles, y las posiciones temporales de los cuadros de video se guían por el reloj y ya no por el número de cuadro<sup class="cite">[<a href="#ref-21" id="cite-23" data-ref="21" aria-label="Referencia 21: Bai, S., Chen, K., Liu, X., et al. (2025). Qwen2.5-VL technical report. arXiv.">21</a>]</sup>.

Qwen3-VL, a finales de 2025, pasó a parches de 16 píxeles, con lo que un token cubre 32×32. También entrelazó los tres grupos de M-RoPE a lo largo de las frecuencias rotatorias, para que al tiempo, a las filas y a las columnas les tocaran frecuencias rápidas y lentas, en vez de un solo bloque a cada uno. Y con lo que sus autores llaman DeepStack llevó características de tres profundidades del codificador a las primeras capas del modelo de lenguaje<sup class="cite">[<a href="#ref-22" id="cite-24" data-ref="22" aria-label="Referencia 22: Qwen Team (2025). Qwen3-VL technical report. arXiv.">22</a>]</sup>.

Ahí la visión dejó de ser una línea aparte. Desde Qwen3.5, publicado en febrero de 2026, los modelos principales de Qwen se entrenan desde el principio con imágenes y texto juntos, y no hay ningún Qwen3.5-VL que descargar <sup class="cite">[<a href="#ref-23" id="cite-25" data-ref="23" aria-label="Referencia 23: Qwen Team (2026). Qwen3.5 model card. Hugging Face.">23</a>]</sup>.

**Otras familias abiertas.** InternVL corta teselas como LLaVA, de 448 píxeles, pero reúne cada bloque de 2×2 vectores vecinos en uno solo mediante una reordenación llamada *pixel shuffle*, y así cada tesela cuesta 256 tokens en vez de 1024<sup class="cite">[<a href="#ref-24" id="cite-26" data-ref="24" aria-label="Referencia 24: Chen, Z., Wang, W., Tian, H., et al. (2024). How far are we to GPT-4V? Closing the gap to commercial multimodal models with open-source suites. arXiv.">24</a>]</sup>.

SmolVLM reúne bloques de 4×4, con lo que una tesela de 512 píxeles se queda en 64 tokens, y al más pequeño de sus modelos, de 256 millones de parámetros, le basta con menos de un gigabyte de memoria<sup class="cite">[<a href="#ref-25" id="cite-27" data-ref="25" aria-label="Referencia 25: Marafioti, A., Zohar, O., Farré, M., et al. (2025). SmolVLM: redefining small and efficient multimodal models. arXiv.">25</a>]</sup>.

Gemma 3 volvió a la tarifa plana. Toda imagen se lleva a 896×896 píxeles y se resume en 256 tokens, y una opción llamada Pan & Scan corta en trozos las imágenes grandes o alargadas cuando el detalle importa<sup class="cite">[<a href="#ref-26" id="cite-28" data-ref="26" aria-label="Referencia 26: Gemma Team (2025). Gemma 3 technical report. arXiv.">26</a>]</sup>.

**De dónde salen los datos.** Las conversaciones de LLaVA las escribió GPT-4 a partir de descripciones en texto de las fotos de COCO. Para ShareGPT4V, GPT-4V describió con detalle 100 mil imágenes, y con esas descripciones se entrenó un modelo que escribió 1,2 millones más<sup class="cite">[<a href="#ref-27" id="cite-29" data-ref="27" aria-label="Referencia 27: Chen, L., Li, J., Dong, X., et al. (2023). ShareGPT4V: improving large multi-modal models with better captions. arXiv. Data: Lin-Chen/ShareGPT4V, CC BY-NC 4.0.">27</a>]</sup>.

Las mezclas posteriores son colecciones de colecciones. The Cauldron reúne 50 conjuntos de datos de visión y lenguaje para Idefics2, de Hugging Face<sup class="cite">[<a href="#ref-28" id="cite-30" data-ref="28" aria-label="Referencia 28: Laurençon, H., Tronchon, L., Cord, M., &amp; Sanh, V. (2024). What matters when building vision-language models? arXiv. Data: HuggingFaceM4/thecauldron.">28</a>]</sup>, y la mezcla con que se entrenó LLaVA-OneVision es pública y se llama [LLaVA-OneVision-Data](https://huggingface.co/datasets/lmms-lab/LLaVA-OneVision-Data). Mucho de lo que aprendieron los modelos abiertos lo escribieron modelos cerrados.

Molmo, de Allen AI, se hizo para evitar eso. Para sus datos, PixMo, unas personas describieron imágenes en voz alta durante un minuto, más o menos, y un modelo solo de texto convirtió las transcripciones en descripciones. Ningún modelo de visión y lenguaje escribió una sola línea<sup class="cite">[<a href="#ref-29" id="cite-31" data-ref="29" aria-label="Referencia 29: Deitke, M., Clark, C., Lee, S., et al. (2024). Molmo and PixMo: open weights and open data for state-of-the-art vision-language models. arXiv.">29</a>, <a href="#ref-9" id="cite-32" data-ref="9" aria-label="Referencia 9: Datasets of the LLaVA line: LLaVA-Pretrain, LLaVA-Instruct-150K, LLaVA-OneVision-Data. PixMo: allenai/pixmo-cap, ODC-BY 1.0.">9</a>]</sup>.

**Con qué se miden.** Las pruebas de lectura preguntan cosas como las de esta lección. [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) tiene 20 882 gráficos de Statista, Pew, Our World in Data y la OCDE, con 9608 preguntas escritas por personas y 23 111 generadas a partir de resúmenes de los gráficos<sup class="cite">[<a href="#ref-30" id="cite-33" data-ref="30" aria-label="Referencia 30: Masry, A., Long, D. X., Tan, J. Q., Joty, S., &amp; Hoque, E. (2022). ChartQA: a benchmark for question answering about charts with visual and logical reasoning. Findings of ACL 2022.">30</a>]</sup>.

[DocVQA](https://www.docvqa.org/datasets/docvqa) tiene 50 000 preguntas sobre 12 767 documentos escaneados de la Industry Documents Library, el archivo de documentos de la industria que tiene la Universidad de California en San Francisco<sup class="cite">[<a href="#ref-31" id="cite-34" data-ref="31" aria-label="Referencia 31: Mathew, M., Karatzas, D., &amp; Jawahar, C. V. (2021). DocVQA: a dataset for VQA on document images. WACV 2021.">31</a>]</sup>. [TextVQA](https://huggingface.co/datasets/facebook/textvqa) pregunta por el texto que aparece en 28 mil fotos de Open Images<sup class="cite">[<a href="#ref-32" id="cite-35" data-ref="32" aria-label="Referencia 32: Singh, A., Natarajan, V., Shah, M., et al. (2019). Towards VQA models that can read. CVPR 2019. Data: facebook/textvqa.">32</a>]</sup>.

[POPE](https://github.com/RUCAIBox/POPE) le pregunta a un modelo si en una foto de COCO está tal o cual objeto. Así se vio que los primeros modelos decían que sí a objetos que no estaban, el problema de las *alucinaciones* de los modelos de visión y lenguaje<sup class="cite">[<a href="#ref-33" id="cite-36" data-ref="33" aria-label="Referencia 33: Li, Y., Du, Y., Zhou, K., et al. (2023). Evaluating object hallucination in large vision-language models. EMNLP 2023.">33</a>]</sup>.

**Licencias.** Revíselas antes de construir algo sobre un modelo. Qwen2-VL 2B, Qwen3-VL 2B, la versión de LLaVA-OneVision para Hugging Face y SmolVLM llevan Apache 2.0. Qwen2.5-VL 3B tiene la licencia de investigación de Qwen, solo para uso no comercial.

La licencia de Llama 3.2 no concede los derechos sobre sus modelos multimodales a personas ni a empresas radicadas en la Unión Europea. Los datos de entrenamiento traen sus propias condiciones. Cada parte de una mezcla conserva su licencia, LLaVA-OneVision-Data es solo para investigación y enseñanza, y las descripciones de ShareGPT4V no admiten uso comercial.

El pasaporte de LLaVA-OneVision 0.5B:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/13/es/passport-light.png" width="760" alt="Pasaporte de LLaVA-OneVision 0.5B. Lo publicó el equipo de LLaVA en agosto de 2024; la versión para Hugging Face tiene licencia Apache 2.0. Un codificador visual, un proyector MLP de dos capas y un modelo de lenguaje decodificador, unos 900 millones de parámetros en total. Visión: SigLIP so400m, con teselas de 384 píxeles y 729 tokens cada una. Lenguaje: Qwen2 0.5B, con 24 bloques. Imágenes: AnyRes, una miniatura y una cuadrícula de teselas elegida entre 36, con un salto de línea por fila. Se entrenó por etapas, primero el proyector, luego con imágenes sueltas y luego con la mezcla one-vision. Sirve para describir fotos y dar respuestas cortas en equipos pequeños; no sirve para documentos densos, ni para contar, ni para datos que no puede ver" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/13/es/passport-dark.png" width="760" alt="Pasaporte de LLaVA-OneVision 0.5B. Lo publicó el equipo de LLaVA en agosto de 2024; la versión para Hugging Face tiene licencia Apache 2.0. Un codificador visual, un proyector MLP de dos capas y un modelo de lenguaje decodificador, unos 900 millones de parámetros en total. Visión: SigLIP so400m, con teselas de 384 píxeles y 729 tokens cada una. Lenguaje: Qwen2 0.5B, con 24 bloques. Imágenes: AnyRes, una miniatura y una cuadrícula de teselas elegida entre 36, con un salto de línea por fila. Se entrenó por etapas, primero el proyector, luego con imágenes sueltas y luego con la mezcla one-vision. Sirve para describir fotos y dar respuestas cortas en equipos pequeños; no sirve para documentos densos, ni para contar, ni para datos que no puede ver" loading="lazy">

## Fuentes
{: id="references"}

1. {:#ref-1} Liu, H., Li, C., Wu, Q., & Lee, Y. J. (2023). [Visual instruction tuning](https://arxiv.org/abs/2304.08485). *NeurIPS 2023*. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Park, S., Shin, S., Lee, B., et al. (2019). [CORD: a consolidated receipt dataset for post-OCR parsing](https://openreview.net/forum?id=SJl3z659UH). *Document Intelligence Workshop at NeurIPS 2019*. Datos: [naver-clova-ix/cord-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2), CC BY 4.0. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Alayrac, J.-B., Donahue, J., Luc, P., et al. (2022). [Flamingo: a visual language model for few-shot learning](https://arxiv.org/abs/2204.14198). *NeurIPS 2022*. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Llama Team, AI @ Meta (2024). [The Llama 3 herd of models](https://arxiv.org/abs/2407.21783). *arXiv*. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Li, J., Li, D., Savarese, S., & Hoi, S. (2023). [BLIP-2: bootstrapping language-image pre-training with frozen image encoders and large language models](https://arxiv.org/abs/2301.12597). *ICML 2023*. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Bai, J., Bai, S., Yang, S., et al. (2023). [Qwen-VL: a versatile vision-language model for understanding, localization, text reading, and beyond](https://arxiv.org/abs/2308.12966). *arXiv*. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Tsimpoukelli, M., Menick, J., Cabi, S., Eslami, S. M. A., Vinyals, O., & Hill, F. (2021). [Multimodal few-shot learning with frozen language models](https://arxiv.org/abs/2106.13884). *NeurIPS 2021*. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Merullo, J., Castricato, L., Eickhoff, C., & Pavlick, E. (2022). [Linearly mapping from image to text space](https://arxiv.org/abs/2209.15162). *ICLR 2023*. <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Conjuntos de datos de la familia LLaVA: [LLaVA-Pretrain](https://huggingface.co/datasets/liuhaotian/LLaVA-Pretrain), [LLaVA-Instruct-150K](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K), [LLaVA-OneVision-Data](https://huggingface.co/datasets/lmms-lab/LLaVA-OneVision-Data). PixMo: [allenai/pixmo-cap](https://huggingface.co/datasets/allenai/pixmo-cap), ODC-BY 1.0. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Liu, H., Li, C., Li, Y., & Lee, Y. J. (2024). [Improved baselines with visual instruction tuning](https://arxiv.org/abs/2310.03744). *CVPR 2024*. <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Li, B., Zhang, Y., Guo, D., et al. (2024). [LLaVA-OneVision: easy visual task transfer](https://arxiv.org/abs/2408.03326). *arXiv*. <a class="ref-back" href="#cite-13" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Liu, H., Li, C., Li, Y., et al. (2024). [LLaVA-NeXT: improved reasoning, OCR, and world knowledge](https://llava-vl.github.io/blog/2024-01-30-llava-next/). Entrada de blog. <a class="ref-back" href="#cite-14" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Schwettmann, S., Chowdhury, N., Klein, S., Bau, D., & Torralba, A. (2023). [Multimodal neurons in pretrained text-only transformers](https://arxiv.org/abs/2308.01544). *ICCV 2023 Workshops*. <a class="ref-back" href="#cite-15" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Shukor, M., & Cord, M. (2024). [Implicit multimodal alignment: on the generalization of frozen LLMs to multimodal inputs](https://arxiv.org/abs/2405.16700). *NeurIPS 2024*. <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} nostalgebraist (2020). [Interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens). *LessWrong*. <a class="ref-back" href="#cite-17" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Neo, C., Ong, L., Torr, P., Geva, M., Krueger, D., & Barez, F. (2024). [Towards interpreting visual information processing in vision-language models](https://arxiv.org/abs/2410.07149). *arXiv*. <a class="ref-back" href="#cite-18" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Wang, P., Bai, S., Tan, S., et al. (2024). [Qwen2-VL: enhancing vision-language model's perception of the world at any resolution](https://arxiv.org/abs/2409.12191). *arXiv*. <a class="ref-back" href="#cite-19" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Chen, L., Zhao, H., Liu, T., et al. (2024). [An image is worth 1/2 tokens after layer 2: plug-and-play inference acceleration for large vision-language models](https://arxiv.org/abs/2403.06764). *ECCV 2024*. <a class="ref-back" href="#cite-20" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} Darcet, T., Oquab, M., Mairal, J., & Bojanowski, P. (2024). [Vision Transformers need registers](https://arxiv.org/abs/2309.16588). *ICLR 2024*. <a class="ref-back" href="#cite-21" aria-label="Volver al texto">&#8617;</a>
20. {:#ref-20} Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). [Efficient streaming language models with attention sinks](https://arxiv.org/abs/2309.17453). *ICLR 2024*. <a class="ref-back" href="#cite-22" aria-label="Volver al texto">&#8617;</a>
21. {:#ref-21} Bai, S., Chen, K., Liu, X., et al. (2025). [Qwen2.5-VL technical report](https://arxiv.org/abs/2502.13923). *arXiv*. <a class="ref-back" href="#cite-23" aria-label="Volver al texto">&#8617;</a>
22. {:#ref-22} Qwen Team (2025). [Qwen3-VL technical report](https://arxiv.org/abs/2511.21631). *arXiv*. <a class="ref-back" href="#cite-24" aria-label="Volver al texto">&#8617;</a>
23. {:#ref-23} Qwen Team (2026). [Qwen3.5 model card](https://huggingface.co/Qwen/Qwen3.5-0.8B). *Hugging Face*. <a class="ref-back" href="#cite-25" aria-label="Volver al texto">&#8617;</a>
24. {:#ref-24} Chen, Z., Wang, W., Tian, H., et al. (2024). [How far are we to GPT-4V? Closing the gap to commercial multimodal models with open-source suites](https://arxiv.org/abs/2404.16821). *arXiv*. <a class="ref-back" href="#cite-26" aria-label="Volver al texto">&#8617;</a>
25. {:#ref-25} Marafioti, A., Zohar, O., Farré, M., et al. (2025). [SmolVLM: redefining small and efficient multimodal models](https://arxiv.org/abs/2504.05299). *arXiv*. <a class="ref-back" href="#cite-27" aria-label="Volver al texto">&#8617;</a>
26. {:#ref-26} Gemma Team (2025). [Gemma 3 technical report](https://arxiv.org/abs/2503.19786). *arXiv*. <a class="ref-back" href="#cite-28" aria-label="Volver al texto">&#8617;</a>
27. {:#ref-27} Chen, L., Li, J., Dong, X., et al. (2023). [ShareGPT4V: improving large multi-modal models with better captions](https://arxiv.org/abs/2311.12793). *arXiv*. Datos: [Lin-Chen/ShareGPT4V](https://huggingface.co/datasets/Lin-Chen/ShareGPT4V), CC BY-NC 4.0. <a class="ref-back" href="#cite-29" aria-label="Volver al texto">&#8617;</a>
28. {:#ref-28} Laurençon, H., Tronchon, L., Cord, M., & Sanh, V. (2024). [What matters when building vision-language models?](https://arxiv.org/abs/2405.02246) *arXiv*. Datos: [HuggingFaceM4/the_cauldron](https://huggingface.co/datasets/HuggingFaceM4/the_cauldron). <a class="ref-back" href="#cite-30" aria-label="Volver al texto">&#8617;</a>
29. {:#ref-29} Deitke, M., Clark, C., Lee, S., et al. (2024). [Molmo and PixMo: open weights and open data for state-of-the-art vision-language models](https://arxiv.org/abs/2409.17146). *arXiv*. <a class="ref-back" href="#cite-31" aria-label="Volver al texto">&#8617;</a>
30. {:#ref-30} Masry, A., Long, D. X., Tan, J. Q., Joty, S., & Hoque, E. (2022). [ChartQA: a benchmark for question answering about charts with visual and logical reasoning](https://arxiv.org/abs/2203.10244). *Findings of ACL 2022*. <a class="ref-back" href="#cite-33" aria-label="Volver al texto">&#8617;</a>
31. {:#ref-31} Mathew, M., Karatzas, D., & Jawahar, C. V. (2021). [DocVQA: a dataset for VQA on document images](https://arxiv.org/abs/2007.00398). *WACV 2021*. <a class="ref-back" href="#cite-34" aria-label="Volver al texto">&#8617;</a>
32. {:#ref-32} Singh, A., Natarajan, V., Shah, M., et al. (2019). [Towards VQA models that can read](https://arxiv.org/abs/1904.08920). *CVPR 2019*. Datos: [facebook/textvqa](https://huggingface.co/datasets/facebook/textvqa). <a class="ref-back" href="#cite-35" aria-label="Volver al texto">&#8617;</a>
33. {:#ref-33} Li, Y., Du, Y., Zhou, K., et al. (2023). [Evaluating object hallucination in large vision-language models](https://arxiv.org/abs/2305.10355). *EMNLP 2023*. <a class="ref-back" href="#cite-36" aria-label="Volver al texto">&#8617;</a>
{: .tfs-refs}

{% endraw %}
