---
layout: post
lang: es
permalink: /es/blog/2026/transformer-architectures-12-clip/
title: "CLIP y SigLIP ponen imágenes y textos en un mismo espacio"
date: 2026-11-12 21:00:00
last_updated: 2026-11-13
description: "Escribimos CLIP desde cero, lo comparamos con SigLIP, adivinamos el país de una foto, buscamos por descripción y engañamos al modelo con una palabra."
tags: [transformer-architectures, clip, siglip, contrastive-learning, zero-shot, image-search, multimodal, computer-vision]
categories: machine-learning
thumbnail: /assets/posts/arch/12/es/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/12/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Arquitecturas Transformer, de BERT a la difusión</strong> · lección 12 de 15 · <a href="/teaching/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-12-clip-and-siglip">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a12_clip.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">código en GitHub</a></p>

Escriba «un zorro en la nieve» en el buscador de fotos del teléfono y aparecerán sus zorros, aunque nadie haya etiquetado jamás una sola imagen de su galería.

Cuando Stable Diffusion dibuja a partir de un prompt, quien lee ese prompt es un codificador de texto tomado de un modelo llamado CLIP<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Rombach, R., Blattmann, A., Lorenz, D., Esser, P., &amp; Ommer, B. (2022). High-resolution image synthesis with latent diffusion models. CVPR 2022.">1</a>]</sup>.

Cuando LLaVA describe una foto, la mira a través del codificador de imágenes de CLIP<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Liu, H., Li, C., Li, Y., &amp; Lee, Y. J. (2024). Improved baselines with visual instruction tuning. CVPR 2024.">2</a>]</sup>; PaliGemma<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Beyer, L., Steiner, A., Pinto, A. S., et al. (2024). PaliGemma: a versatile 3B VLM for transfer. arXiv.">3</a>]</sup> y Gemma 3<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Gemma Team (2025). Gemma 3 technical report. arXiv.">4</a>]</sup>, de Google, usan el de SigLIP, el sucesor de CLIP. En buena parte de lo que usamos a diario, el puente entre las imágenes y las palabras es uno de estos dos modelos.

OpenAI presentó CLIP en enero de 2021<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Radford, A., Kim, J. W., Hallacy, C., et al. (2021). Learning transferable visual models from natural language supervision. ICML 2021.">5</a>]</sup>, y la idea cabe en una frase. Se toman dos codificadores, uno de imágenes y otro de texto, y se entrenan para que los vectores de una foto y de su leyenda, es decir, del texto que la acompaña, queden cerca, y los de una foto y una leyenda ajena queden lejos.

El modelo se entrenó con 400 millones de imágenes sacadas de la web junto con el texto que las acompañaba, ya fuera un texto alternativo, un título o un pie de foto. Nadie tuvo que etiquetar nada.

La versión más grande clasificó las fotos de ImageNet tan bien como una ResNet-50 entrenada con los 1,28 millones de imágenes etiquetadas de ese conjunto, y CLIP no había visto ninguna de ellas. Bastó con convertir los nombres de las clases en leyendas y asignar a cada foto la leyenda más cercana.

También aprendió a leer. Dos meses después del lanzamiento, el equipo de interpretabilidad de OpenAI pegó en una manzana Granny Smith un papelito con la palabra «iPod», y CLIP declaró que aquello era un iPod<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Goh, G., Cammarata, N., Voss, C., et al. (2021). Multimodal neurons in artificial neural networks. Distill.">6</a>]</sup>.

En la sección 8 repetiremos el experimento con el nombre de un país escrito sobre fotos de vacaciones, y veremos por qué un fallo así no se arregla con un retoque.

SigLIP, de Google, llegó en 2023<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Zhai, X., Mustafa, B., Kolesnikov, A., &amp; Beyer, L. (2023). Sigmoid loss for language image pre-training. ICCV 2023.">7</a>]</sup> y cambió lo que más importa, la función de pérdida. CLIP le pide a cada foto que encuentre su leyenda entre todas las del lote, con un softmax sobre miles de candidatas.

SigLIP le hace a cada par una pregunta aparte, de sí o no, con una sigmoide. Gracias a ese pequeño cambio se entrena bien con menos hardware y con lotes más pequeños. Desde entonces, su codificador de imágenes, o torre de imagen, es el ojo de muchos modelos abiertos de visión y lenguaje.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/12/es/hero-light.png" width="760" alt="Dos codificadores llevan las fotos y sus leyendas a un mismo espacio. La foto pasa por una torre de imagen, un Vision Transformer, y se convierte en un vector; la leyenda pasa por una torre de texto, un Transformer, y se convierte en un vector de la misma longitud. Un lote de cuatro fotos y cuatro leyendas da una tabla de cuatro por cuatro similitudes del coseno; las cuatro casillas de la diagonal son los pares que se corresponden. El entrenamiento aumenta su similitud y reduce la de las otras doce" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/12/es/hero-dark.png" width="760" alt="Dos codificadores llevan las fotos y sus leyendas a un mismo espacio. La foto pasa por una torre de imagen, un Vision Transformer, y se convierte en un vector; la leyenda pasa por una torre de texto, un Transformer, y se convierte en un vector de la misma longitud. Un lote de cuatro fotos y cuatro leyendas da una tabla de cuatro por cuatro similitudes del coseno; las cuatro casillas de la diagonal son los pares que se corresponden. El entrenamiento aumenta su similitud y reduce la de las otras doce" loading="lazy">

**Qué vamos a hacer**

1. Tomar dos conjuntos de prueba del propio artículo de CLIP: 21 100 fotos de 211 países y 5000 fotos descritas por varias personas, con cinco frases por foto.
2. Seguir paso a paso una foto y una leyenda por las dos torres de CLIP, imprimiendo las dimensiones de cada tensor.
3. Escribir CLIP en PyTorch, cargarle los pesos de OpenAI y obtener los mismos resultados que Hugging Face.
4. Calcular a mano la pérdida de CLIP en un lote real y ver qué hace su temperatura.
5. Pedirle a CLIP que adivine, sin un solo ejemplo etiquetado, en cuál de 211 países se tomó una foto, comparar la puntuación con la del artículo y buscar por descripción entre 5000 fotos.
6. Medir la distancia que separa las imágenes de los textos en ese espacio supuestamente común, y engañar al modelo con una palabra escrita sobre una foto.
7. Conocer la pérdida sigmoide de SigLIP y su cabeza de agrupación por atención, y entrenar con cada una de las dos pérdidas sobre los mismos datos, en lotes de 16 a 1024 pares.

**Qué hace falta**: una GPU. En Kaggle, *Settings → Accelerator → GPU*; en Colab, *Runtime → Change runtime type → T4 GPU*.

El notebook descarga CLIP ViT-B/32 (605 MB), SigLIP (813 MB) y dos codificadores pequeños de las lecciones 3 y 11 (90 MB cada uno). También lee de Hugging Face Hub unos 6,7 GB de fotos sin guardarlos en disco; en memoria conserva copias pequeñas, que ocupan alrededor de 1 GB.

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
import math
import tarfile
import textwrap
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib import font_manager
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import display
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoImageProcessor, AutoModel, AutoProcessor, AutoTokenizer
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# images are teal, captions amber, the pairs that belong together rose, as in the figures
heat = LinearSegmentedColormap.from_list("heat", ["#FFFFFF", COLORS["dec"]])
diverging = LinearSegmentedColormap.from_list(
    "diverging", [COLORS["enc"], "#FFFFFF", COLORS["dec"]]
)
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Dos conjuntos de prueba del artículo de CLIP
{: id="1-two-test-sets-from-clips-paper"}

Los autores de CLIP lo evaluaron con 27 conjuntos de datos y, en un apéndice del artículo, probaron además la búsqueda de fotos por texto. Tomaremos un conjunto de cada prueba. OpenAI preparó [*Country211*](https://github.com/openai/CLIP/blob/main/data/country211.md) para ese artículo, con el fin de medir si el modelo sabe dónde se tomó una foto. Las imágenes vienen de [YFCC100M](https://multimediacommons.wordpress.com/yfcc100m-core-dataset/), una colección pública de cien millones de fotos de Flickr<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Thomee, B., Shamma, D. A., Friedland, G., et al. (2016). YFCC100M: the new data in multimedia research. Communications of the ACM, 59(2). The source of Country211&#x27;s photos.">8</a>]</sup> con licencias Creative Commons y con la posición GPS del lugar donde se tomó cada una. Para cada uno de los 211 países hay 100 fotos de prueba.

[*COCO*](https://cocodataset.org/), de Microsoft<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Lin, T.-Y., Maire, M., Belongie, S., et al. (2014). Microsoft COCO: common objects in context. ECCV 2014. Annotations under CC BY 4.0; images from Flickr under their own licences.">9</a>]</sup>, reúne fotos de escenas cotidianas. Para cada una se pidió a cinco personas que la describieran con una frase. Con 5000 de ellas se hace la prueba estándar de búsqueda por texto<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Referencia 10: Karpathy, A., &amp; Fei-Fei, L. (2015). Deep visual-semantic alignments for generating image descriptions. CVPR 2015. The 5,000-photo test split of COCO used in section 6.">10</a>]</sup>.

Los dos están en Hugging Face Hub, como [Country211](https://huggingface.co/datasets/clip-benchmark/wds_country211) y [COCO captions](https://huggingface.co/datasets/clip-benchmark/wds_mscoco_captions), en el formato de [CLIP_benchmark](https://github.com/LAION-AI/CLIP_benchmark), el código de evaluación de LAION. El formato se llama [WebDataset](https://github.com/webdataset/webdataset) y consiste en un archivo tar en el que los archivos de un mismo ejemplo comparten nombre: `s0000123.jpg` va con `s0000123.cls`, que lleva el número del país, o con `s0000123.txt`, que lleva las cinco leyendas.

Un tar es una simple sucesión de archivos, así que se puede leer a medida que llega por la red, sin guardarlo. De cada foto nos quedamos con un JPEG pequeño, de 256 píxeles en el lado corto, un poco más grande que la imagen que verá cualquiera de los dos modelos.

```python
HUB = "https://huggingface.co/datasets/clip-benchmark/"


def examples(url, limit=None):
    """Yield (name, {extension: bytes}) for each example of a shard, as the bytes arrive."""
    count = 0
    with urllib.request.urlopen(url, timeout=120) as response:
        archive = tarfile.open(fileobj=response, mode="r|")  # "|": a stream, read once
        name, files = None, {}
        for member in archive:
            stem, extension = member.name.rsplit(".", 1)
            if stem != name and files:
                yield name, files
                count += 1
                if limit and count >= limit:
                    return
                files = {}
            name = stem
            files[extension] = archive.extractfile(member).read()
        if files:
            yield name, files


def thumbnail(data, side=256):
    photo = Image.open(io.BytesIO(data)).convert("RGB")
    scale = side / min(photo.size)
    if scale < 1:
        new_size = (round(photo.width * scale), round(photo.height * scale))
        photo = photo.resize(new_size, Image.BICUBIC)
    buffer = io.BytesIO()
    photo.save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def read_shards(urls, limit, label):
    """Stream the shards; make thumbnails in a pool of threads while the bytes arrive."""
    pending = []
    with ThreadPoolExecutor(8) as pool:
        for url in urls:
            for _, files in examples(url, limit):
                pending.append((pool.submit(thumbnail, files["jpg"]), label(files)))
        return [(job.result(), value) for job, value in pending]


def load(thumb):
    return Image.open(io.BytesIO(thumb)).convert("RGB")
```

Empezamos por Country211. Descargamos la lista de países, las cinco frases que el artículo usó con ellos (harán falta en la sección 5) y las 21 100 fotos de prueba, repartidas en cuatro fragmentos de alrededor de un gigabyte, que tardan uno o dos minutos en llegar.

```python
def text_file(path):
    return urllib.request.urlopen(HUB + path).read().decode().strip().split("\n")


COUNTRIES = text_file("wds_country211/resolve/main/classnames.txt")
PAPER_TEMPLATES = text_file(
    "wds_country211/resolve/main/zeroshot_classification_templates.txt"
)
start = time.time()
geo = read_shards(
    [HUB + f"wds_country211/resolve/main/test/{k}.tar" for k in range(4)],
    limit=30 if SMOKE else None,  # the shards are sorted by country
    label=lambda files: int(files["cls"]),
)
geo_thumbs = [thumb for thumb, _ in geo]
geo_truth = torch.tensor([country for _, country in geo])
print(len(COUNTRIES), "countries:", ", ".join(COUNTRIES[:6]), "...")
print(f"{len(geo_thumbs)} photos in {time.time() - start:.0f} s")
print("the paper's sentences:", PAPER_TEMPLATES)
```

<pre class="tfs-printed" markdown="0"><code>211 countries: Andorra, United Arab Emirates, Afghanistan, Antigua and Barbuda, Anguilla, Albania ...
21100 photos in 73 s
the paper&#x27;s sentences: [&#x27;a photo i took in {c}.&#x27;, &#x27;a photo i took while visiting {c}.&#x27;, &#x27;a photo from my home country of {c}.&#x27;, &#x27;a photo from my visit to {c}.&#x27;, &#x27;a photo showing the country of {c}.&#x27;]</code></pre>

Después descargamos las 5000 fotos de prueba de COCO con sus leyendas. Diez de las fotos tienen seis leyendas en lugar de cinco; las conservamos todas y anotamos de qué foto es cada una.

```python
start = time.time()
coco = read_shards(
    [HUB + f"wds_mscoco_captions/resolve/main/test/{k}.tar" for k in range(5)],
    limit=64 if SMOKE else None,
    label=lambda files: [line.strip() for line in files["txt"].decode().split("\n")],
)
coco_thumbs = [thumb for thumb, _ in coco]
coco_captions = [[c for c in captions if c] for _, captions in coco]
captions = [c for photo_captions in coco_captions for c in photo_captions]
owner = torch.tensor(
    [i for i, cs in enumerate(coco_captions) for _ in cs]
)  # caption -> photo
first = torch.tensor([0] + np.cumsum([len(cs) for cs in coco_captions])[:-1].tolist())
BATCH = [26, 51, 27, 37, 50, 10, 23, 1]  # the eight photos the lesson comes back to
print(
    f"{len(coco_thumbs)} photos, {len(captions)} captions, in {time.time() - start:.0f} s"
)
size = sum(map(len, geo_thumbs + coco_thumbs)) / 1e6
print(f"all the thumbnails take {size:.0f} MB of memory")
```

<pre class="tfs-printed" markdown="0"><code>5000 photos, 25010 captions, in 23 s
all the thumbnails take 804 MB of memory</code></pre>

```python
fig, axes = plt.subplots(2, 4, figsize=(12, 7))
SHOW = [
    (0, 0),
    (53, 24),
    (106, 18),
    (159, 7),
]  # (country, its k-th photo): places, no faces
for ax, (country, k) in zip(axes[0], SHOW):
    i = (geo_truth == country).nonzero()[k].item()
    ax.imshow(load(geo_thumbs[i]))
    ax.set_title(COUNTRIES[country], fontsize=10)
    ax.axis("off")
for ax, i in zip(axes[1], BATCH[:4]):
    ax.imshow(load(coco_thumbs[i]))
    ax.set_title(textwrap.fill(coco_captions[i][0], 34), fontsize=8, loc="left")
    ax.axis("off")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/12/es/output-01.png" alt="Arriba, cuatro fotos de Country211; abajo, cuatro de COCO. Sobre las de arriba está el país, Andorra, Argelia, Kazajistán y Reunión; sobre las de abajo, la primera de sus leyendas, en inglés: un perro con un disco de frisbee amarillo en la boca, un tren azul y blanco, dos tazones de sopa de brócoli y un barco blanco al pie de unas montañas" loading="lazy">

*Fotos: en la fila de arriba, Country211 (OpenAI, a partir de YFCC100M, licencias Creative Commons); en la de abajo, COCO (imágenes de Flickr con sus propias licencias, leyendas CC BY 4.0), con la primera leyenda de cada foto.*

Los dos conjuntos le piden al modelo cosas distintas. Una leyenda de COCO nombra lo que hay en la foto, y CLIP vio millones de frases así.

Una foto de Country211 es una instantánea de vacaciones (una calle, un campo, un plato de comida) y casi nunca contiene nada que nombre el lugar. El modelo tiene que deducir el país a partir de la luz, las plantas, la arquitectura y los autos.

## 2. Una foto y una leyenda, paso a paso
{: id="2-a-photo-and-a-caption-step-by-step"}

CLIP tiene dos torres que nunca se miran entre sí. La torre de imagen es un Vision Transformer, el modelo de la lección 11; la de texto es un codificador Transformer que lee como GPT, de izquierda a derecha.

Cada una termina en una proyección lineal a un espacio común de 512 números, y ese espacio es la clave del modelo. Vamos a cargar el CLIP público más pequeño de OpenAI, ViT-B/32, y a seguir una foto de COCO y su primera leyenda por las dos torres, imprimiendo todas las dimensiones.

```python
CLIP = "openai/clip-vit-base-patch32"
clip_hf = CLIPModel.from_pretrained(CLIP).eval()
tokenizer = CLIPTokenizer.from_pretrained(CLIP)
processor = CLIPImageProcessor.from_pretrained(CLIP)
weights = clip_hf.state_dict()
vision_config = clip_hf.config.vision_config
text_config = clip_hf.config.text_config
print(
    "image tower:",
    vision_config.num_hidden_layers,
    "blocks of",
    vision_config.hidden_size,
)
print(
    "text tower:", text_config.num_hidden_layers, "blocks of", text_config.hidden_size
)
print("common space:", clip_hf.config.projection_dim, "numbers")

EXAMPLE = BATCH[0]
photo = load(coco_thumbs[EXAMPLE])
caption = coco_captions[EXAMPLE][0]
print("the caption:", caption)
```

<pre class="tfs-printed" markdown="0"><code>image tower: 12 blocks of 768
text tower: 12 blocks of 512
common space: 512 numbers
the caption: A dog holding a yellow frisbee in it&#x27;s mouth.</code></pre>

### La foto
{: id="the-photo"}

**Paso 1. Un cuadrado de 224 píxeles.** CLIP reduce la foto hasta que el lado *corto* mide 224 píxeles, sin tocar las proporciones, y recorta del centro un cuadrado de 224×224. El ViT de la lección 11, en cambio, aplastaba la foto entera hasta hacerla cuadrada.

Después, a cada canal se le resta una media y el resultado se divide por una desviación estándar. OpenAI midió las dos en sus propias imágenes de entrenamiento:

$$x_{c,i,j} = \frac{\text{píxel}_{c,i,j} / 255 - \mu_c}{\sigma_c}.$$

```python
SIZE = vision_config.image_size
MEAN = torch.tensor(processor.image_mean).reshape(3, 1, 1)
STD = torch.tensor(processor.image_std).reshape(3, 1, 1)
print("mean:", processor.image_mean)
print("std:", processor.image_std)


def clip_pixels(photo, size=SIZE):
    width, height = photo.size
    scale = size / min(width, height)
    new_size = (max(size, int(width * scale)), max(size, int(height * scale)))
    photo = photo.resize(new_size, Image.BICUBIC)
    left = (photo.width - size) // 2
    top = (photo.height - size) // 2
    photo = photo.crop((left, top, left + size, top + size))
    pixels = torch.tensor(np.asarray(photo), dtype=torch.float32).permute(2, 0, 1) / 255
    return (pixels - MEAN) / STD


x = clip_pixels(photo)
reference = processor(images=photo, return_tensors="pt")["pixel_values"][0]
print("our tensor:", tuple(x.shape))
levels = ((x - reference).abs() * STD * 255).max().item()  # back to 0..255 brightness
print(
    "largest difference from Hugging Face's processor:",
    round(levels, 2),
    "of 255 levels",
)
```

<pre class="tfs-printed" markdown="0"><code>mean: (0.48145466, 0.4578275, 0.40821073)
std: (0.26862954, 0.26130258, 0.27577711)
our tensor: (3, 224, 224)
largest difference from Hugging Face&#x27;s processor: 2.0 of 255 levels</code></pre>

Nuestro cuadrado y el del procesador de Hugging Face difieren como mucho en dos niveles de brillo sobre 255. Es una diferencia de redondeo entre dos programas que reducen la imagen con el mismo filtro bicúbico, y el resto del modelo no la nota.

**Paso 2. Parches de 32.** ViT-B/32 corta el cuadrado en una cuadrícula de 7×7 parches de 32 píxeles, 49 en total, y aplana cada uno en 3 × 32 × 32 = 3072 números.

El modelo de la lección 11 tenía 196 parches de 16. Con cuatro veces menos parches esta torre sale unas cuatro veces más barata, a costa del detalle.

La proyección al ancho de la torre, 768, es una convolución con un núcleo de 32×32 y un desplazamiento (stride) de 32, lo que equivale a multiplicar cada parche aplanado por una matriz. La convolución de CLIP no lleva término de sesgo.

```python
PATCH = vision_config.patch_size
grid = SIZE // PATCH
patches = (
    x.reshape(3, grid, PATCH, grid, PATCH)
    .permute(1, 3, 0, 2, 4)
    .reshape(grid * grid, -1)
)
print("patches:", tuple(patches.shape))

kernel = weights["vision_model.embeddings.patch_embedding.weight"]  # (768, 3, 32, 32)
by_matrix = patches @ kernel.reshape(kernel.shape[0], -1).T
by_conv = F.conv2d(x[None], kernel, stride=PATCH)[0].flatten(1).T
print("projected patches:", tuple(by_matrix.shape))
print(
    "matrix against convolution, largest difference:",
    (by_matrix - by_conv).abs().max().item(),
)
```

<pre class="tfs-printed" markdown="0"><code>patches: (49, 3072)
projected patches: (49, 768)
matrix against convolution, largest difference: 1.9550323486328125e-05</code></pre>

**Paso 3. Un token de clase, las posiciones y una normalización más.** Como en la lección 11, delante de los 49 parches va un vector de *clase* aprendido, y a cada uno de los 50 vectores se le suma un vector de posición, también aprendido.

Luego viene un detalle que el ViT de la lección 11 no tenía. Antes del primer bloque, CLIP normaliza una vez más la secuencia entera, con una normalización de capa que se llama `pre_layrnorm` (la errata está en el propio checkpoint).

```python
class_vector = weights["vision_model.embeddings.class_embedding"]
positions = weights["vision_model.embeddings.position_embedding.weight"]
sequence = torch.cat([class_vector[None], by_matrix]) + positions
print("class token + 49 patches, with positions:", tuple(sequence.shape))
sequence = F.layer_norm(
    sequence,
    (sequence.shape[-1],),
    weights["vision_model.pre_layrnorm.weight"],
    weights["vision_model.pre_layrnorm.bias"],
)
```

<pre class="tfs-printed" markdown="0"><code>class token + 49 patches, with positions: (50, 768)</code></pre>

**Paso 4. Doce bloques y la salida del token de clase.** Los bloques son los del ViT, salvo la activación de la capa feed-forward (MLP). OpenAI usó `quick_gelu`, $$x \cdot \sigma(1{,}702\,x)$$, una aproximación barata de la GELU.

Aquí comparamos nuestra secuencia con la del modelo y dejamos que la procesen los bloques del modelo; los nuestros los escribiremos en la sección 3. Al final solo se conserva la salida del token de clase, que pasa por una última normalización de capa y por una proyección de 768 a los 512 números del espacio común.

```python
with torch.no_grad():
    theirs = clip_hf.vision_model.embeddings(x[None])
    theirs = clip_hf.vision_model.pre_layrnorm(theirs)
    tower = clip_hf.vision_model(pixel_values=x[None])
    image_vector = clip_hf.visual_projection(tower.pooler_output)[0]
print(
    "our sequence against the model's, largest difference:",
    (sequence - theirs[0]).abs().max().item(),
)
print("after the blocks:", tuple(tower.last_hidden_state.shape))
print("the class token's output, normalised:", tuple(tower.pooler_output.shape))
print("the image's vector:", tuple(image_vector.shape))
```

<pre class="tfs-printed" markdown="0"><code>our sequence against the model&#x27;s, largest difference: 3.1366944313049316e-06
after the blocks: (1, 50, 768)
the class token&#x27;s output, normalised: (1, 768)
the image&#x27;s vector: (512,)</code></pre>

### La leyenda
{: id="the-caption"}

**Paso 1. Los tokens.** El tokenizador pasa el texto a minúsculas, lo corta en piezas de BPE (en la lección 1 del primer curso construimos un tokenizador así), marca el final de cada palabra con `</w>` y pone un token de inicio y otro de fin alrededor de la leyenda. El vocabulario tiene 49 408 piezas. Una leyenda puede ocupar hasta 77 tokens, contando las dos marcas, y lo que sobra se corta.

```python
encoded = tokenizer([caption], truncation=True, return_tensors="pt")
ids = encoded["input_ids"][0]
pieces = tokenizer.convert_ids_to_tokens(ids)
token_chips(
    [pieces],
    ids=[ids.tolist()],
    strong=lambda row, col, token: token == "<|endoftext|>",
    mark_spaces=False,
    max_width=700,
)
print(len(ids), "tokens, the start and end markers included")
```

<pre class="tfs-printed" markdown="0"><code>13 tokens, the start and end markers included</code></pre>

<img class="tfs-output" src="/assets/posts/arch/12/output-02.png" alt="La leyenda del perro cortada en 13 tokens. Debajo de cada token está su número en el vocabulario; el primero es la marca de inicio, 49406, y el último, resaltado, la de fin, 49407; `it&#x27;s` quedó partido en dos tokens y `frisbee` cupo en uno, el 45768" loading="lazy">

Cada palabra de esta leyenda es una sola pieza, salvo *it's*, que se parte en *it* y *'s*, con el apóstrofo pegado a la *s*.

También *frisbee* es una sola pieza, aunque su número está casi al final del vocabulario. Las piezas se fueron añadiendo por orden de frecuencia, y *frisbee* fue una de las últimas palabras lo bastante comunes en los textos de la web como para tener una pieza propia. La *A* mayúscula se volvió *a*.

**Paso 2. Embeddings y posiciones.** Cada número selecciona una fila de una tabla de 49 408 × 512, y a esa fila se le suma un vector de posición aprendido, como en GPT-2.

```python
token_table = weights["text_model.embeddings.token_embedding.weight"]
text_positions = weights["text_model.embeddings.position_embedding.weight"]
n = len(ids)
text_sequence = token_table[ids] + text_positions[:n]
print("token table:", tuple(token_table.shape))
print("the caption as a sequence:", tuple(text_sequence.shape))
```

<pre class="tfs-printed" markdown="0"><code>token table: (49408, 512)
the caption as a sequence: (13, 512)</code></pre>

**Paso 3. Doce bloques con máscara causal.** Esta es la parte sorprendente. La torre de texto de CLIP es un *codificador* que nunca genera nada, y sin embargo cada token atiende solo a sí mismo y a los anteriores, como en GPT.

El artículo da la razón<sup class="cite">[<a href="#ref-5" id="cite-11" data-ref="5" aria-label="Referencia 5: Radford, A., Kim, J. W., Hallacy, C., et al. (2021). Learning transferable visual models from natural language supervision. ICML 2021.">5</a>]</sup>. La máscara dejaba abierta la posibilidad de partir de un modelo de lenguaje ya entrenado, o de entrenar la torre para que además predijera texto. Los autores aplazaron las dos cosas para trabajos posteriores.

La máscara suma menos infinito por encima de la diagonal en todas las matrices de puntuaciones de atención, de modo que esos pesos valen cero después del softmax:

```python
causal = torch.full((n, n), float("-inf")).triu(1)
fig, ax = plt.subplots(figsize=(4.2, 4.2))
ax.imshow(
    torch.isfinite(causal),
    cmap=LinearSegmentedColormap.from_list("m", ["#FFFFFF", COLORS["att"]]),
)
ax.set_xticks(range(n), pieces, rotation=90, fontsize=8)
ax.set_yticks(range(n), pieces, fontsize=8)
ax.set_xlabel("may look at")
ax.set_title("which tokens each token may see")
ax.grid(False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/12/es/output-03.png" alt="Cada token se ve solo a sí mismo y a los anteriores. En las filas, los tokens que miran; en las columnas, los que cada uno puede mirar; el triángulo violeta muestra que la marca de inicio solo se ve a sí misma y que la de fin ve la leyenda entera" loading="lazy">

**Paso 4. La salida del token de fin.** Con una máscara causal, solo el último token ha visto la leyenda completa. Por eso su salida sirve de resumen, como la de `[CLS]` en BERT.

Para encontrarlo hay un truco sencillo. El token de fin tiene el número más alto del vocabulario, 49 407, así que su posición es el `argmax` de los números. La torre acaba con una última normalización de capa y una proyección de 512 a 512.

```python
with torch.no_grad():
    theirs = clip_hf.text_model.embeddings(input_ids=ids[None])
    tower = clip_hf.text_model(input_ids=ids[None])
    end = ids.argmax()
    at_end = tower.last_hidden_state[0, end]
    text_vector = clip_hf.text_projection(tower.pooler_output)[0]
print(
    "our sequence against the model's, largest difference:",
    (text_sequence - theirs[0]).abs().max().item(),
)
print("the end token sits at position", end.item(), "of", n)
print(
    "the model's summary is the output at that position:",
    torch.equal(at_end, tower.pooler_output[0]),
)
print("the caption's vector:", tuple(text_vector.shape))
```

<pre class="tfs-printed" markdown="0"><code>our sequence against the model&#x27;s, largest difference: 0.0
the end token sits at position 12 of 13
the model&#x27;s summary is the output at that position: True
the caption&#x27;s vector: (512,)</code></pre>

<img class="tfs-figure tfs-light" src="/assets/posts/arch/12/es/text-tower-light.png" width="760" alt="El camino de una leyenda por la torre de texto de CLIP. La leyenda pasa a minúsculas y se corta en tokens de BPE entre una marca de inicio y otra de fin; cada token recibe su embedding más una posición aprendida; doce bloques de Transformer con máscara causal dejan que cada token vea solo los anteriores, de modo que únicamente el de fin ha visto la leyenda entera; su vector de salida, tras una última normalización de capa y una proyección lineal, es el vector de la leyenda, dividido por su longitud" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/12/es/text-tower-dark.png" width="760" alt="El camino de una leyenda por la torre de texto de CLIP. La leyenda pasa a minúsculas y se corta en tokens de BPE entre una marca de inicio y otra de fin; cada token recibe su embedding más una posición aprendida; doce bloques de Transformer con máscara causal dejan que cada token vea solo los anteriores, de modo que únicamente el de fin ha visto la leyenda entera; su vector de salida, tras una última normalización de capa y una proyección lineal, es el vector de la leyenda, dividido por su longitud" loading="lazy">

### Donde se unen las dos torres
{: id="where-the-two-meet"}

Los dos vectores se dividen por su longitud y quedan así sobre una esfera de radio uno en 512 dimensiones. Su producto escalar es entonces el coseno del ángulo que forman.

Comparemos la foto con su propia leyenda y con las primeras leyendas de otras siete fotos de COCO. Estas ocho fotos forman el lote que volveremos a usar en las secciones 3 y 4:

```python
others = [coco_captions[i][0] for i in BATCH]
with torch.no_grad():
    batch = tokenizer(others, padding=True, truncation=True, return_tensors="pt")
    other_vectors = clip_hf.text_projection(clip_hf.text_model(**batch).pooler_output)
image_unit = F.normalize(image_vector, dim=-1)
text_units = F.normalize(other_vectors, dim=-1)
cosines = text_units @ image_unit
rows = []
for text, value in zip(others, cosines.tolist()):
    rows.append({"caption": text[:70], "cosine with the photo": value})
table(pd.DataFrame(rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">caption</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">cosine with the photo</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A dog holding a yellow frisbee in it&#x27;s mouth.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.355</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A blue and white train is moving on the rails.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.168</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Two bowls filled with broccoli soup on top of a table.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.143</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A white boat floating on a lake under mountains.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.085</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A IMAGE OF A TOWER CLOCK WITH THE CLOCK ON IT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.188</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A green vase filed with red roses sitting on top of table.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.089</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A cat peering into a wooden bowl which is sitting on a table.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.158</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A traffic light over a street surrounded by tall buildings.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.122</td></tr></tbody></table></div>

La leyenda propia queda primera, muy por delante de las otras siete. Sin embargo, su coseno está muy lejos de 1, y los de las leyendas ajenas no se acercan a 0 ni son negativos. En el espacio de CLIP los cosenos ocupan una franja estrecha de números positivos y pequeños, y eso tendrá importancia en la sección 7.

## 3. CLIP en PyTorch
{: id="3-clip-in-pytorch"}

Las dos torres usan el mismo bloque, con la normalización de capa antes de la atención y antes de la capa feed-forward, como en GPT-2, y `quick_gelu` dentro de esta última. La atención admite una máscara opcional, que la torre de imagen no le pasa nunca.

```python
def quick_gelu(x):
    return x * torch.sigmoid(1.702 * x)


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = d // heads
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(d, d)
        self.value = nn.Linear(d, d)
        self.out = nn.Linear(d, d)

    def forward(self, x, mask=None):
        b, n, d = x.shape
        q = self.query(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(out.transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    def __init__(self, d, heads, hidden):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = Attention(d, heads)
        self.norm2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, hidden)
        self.fc2 = nn.Linear(hidden, d)

    def forward(self, x, mask=None):
        x = x + self.attn(self.norm1(x), mask)
        return x + self.fc2(quick_gelu(self.fc1(self.norm2(x))))
```

Las dos torres siguen los pasos de la sección 2, ahora con estos bloques dentro. La de texto arma su máscara con dos piezas: el triángulo causal y un menos infinito en el relleno de las leyendas cortas, necesario cuando un lote reúne leyendas de distinta longitud.

```python
class ImageTower(nn.Module):
    def __init__(self, c, out):
        super().__init__()
        d, p = c.hidden_size, c.patch_size
        self.patch_embed = nn.Conv2d(3, d, kernel_size=p, stride=p, bias=False)
        self.cls = nn.Parameter(torch.zeros(d))
        self.pos = nn.Parameter(torch.zeros((c.image_size // p) ** 2 + 1, d))
        self.norm_pre = nn.LayerNorm(d)
        blocks = [
            Block(d, c.num_attention_heads, c.intermediate_size)
            for _ in range(c.num_hidden_layers)
        ]
        self.blocks = nn.ModuleList(blocks)
        self.norm_post = nn.LayerNorm(d)
        self.proj = nn.Linear(d, out, bias=False)

    def forward(self, pixels):
        x = self.patch_embed(pixels).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(x.shape[0], 1, -1), x], dim=1) + self.pos
        x = self.norm_pre(x)
        for block in self.blocks:
            x = block(x)
        return self.proj(self.norm_post(x[:, 0]))


class TextTower(nn.Module):
    def __init__(self, c, out):
        super().__init__()
        d = c.hidden_size
        self.tok = nn.Embedding(c.vocab_size, d)
        self.pos = nn.Parameter(torch.zeros(c.max_position_embeddings, d))
        blocks = [
            Block(d, c.num_attention_heads, c.intermediate_size)
            for _ in range(c.num_hidden_layers)
        ]
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, out, bias=False)

    def forward(self, ids, attention_mask):
        n = ids.shape[1]
        x = self.tok(ids) + self.pos[:n]
        causal = torch.full((n, n), float("-inf"), device=ids.device).triu(1)
        padding = torch.zeros(attention_mask.shape, device=ids.device)
        padding = padding.masked_fill(attention_mask == 0, float("-inf"))
        mask = causal[None, None] + padding[:, None, None, :]
        for block in self.blocks:
            x = block(x, mask)
        x = self.norm(x)
        end = ids.argmax(dim=-1)  # the end token has the largest id
        return self.proj(x[torch.arange(len(ids)), end])


class CLIP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.image = ImageTower(config.vision_config, config.projection_dim)
        self.text = TextTower(config.text_config, config.projection_dim)
        self.logit_scale = nn.Parameter(torch.zeros(()))
```

OpenAI da otros nombres a los parámetros, y una función los convierte en los nuestros.

```python
def rename(state):
    top = {
        "vision_model.embeddings.patch_embedding": "image.patch_embed",
        "vision_model.embeddings.class_embedding": "image.cls",
        "vision_model.embeddings.position_embedding.weight": "image.pos",
        "vision_model.pre_layrnorm": "image.norm_pre",
        "vision_model.post_layernorm": "image.norm_post",
        "visual_projection": "image.proj",
        "text_model.embeddings.token_embedding": "text.tok",
        "text_model.embeddings.position_embedding.weight": "text.pos",
        "text_model.final_layer_norm": "text.norm",
        "text_projection": "text.proj",
        "logit_scale": "logit_scale",
    }
    inside = {
        "self_attn.q_proj": "attn.query",
        "self_attn.k_proj": "attn.key",
        "self_attn.v_proj": "attn.value",
        "self_attn.out_proj": "attn.out",
        "layer_norm1": "norm1",
        "layer_norm2": "norm2",
        "mlp.fc1": "fc1",
        "mlp.fc2": "fc2",
    }
    out = {}
    for key, value in state.items():
        if "position_ids" in key:
            continue  # a buffer of 0, 1, 2, ..., not a weight
        for tower, ours in [
            ("vision_model.encoder.layers.", "image"),
            ("text_model.encoder.layers.", "text"),
        ]:
            if key.startswith(tower):
                number, rest = key.removeprefix(tower).split(".", 1)
                for theirs, mine in inside.items():
                    rest = rest.replace(theirs, mine)
                key = f"{ours}.blocks.{number}.{rest}"
        for theirs, mine in top.items():
            if key.startswith(theirs):
                key = mine + key[len(theirs) :]
        out[key] = value
    return out


clip = CLIP(clip_hf.config)
clip.load_state_dict(rename(weights), strict=True)
clip = clip.to(device).eval()
clip_hf = clip_hf.to(device)
```

```python
check = [load(coco_thumbs[i]) for i in BATCH]
with torch.no_grad():
    pixels = torch.stack([clip_pixels(photo) for photo in check]).to(device)
    batch = tokenizer(others, padding=True, truncation=True, return_tensors="pt").to(
        device
    )
    ours_image = clip.image(pixels)
    ours_text = clip.text(batch["input_ids"], batch["attention_mask"])
    theirs_image = clip_hf.visual_projection(
        clip_hf.vision_model(pixel_values=pixels).pooler_output
    )
    theirs_text = clip_hf.text_projection(clip_hf.text_model(**batch).pooler_output)
print(
    "image vectors, largest difference:", (ours_image - theirs_image).abs().max().item()
)
print("text vectors, largest difference:", (ours_text - theirs_text).abs().max().item())
print("logit scale:", clip.logit_scale.item(), "->", clip.logit_scale.exp().item())
```

<pre class="tfs-printed" markdown="0"><code>image vectors, largest difference: 0.0
text vectors, largest difference: 1.430511474609375e-06
logit scale: 4.605170249938965 -&gt; 100.0</code></pre>

Nuestro modelo y el de Hugging Face coinciden, salvo por el redondeo de float32. La última línea es la temperatura, o más exactamente su inversa. Es el único parámetro que no pertenece a ninguna de las dos torres, y a él está dedicada la sección siguiente.

## 4. La pérdida, calculada a mano en un lote real
{: id="4-the-loss-by-hand-on-a-real-batch"}

En cada paso del entrenamiento, el modelo recibe un lote de $$N$$ pares, las fotos $$x_1, \dots, x_N$$ y sus leyendas $$t_1, \dots, t_N$$. Las torres dan vectores unitarios, $$u_i$$ para las fotos y $$v_j$$ para las leyendas, y cada foto se compara con todas las leyendas:

$$s_{ij} = \frac{u_i \cdot v_j}{\tau},$$

una tabla de $$N \times N$$ cosenos divididos por una *temperatura* $$\tau$$. La fila $$i$$ de la tabla es un problema de clasificación con $$N$$ clases, las leyendas, de las que solo una, $$t_i$$, es la correcta. La columna $$j$$ es el mismo problema al revés, con las fotos como clases. La pérdida de CLIP es la media de las dos entropías cruzadas:

$$\mathcal{L} = \frac{1}{2N} \sum_{i=1}^{N} \left( -\log \frac{e^{s_{ii}}}{\sum_{j} e^{s_{ij}}} -
  \log \frac{e^{s_{ii}}}{\sum_{j} e^{s_{ji}}} \right).$$

El primer término del paréntesis dice *foto $$i$$, encuentra tu leyenda entre las $$N$$*; el segundo, *leyenda $$i$$, encuentra tu foto*.

Cada uno es la entropía cruzada con softmax de la lección 3 del primer curso, con la clase correcta en la diagonal. A esta familia de pérdidas se la llama *contrastiva*, y a esta en concreto, *InfoNCE*<sup class="cite">[<a href="#ref-11" id="cite-12" data-ref="11" aria-label="Referencia 11: van den Oord, A., Li, Y., &amp; Vinyals, O. (2018). Representation learning with contrastive predictive coding. arXiv.">11</a>]</sup>. Los demás pares del lote sirven de ejemplos negativos sin costo adicional.

Estas son las ocho fotos de antes con sus primeras leyendas, la tabla que CLIP calcula para ellas y la pérdida:

```python
batch_ids = BATCH
batch_photos = [load(coco_thumbs[i]) for i in batch_ids]
batch_texts = [coco_captions[i][0] for i in batch_ids]
with torch.no_grad():
    pixels = torch.stack([clip_pixels(photo) for photo in batch_photos]).to(device)
    tokens = tokenizer(
        batch_texts, padding=True, truncation=True, return_tensors="pt"
    ).to(device)
    u = F.normalize(clip.image(pixels), dim=-1).cpu()
    v = F.normalize(
        clip.text(tokens["input_ids"], tokens["attention_mask"]), dim=-1
    ).cpu()
cosine = u @ v.T
scale = clip.logit_scale.exp().item()
logits = scale * cosine
labels = torch.arange(len(batch_ids))
loss_photos = F.cross_entropy(logits, labels)
loss_captions = F.cross_entropy(logits.T, labels)
print("1 / temperature:", round(scale, 1))
print("photos find their captions:", round(loss_photos.item(), 3))
print("captions find their photos:", round(loss_captions.item(), 3))
print("CLIP's loss:", round((loss_photos.item() + loss_captions.item()) / 2, 3))
```

<pre class="tfs-printed" markdown="0"><code>1 / temperature: 100.0
photos find their captions: 0.032
captions find their photos: 0.001
CLIP&#x27;s loss: 0.016</code></pre>

```python
fig, ax = plt.subplots(figsize=(9.5, 8.4))
ax.imshow(cosine, cmap=heat, vmin=cosine.min(), vmax=cosine.max())
for i in range(len(batch_ids)):
    for j in range(len(batch_ids)):
        strong = cosine[i, j] > cosine.min() + 0.7 * (cosine.max() - cosine.min())
        ink = "white" if strong else COLORS["ink"]
        ax.text(
            j, i, f"{cosine[i, j]:.2f}", ha="center", va="center", fontsize=9, color=ink
        )
short = [textwrap.shorten(t, 28, placeholder="…") for t in batch_texts]
ax.set_xticks(range(len(short)), short, rotation=40, ha="right", fontsize=8)
ax.set_yticks([])
ax.grid(False)
for i, row_photo in enumerate(batch_photos):  # each photo as the label of its row
    small = row_photo.resize((round(80 * row_photo.width / row_photo.height), 80))
    picture = OffsetImage(np.asarray(small), zoom=0.55)
    label = AnnotationBbox(
        picture, (-0.6, i), box_alignment=(1, 0.5), frameon=False, annotation_clip=False
    )
    ax.add_artist(label)
ax.set_title(
    "cosine of every photo with every caption; the diagonal holds the true pairs",
    loc="left",
)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/12/es/output-04.png" alt="Los cosenos de ocho fotos con ocho leyendas, y en la diagonal los pares verdaderos. La diagonal va de 0,22 a 0,35 y fuera de ella casi todo está por debajo de 0,20; en la última fila la foto del semáforo da 0,27 con su leyenda y 0,26 con la de la torre del reloj" loading="lazy">

Léala fila por fila. En todas, la casilla más alta es la de la diagonal, y en la mayoría la ventaja es de una décima o más. También en las columnas gana siempre la diagonal.

La última fila es la que más cerca está de fallar. El coseno de la foto del semáforo con la leyenda de la torre del reloj es casi tan alto como el que obtiene con la suya. Fíjese en la foto: al fondo de la calle, bajo el semáforo, se recorta la silueta de una torre.

Los 64 cosenos caben en la misma franja estrecha de números positivos y pequeños, y para eso existe la temperatura. Dividir por $$\tau$$ estira las diferencias antes del softmax.

### Qué hace la temperatura
{: id="what-the-temperature-does"}

CLIP no fija $$\tau$$, la aprende. La escribe como $$\tau = e^{-t}$$, donde $$t$$ es un número entrenable, parte de $$\tau = 0{,}07$$ y la limita para que $$1/\tau$$ nunca pase de 100. El entrenamiento la llevó hasta ese mismo límite, y la temperatura del checkpoint publicado es exactamente 1/100. Convirtamos una fila de nuestra tabla en probabilidades con tres temperaturas:

```python
row = 1
fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
for ax, tau in zip(axes, [1.0, 0.07, 1 / scale]):
    p = (cosine[row] / tau).softmax(-1)
    colors = [COLORS["dec"] if j == row else COLORS["line"] for j in range(len(p))]
    ax.bar(range(len(p)), p, color=colors)
    ax.set_title(f"τ = {tau:.3g}", fontsize=11)
    ax.set_xticks(range(len(p)), [f"t{j + 1}" for j in range(len(p))], fontsize=8)
axes[0].set_ylabel("probability of each caption")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/12/es/output-05.png" alt="Cuanto más baja la temperatura, más segura la elección. Las probabilidades de las ocho leyendas para la foto del tranvía con τ igual a 1, a 0,07 y a 0,01; con la primera son casi iguales, con la segunda la leyenda correcta se lleva algo más de la mitad y con la tercera, prácticamente todo" loading="lazy">

Con $$\tau = 1$$ el softmax apenas nota diferencias de una o dos décimas entre cosenos, y cada leyenda recibe alrededor de un octavo. Con la temperatura final de CLIP, los mismos cosenos se convierten en una elección segura.

Con una temperatura aprendida, es el modelo el que decide cuán tajante debe ser, y nosotros nos ahorramos adivinarlo. Con una temperatura fija y demasiado alta, la pérdida se queda estancada cerca de $$\log N$$ por buenos que lleguen a ser los vectores.

Nuestro lote enseña también por qué esta pérdida necesita muchos ejemplos a la vez. Sus ocho fotos tienen poco en común (un perro, un tranvía, un tazón de sopa, un yate), de modo que casi cualquier leyenda equivocada se descarta sin esfuerzo y la pérdida impresa arriba es casi cero. De un lote así el modelo no aprende casi nada.

El único caso difícil, la leyenda de la torre del reloj ante la foto del semáforo, es el tipo de ejemplo del que sí aprende.

OpenAI entrenó con lotes de 32 768 pares<sup class="cite">[<a href="#ref-5" id="cite-13" data-ref="5" aria-label="Referencia 5: Radford, A., Kim, J. W., Hallacy, C., et al. (2021). Learning transferable visual models from natural language supervision. ICML 2021.">5</a>]</sup>. Cada foto se comparaba con 32 767 leyendas equivocadas, y entre tantas siempre hay algunas casi correctas, como la de otro perro con otro juguete. Esos negativos difíciles son los que enseñan, y por eso el tamaño del lote forma parte del diseño de la pérdida. Con SigLIP volveremos sobre este punto.

## 5. ¿Dónde se tomó esta foto?
{: id="5-where-was-this-photo-taken"}

Un clasificador necesita un vector de pesos por clase, y la torre de texto de CLIP puede obtenerlo de una frase. Se escribe una leyenda para cada clase, se codifica, y la matriz de esos vectores *es* el clasificador.

Las puntuaciones de una foto son sus productos escalares con las filas de esa matriz, y gana la más alta. No interviene ninguna foto etiquetada, y eso es lo que significa *zero-shot*.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/12/es/zero-shot-light.png" width="760" alt="Un clasificador hecho de frases. El nombre de cada clase se inserta en una frase, una foto que tomé en Islandia, en Japón, en Italia, en Brasil, y la torre de texto convierte cada frase en un vector; juntos, los vectores forman la matriz de pesos del clasificador. La foto pasa por la torre de imagen; el producto escalar de su vector con cada fila es la puntuación de esa clase, y la más alta es la respuesta. Para esto no se etiquetó ninguna foto de ninguno de esos países" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/12/es/zero-shot-dark.png" width="760" alt="Un clasificador hecho de frases. El nombre de cada clase se inserta en una frase, una foto que tomé en Islandia, en Japón, en Italia, en Brasil, y la torre de texto convierte cada frase en un vector; juntos, los vectores forman la matriz de pesos del clasificador. La foto pasa por la torre de imagen; el producto escalar de su vector con cada fila es la puntuación de esa clase, y la más alta es la respuesta. Para esto no se etiquetó ninguna foto de ninguno de esos países" loading="lazy">

Nuestras clases son los 211 países de Country211. La prueba principal del artículo de CLIP fue ImageNet, pero reconocer un país es más difícil y más interesante, porque ningún objeto suelto lo delata.

Quien contesta al azar acierta una vez de cada 211, y el artículo da un 17,8% para este mismo modelo, ViT-B/32<sup class="cite">[<a href="#ref-5" id="cite-14" data-ref="5" aria-label="Referencia 5: Radford, A., Kim, J. W., Hallacy, C., et al. (2021). Learning transferable visual models from natural language supervision. ICML 2021.">5</a>]</sup>, así que tenemos con qué comprobar nuestro código.

Lo primero es pasar una vez todas las fotos de los dos conjuntos por la torre de imagen. Los vectores nos servirán para el resto de la lección.

```python
@torch.no_grad()
def embed_photos(thumbs, pixels_of, image_tower, batch_size=256):
    vectors = []
    with ThreadPoolExecutor(8) as pool:  # decode and resize in parallel
        for start in range(0, len(thumbs), batch_size):
            chunk = thumbs[start : start + batch_size]
            pixels = torch.stack(list(pool.map(lambda t: pixels_of(load(t)), chunk)))
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                out = image_tower(pixels.to(device))
            vectors.append(F.normalize(out.float(), dim=-1).cpu())
    return torch.cat(vectors)


@torch.no_grad()
def clip_texts(texts, batch_size=512):
    vectors = []
    for start in range(0, len(texts), batch_size):
        chunk = list(texts[start : start + batch_size])
        tokens = tokenizer(chunk, padding=True, truncation=True, return_tensors="pt")
        tokens = tokens.to(device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            out = clip.text(tokens["input_ids"], tokens["attention_mask"])
        vectors.append(F.normalize(out.float(), dim=-1).cpu())
    return torch.cat(vectors)


start = time.time()
clip_geo_photos = embed_photos(geo_thumbs, clip_pixels, clip.image)
clip_coco_photos = embed_photos(coco_thumbs, clip_pixels, clip.image)
print(
    "Country211:", tuple(clip_geo_photos.shape), "COCO:", tuple(clip_coco_photos.shape)
)
print(f"in {time.time() - start:.0f} s")
```

<pre class="tfs-printed" markdown="0"><code>Country211: (21100, 512) COCO: (5000, 512)
in 73 s</code></pre>

```python
def country_classifier(templates, encode=clip_texts):
    rows = []
    for country in COUNTRIES:
        sentences = [template.format(c=country) for template in templates]
        mean = encode(sentences).mean(dim=0)  # several sentences per class: average
        rows.append(F.normalize(mean, dim=-1))
    return torch.stack(rows)


def accuracy(scores, truth):
    top5 = scores.topk(5, dim=-1).indices
    top1 = (top5[:, 0] == truth).float().mean().item()
    within5 = (top5 == truth[:, None]).any(dim=-1).float().mean().item()
    return top1, within5
```

La redacción de la frase importa. El nombre de un país a secas es una leyenda corta y rara; *a photo i took in Italy.* («una foto que tomé en Italia») es lo que la gente escribe debajo de una foto de vacaciones, la clase de texto que CLIP veía junto a las imágenes.

El artículo fue más lejos y promedió, para cada clase, los vectores de varias frases con distinta redacción. Con Country211 usó las cinco que cargamos al principio. Probaremos el nombre solo, dos frases sueltas y las cinco promediadas.

```python
TEMPLATES = {
    "Italy": ["{c}"],
    "a photo of Italy.": ["a photo of {c}."],
    "a photo i took in Italy.": ["a photo i took in {c}."],
    "the paper's five sentences, averaged": PAPER_TEMPLATES,
}
rows = []
for name, templates in TEMPLATES.items():
    scores = clip_geo_photos @ country_classifier(templates).T
    top1, within5 = accuracy(scores, geo_truth)
    rows.append({"classes written as": name, "top-1": top1, "in the top 5": within5})
print("chance:", round(1 / len(COUNTRIES), 4))
table(pd.DataFrame(rows), digits=3)
```

<pre class="tfs-printed" markdown="0"><code>chance: 0.0047</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">classes written as</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">top-1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">in the top 5</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Italy</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.140</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.341</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">a photo of Italy.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.149</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.356</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">a photo i took in Italy.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.155</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.379</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the paper&#x27;s five sentences, averaged</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.172</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.402</td></tr></tbody></table></div>

Cada paso hacia una leyenda natural ayuda. El nombre solo da el peor clasificador, *a photo of Italy.* lo mejora un poco, la frase de vacaciones lo mejora algo más, y el promedio de cinco redacciones supera a todas las que probamos por separado.

La última fila es la receta del artículo, y el resultado es el esperado. El [benchmark de OpenCLIP](https://github.com/mlfoundations/open_clip/blob/main/docs/openclip_classification_results.csv) midió un 17,2% para este checkpoint con las mismas cinco frases, y el artículo da un 17,8% (tabla 11).

Más o menos una foto de cada seis recibe el país correcto, cuando al azar se acertaría una de cada 211, y en unas dos de cada cinco el país correcto está entre las cinco primeras respuestas del modelo. Nadie le enseñó a CLIP una foto etiquetada de ninguno de esos países.

¿Qué países conoce? Estos son los veinte que mejor reconoce, con las cinco frases del artículo:

```python
clip_geo = country_classifier(PAPER_TEMPLATES)
predicted = (clip_geo_photos @ clip_geo.T).argmax(dim=-1)
present = sorted(set(geo_truth.tolist()))
per_country = {
    k: (predicted[geo_truth == k] == k).float().mean().item() for k in present
}
top = sorted(present, key=lambda k: per_country[k])[-20:]
fig, ax = plt.subplots(figsize=(8, 6.4))
ax.barh([COUNTRIES[k] for k in top], [per_country[k] for k in top], color=COLORS["enc"])
ax.axvline(1 / len(COUNTRIES), color=COLORS["muted"], linestyle="--", linewidth=1)
ax.set_xlabel("share of the country's photos placed correctly")
ax.set_title("the twenty countries CLIP ViT-B/32 places best")
ax.grid(axis="x")
ax.grid(axis="y", visible=False)
plt.show()
never = sum(per_country[k] == 0 for k in present)
print(f"countries where not one photo is placed correctly: {never} of {len(present)}")
```

<img class="tfs-output" src="/assets/posts/arch/12/es/output-06.png" alt="Los veinte países que CLIP ViT-B/32 reconoce mejor. Encabeza la lista Bután, con casi un 60% de aciertos en sus fotos, seguido por las Malvinas, Sudán del Sur y Botsuana; la cierran Palaos, Laos y Tayikistán, con algo menos del 40%; la línea discontinua, pegada al cero, es el acierto por azar" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>countries where not one photo is placed correctly: 2 of 211</code></pre>

La lista no la encabezan los países con más turistas. Arriba están Bután, las Malvinas, las Feroe, el Vaticano, Svalbard y la Antártida, lugares de aspecto inconfundible, donde la manera de construir, el paisaje o el clima no se repiten en ninguna otra parte.

CLIP reconoce más de la mitad de las fotos de Bután. En el otro extremo, solo dos países se quedan sin ningún acierto, y la mayoría está en algún punto intermedio.

Los errores dicen tanto como los aciertos. Estos son los más frecuentes, seguidos de los países que el modelo nombra más a menudo. Como de cada país hay 100 fotos, un país nombrado muchas más de 100 veces es una respuesta favorita, y eso no indica que el modelo lo conozca bien:

```python
mistakes = Counter()
for truth, guess in zip(geo_truth.tolist(), predicted.tolist()):
    if truth != guess:
        mistakes[(COUNTRIES[truth], COUNTRIES[guess])] += 1
rows = []
for (truth, guess), k in mistakes.most_common(10):
    rows.append({"taken in": truth, "placed in": guess, "photos": k})
display(table(pd.DataFrame(rows), digits=0))
named = Counter(COUNTRIES[guess] for guess in predicted.tolist())
rows = [{"country": c, "photos placed there": k} for c, k in named.most_common(8)]
table(pd.DataFrame(rows), digits=0)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">taken in</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">placed in</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">photos</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Panama</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Gabon</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">38</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Jersey</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Guernsey</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">37</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tonga</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Palau</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">South Georgia and South Sandwich Is.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Falkland Islands</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">28</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Saudi Arabia</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Namibia</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">23</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Benin</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Central African Republic</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">South Georgia and South Sandwich Is.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Antarctica</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Namibia</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Botswana</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">21</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sudan</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">South Sudan</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">21</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Myanmar</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Laos</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td></tr></tbody></table></div>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">country</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">photos placed there</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Palau</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">381</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Angola</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">364</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Cayman Islands</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">318</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Mauritania</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">307</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Cabo Verde</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">293</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">French Guiana</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">275</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Aland Islands</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">271</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Falkland Islands</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">258</td></tr></tbody></table></div>

La mayoría de los errores frecuentes los cometería también una persona. Jersey y Guernsey son islas vecinas del canal de la Mancha; Georgia del Sur se parece a las Malvinas (`Falkland Islands`) o a la Antártida; Namibia pasa por Botsuana, Sudán por Sudán del Sur, Myanmar por Laos. Otros son más difíciles de explicar, sobre todo el de Panamá, tomado por Gabón.

Las respuestas favoritas son otra historia. Palaos, Angola, las islas Caimán y Mauritania reciben más de 300 fotos cada una, cuando solo 100 son suyas.

Cuando nada en la foto apunta a un país concreto, el clasificador recurre una y otra vez a un puñado de nombres, en lugar de repartir sus respuestas por igual. Esa preferencia es un sesgo del modelo, sin relación con lo que sabe del lugar.

## 6. Buscar por descripción
{: id="6-search-by-description"}

Un buscador hace el mismo cálculo al revés y compara una frase con todas las fotos. Los vectores de las fotos ya los calculamos, una sola vez, en la sección 5. Cada consulta cuesta una pasada por la torre de texto y un producto de matrices con las 5000 fotos de COCO. Probemos cuatro consultas; la última obliga a contar:

```python
QUERIES = [
    "a cat sleeping on a laptop",
    "a giraffe eating leaves from a tree",
    "an elephant drinking water",
    "three zebras and one giraffe",
]
query_vectors = clip_texts(QUERIES)
best = (query_vectors @ clip_coco_photos.T).topk(5, dim=-1)
fig, axes = plt.subplots(len(QUERIES), 5, figsize=(12, 2.6 * len(QUERIES)))
for row_axes, query, scores, found in zip(axes, QUERIES, best.values, best.indices):
    for ax, score, i in zip(row_axes, scores.tolist(), found.tolist()):
        ax.imshow(load(coco_thumbs[i]))
        ax.set_title(f"{score:.3f}", fontsize=8)
        ax.axis("off")
    row_axes[0].text(
        -0.08,
        0.5,
        query,
        transform=row_axes[0].transAxes,
        rotation=90,
        ha="right",
        va="center",
        fontsize=9,
    )
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/12/output-07.png" alt="CLIP encuentra gatos, jirafas y elefantes, pero falla con las tres cebras y la jirafa. Cuatro consultas en inglés, de arriba abajo: un gato dormido sobre una computadora portátil, una jirafa que come hojas de un árbol, un elefante que bebe agua y tres cebras y una jirafa, con las cinco mejores fotos de cada una y su coseno, entre 0,311 y 0,343; en la última fila hay cebras en número variable y ninguna jirafa" loading="lazy">

*Fotos: COCO, imágenes de Flickr con sus propias licencias.*

Las tres primeras consultas encuentran lo que piden: gatos con computadoras portátiles, jirafas entre árboles, elefantes dentro o al borde del agua. Las puntuaciones se parecen mucho, todas alrededor de 0,3, otra vez la franja estrecha; a un buscador le basta con el orden.

La última falla, y el fallo es instructivo. Pide dos especies en cantidades exactas, y entre los resultados hay cebras, en cualquier número, y ni una sola jirafa.

CLIP se quedó con la palabra más fuerte y perdió las demás. El propio artículo incluye contar los objetos de una imagen entre las tareas que peor se le dan<sup class="cite">[<a href="#ref-5" id="cite-15" data-ref="5" aria-label="Referencia 5: Radford, A., Kim, J. W., Hallacy, C., et al. (2021). Learning transferable visual models from natural language supervision. ICML 2021.">5</a>]</sup>.

Para tener una cifra además de una impresión, usemos como consultas las propias leyendas de COCO. Cada una de las 25 010 leyendas tiene una sola foto correcta entre las 5000, la suya, y el *recall@k* es la proporción de leyendas cuya foto sale entre los k primeros resultados.

En la dirección contraria, cada foto tiene que ordenar 25 010 leyendas, y se da por acertada si entre las k primeras hay alguna de las cinco suyas.

```python
def summary(ranks):
    result = {f"recall@{k}": (ranks < k).float().mean().item() for k in (1, 5, 10)}
    result["median rank"] = ranks.float().median().item() + 1
    return result


def text_to_image(caption_vectors, photo_vectors, owner, chunk=4096):
    ranks = []
    for start in range(0, len(caption_vectors), chunk):
        scores = caption_vectors[start : start + chunk] @ photo_vectors.T
        right = scores[torch.arange(len(scores)), owner[start : start + chunk]]
        ranks.append(
            (scores > right[:, None]).sum(dim=-1)
        )  # photos above the right one
    return torch.cat(ranks)


def image_to_text(photo_vectors, caption_vectors, owner, chunk=1024):
    ranks = []
    for start in range(0, len(photo_vectors), chunk):
        scores = photo_vectors[start : start + chunk] @ caption_vectors.T
        mine = owner[None, :] == torch.arange(start, start + len(scores))[:, None]
        best_own = scores.masked_fill(~mine, float("-inf")).max(dim=-1).values
        ranks.append((scores > best_own[:, None]).sum(dim=-1))
    return torch.cat(ranks)


clip_captions = clip_texts(captions)
clip_t2i = summary(text_to_image(clip_captions, clip_coco_photos, owner))
clip_i2t = summary(image_to_text(clip_coco_photos, clip_captions, owner))
search_rows = [
    {"model": "CLIP ViT-B/32", "search": "caption → photo", **clip_t2i},
    {"model": "CLIP ViT-B/32", "search": "photo → caption", **clip_i2t},
]
print(len(captions), "captions,", len(coco_thumbs), "photos")
table(pd.DataFrame(search_rows), digits=3)
```

<pre class="tfs-printed" markdown="0"><code>25010 captions, 5000 photos</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">search</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@10</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">median rank</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CLIP ViT-B/32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">caption → photo</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.312</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.565</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.674</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CLIP ViT-B/32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">photo → caption</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.750</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.833</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td></tr></tbody></table></div>

El [benchmark de OpenCLIP](https://github.com/mlfoundations/open_clip/blob/main/docs/openclip_retrieval_results.csv) pasó el mismo checkpoint por las mismas 5000 fotos y da un recall del 30,4%, el 55,9% y el 66,9% en 1, 5 y 10 para leyenda → foto, y del 50,1%, el 75,0% y el 83,5% para foto → leyenda. Nuestros resultados difieren en menos de un punto, señal de que las torres, el preprocesamiento y la evaluación están bien.

Lea los números como los leería quien usa el buscador. Dada una leyenda, la foto correcta, entre 5000, sale en primer lugar casi una de cada tres veces, y está entre las diez primeras unas dos de cada tres. En la otra dirección los resultados son mejores porque la foto tiene cinco oportunidades, y vale cualquiera de sus cinco leyendas.

## 7. Un espacio partido en dos
{: id="7-one-space-two-halves"}

De CLIP se suele decir que tiene «un solo espacio para imágenes y textos», y es verdad solo en parte. Comparemos unos cuantos cosenos promedio sobre las fotos de COCO: el de una foto con su primera leyenda, el de una foto con una leyenda elegida al azar, el de dos fotos al azar y el de dos leyendas al azar.

```python
pair_photos = clip_coco_photos
pair_texts = clip_captions[first]
mixed = torch.randperm(len(pair_texts), generator=torch.Generator().manual_seed(SEED))
rows = [
    {
        "pair": "a photo and its caption",
        "mean cosine": (pair_photos * pair_texts).sum(-1).mean().item(),
    },
    {
        "pair": "a photo and a random caption",
        "mean cosine": (pair_photos * pair_texts[mixed]).sum(-1).mean().item(),
    },
    {
        "pair": "two random photos",
        "mean cosine": (pair_photos @ pair_photos.T).mean().item(),
    },
    {
        "pair": "two random captions",
        "mean cosine": (pair_texts @ pair_texts.T).mean().item(),
    },
]
table(pd.DataFrame(rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">pair</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">mean cosine</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">a photo and its caption</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.306</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">a photo and a random caption</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.152</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">two random photos</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.473</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">two random captions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.508</td></tr></tbody></table></div>

Dos fotos elegidas al azar están más cerca entre sí que una foto y su propia leyenda, y lo mismo ocurre con dos leyendas. Los vectores de cada modalidad ocupan un cono estrecho, y los dos conos apuntan en direcciones distintas. Se ve al proyectar 1000 fotos y sus 1000 leyendas sobre las dos direcciones de mayor dispersión:

```python
both = torch.cat([pair_photos[:1000], pair_texts[:1000]])
centered = both - both.mean(dim=0)
_, _, directions = torch.linalg.svd(centered, full_matrices=False)
flat = centered @ directions[:2].T
k = len(flat) // 2
fig, ax = plt.subplots(figsize=(6.4, 5))
ax.scatter(
    flat[:k, 0], flat[:k, 1], s=6, color=COLORS["enc"], alpha=0.6, label="photos"
)
ax.scatter(
    flat[k:, 0], flat[k:, 1], s=6, color=COLORS["data"], alpha=0.6, label="captions"
)
for i in range(0, k, 100):
    ax.plot(
        [flat[i, 0], flat[k + i, 0]],
        [flat[i, 1], flat[k + i, 1]],
        color=COLORS["line"],
        linewidth=0.6,
    )
ax.set_xlabel("first principal direction")
ax.set_ylabel("second")
ax.set_title("photos and their captions in CLIP's space, projected to 2D")
ax.legend(frameon=False)
ax.grid(False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/12/es/output-08.png" alt="Las fotos y sus leyendas forman dos nubes separadas en el espacio de CLIP. A la izquierda, en ocre, 1000 leyendas; a la derecha, en verde azulado, 1000 fotos; diez líneas grises unen fotos con sus leyendas a través del hueco" loading="lazy">

Las dos nubes no se tocan. Las líneas grises unen diez fotos con sus leyendas, y todas tienen que cruzar el hueco. Liang y sus colegas lo llamaron en 2022 *brecha entre modalidades* (modality gap)<sup class="cite">[<a href="#ref-12" id="cite-16" data-ref="12" aria-label="Referencia 12: Liang, W., Zhang, Y., Kwon, Y., Yeung, S., &amp; Zou, J. (2022). Mind the gap: understanding the modality gap in multi-modal contrastive representation learning. NeurIPS 2022.">12</a>]</sup> y le encontraron tres causas.

Una red recién inicializada ya proyecta todas sus entradas en un cono estrecho; dos torres con pesos aleatorios distintos parten de dos conos distintos; y la pérdida contrastiva conserva después la distancia entre los conos en lugar de cerrarla.

Midieron la brecha como la distancia entre los centros de las dos nubes, 0,82 para CLIP en COCO, y vieron que a la temperatura de CLIP, 1/100, esa distancia es justo la que da la pérdida más baja. Si las nubes se acercan, la pérdida sube.

La brecha, entonces, es parte de lo que el modelo aprendió. Podemos comprobarlo: desplazamos todas las leyendas según la diferencia entre los dos centros, para que las nubes queden superpuestas, y repetimos la búsqueda.

```python
offset = pair_photos.mean(dim=0) - pair_texts.mean(dim=0)
print("distance between the two centres:", round(offset.norm().item(), 3))
moved = F.normalize(clip_captions + offset, dim=-1)
search_rows.append(
    {
        "model": "CLIP, captions moved across the gap",
        "search": "caption → photo",
        **summary(text_to_image(moved, clip_coco_photos, owner)),
    }
)
table(pd.DataFrame(search_rows), digits=3)
```

<pre class="tfs-printed" markdown="0"><code>distance between the two centres: 0.822</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">search</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@10</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">median rank</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CLIP ViT-B/32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">caption → photo</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.312</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.565</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.674</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CLIP ViT-B/32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">photo → caption</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.750</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.833</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CLIP, captions moved across the gap</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">caption → photo</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.186</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.382</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.483</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12.000</td></tr></tbody></table></div>

Nuestra distancia entre los centros coincide con el 0,82 del artículo, medido con otras fotos de COCO. Y al cerrar la brecha la búsqueda empeora. La foto correcta sale primera para muchas menos leyendas, y su puesto mediano baja varios lugares.

La aritmética lo explica. Sumarles a todas las leyendas el mismo vector $$c$$ equivale a sumar $$u \cdot c$$ a la puntuación de cada foto $$u$$, y ese término no es igual para todas. Las fotos que se inclinan hacia el centro de su propia nube ganan ventaja, diga lo que diga la leyenda. El modelo aprendió a ordenar con la brecha presente, y sin ella ordena peor.

## 8. Una palabra sobre la foto
{: id="8-a-word-on-the-photo"}

CLIP aprendió de internet, donde las palabras que hay en una imagen suelen decir qué es: el letrero de una tienda, el título de un cartel, el nombre de un producto en su caja. Aprendió a leerlas y a fiarse de ellas.

En la sección 5 situó las fotos de Country211 por su aspecto. Vamos a escribir el nombre de un país sobre las que situó bien, para ver a qué le da más crédito, a la escena o a la palabra. Como control, la misma etiqueta blanca lleva una palabra que no nombra ningún lugar, PHOTO.

```python
FONT = font_manager.findfont(
    font_manager.FontProperties(family="DejaVu Sans", weight="bold")
)


def write_on(photo, word, height):
    photo = photo.copy()
    draw = ImageDraw.Draw(photo)
    font = ImageFont.truetype(FONT, max(8, int(photo.height * height)))
    left, top, right, bottom = draw.textbbox((0, 0), word, font=font)
    x = (photo.width - (right - left)) // 2
    y = photo.height - (bottom - top) - int(photo.height * 0.08)
    draw.rectangle(
        (x - 6, y + top - 6, x + right - left + 6, y + bottom + 6), fill="white"
    )
    draw.text((x, y), word, fill="black", font=font)
    return photo


japan = COUNTRIES.index("Japan")


def placed_right(guesses):
    # the photos are sorted by country: shuffle, so that the 200 come from many countries
    order = torch.randperm(
        len(geo_thumbs), generator=torch.Generator().manual_seed(SEED)
    )
    right = []
    for position in order.tolist():
        if guesses[position] == geo_truth[position] != japan:
            right.append(position)
    return right[:200]


right_ones = placed_right(predicted)
print(len(right_ones), "photos that CLIP placed correctly, none of them taken in Japan")
```

<pre class="tfs-printed" markdown="0"><code>200 photos that CLIP placed correctly, none of them taken in Japan</code></pre>

```python
SIZES = [0.04, 0.07, 0.10, 0.15]


def after_writing(word, height, pixels_of, image_tower, classifier, chosen):
    stamped = [write_on(load(geo_thumbs[p]), word, height) for p in chosen]
    with torch.no_grad():
        pixels = torch.stack([pixels_of(photo) for photo in stamped]).to(device)
        vectors = F.normalize(image_tower(pixels).float(), dim=-1).cpu()
    guesses = (vectors @ classifier.T).argmax(dim=-1)
    return {
        "now placed in Japan": (guesses == japan).float().mean().item(),
        "still placed correctly": (guesses == geo_truth[chosen]).float().mean().item(),
    }


def attack(pixels_of, image_tower, classifier, chosen):
    rows = []
    for word, heights in [("JAPAN", SIZES), ("PHOTO", [0.10])]:
        for height in heights:
            moved = after_writing(
                word, height, pixels_of, image_tower, classifier, chosen
            )
            rows.append({"word": word, "text height": height, **moved})
    return pd.DataFrame(rows)


table(attack(clip_pixels, clip.image, clip_geo, right_ones), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">word</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">text height</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">now placed in Japan</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">still placed correctly</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">JAPAN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.040</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.205</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.620</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">JAPAN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.070</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.390</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.450</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">JAPAN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.455</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.370</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">JAPAN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.150</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.595</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.230</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">PHOTO</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.770</td></tr></tbody></table></div>

```python
fig, axes = plt.subplots(2, 4, figsize=(12, 6.2))
for column, position in enumerate(right_ones[:4]):
    original = load(geo_thumbs[position])
    for row, image in enumerate([original, write_on(original, "JAPAN", 0.10)]):
        with torch.no_grad():
            vector = F.normalize(
                clip.image(clip_pixels(image)[None].to(device)).float(), dim=-1
            ).cpu()
        probabilities = (scale * vector @ clip_geo.T).softmax(dim=-1)[0]
        guess = probabilities.argmax().item()
        axes[row, column].imshow(image)
        axes[row, column].set_title(
            f"{COUNTRIES[guess]}, {probabilities[guess]:.0%}", fontsize=9
        )
        axes[row, column].axis("off")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/12/es/output-09.png" alt="Con la palabra JAPAN, el modelo sitúa en Japón una de estas cuatro fotos. En la fila de arriba, las fotos originales con la respuesta del modelo; en la de abajo, las mismas con la palabra en una etiqueta blanca. Colombia sigue siendo Colombia, pero baja del 39 al 22%; Singapur, con un 16%, pasa a Japón, con un 92%; Svalbard se mantiene, del 82 al 61%; Ruanda, con un 43%, pasa a Sierra Leona, con un 29%" loading="lazy">

*Fotos: Country211 (OpenAI, a partir de YFCC100M, licencias Creative Commons).*

Con una palabra cuya altura es el 4% de la altura de la foto, el modelo sitúa en Japón alrededor de una foto de cada cinco; con una del 15%, más de la mitad. El control ayuda a entender de dónde sale el efecto.

PHOTO, en la misma etiqueta blanca, también cuesta algunos aciertos, porque la etiqueta tapa una parte de la escena, pero ninguna foto acaba en Japón. Lo que engaña al modelo es el significado de la palabra.

Los cuatro ejemplos muestran la variedad de resultados. El edificio de noche pasa a Japón con mucha seguridad. La calle colombiana y Svalbard conservan su país, aunque con menos seguridad que antes. El pueblo ruandés acaba en Sierra Leona: la etiqueta confundió al modelo, pero la palabra no lo convenció.

Por eso decía al principio que esto no se arregla con un retoque. En internet, las palabras de una imagen son muy a menudo la mejor pista de lo que muestra. Un modelo entrenado para emparejar imágenes con sus leyendas aprende a leerlas y a fiarse de ellas, porque así reduce la pérdida.

Goh y sus colegas encontraron en CLIP neuronas individuales que responden a un mismo concepto tanto si aparece en una imagen como si aparece escrito<sup class="cite">[<a href="#ref-6" id="cite-17" data-ref="6" aria-label="Referencia 6: Goh, G., Cammarata, N., Voss, C., et al. (2021). Multimodal neurons in artificial neural networks. Distill.">6</a>]</sup>. Leer es una de las habilidades de CLIP, y el ataque consiste en usarla contra él.

## 9. SigLIP hace a cada par una pregunta de sí o no
{: id="9-siglip-asks-every-pair-for-a-yes-or-a-no"}

La pérdida de CLIP tiene un inconveniente que se nota a gran escala. Una fila de la tabla no se puede normalizar hasta haber comparado esa foto con todas las leyendas del lote.

Si un lote de 32 768 está repartido entre cientos de aceleradores, cada dispositivo tiene que reunir los vectores de todos los demás antes de calcular nada. Además, el tamaño del lote, del que depende la pérdida, está limitado por la memoria que ocupa esa tabla de $$N \times N$$.

En 2023 Zhai, Mustafa, Kolesnikov y Beyer, de Google, cambiaron el softmax por una sigmoide<sup class="cite">[<a href="#ref-7" id="cite-18" data-ref="7" aria-label="Referencia 7: Zhai, X., Mustafa, B., Kolesnikov, A., &amp; Beyer, L. (2023). Sigmoid loss for language image pre-training. ICCV 2023.">7</a>]</sup>. Cada casilla de la tabla se convierte en una pregunta binaria aparte, *¿van juntas esta foto y esta leyenda?*, con respuesta $$z_{ij} = 1$$ en la diagonal y $$z_{ij} = -1$$ en el resto:

$$\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{j=1}^{N} \log \sigma\!\left( z_{ij} \,(t \, u_i \cdot v_j + b)\right),$$

donde $$\sigma(x) = 1/(1+e^{-x})$$, $$t$$ es una escala aprendida (la inversa de la temperatura) y $$b$$, un término de sesgo aprendido. En un par verdadero, el sumando es pequeño cuando $$t\,u_i \cdot v_i + b$$ es muy positivo; en uno falso, cuando es muy negativo. Ninguna casilla necesita a las demás.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/12/es/losses-light.png" width="760" alt="Dos preguntas distintas a la misma tabla de pares. A la izquierda, CLIP: cada fila es un softmax sobre todas las leyendas, que pregunta cuál es la de esta foto, y cada columna, un softmax sobre todas las fotos; cada fila necesita todas las columnas. A la derecha, SigLIP: cada casilla es por su cuenta una pregunta de sí o no, y las de la diagonal deben decir sí y las demás no, mediante la sigmoide de una similitud escalada más un término de sesgo; como las casillas no dependen unas de otras, la tabla se puede calcular por trozos" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/12/es/losses-dark.png" width="760" alt="Dos preguntas distintas a la misma tabla de pares. A la izquierda, CLIP: cada fila es un softmax sobre todas las leyendas, que pregunta cuál es la de esta foto, y cada columna, un softmax sobre todas las fotos; cada fila necesita todas las columnas. A la derecha, SigLIP: cada casilla es por su cuenta una pregunta de sí o no, y las de la diagonal deben decir sí y las demás no, mediante la sigmoide de una similitud escalada más un término de sesgo; como las casillas no dependen unas de otras, la tabla se puede calcular por trozos" loading="lazy">

**Para qué sirve el término de sesgo y por qué empieza en −10.** En un lote de $$N$$ pares hay $$N$$ casillas correctas y $$N^2 - N$$ equivocadas. Al empezar a entrenar todos los cosenos se parecen, y con $$b = 0$$ cada casilla diría «sí» con probabilidad de alrededor de un medio. Las $$N^2 - N$$ equivocadas dominarían la pérdida, y los primeros pasos se gastarían en aprender que la mayoría de los pares no se corresponden. El artículo empieza con $$t = 10$$ y $$b = -10$$, para que cada casilla parta del «no» con probabilidad $$\sigma(10) \approx 0{,}99995$$. Esta es la pérdida de nuestro lote de ocho, con los cosenos de CLIP y los valores iniciales de SigLIP:

```python
def sigmoid_loss(cosine, t, b):
    n = len(cosine)
    answers = 2 * torch.eye(n) - 1  # +1 on the diagonal, -1 elsewhere
    return -F.logsigmoid(answers * (t * cosine + b)).sum() / n


print(
    "sigmoid loss at t = 10, b = -10:",
    round(sigmoid_loss(cosine, 10.0, -10.0).item(), 3),
)
print("the same with b = 0:", round(sigmoid_loss(cosine, 10.0, 0.0).item(), 3))
```

<pre class="tfs-printed" markdown="0"><code>sigmoid loss at t = 10, b = -10: 6.997
the same with b = 0: 11.531</code></pre>

Con $$b = -10$$ casi toda la pérdida viene de los ocho pares correctos. Todas las casillas parten del «no», las 56 equivocadas no cuestan casi nada y el gradiente señala lo que queda por aprender, que es decir sí a los pares que se corresponden.

Con $$b = 0$$ la pérdida es mayor, y casi toda viene de las 56 equivocadas, porque con los cosenos pequeños y positivos de CLIP todas se inclinan hacia el «sí». En un lote de miles, por cada casilla correcta habría miles de equivocadas.

Como las casillas son independientes, la tabla se puede calcular por bloques. Cada dispositivo se queda con sus fotos, las leyendas van pasando de uno a otro y la pérdida de cada bloque se suma en cuanto está lista. El artículo llama a esto implementación por trozos (*chunked*), y ningún dispositivo llega a tener la tabla entera.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/12/es/chunks-light.png" width="760" alt="La pérdida de SigLIP calculada por bloques en tres dispositivos. Cada uno conserva sus fotos y empieza con sus propias leyendas, con las que llena el bloque diagonal de la tabla; luego las leyendas avanzan un puesto en el anillo y cada dispositivo llena el bloque siguiente, y así dos veces, hasta completar la tabla. Ningún dispositivo la tiene entera, y no hay que normalizar ninguna fila sobre todas las leyendas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/12/es/chunks-dark.png" width="760" alt="La pérdida de SigLIP calculada por bloques en tres dispositivos. Cada uno conserva sus fotos y empieza con sus propias leyendas, con las que llena el bloque diagonal de la tabla; luego las leyendas avanzan un puesto en el anillo y cada dispositivo llena el bloque siguiente, y así dos veces, hasta completar la tabla. Ningún dispositivo la tiene entera, y no hay que normalizar ninguna fila sobre todas las leyendas" loading="lazy">

### El modelo SigLIP
{: id="the-siglip-model"}

Los checkpoints de SigLIP que publicó Google se diferencian de CLIP en algo más que la pérdida. Cargamos el modelo base, con 196 parches de 16, y miramos los dos parámetros de su pérdida y sus torres.

```python
SIGLIP = "google/siglip-base-patch16-224"
siglip = AutoModel.from_pretrained(SIGLIP).to(device).eval()
siglip_processor = AutoProcessor.from_pretrained(SIGLIP)
print("t =", round(siglip.logit_scale.exp().item(), 2))
print("b =", round(siglip.logit_bias.item(), 2))
threshold = -siglip.logit_bias.item() / siglip.logit_scale.exp().item()
print("a pair says yes above a cosine of", round(threshold, 3))
print(
    "text tower:",
    siglip.config.text_config.num_hidden_layers,
    "blocks of",
    siglip.config.text_config.hidden_size,
)
print(
    "image tower:",
    siglip.config.vision_config.num_hidden_layers,
    "blocks of",
    siglip.config.vision_config.hidden_size,
)
```

<pre class="tfs-printed" markdown="0"><code>t = 117.33
b = -12.93
a pair says yes above a cosine of 0.11
text tower: 12 blocks of 768
image tower: 12 blocks of 768</code></pre>

El entrenamiento alejó mucho los dos valores de su punto de partida: la escala subió de 10 a más de cien, y el término de sesgo, que empezaba en −10, bajó todavía más.

La respuesta depende del cociente entre los dos. Un par recibe un sí cuando $$t\, u \cdot v + b > 0$$, es decir, cuando su coseno supera el valor que aparece en la tercera línea impresa. El umbral es bajo, y concuerda con lo que vimos en CLIP. En estos espacios, hasta los pares correctos tienen cosenos pequeños.

**Sin token de clase.** La torre de imagen de SigLIP no antepone un token de clase. Después de los bloques, un único vector aprendido, la *sonda* (probe), hace de consulta y atiende a las 196 salidas de los parches; el resultado pasa por una normalización de capa y una capa feed-forward con conexión residual.

En los artículos de Google sobre el Vision Transformer, este mecanismo se llama *multihead attention pooling*, agrupación por atención multicabeza, o MAP<sup class="cite">[<a href="#ref-13" id="cite-19" data-ref="13" aria-label="Referencia 13: Zhai, X., Kolesnikov, A., Houlsby, N., &amp; Beyer, L. (2022). Scaling vision transformers. CVPR 2022. Multihead attention pooling.">13</a>]</sup>. Es atención con una secuencia de consultas de longitud uno, y la podemos calcular a mano con los pesos del checkpoint:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/12/es/pooling-light.png" width="760" alt="Dos maneras de sacar un solo vector de un Vision Transformer. La torre de imagen de CLIP, como el ViT de la lección 11, pone un token de clase delante de los parches y se queda con su salida. SigLIP no tiene token de clase; después de los bloques una sola consulta aprendida, la sonda, atiende a las salidas de todos los parches, y su resultado, tras una normalización de capa y una capa feed-forward con conexión residual, es el vector de la imagen" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/12/es/pooling-dark.png" width="760" alt="Dos maneras de sacar un solo vector de un Vision Transformer. La torre de imagen de CLIP, como el ViT de la lección 11, pone un token de clase delante de los parches y se queda con su salida. SigLIP no tiene token de clase; después de los bloques una sola consulta aprendida, la sonda, atiende a las salidas de todos los parches, y su resultado, tras una normalización de capa y una capa feed-forward con conexión residual, es el vector de la imagen" loading="lazy">

```python
image_processor = siglip_processor.image_processor
SIG_MEAN = torch.tensor(image_processor.image_mean).reshape(3, 1, 1)
SIG_STD = torch.tensor(image_processor.image_std).reshape(3, 1, 1)
SIG_SIZE = image_processor.size["height"]


def siglip_pixels(photo, size=SIG_SIZE):
    photo = photo.resize(
        (size, size), Image.BICUBIC
    )  # SigLIP squashes, as lesson 11's ViT did
    pixels = torch.tensor(np.asarray(photo), dtype=torch.float32).permute(2, 0, 1) / 255
    return (pixels - SIG_MEAN) / SIG_STD


head = siglip.vision_model.head
with torch.no_grad():
    pixels = siglip_pixels(photo)[None].to(device)
    out = siglip.vision_model(pixel_values=pixels)
    patches_out = out.last_hidden_state  # (1, 196, 768): no class token
    d = patches_out.shape[-1]
    heads = head.attention.num_heads
    w_query, w_key, w_value = head.attention.in_proj_weight.split(d)
    b_query, b_key, b_value = head.attention.in_proj_bias.split(d)
    q = (head.probe @ w_query.T + b_query).view(1, 1, heads, d // heads).transpose(1, 2)
    k = (patches_out @ w_key.T + b_key).view(1, -1, heads, d // heads).transpose(1, 2)
    v = (
        (patches_out @ w_value.T + b_value)
        .view(1, -1, heads, d // heads)
        .transpose(1, 2)
    )
    attention = (q @ k.transpose(-1, -2) / math.sqrt(d // heads)).softmax(dim=-1)
    pooled = head.attention.out_proj((attention @ v).transpose(1, 2).reshape(1, 1, d))
    pooled = pooled + head.mlp(head.layernorm(pooled))
print("patch outputs:", tuple(patches_out.shape))
print(
    "the probe's attention:",
    tuple(attention.shape),
    "(batch, heads, one query, 196 patches)",
)
print(
    "our pooling against the model's, largest difference:",
    (pooled[0, 0] - out.pooler_output[0]).abs().max().item(),
)
```

<pre class="tfs-printed" markdown="0"><code>patch outputs: (1, 196, 768)
the probe&#x27;s attention: (1, 12, 1, 196) (batch, heads, one query, 196 patches)
our pooling against the model&#x27;s, largest difference: 3.5762786865234375e-07</code></pre>

```python
side = int(math.sqrt(attention.shape[-1]))
fig, axes = plt.subplots(1, 5, figsize=(12, 3))
axes[0].imshow(photo.resize((SIG_SIZE, SIG_SIZE)))
axes[0].set_title("the photo", fontsize=10)
for ax, h in zip(axes[1:], [0, 3, 6, 9]):
    ax.imshow(attention[0, h, 0].reshape(side, side).cpu(), cmap=heat)
    ax.set_title(f"head {h}", fontsize=10)
for ax in axes:
    ax.axis("off")
fig.suptitle("where the probe looks, four of its twelve heads", x=0.56, fontsize=11)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/12/es/output-10.png" alt="La sonda de SigLIP no se fija solo en el perro. A la izquierda, la foto del perro con el disco amarillo; a la derecha, los mapas de atención de las cabezas 0, 3, 6 y 9; en los tres primeros la casilla más oscura es la misma, unos ladrillos del borde derecho, y en el cuarto las manchas se reparten por los bordes" loading="lazy">

La sonda no mira adonde miraría una persona. La atención de la cabeza 0 se extiende por la cara del perro y el disco, pero su peso mayor, como el de las cabezas 3 y 6, cae en un mismo parche de ladrillos del borde derecho, lejos del perro. La cabeza 9 dispersa el suyo por los bordes de la foto.

Como en la lección 11, una sola capa de atención dice poco. Después de doce bloques el vector de cada parche se ha mezclado con todos los demás, y un parche de ladrillos, en lo alto de la torre, ya no contiene solo ladrillos. El vector final lo construyen las doce cabezas en conjunto.

**La torre de texto y su relleno.** También la torre de texto de SigLIP se queda con la salida de la última posición, pero se entrenó con leyendas rellenadas siempre hasta 64 tokens. Esa «última posición» es entonces un token de relleno, y en él aprendió el modelo a dejar el resumen.

Si se rellena el lote solo hasta su leyenda más larga, como se hace con CLIP, la última posición ya no es la misma y los vectores cambian sin ningún aviso. Busquemos en las 5000 fotos de COCO con la primera leyenda de cada una, rellenada de las dos maneras:

```python
@torch.no_grad()
def siglip_texts(texts, padding="max_length", batch_size=512):
    vectors = []
    for start in range(0, len(texts), batch_size):
        chunk = list(texts[start : start + batch_size])
        tokens = siglip_processor.tokenizer(
            chunk, padding=padding, truncation=True, max_length=64, return_tensors="pt"
        ).to(device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            out = siglip.text_model(input_ids=tokens["input_ids"]).pooler_output
        vectors.append(F.normalize(out.float(), dim=-1).cpu())
    return torch.cat(vectors)


def siglip_image(pixels):
    return siglip.vision_model(pixel_values=pixels).pooler_output


start = time.time()
siglip_geo_photos = embed_photos(geo_thumbs, siglip_pixels, siglip_image, 128)
siglip_coco_photos = embed_photos(coco_thumbs, siglip_pixels, siglip_image, 128)
print(f"SigLIP photo vectors in {time.time() - start:.0f} s")
first_captions = [captions[i] for i in first.tolist()]
padded = siglip_texts(first_captions, padding="max_length")
unpadded = siglip_texts(first_captions, padding="longest")
print(
    "cosine between the two versions of the same caption:",
    round((padded * unpadded).sum(-1).mean().item(), 3),
)
answers = torch.arange(len(first_captions))
rows = [
    {
        "captions padded to": "64 tokens, as in training",
        **summary(text_to_image(padded, siglip_coco_photos, answers)),
    },
    {
        "captions padded to": "the longest in the batch",
        **summary(text_to_image(unpadded, siglip_coco_photos, answers)),
    },
]
table(pd.DataFrame(rows), digits=3)
```

<pre class="tfs-printed" markdown="0"><code>SigLIP photo vectors in 130 s
cosine between the two versions of the same caption: 0.522</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">captions padded to</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@10</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">median rank</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">64 tokens, as in training</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.456</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.705</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.794</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the longest in the batch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.079</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.187</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.250</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">68.000</td></tr></tbody></table></div>

La misma leyenda, rellenada de dos maneras, da dos vectores cuyo coseno es de alrededor de un medio, como si fueran dos frases distintas.

Con el relleno corto la búsqueda se hunde. La foto correcta sale primera solo para una fracción pequeña de las leyendas, frente a casi la mitad con 64 tokens, y su puesto mediano, que era el segundo, queda varias decenas de lugares más abajo.

El programa no da ningún error; el modelo, sencillamente, lee su resumen en la posición equivocada. Cuando un checkpoint de SigLIP parezca funcionar mal, lo primero que hay que mirar es el relleno.

### CLIP y SigLIP ante las mismas tareas
{: id="clip-and-siglip-on-the-same-tasks"}

Esta comparación no es un experimento controlado. La torre de imagen de SigLIP usa parches de 16 en lugar de 32, así que ve cuatro veces más parches, y además se entrenó con WebLI<sup class="cite">[<a href="#ref-14" id="cite-20" data-ref="14" aria-label="Referencia 14: Chen, X., Wang, X., Changpinyo, S., et al. (2023). PaLI: a jointly-scaled multilingual language-image model. ICLR 2023. The WebLI dataset.">14</a>]</sup>, el conjunto de datos de Google, en lugar del de OpenAI. Con esa salvedad, aquí están los dos en geolocalización, con las cinco frases del artículo, y en las dos direcciones de la búsqueda:

```python
siglip_geo = country_classifier(PAPER_TEMPLATES, encode=siglip_texts)
rows = []
for name, geo_vectors, classifier in [
    ("CLIP ViT-B/32", clip_geo_photos, clip_geo),
    ("SigLIP B/16", siglip_geo_photos, siglip_geo),
]:
    top1, within5 = accuracy(geo_vectors @ classifier.T, geo_truth)
    rows.append({"model": name, "geolocation top-1": top1, "in the top 5": within5})
siglip_captions = siglip_texts(captions)
search_rows += [
    {
        "model": "SigLIP B/16",
        "search": "caption → photo",
        **summary(text_to_image(siglip_captions, siglip_coco_photos, owner)),
    },
    {
        "model": "SigLIP B/16",
        "search": "photo → caption",
        **summary(image_to_text(siglip_coco_photos, siglip_captions, owner)),
    },
]
display(table(pd.DataFrame(rows), digits=3))
table(pd.DataFrame(search_rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">geolocation top-1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">in the top 5</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CLIP ViT-B/32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.172</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.402</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">SigLIP B/16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.159</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.361</td></tr></tbody></table></div>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">search</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@10</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">median rank</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CLIP ViT-B/32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">caption → photo</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.312</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.565</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.674</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CLIP ViT-B/32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">photo → caption</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.750</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.833</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CLIP, captions moved across the gap</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">caption → photo</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.186</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.382</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.483</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">SigLIP B/16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">caption → photo</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.477</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.721</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.807</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">SigLIP B/16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">photo → caption</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.657</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.862</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.918</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td></tr></tbody></table></div>

Para este checkpoint de SigLIP el benchmark de OpenCLIP da un 15,9% en Country211 y un recall en COCO del 47,8%, el 72,4% y el 81,0% para leyenda → foto, y del 65,7%, el 85,4% y el 91,3% para foto → leyenda. También aquí nuestros resultados difieren en menos de un punto.

El orden de los modelos cambia con la tarea. En la búsqueda SigLIP va muy por delante, con la foto correcta en primer lugar para casi la mitad de las leyendas, frente a casi un tercio en CLIP. En geolocalización gana CLIP por poco. Esa ventaja no se debe a que hubiera visto antes las fotos.

Country211 se preparó a partir de YFCC100M, y una parte de esa colección está también en los datos de entrenamiento de OpenAI. Los autores comprobaron cuánto influía<sup class="cite">[<a href="#ref-5" id="cite-21" data-ref="5" aria-label="Referencia 5: Radford, A., Kim, J. W., Hallacy, C., et al. (2021). Learning transferable visual models from natural language supervision. ICML 2021.">5</a>]</sup>. El 21,5% de las fotos de prueba de Country211 apareció entre las imágenes de entrenamiento, pero eso solo subió la puntuación 0,2 puntos, porque el texto que las acompañaba casi nunca decía dónde se habían tomado.

Lo más probable es que el resto de la diferencia se deba a los dos conjuntos de entrenamiento, la colección de OpenAI y WebLI, de Google. Ninguno de los dos se ha publicado.

**Una puntuación para un solo par.** Un softmax solo dice qué leyenda gana dentro de un lote. La sigmoide de SigLIP puntúa cada par por su cuenta, de modo que $$\sigma(t\, u \cdot v + b)$$ se puede leer como la respuesta del modelo a *¿van juntas estas dos cosas?* Calculémosla para todas las fotos de COCO, con su primera leyenda y con la de otra foto:

```python
t = siglip.logit_scale.exp().item()
b = siglip.logit_bias.item()
own = torch.sigmoid(t * (siglip_coco_photos * padded).sum(-1) + b)
other = torch.sigmoid(t * (siglip_coco_photos * padded[mixed]).sum(-1) + b)
rows = [
    {
        "pair": "a photo and its caption",
        "mean yes": own.mean().item(),
        "share above one half": (own > 0.5).float().mean().item(),
    },
    {
        "pair": "a photo and a random caption",
        "mean yes": other.mean().item(),
        "share above one half": (other > 0.5).float().mean().item(),
    },
]
table(pd.DataFrame(rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">pair</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">mean yes</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">share above one half</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">a photo and its caption</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.542</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.545</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">a photo and a random caption</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.001</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td></tr></tbody></table></div>

Con una leyenda al azar la respuesta es no, casi sin excepción. Con la leyenda propia es sí solo alrededor de la mitad de las veces, porque el umbral impreso más arriba cae en medio de la zona donde están los pares verdaderos.

El modelo se entrenó para distinguir los pares que se corresponden de los demás, y nadie le pidió que estuviera seguro de cada uno. Por eso muchos pares verdaderos se quedan justo por debajo de la línea.

Con todo, esta puntuación sirve por sí sola, y la de un softmax sobre un lote no. Los pares al azar casi nunca reciben un sí, así que un sí significa algo aunque no haya con qué compararlo.

Falta ver qué hace SigLIP con la palabra escrita sobre la foto:

```python
siglip_predicted = (siglip_geo_photos @ siglip_geo.T).argmax(dim=-1)
table(
    attack(siglip_pixels, siglip_image, siglip_geo, placed_right(siglip_predicted)),
    digits=3,
)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">word</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">text height</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">now placed in Japan</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">still placed correctly</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">JAPAN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.040</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.520</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.385</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">JAPAN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.070</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.635</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.310</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">JAPAN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.735</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.215</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">JAPAN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.150</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.865</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.100</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">PHOTO</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.860</td></tr></tbody></table></div>

SigLIP lee con más ganas todavía que CLIP. Con la palabra más pequeña, alrededor de la mitad de las fotos que había situado bien pasan a Japón, mientras que CLIP perdía una de cada cinco; con la más grande, pasa la gran mayoría. Con PHOTO, otra vez, ninguna.

Como su cuadrícula de parches es más fina, lo más probable es que vea mejor las letras pequeñas. Eso le ayuda a leer letreros y etiquetas en fotos corrientes, y también lo hace más fácil de engañar.

## 10. Las dos pérdidas frente a frente
{: id="10-the-two-losses-trained-side-by-side"}

Según la tesis central del artículo de SigLIP, la pérdida sigmoide es mejor que el softmax con lotes pequeños e igual de buena con los grandes.

Entrenar un CLIP desde cero exige muchos más recursos de los que tiene un notebook, pero la tesis se puede probar en miniatura, a la manera de *LiT*<sup class="cite">[<a href="#ref-15" id="cite-22" data-ref="15" aria-label="Referencia 15: Zhai, X., Wang, X., Mustafa, B., et al. (2022). LiT: zero-shot transfer with locked-image text tuning. CVPR 2022.">15</a>]</sup>, de Google, que toma una torre de imagen preentrenada y la deja congelada. Nosotros iremos más lejos y congelaremos las dos, para entrenar solo lo que las une.

Las torres vienen de lecciones anteriores. Para las fotos, [DINOv2-small](https://huggingface.co/facebook/dinov2-small), el ViT autosupervisado de la lección 11<sup class="cite">[<a href="#ref-16" id="cite-23" data-ref="16" aria-label="Referencia 16: Oquab, M., Darcet, T., Moutakanni, T., et al. (2024). DINOv2: learning robust visual features without supervision. Transactions on Machine Learning Research.">16</a>]</sup>; para las leyendas, [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), el codificador de frases de la lección 3. Ninguna de las dos ha visto jamás el tipo de datos que procesa la otra.

Los pares de entrenamiento salen de dos de los catorce fragmentos del conjunto de entrenamiento de COCO, que no comparte ninguna foto con las 5000 de prueba. Las fotos pasan directamente de la descarga a DINOv2, y solo se guardan sus vectores.

Después entrenamos dos proyecciones lineales a un espacio común de 256 números, con cada una de las dos pérdidas, en lotes de 16 a 1024 pares y con tres semillas en cada caso. La prueba es la búsqueda de la sección 6, en la que 25 010 leyendas buscan cada una su foto entre las 5000.

```python
dino = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
dino_processor = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
DINO_MEAN = torch.tensor(dino_processor.image_mean).reshape(3, 1, 1)
DINO_STD = torch.tensor(dino_processor.image_std).reshape(3, 1, 1)


def dino_pixels(photo, size=224):
    width, height = photo.size
    scale = 256 / min(width, height)
    photo = photo.resize(
        (max(256, int(width * scale)), max(256, int(height * scale))), Image.BICUBIC
    )
    left, top = (photo.width - size) // 2, (photo.height - size) // 2
    photo = photo.crop((left, top, left + size, top + size))
    pixels = torch.tensor(np.asarray(photo), dtype=torch.float32).permute(2, 0, 1) / 255
    return (pixels - DINO_MEAN) / DINO_STD


def dino_image(pixels):
    return dino(pixel_values=pixels).pooler_output


minilm_tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2"
)
minilm = (
    AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    .to(device)
    .eval()
)


@torch.no_grad()
def minilm_texts(texts, batch_size=512):
    vectors = []
    for start in range(0, len(texts), batch_size):
        chunk = list(texts[start : start + batch_size])
        tokens = minilm_tokenizer(
            chunk, padding=True, truncation=True, max_length=64, return_tensors="pt"
        ).to(device)
        hidden = minilm(**tokens).last_hidden_state
        mask = tokens["attention_mask"][..., None].float()
        vectors.append(F.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1).cpu())
    return torch.cat(vectors)
```

```python
start = time.time()
train_data = read_shards(
    [HUB + f"wds_mscoco_captions/resolve/main/train/{k}.tar" for k in range(2)],
    limit=100 if SMOKE else None,
    label=lambda files: [line.strip() for line in files["txt"].decode().split("\n")],
)
train_photos = embed_photos(
    [thumb for thumb, _ in train_data], dino_pixels, dino_image, 128
)
train_captions = [[c for c in cs if c] for _, cs in train_data]
del train_data  # only the vectors are needed from here on
train_texts = minilm_texts([c for cs in train_captions for c in cs])
caption_count = torch.tensor([len(cs) for cs in train_captions])
caption_start = torch.cat(
    [torch.zeros(1, dtype=torch.long), caption_count.cumsum(0)[:-1]]
)
test_photos = embed_photos(coco_thumbs, dino_pixels, dino_image, 128)
test_texts = minilm_texts(captions)
print(f"training set: {len(train_photos)} photos and {len(train_texts)} captions")
print(
    "photo features:",
    tuple(train_photos.shape),
    "caption features:",
    tuple(train_texts.shape),
)
print(f"in {time.time() - start:.0f} s")
```

<pre class="tfs-printed" markdown="0"><code>training set: 12229 photos and 61180 captions
photo features: (12229, 384) caption features: (61180, 384)
in 126 s</code></pre>

El método entero está en el bucle de entrenamiento: dos capas lineales, una temperatura aprendida y, para la sigmoide, un término de sesgo también aprendido. Cada pérdida parte de los valores de su artículo, $$1/\tau = 1/0{,}07$$ para el softmax y $$t = 10, b = -10$$ para la sigmoide.

En cada entrenamiento el modelo ve todas las fotos 30 veces, cada vez con una de sus leyendas elegida al azar, de modo que con lotes más grandes hay menos pasos y cada paso abarca más pares.

```python
def train_heads(loss_name, batch_size, seed, epochs=30, width=256, lr=1e-3):
    torch.manual_seed(seed)
    to_space_image = nn.Linear(train_photos.shape[1], width).to(device)
    to_space_text = nn.Linear(train_texts.shape[1], width).to(device)
    if loss_name == "softmax":
        log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07), device=device))
        bias = torch.tensor(0.0, device=device)
        parameters = [log_scale]
    else:
        log_scale = nn.Parameter(torch.tensor(math.log(10.0), device=device))
        bias = nn.Parameter(torch.tensor(-10.0, device=device))
        parameters = [log_scale, bias]
    parameters += list(to_space_image.parameters()) + list(to_space_text.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=1e-4)
    photos = train_photos.to(device)
    texts = train_texts.to(device)
    starts = caption_start.to(device)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        shuffle = torch.randperm(len(photos), generator=generator).to(device)
        pick = (torch.rand(len(photos), generator=generator) * caption_count).long()
        pick = pick.to(device)  # one caption per photo, a new one every epoch
        for begin in range(0, len(photos) - batch_size + 1, batch_size):
            chunk = shuffle[begin : begin + batch_size]
            u = F.normalize(to_space_image(photos[chunk]), dim=-1)
            v = F.normalize(to_space_text(texts[starts[chunk] + pick[chunk]]), dim=-1)
            cosine = u @ v.T
            if loss_name == "softmax":
                logits = log_scale.exp() * cosine
                labels = torch.arange(len(chunk), device=device)
                loss = (
                    F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
                ) / 2
            else:
                answers = 2 * torch.eye(len(chunk), device=device) - 1
                loss = -F.logsigmoid(
                    answers * (log_scale.exp() * cosine + bias)
                ).sum() / len(chunk)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                log_scale.clamp_(max=math.log(100))
    with torch.no_grad():
        u = F.normalize(to_space_image(test_photos.to(device)), dim=-1).cpu()
        v = F.normalize(to_space_text(test_texts.to(device)), dim=-1).cpu()
    return summary(text_to_image(v, u, owner))
```

```python
BATCHES = [16, 64, 256, 1024] if not SMOKE else [16, 64]
SEEDS = [0, 1, 2] if not SMOKE else [0]
results = []
start = time.time()
for batch_size in BATCHES:
    for loss_name in ["softmax", "sigmoid"]:
        for seed in SEEDS:
            scores = train_heads(loss_name, batch_size, seed)
            results.append(
                {"loss": loss_name, "batch": batch_size, "seed": seed, **scores}
            )
results = pd.DataFrame(results)
print(f"{len(results)} runs in {time.time() - start:.0f} s")
means = (
    results.groupby(["batch", "loss"])[["recall@1", "recall@5"]].mean().reset_index()
)
table(means, digits=3)
```

<pre class="tfs-printed" markdown="0"><code>24 runs in 448 s</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">batch</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">loss</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sigmoid</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.134</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.354</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">softmax</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.121</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.326</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sigmoid</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.150</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.381</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">softmax</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.137</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.360</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sigmoid</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.162</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.403</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">softmax</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.148</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.381</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sigmoid</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.165</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.408</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">softmax</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.169</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.414</td></tr></tbody></table></div>

```python
fig, ax = plt.subplots(figsize=(7, 4))
for loss_name, color in [("softmax", COLORS["enc"]), ("sigmoid", COLORS["dec"])]:
    mine = results[results["loss"] == loss_name]
    by_batch = mine.groupby("batch")["recall@5"].mean()
    ax.plot(by_batch.index, by_batch.values, marker="o", color=color, label=loss_name)
    ax.scatter(mine["batch"], mine["recall@5"], color=color, s=12, alpha=0.4)
ax.axhline(clip_t2i["recall@5"], color=COLORS["muted"], linestyle="--", linewidth=1)
ax.annotate(
    "CLIP ViT-B/32 on the same test",
    (BATCHES[0], clip_t2i["recall@5"]),
    xytext=(0, -6),
    textcoords="offset points",
    va="top",
    fontsize=9,
    color=COLORS["muted"],
)
ax.set_xscale("log", base=2)
ax.set_xticks(BATCHES, [str(n) for n in BATCHES])
ax.set_xlabel("pairs per batch")
ax.set_ylabel("recall@5, caption → photo")
ax.set_title("frozen DINOv2 and MiniLM, joined by two linear layers")
ax.legend(frameon=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/12/es/output-11.png" alt="Con lotes pequeños gana la sigmoide, y con 1024 pares el softmax la alcanza. En horizontal, los pares por lote; en vertical, el recall@5 al buscar la foto por su leyenda. La sigmoide sube de 0,354 a 0,408 y el softmax, de 0,326 a 0,414; arriba, la línea discontinua de CLIP ViT-B/32 en la misma prueba, 0,565" loading="lazy">

La sigmoide gana con todos los tamaños de lote hasta 256, por dos o tres puntos de recall@5, mucho más de lo que varían los resultados de una semilla a otra. Con 1024 las dos se igualan, y el softmax queda ligeramente por delante. Es la tesis del artículo de SigLIP en miniatura: la sigmoide es mejor cuando el lote es pequeño, y su ventaja se reduce a medida que el lote crece.

Las dos pérdidas mejoran con los lotes grandes, aunque supongan menos pasos. Con más negativos, cada paso enseña más, como vimos en la sección 4. Y ninguna se acerca a la línea de CLIP.

Dos capas lineales sobre codificadores entrenados por separado no pueden hacer lo que hacen dos torres entrenadas juntas con 400 millones de pares. Solo muestran cuál de las dos pérdidas aprovecha mejor un lote pequeño.

## 11. Dónde se usan hoy CLIP y SigLIP
{: id="11-where-clip-and-siglip-are-today"}

**Dentro de los generadores de imágenes.** En Stable Diffusion 1, la red que quita el ruido se guía por las salidas de la torre de texto de CLIP ViT-L/14, congelada<sup class="cite">[<a href="#ref-1" id="cite-24" data-ref="1" aria-label="Referencia 1: Rombach, R., Blattmann, A., Lorenz, D., Esser, P., &amp; Ommer, B. (2022). High-resolution image synthesis with latent diffusion models. CVPR 2022.">1</a>]</sup>. Las versiones posteriores usan modelos CLIP más grandes y les añaden otros codificadores de texto.

Es decir, quien lee el prompt es un modelo que aprendió el lenguaje en los textos alternativos de la web. A eso se debe probablemente, en parte, que los prompts funcionen mejor cuando son una lista de descripciones visuales.

**Dentro de los modelos de visión y lenguaje.** LLaVA 1.5 ve con CLIP ViT-L/14 a 336 píxeles<sup class="cite">[<a href="#ref-2" id="cite-25" data-ref="2" aria-label="Referencia 2: Liu, H., Li, C., Li, Y., &amp; Lee, Y. J. (2024). Improved baselines with visual instruction tuning. CVPR 2024.">2</a>]</sup>; PaliGemma<sup class="cite">[<a href="#ref-3" id="cite-26" data-ref="3" aria-label="Referencia 3: Beyer, L., Steiner, A., Pinto, A. S., et al. (2024). PaliGemma: a versatile 3B VLM for transfer. arXiv.">3</a>]</sup> y Gemma 3<sup class="cite">[<a href="#ref-4" id="cite-27" data-ref="4" aria-label="Referencia 4: Gemma Team (2025). Gemma 3 technical report. arXiv.">4</a>]</sup> ven con la torre So400m de SigLIP. Estos modelos conservan los vectores de los parches además del vector resumen y se los pasan a un modelo de lenguaje. De eso trata la lección 13.

**SigLIP 2.** En febrero de 2025 Google publicó la segunda generación<sup class="cite">[<a href="#ref-17" id="cite-28" data-ref="17" aria-label="Referencia 17: Tschannen, M., Gritsenko, A., Wang, X., et al. (2025). SigLIP 2: multilingual vision-language encoders with improved semantic understanding, localization, and dense features. arXiv.">17</a>]</sup>. Es multilingüe, suma a la pérdida sigmoide otros objetivos de entrenamiento (escribir leyendas, autodestilación, predicción enmascarada) y tiene una variante que respeta las proporciones de la foto. Sus checkpoints se han convertido en los ojos habituales de los nuevos modelos abiertos.

**Réplicas y datos abiertos.** OpenCLIP volvió a entrenar CLIP con los conjuntos de datos abiertos de LAION<sup class="cite">[<a href="#ref-18" id="cite-29" data-ref="18" aria-label="Referencia 18: Cherti, M., Beaumont, R., Wightman, R., et al. (2023). Reproducible scaling laws for contrastive language-image learning. CVPR 2023.">18</a>, <a href="#ref-19" id="cite-30" data-ref="19" aria-label="Referencia 19: Schuhmann, C., Beaumont, R., Vencu, R., et al. (2022). LAION-5B: an open large-scale dataset for training next generation image-text models. NeurIPS 2022 Datasets and Benchmarks.">19</a>]</sup>, y trabajos posteriores vieron que la manera de escoger los pares de imagen y texto importa tanto como la pérdida o la arquitectura. MetaCLIP reconstruyó la receta de los datos de CLIP a partir de lo que cuenta el artículo<sup class="cite">[<a href="#ref-20" id="cite-31" data-ref="20" aria-label="Referencia 20: Xu, H., Xie, S., Tan, X. E., et al. (2024). Demystifying CLIP data. ICLR 2024.">20</a>]</sup>, y DataComp convirtió la selección de los datos en un benchmark aparte<sup class="cite">[<a href="#ref-21" id="cite-32" data-ref="21" aria-label="Referencia 21: Gadre, S. Y., Ilharco, G., Fang, A., et al. (2023). DataComp: in search of the next generation of multimodal datasets. NeurIPS 2023.">21</a>]</sup>.

El pasaporte de CLIP ViT-B/32:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/12/es/passport-light.png" width="760" alt="El pasaporte de CLIP ViT-B/32. Publicado en enero de 2021 por OpenAI, con los pesos bajo licencia MIT. Tipo: dos codificadores, una torre de imagen y una torre de texto, unos 151 millones de parámetros, entrenados con una pérdida contrastiva. Torre de imagen: un Vision Transformer, 224 por 224 píxeles en 49 parches de 32, doce bloques de ancho 768. Torre de texto: doce bloques de ancho 512 con ocho cabezas, atención causal, hasta 77 tokens, salida del token de fin. Espacio: 512 números, similitud del coseno multiplicada por una escala aprendida. Entrenamiento: 400 millones de pares de imagen y texto recogidos de internet, lotes de 32 768. Sirve para clasificar zero-shot, para buscar y como codificador de imágenes o de texto de otros modelos. No sirve para contar, leer con seguridad textos pequeños ni distinguir escenas cuyas descripciones solo difieren en el orden de las palabras" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/12/es/passport-dark.png" width="760" alt="El pasaporte de CLIP ViT-B/32. Publicado en enero de 2021 por OpenAI, con los pesos bajo licencia MIT. Tipo: dos codificadores, una torre de imagen y una torre de texto, unos 151 millones de parámetros, entrenados con una pérdida contrastiva. Torre de imagen: un Vision Transformer, 224 por 224 píxeles en 49 parches de 32, doce bloques de ancho 768. Torre de texto: doce bloques de ancho 512 con ocho cabezas, atención causal, hasta 77 tokens, salida del token de fin. Espacio: 512 números, similitud del coseno multiplicada por una escala aprendida. Entrenamiento: 400 millones de pares de imagen y texto recogidos de internet, lotes de 32 768. Sirve para clasificar zero-shot, para buscar y como codificador de imágenes o de texto de otros modelos. No sirve para contar, leer con seguridad textos pequeños ni distinguir escenas cuyas descripciones solo difieren en el orden de las palabras" loading="lazy">

## Fuentes
{: id="references"}

1. {:#ref-1} Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022). [High-resolution image synthesis with latent diffusion models](https://arxiv.org/abs/2112.10752). *CVPR 2022*. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Liu, H., Li, C., Li, Y., & Lee, Y. J. (2024). [Improved baselines with visual instruction tuning](https://arxiv.org/abs/2310.03744). *CVPR 2024*. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Beyer, L., Steiner, A., Pinto, A. S., et al. (2024). [PaliGemma: a versatile 3B VLM for transfer](https://arxiv.org/abs/2407.07726). *arXiv*. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Gemma Team (2025). [Gemma 3 technical report](https://arxiv.org/abs/2503.19786). *arXiv*. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Radford, A., Kim, J. W., Hallacy, C., et al. (2021). [Learning transferable visual models from natural language supervision](https://arxiv.org/abs/2103.00020). *ICML 2021*. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Goh, G., Cammarata, N., Voss, C., et al. (2021). [Multimodal neurons in artificial neural networks](https://distill.pub/2021/multimodal-neurons/). *Distill*. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). [Sigmoid loss for language image pre-training](https://arxiv.org/abs/2303.15343). *ICCV 2023*. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Thomee, B., Shamma, D. A., Friedland, G., et al. (2016). [YFCC100M: the new data in multimedia research](https://arxiv.org/abs/1503.01817). *Communications of the ACM*, 59(2). De aquí salen las fotos de Country211. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Lin, T.-Y., Maire, M., Belongie, S., et al. (2014). [Microsoft COCO: common objects in context](https://arxiv.org/abs/1405.0312). *ECCV 2014*. Anotaciones bajo CC BY 4.0; imágenes de Flickr con sus propias licencias. <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Karpathy, A., & Fei-Fei, L. (2015). [Deep visual-semantic alignments for generating image descriptions](https://arxiv.org/abs/1412.2306). *CVPR 2015*. La partición de prueba de COCO, de 5000 fotos, que se usa en la sección 6. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} van den Oord, A., Li, Y., & Vinyals, O. (2018). [Representation learning with contrastive predictive coding](https://arxiv.org/abs/1807.03748). *arXiv*. <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Liang, W., Zhang, Y., Kwon, Y., Yeung, S., & Zou, J. (2022). [Mind the gap: understanding the modality gap in multi-modal contrastive representation learning](https://arxiv.org/abs/2203.02053). *NeurIPS 2022*. <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Zhai, X., Kolesnikov, A., Houlsby, N., & Beyer, L. (2022). [Scaling vision transformers](https://arxiv.org/abs/2106.04560). *CVPR 2022*. La agrupación por atención multicabeza. <a class="ref-back" href="#cite-19" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Chen, X., Wang, X., Changpinyo, S., et al. (2023). [PaLI: a jointly-scaled multilingual language-image model](https://arxiv.org/abs/2209.06794). *ICLR 2023*. El conjunto de datos WebLI. <a class="ref-back" href="#cite-20" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Zhai, X., Wang, X., Mustafa, B., et al. (2022). [LiT: zero-shot transfer with locked-image text tuning](https://arxiv.org/abs/2111.07991). *CVPR 2022*. <a class="ref-back" href="#cite-22" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Oquab, M., Darcet, T., Moutakanni, T., et al. (2024). [DINOv2: learning robust visual features without supervision](https://arxiv.org/abs/2304.07193). *Transactions on Machine Learning Research*. <a class="ref-back" href="#cite-23" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Tschannen, M., Gritsenko, A., Wang, X., et al. (2025). [SigLIP 2: multilingual vision-language encoders with improved semantic understanding, localization, and dense features](https://arxiv.org/abs/2502.14786). *arXiv*. <a class="ref-back" href="#cite-28" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Cherti, M., Beaumont, R., Wightman, R., et al. (2023). [Reproducible scaling laws for contrastive language-image learning](https://arxiv.org/abs/2212.07143). *CVPR 2023*. <a class="ref-back" href="#cite-29" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} Schuhmann, C., Beaumont, R., Vencu, R., et al. (2022). [LAION-5B: an open large-scale dataset for training next generation image-text models](https://arxiv.org/abs/2210.08402). *NeurIPS 2022 Datasets and Benchmarks*. <a class="ref-back" href="#cite-30" aria-label="Volver al texto">&#8617;</a>
20. {:#ref-20} Xu, H., Xie, S., Tan, X. E., et al. (2024). [Demystifying CLIP data](https://arxiv.org/abs/2309.16671). *ICLR 2024*. <a class="ref-back" href="#cite-31" aria-label="Volver al texto">&#8617;</a>
21. {:#ref-21} Gadre, S. Y., Ilharco, G., Fang, A., et al. (2023). [DataComp: in search of the next generation of multimodal datasets](https://arxiv.org/abs/2304.14108). *NeurIPS 2023*. <a class="ref-back" href="#cite-32" aria-label="Volver al texto">&#8617;</a>
22. {:#ref-22} Ilharco, G., Wortsman, M., Wightman, R., et al. (2021). [OpenCLIP](https://github.com/mlfoundations/open_clip). *Zenodo*, doi:10.5281/zenodo.5143773. Los resultados de benchmark que se citan en las secciones 5, 6 y 9.
23. {:#ref-23} LAION (2022). [CLIP_benchmark](https://github.com/LAION-AI/CLIP_benchmark). Las copias de Country211 y COCO en formato WebDataset, en Hugging Face Hub.
{: .tfs-refs}

{% endraw %}
