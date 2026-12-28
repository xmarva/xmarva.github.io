---
layout: post
lang: es
permalink: /es/blog/2026/cognitive-science-01-fmri-encoding/
title: "Cómo predice GPT-2 la actividad del cerebro"
date: 2026-12-23 09:01:00
description: "Alguien escucha relatos en un escáner y GPT-2 los lee. Un modelo de codificación de fMRI en Python, con regresión ridge y techo de ruido, desde cero."
tags: [cognitive-science, fmri, encoding-models, neuroscience, gpt-2, language, ridge-regression, brain-decoding]
categories: [machine-learning, cognitive-science]
thumbnail: /assets/posts/cog/01/es/cover.png
og_image: https://modelsofmind.com/assets/posts/cog/01/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Ciencia cognitiva computacional</strong> · lección 1 de 21 · <a href="/teaching/computational-cognitive-science/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/cognitive-science-01-fmri-encoding-models">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/computational-cognitive-science/blob/main/notebooks/colab/c01_fmri_encoding.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/computational-cognitive-science">código en GitHub</a></p>

En mayo de 2023 un laboratorio de la Universidad de Texas en Austin presentó un decodificador que, a partir de registros de fMRI, reconstruía los relatos que la gente había estado escuchando. Una de esas personas oyó *«todavía no tengo licencia de conducir y me bajé de un salto justo cuando tenía que hacerlo»*.

El decodificador, que solo veía el flujo de la sangre en el cerebro de esa persona, escribió *«todavía no está lista ni ha empezado siquiera a aprender a conducir y tuve que sacarla del auto a empujones»*<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Tang, J., LeBel, A., Jain, S., &amp; Huth, A. G. (2023). Semantic reconstruction of continuous language from non-invasive brain recordings. Nature Neuroscience, 26, 858–866.">1</a>]</sup>. La prensa lo llamó leer la mente.

Captó el sentido general, aunque perdió la mayoría de las palabras. Había aprendido con unas dieciséis horas de registros de esa misma persona, y con cerebros ajenos apenas superaba el azar. Si el oyente, en lugar de seguir el relato, nombraba animales en silencio, no se podía recuperar casi nada.

Aun así, el decodificador logró extraer el significado de relatos que no conocía a partir de una señal que va varios segundos por detrás de las palabras y se mide una sola vez cada dos segundos.

Lo hizo posible un **modelo de codificación** (encoding model), que recorre el camino contrario. A partir de las palabras que oye una persona, predice la actividad de cada **vóxel**, es decir, de cada uno de los pequeños cubos en que el escáner divide su cerebro.

El decodificador proponía palabras con un modelo de lenguaje, le preguntaba al modelo de codificación qué respuesta provocaría en el cerebro cada propuesta y se quedaba con aquellas cuya predicción se parecía más a la respuesta medida.

En esta lección construimos ese modelo de codificación desde cero con los registros públicos del laboratorio: un solo oyente, unas dieciséis horas de relatos, 81 126 vóxeles y las activaciones de GPT-2 para cada palabra que oyó.

Por el camino zanjaremos con nuestros propios números cuatro discusiones del campo: qué capa de un modelo de lenguaje se parece más al cerebro; si el parecido aumenta cuando el modelo es más grande; qué parte de un *brain score*, la puntuación que mide ese parecido, se debe solo al ritmo del habla; y cuánto revela de una persona su cerebro cuando ya se tienen dieciséis horas de registros.

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

Un modelo de codificación predice la respuesta de cada vóxel de la fMRI a partir de lo que oye la persona. Con un modelo ajustado a dieciséis horas de un solo oyente, las capas intermedias de GPT-2 predicen buena parte de la corteza que responde a un relato, mucho más de lo que consiguen el ritmo de palabras o un embedding clásico, y permiten reconocer qué veinte segundos de un relato nuevo oyó la persona.

Un modelo doce veces más grande mejora el resultado en un pequeño porcentaje. Con más horas de registros del mismo cerebro se gana mucho más.

<div class="stats">
<div class="stat"><span class="stat-value">16,5 h</span><span class="stat-label">de fMRI de una sola persona mientras escuchaba 84 relatos</span></div>
<div class="stat"><span class="stat-value">27%</span><span class="stat-label">de la varianza explicable de los vóxeles fiables la explica una sola capa de GPT-2</span></div>
<div class="stat"><span class="stat-value">97%</span><span class="stat-label">de los fragmentos de 20 segundos de un relato nuevo, reconocidos tras una sola escucha; al azar se acertaría el 3,4%</span></div>
</div>
</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/cog/01/es/hero-light.png" width="760" alt="De las palabras de un relato a la respuesta del cerebro. Una persona escucha un relato dentro del escáner, y de cada palabra se sabe en qué momento sonó. GPT-2 convierte cada palabra, junto con las anteriores, en un vector. Los vectores se pasan al reloj del escáner, que toma un volumen cada 2 segundos, y se copian con retardos de 2 a 8 segundos, porque el flujo de la sangre responde a las neuronas con segundos de retraso. Para cada uno de los 81 126 vóxeles, una regresión ridge aparte aprende los pesos que convierten esos rasgos en la respuesta medida, y se evalúa por lo bien que predice la respuesta a un relato que no ha visto" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/01/es/hero-dark.png" width="760" alt="De las palabras de un relato a la respuesta del cerebro. Una persona escucha un relato dentro del escáner, y de cada palabra se sabe en qué momento sonó. GPT-2 convierte cada palabra, junto con las anteriores, en un vector. Los vectores se pasan al reloj del escáner, que toma un volumen cada 2 segundos, y se copian con retardos de 2 a 8 segundos, porque el flujo de la sangre responde a las neuronas con segundos de retraso. Para cada uno de los 81 126 vóxeles, una regresión ridge aparte aprende los pesos que convierten esos rasgos en la respuesta medida, y se evalúa por lo bien que predice la respuesta a un relato que no ha visto" loading="lazy">

**Qué vamos a hacer**

1. Descargar dieciséis horas de fMRI de una persona, registradas mientras escuchaba 84 relatos, y el momento exacto de cada palabra que oyó.
2. Medir, con diez escuchas del mismo relato, qué parte de la señal de cada vóxel se repite, y dibujarla en un mapa plano de la corteza.
3. Pasar las palabras al reloj del escáner con un filtro de Lanczos y cotejar el resultado con el del código del laboratorio.
4. Programar una regresión ridge para 81 126 vóxeles a la vez, con una penalización elegida para cada uno, y dejar que aprenda la forma de la respuesta hemodinámica a partir del ritmo de palabras, sin ningún otro dato.
5. Predecir la actividad del cerebro con cada capa de GPT-2, con un GPT-2 de pesos aleatorios y con un embedding clásico, y ver en qué zonas funciona cada uno.
6. Variar el contexto que ve GPT-2, el tamaño del modelo y las horas de datos de entrenamiento.
7. Averiguar, solo por la actividad del cerebro, qué veinte segundos de un relato nuevo estaba oyendo la persona.

**Qué hace falta**: una GPU. En Kaggle, *Settings → Accelerator → GPU*; en Colab, *Runtime → Change runtime type → T4 GPU*.

El notebook descarga de OpenNeuro unos 20 GB de respuestas de fMRI y las lee relato a relato, así que le bastan unos 8 GB de memoria. GPT-2, en cuatro tamaños, y Qwen2.5 llegan del Hub de Hugging Face.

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
import concurrent.futures
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

for package in ["h5py", "nibabel"]:  # both preinstalled on Kaggle; Colab may lack nibabel
    if importlib.util.find_spec(package) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])

import h5py
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from transformers import AutoModel, AutoTokenizer, GPT2Config, GPT2Model

SMOKE = env.smoke()  # CI runs the lesson on a few stories; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
torch.set_grad_enabled(False)  # nothing in this lesson trains a network
DATA = WORK_DIR / "ds003020"
S3 = "https://s3.amazonaws.com/openneuro.org/ds003020"
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Codificar y decodificar en fMRI
{: id="1-encoding-and-decoding-in-fmri"}

Un modelo de codificación y uno de decodificación responden a preguntas opuestas. Según las definiciones de una revisión del laboratorio de Gallant, los modelos de codificación basados en vóxeles *«predicen la actividad que distintas condiciones sensoriales, cognitivas o de la tarea provocan en cada vóxel»*, y los de decodificación *«usan la actividad de los vóxeles para predecir información sensorial, cognitiva o motora»*<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Naselaris, T., Kay, K. N., Nishimoto, S., &amp; Gallant, J. L. (2011). Encoding and decoding in fMRI. NeuroImage, 56(2), 400–410.">2</a>]</sup>.

La misma revisión explica por qué en este campo se empieza por la codificación. De un buen modelo de codificación se deduce un decodificador óptimo, mientras que el camino inverso es mucho más difícil. El primer resultado famoso fue un decodificador construido justo de esta manera.

Kay y sus colegas ajustaron modelos de codificación de la corteza visual con 1750 fotografías, y después los usaron para averiguar cuál de 120 fotos nuevas estaba mirando una persona.

Con una de las dos personas que pasaron por el escáner acertaron el 92% de las imágenes; al azar se habría acertado el 0,8%<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Kay, K. N., Naselaris, T., Prenger, R. J., &amp; Gallant, J. L. (2008). Identifying natural images from human brain activity. Nature, 452, 352–355.">3</a>]</sup>. Las dos figuran entre los autores del artículo.

El decodificador de Tang hace lo mismo con el lenguaje y necesita una pieza más. Se puede hacer una lista de 120 fotos, pero no de todas las frases posibles, y por eso un modelo de lenguaje propone las palabras candidatas. Lo que vamos a construir es la fila de arriba de este esquema.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/01/es/encode-decode-light.png" width="760" alt="Decodificar es buscar palabras y evaluarlas con un modelo de codificación. La codificación va del estímulo al cerebro: las palabras se convierten en rasgos, y los pesos aprendidos predicen la respuesta de cada vóxel. La decodificación va en sentido contrario. El decodificador semántico de Tang y sus colegas (2023) usa un modelo de codificación dentro de una búsqueda: un modelo de lenguaje propone cómo continuar el texto ya descifrado, el modelo de codificación predice qué respuesta causaría en el cerebro cada continuación, y se conservan las candidatas cuya predicción se acerca más a la respuesta medida" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/01/es/encode-decode-dark.png" width="760" alt="Decodificar es buscar palabras y evaluarlas con un modelo de codificación. La codificación va del estímulo al cerebro: las palabras se convierten en rasgos, y los pesos aprendidos predicen la respuesta de cada vóxel. La decodificación va en sentido contrario. El decodificador semántico de Tang y sus colegas (2023) usa un modelo de codificación dentro de una búsqueda: un modelo de lenguaje propone cómo continuar el texto ya descifrado, el modelo de codificación predice qué respuesta causaría en el cerebro cada continuación, y se conservan las candidatas cuya predicción se acerca más a la respuesta medida" loading="lazy">

## 2. Dieciséis horas de relatos dentro de un escáner
{: id="2-sixteen-hours-of-stories-heard-in-a-scanner"}

Los registros proceden del conjunto público del laboratorio de Huth, que está en OpenNeuro con licencia CC0<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: LeBel, A., Wagner, L., Jain, S., et al. (2023). A natural language fMRI dataset for voxelwise encoding models. Scientific Data, 10, 555. Data: OpenNeuro ds003020, CC0; code: HuthLab/deep-fMRI-dataset, MIT.">4</a>]</sup>. Las personas, tumbadas en un escáner de 3 T, escuchaban relatos autobiográficos de *The Moth Radio Hour* y *Modern Love*, de cinco a quince minutos cada uno, y no tenían más tarea que escuchar.

Ocho de ellas oyeron 27 relatos, unas seis horas cada una. Tres volvieron hasta completar quince sesiones y oyeron 82 relatos, cerca de dieciséis horas, la misma cantidad con la que se entrenó el decodificador de Tang. Desde entonces el conjunto ha crecido hasta diez participantes.

Trabajaremos con una de esas tres personas, UTS01. El escáner registraba el cerebro entero una vez cada 2 segundos, en vóxeles de 2,6 mm de lado. Cada una de esas tomas se llama volumen.

Un relato, que en los datos figura como `wheretheressmoke`, sonó diez veces a lo largo de las sesiones. Será nuestro relato de prueba. Con él no ajustaremos nada, y sus diez escuchas nos dirán qué parte de la señal se repite.

```python
def fetch(url, path, attempts=5):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(attempts):  # S3 drops a connection now and then; try again
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                with open(part, "wb") as f:
                    shutil.copyfileobj(response, f, length=1 << 22)
            part.rename(path)
            return path
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))
    return path


respdict_path = fetch(f"{S3}/derivatives/respdict.json", DATA / "respdict.json")
respdict = json.loads(respdict_path.read_text())  # volumes in every scan
TEST = "wheretheressmoke"  # the story heard ten times
stories = sorted(respdict)
if SMOKE:
    stories = ["adollshouse", "againstthewind", "avatar", "buck", "legacy", TEST]
hours = sum(respdict[s] for s in stories) * 2 / 3600  # one volume every 2 seconds
print("stories:", len(stories))
print(f"scanner time with the stories: {hours:.1f} hours")
```

<pre class="tfs-printed" markdown="0"><code>stories: 84
scanner time with the stories: 16.5 hours</code></pre>

Cada relato viene con una transcripción alineada con el audio, en el formato TextGrid de Praat, un programa de análisis fonético. La transcripción indica el principio y el final de cada palabra y de cada fonema, y gracias a eso podremos poner las palabras y los volúmenes en un mismo reloj.

```python
with concurrent.futures.ThreadPoolExecutor(8) as pool:
    grids = {}
    urls = [f"{S3}/derivatives/TextGrids/{s}.TextGrid" for s in stories]
    paths = [DATA / "TextGrids" / f"{s}.TextGrid" for s in stories]
    for story, path in zip(stories, pool.map(fetch, urls, paths)):
        grids[story] = path.read_text(encoding="utf-8", errors="replace")
formats = {}
for text in grids.values():
    first = text.lstrip().split("\n")[0]
    if "chronological" in first:
        kind = "chronological"
    else:
        kind = "long" if "item [" in text else "short"
    formats[kind] = formats.get(kind, 0) + 1
print("transcripts by format:", formats)
```

<pre class="tfs-printed" markdown="0"><code>transcripts by format: {&#x27;long&#x27;: 81, &#x27;chronological&#x27;: 2, &#x27;short&#x27;: 1}</code></pre>

Casi todas las transcripciones usan el formato de texto largo de Praat, con una línea `xmin = …` para cada número.

Las demás se guardaron en otros dos formatos que Praat sabe escribir, el corto y el «cronológico», y un programa que solo entienda el largo no extrae nada de ellas y tampoco avisa. El nuestro lee los tres formatos. Los silencios, las respiraciones y las marcas del alineador se descartan, igual que en el código del laboratorio.

```python
LONG = re.compile(r'xmin = ([\d.]+)\s*\n\s*xmax = ([\d.]+)\s*\n\s*text = "(.*)"')


def chronological(lines):  # "tier start end" on one line, the label on the next
    names = []
    i = 3
    while lines[i].startswith('"IntervalTier"'):
        names.append(lines[i].split('"')[3])
        i += 1
    tiers = {name: [] for name in names}
    while i + 1 < len(lines) and lines[i]:
        number, start, end = lines[i].split()[:3]
        label = lines[i + 1].strip('"')
        tiers[names[int(number) - 1]].append((float(start), float(end), label))
        i += 2
    return tiers


def short(lines):  # bare values: a tier's name, its span and size, then start, end, label
    tiers, i = {}, 0
    while i < len(lines):
        if lines[i] != '"IntervalTier"':
            i += 1
            continue
        name, n = lines[i + 1].strip('"'), int(lines[i + 4])
        i += 5
        tiers[name] = []
        for _ in range(n):
            label = lines[i + 2].strip('"')
            tiers[name].append((float(lines[i]), float(lines[i + 1]), label))
            i += 3
    return tiers


def read_textgrid(text):
    text = text.replace("\r", "")
    lines = [line.strip() for line in text.split("\n")]
    if lines[0].startswith('"Praat chronological'):
        return chronological(lines)
    if "item [" not in text:
        return short(lines)
    tiers = {}  # the long format: "xmin = ", "xmax = ", "text = " for every interval
    for part in text.split('class = "IntervalTier"')[1:]:
        name = re.search(r'name = "(.*)"', part).group(1)
        tiers[name] = [(float(a), float(b), c) for a, b, c in LONG.findall(part)]
    return tiers


# silences, breaths, laughter and the aligner's own markers are not words
SKIP = {"sentence_start", "sentence_end", "br", "lg", "ls", "ns", "sp", ""}
words, phones = {}, {}
for story, text in grids.items():
    tiers = read_textgrid(text)
    words[story] = []
    for start, end, label in tiers["word"]:
        if label.lower().strip("{}").strip() not in SKIP:
            words[story].append((start, end, label.lower()))
    phones[story] = []
    for start, end, label in tiers["phone"]:
        if label.lower().strip("{}").strip() not in SKIP:
            phones[story].append((start, end, label))
print("words heard:", sum(len(w) for w in words.values()))
first = pd.DataFrame(words[TEST][:10], columns=["start, s", "end, s", "word"])
table(first.round(2))
```

<pre class="tfs-printed" markdown="0"><code>words heard: 158502</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">start, s</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">end, s</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">word</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">i</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">reached</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">over</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">and</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.73</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">secretly</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">undid</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">my</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">seatbelt</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.66</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">and</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.66</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.84</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">when</td></tr></tbody></table></div>

Las respuestas vienen ya preprocesadas. En cada registro se corrigió el movimiento de la cabeza, se alineó la imagen con las demás, se quitó la deriva lenta con un filtro de Savitzky–Golay de dos minutos, se recortaron 10 volúmenes en cada extremo y se pasó cada vóxel a puntuaciones z, es decir, a desviaciones estándar respecto de su media<sup class="cite">[<a href="#ref-4" id="cite-5" data-ref="4" aria-label="Referencia 4: LeBel, A., Wagner, L., Jain, S., et al. (2023). A natural language fMRI dataset for voxelwise encoding models. Scientific Data, 10, 555. Data: OpenNeuro ds003020, CC0; code: HuthLab/deep-fMRI-dataset, MIT.">4</a>]</sup>. Cada relato ocupa un archivo HDF5 con una matriz de volúmenes por vóxeles; el del relato de prueba guarda además las diez escuchas por separado.

Veinte gigabytes son demasiados para el disco de un notebook gratuito, así que el cargador lee cada archivo, lo conserva en memoria en números de 16 bits y lo borra. En puntuaciones z, la precisión que se pierde es de unas milésimas de desviación estándar.

```python
SUBJECT = "UTS01"


def load_response(story):
    url = f"{S3}/derivatives/preprocessed_data/{SUBJECT}/{story}.hf5"
    path = fetch(url, DATA / SUBJECT / f"{story}.hf5")
    size = path.stat().st_size
    with h5py.File(path, "r") as f:
        data = f["data"][:]
        repeats = f["individual_repeats"][:] if story == TEST else None
    path.unlink()  # keep the disk free: 20 GB would not fit twice
    missing = np.isnan(data).any(0)
    data = np.nan_to_num(data).astype(np.float16)  # z-scored: 0 is the voxel's mean
    if repeats is not None:
        repeats = np.nan_to_num(repeats).astype(np.float16)
    return data, repeats, size, missing


start = time.time()
responses, downloaded, missing = {}, 0, 0
with concurrent.futures.ThreadPoolExecutor(6) as pool:
    loaded = pool.map(load_response, stories)
    for story, (data, repeats, size, gaps) in zip(stories, loaded):
        responses[story] = data
        downloaded += size
        missing = missing | gaps
        if repeats is not None:
            test_repeats = repeats
minutes = (time.time() - start) / 60
print(f"downloaded {downloaded / 1e9:.1f} GB in {minutes:.1f} minutes")
n_voxels = responses[TEST].shape[1]
print("voxels:", n_voxels)
print("volumes of the test story:", responses[TEST].shape[0])
print("its ten listenings:", test_repeats.shape)
print("voxels with missing values in some story, set to zero:", int(np.sum(missing)))
```

<pre class="tfs-printed" markdown="0"><code>downloaded 20.1 GB in 1.4 minutes
voxels: 81126
volumes of the test story: 291
its ten listenings: (10, 291, 81126)
voxels with missing values in some story, set to zero: 10</code></pre>

## 3. La señal BOLD, o qué mide la fMRI
{: id="3-what-fmri-measures-the-bold-signal-and-the-haemodynamic-response"}

La fMRI mide sangre. Cuando las neuronas de un trozo de corteza trabajan más, el flujo de sangre hacia ese trozo crece más que su consumo de oxígeno, y allí la sangre queda más oxigenada.

La hemoglobina que lleva oxígeno y la que ya lo ha cedido deforman de manera distinta el campo magnético del escáner, y por eso la señal sube en ese lugar, como mucho en un pequeño porcentaje. Esa es la señal **BOLD**, *blood-oxygen-level dependent*, «dependiente del nivel de oxígeno en la sangre».

Se demostró por primera vez en 1990, con ratas anestesiadas y a 7 T<sup class="cite">[<a href="#ref-5" id="cite-6" data-ref="5" aria-label="Referencia 5: Ogawa, S., Lee, T. M., Kay, A. R., &amp; Tank, D. W. (1990). Brain magnetic resonance imaging with contrast dependent on blood oxygenation. PNAS, 87(24), 9868–9872.">5</a>]</sup>, y en 1992 tres grupos publicaron con ella los primeros mapas del cerebro humano en actividad<sup class="cite">[<a href="#ref-6" id="cite-7" data-ref="6" aria-label="Referencia 6: Kwong, K. K., Belliveau, J. W., Chesler, D. A., et al. (1992). Dynamic magnetic resonance imaging of human brain activity during primary sensory stimulation. PNAS, 89(12), 5675–5679.">6</a>, <a href="#ref-7" id="cite-8" data-ref="7" aria-label="Referencia 7: Ogawa, S., Tank, D. W., Menon, R., et al. (1992). Intrinsic signal changes accompanying sensory stimulation: functional brain mapping with magnetic resonance imaging. PNAS, 89(13), 5951–5955.">7</a>, <a href="#ref-8" id="cite-9" data-ref="8" aria-label="Referencia 8: Bandettini, P. A., Wong, E. C., Hinks, R. S., Tikofsky, R. S., &amp; Hyde, J. S. (1992). Time course EPI of human brain function during task activation. Magnetic Resonance in Medicine, 25(2), 390–397.">8</a>]</sup>.

La señal es lenta. Después de una breve ráfaga de actividad tarda entre 4 y 6 segundos en llegar al máximo, y luego queda un rato por debajo de la línea de base<sup class="cite">[<a href="#ref-9" id="cite-10" data-ref="9" aria-label="Referencia 9: Polimeni, J. R., &amp; Lewis, L. D. (2021). Imaging faster neural dynamics with fast fMRI: a need for updated models of the hemodynamic response. Progress in Neurobiology, 207, 102174.">9</a>, <a href="#ref-10" id="cite-11" data-ref="10" aria-label="Referencia 10: Buxton, R. B. (2013). The physics of functional magnetic resonance imaging (fMRI). Reports on Progress in Physics, 76, 096601.">10</a>]</sup>.

La forma de esa respuesta se llama **función de respuesta hemodinámica**. En un relato se oyen dos o tres palabras por segundo, así que en cada momento la señal de un vóxel suma las respuestas a la última docena de palabras, o a más.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/01/es/bold-light.png" width="760" alt="La señal BOLD responde con segundos de retraso. A la izquierda, una breve ráfaga de actividad de las neuronas en el segundo cero y la respuesta que la sigue: a ese lugar llega sangre oxigenada, la respuesta hemodinámica canónica alcanza el máximo a los 5 segundos, cae a su punto más bajo hacia los 16 y vuelve a la línea de base. Los puntos marcan las tomas del escáner, una cada 2 segundos. A la derecha, los primeros 12 segundos de un relato: cada una de las 31 palabras provoca una respuesta así, y la señal es la suma de todas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/01/es/bold-dark.png" width="760" alt="La señal BOLD responde con segundos de retraso. A la izquierda, una breve ráfaga de actividad de las neuronas en el segundo cero y la respuesta que la sigue: a ese lugar llega sangre oxigenada, la respuesta hemodinámica canónica alcanza el máximo a los 5 segundos, cae a su punto más bajo hacia los 16 y vuelve a la línea de base. Los puntos marcan las tomas del escáner, una cada 2 segundos. A la derecha, los primeros 12 segundos de un relato: cada una de las 31 palabras provoca una respuesta así, y la señal es la suma de todas" loading="lazy">

Los vóxeles, además, son gruesos. Logothetis calculó que *«un vóxel típico de fMRI sin filtrar, de 55 μl, contiene 5,5 millones de neuronas, 2,2–5,5 × 10¹⁰ sinapsis, 22 km de dendritas y 220 km de axones»*<sup class="cite">[<a href="#ref-11" id="cite-12" data-ref="11" aria-label="Referencia 11: Logothetis, N. K. (2008). What we can do and what we cannot do with fMRI. Nature, 453, 869–878.">11</a>]</sup>.

Los nuestros tienen la tercera parte de ese volumen. Todo lo que encuentre un modelo de codificación lo encontrará en el riego sanguíneo de una multitud de neuronas.

Modelar la fMRI durante un relato presenta, pues, dos dificultades más. El cerebro responde con segundos de retraso, y cada respuesta se extiende por los diez segundos siguientes.

Pero antes hay una pregunta más sencilla. De todo lo que registra el escáner, ¿cuánto se debe al relato?

```python
def correlation(a, b):  # Pearson's r of every column of a with the same column of b
    a = a - a.mean(0, keepdim=True)
    b = b - b.mean(0, keepdim=True)
    return (a * b).sum(0) / (a.norm(dim=0) * b.norm(dim=0) + 1e-8)


repeats = torch.from_numpy(test_repeats).to(device).float()  # (listenings, volumes, voxels)
rng = np.random.default_rng(SEED)
split_half = torch.zeros(n_voxels, device=device)
for _ in range(50):
    order = rng.permutation(len(repeats))
    half_a = repeats[order[:5]].mean(0)
    half_b = repeats[order[5:]].mean(0)
    split_half += correlation(half_a, half_b) / 50
split_half = split_half.cpu().numpy()
best = int(np.argmax(split_half))
print("most repeatable voxel:", best, f"split-half r = {split_half[best]:.2f}")
print(f"median voxel: r = {np.median(split_half):.3f}")
```

<pre class="tfs-printed" markdown="0"><code>most repeatable voxel: 37233 split-half r = 0.85
median voxel: r = 0.061</code></pre>

```python
seconds = 11 + 2 * np.arange(test_repeats.shape[1])  # the volume's time in the story
fig, ax = plt.subplots(figsize=(11, 3.2))
for k in range(len(test_repeats)):
    ax.plot(seconds, test_repeats[k, :, best], color=COLORS["dec"], lw=0.7, alpha=0.25)
mean_of_ten = test_repeats[:, :, best].astype(np.float32).mean(0)
ax.plot(seconds, mean_of_ten, color=COLORS["dec"], lw=2, label="mean of ten")
ax.set_xlabel("seconds into the story")
ax.set_ylabel("response, z-score")
ax.set_xlim(seconds[0], seconds[-1])
ax.legend(loc="upper right")
ax.set_title("One voxel, ten listenings of the same story")
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/es/output-01.png" alt="Un vóxel, diez escuchas del mismo relato. Diez líneas pálidas, una por escucha, suben y bajan casi a la vez durante los diez minutos del relato; la línea oscura es su media" loading="lazy">

Las líneas pálidas son las diez escuchas; la oscura, su media. El vóxel responde al relato de la misma manera todas las veces, y cada vez se le superpone una fluctuación distinta.

Lo que se repite es la respuesta del cerebro al relato. La fluctuación, para cualquier modelo del relato, es ruido.

## 4. Qué parte de la señal es ruido
{: id="4-how-much-of-the-signal-is-noise"}

Ningún modelo del relato puede predecir esa fluctuación, y por eso la correlación que puede alcanzar en el relato de prueba tiene un límite. Ese límite es el **techo de ruido** (noise ceiling), y cambia de un vóxel a otro. Sin él, una r de 0,3 no dice nada, porque es excelente en un vóxel con un techo de 0,35 y pobre en uno con un techo de 0,9.

Lo estimamos de la manera habitual. Repartimos las diez escuchas en dos mitades de cinco, calculamos la correlación entre las medias de las dos mitades y promediamos el resultado de 50 repartos al azar.

Así se obtiene la fiabilidad de una media de cinco escuchas, pero en la prueba usaremos la media de las diez, que es más fiable. La corrección se hace con la fórmula de Spearman–Brown, que procede de dos artículos de 1910 sobre cómo medir las capacidades mentales<sup class="cite">[<a href="#ref-12" id="cite-13" data-ref="12" aria-label="Referencia 12: Spearman, C. (1910). Correlation calculated from faulty data. British Journal of Psychology, 3(3), 271–295.">12</a>, <a href="#ref-13" id="cite-14" data-ref="13" aria-label="Referencia 13: Brown, W. (1910). Some experimental results in the correlation of mental abilities. British Journal of Psychology, 3(3), 296–322.">13</a>]</sup>:

$$\rho_{k} = \frac{k\,r}{1 + (k - 1)\,r}$$

Aquí $$r$$ es la fiabilidad de una parte, o sea, la correlación entre las dos mitades; $$k$$ es el número de esas partes que reúne la media final, en nuestro caso dos mitades, y $$\rho_k$$ es la fiabilidad de la media completa. Con $$k = 2$$ la fórmula se queda en $$2r / (1 + r)$$.

El techo es la raíz cuadrada de esa fiabilidad. En el mejor de los casos, un modelo predice exactamente la parte de la respuesta que se repite, y la correlación de esa parte con la media medida es $$\sqrt{\rho_k}$$<sup class="cite">[<a href="#ref-14" id="cite-15" data-ref="14" aria-label="Referencia 14: Schoppe, O., Harper, N. S., Willmore, B. D. B., King, A. J., &amp; Schnupp, J. W. H. (2016). Measuring the performance of neural models. Frontiers in Computational Neuroscience, 10.">14</a>, <a href="#ref-15" id="cite-16" data-ref="15" aria-label="Referencia 15: van Bree, S., Styrnal, M., &amp; Hebart, M. N. (2026). How much variance does your model explain? A clarifying note on the use of split-half reliability for computing noise ceilings. PLOS Computational Biology, 22(12), e1014999.">15</a>]</sup>.

En vez de fiarnos de la fórmula, probémosla con un vóxel inventado, del que conocemos la señal verdadera.

```python
toy = np.random.default_rng(0)
signal = toy.standard_normal(300)
listenings = signal + 2.0 * toy.standard_normal((10, 300))  # noise twice as strong
half_r = np.corrcoef(listenings[:5].mean(0), listenings[5:].mean(0))[0, 1]
predicted = 2 * half_r / (1 + half_r)  # Spearman-Brown, from 5 listenings to 10
truth = np.corrcoef(signal, listenings.mean(0))[0, 1] ** 2
print(f"split-half r: {half_r:.3f}")
print(f"reliability of the mean of ten, predicted: {predicted:.3f}")
print(f"the same, measured against the true signal: {truth:.3f}")
```

<pre class="tfs-printed" markdown="0"><code>split-half r: 0.569
reliability of the mean of ten, predicted: 0.725
the same, measured against the true signal: 0.735</code></pre>

La fiabilidad que se deduce de las dos mitades y la que se mide contra la señal verdadera coinciden, salvo por el ruido que cabe esperar con 300 muestras. Ahora hacemos lo mismo con 81 126 vóxeles de verdad.

```python
reliability = 2 * split_half / (1 + split_half)
ceiling = np.sqrt(np.clip(reliability, 0, None))  # the best r any model can reach
test_mean = test_repeats.astype(np.float32).mean(0)
print(f"ceiling of the median voxel: {np.median(ceiling):.2f}")
for threshold in [0.3, 0.5, 0.7]:
    print(f"voxels with a ceiling above {threshold}: {(ceiling > threshold).mean():.1%}")
```

<pre class="tfs-printed" markdown="0"><code>ceiling of the median voxel: 0.34
voxels with a ceiling above 0.3: 58.5%
voxels with a ceiling above 0.5: 17.7%
voxels with a ceiling above 0.7: 3.0%</code></pre>

El techo del vóxel mediano es modesto, y solo una minoría de los vóxeles pasa de 0,5. A esa minoría la llamaremos **vóxeles fiables**, y la media sobre ellos será nuestra cifra principal de aquí en adelante. El conjunto se elige solo con las diez escuchas, antes de que exista ningún modelo, así que ningún modelo puede quedarse con los vóxeles que casualmente predice bien.

### Los vóxeles en un mapa de la corteza
{: id="putting-voxels-on-a-map-of-the-cortex"}

Una lista de números de vóxel no le dice nada a nadie. Un mapa de la corteza, sí.

La corteza es una lámina plegada, y el laboratorio reconstruyó la de esta persona a partir de una imagen anatómica. Hay una malla que sigue la frontera con la sustancia blanca, otra que sigue la superficie exterior, la pial, y una versión de la misma malla cortada y extendida sobre un plano. Cada vértice existe en las tres.

Desde cada vértice recorremos la recta que va de su punto en la sustancia blanca a su punto en la superficie pial, miramos en qué vóxel caen 16 puntos a distancias iguales y promediamos lo que encontramos.

Así el valor de cada vóxel queda sobre la lámina, y al dibujar la malla plana cabe en una página toda la corteza de los dos hemisferios. pycortex, la biblioteca del laboratorio, lo hace con más cuidado; lo esencial ocupa unas pocas líneas.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/01/es/surface-light.png" width="760" alt="De los vóxeles a un mapa plano de la corteza. La corteza es una lámina plegada de unos milímetros de espesor, entre la superficie de la sustancia blanca y la superficie pial. En cada punto de la malla, la lección toma muestras a distancias iguales a lo largo de la recta que une las dos superficies, mira en qué vóxel cae cada una y promedia sus valores. La misma malla, cortada y extendida, da el mapa de toda la corteza de un hemisferio" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/01/es/surface-dark.png" width="760" alt="De los vóxeles a un mapa plano de la corteza. La corteza es una lámina plegada de unos milímetros de espesor, entre la superficie de la sustancia blanca y la superficie pial. En cada punto de la malla, la lección toma muestras a distancias iguales a lo largo de la recta que une las dos superficies, mira en qué vóxel cae cada una y promedia sus valores. La misma malla, cortada y extendida, da el mapa de toda la corteza de un hemisferio" loading="lazy">

```python
DB = f"{S3}/derivatives/pycortex-db/{SUBJECT}"
XFM = f"transforms/{SUBJECT}_auto"
files = [f"{XFM}/mask_thick.nii.gz", f"{XFM}/matrices.xfm", "surface-info/curvature.npz",
         "overlays.svg"]
for hemi in ["lh", "rh"]:
    files += [f"surfaces/{kind}_{hemi}.gii" for kind in ["wm", "pia", "flat"]]
for name in files:
    fetch(f"{DB}/{name}", DATA / "pycortex" / name)
CORTEX = DATA / "pycortex"
mask = nib.load(CORTEX / XFM / "mask_thick.nii.gz").get_fdata().T > 0  # (z, y, x)
voxel_number = np.full(mask.shape, -1)
voxel_number[mask] = np.arange(mask.sum())
assert mask.sum() == n_voxels  # the responses are the voxels of this mask, in this order
coord = np.array(json.loads((CORTEX / XFM / "matrices.xfm").read_text())["coord"])
print("surface millimetres to voxel indices:")
print(coord.round(3))
```

<pre class="tfs-printed" markdown="0"><code>surface millimetres to voxel indices:
[[-3.8000e-01  3.7000e-02  3.0000e-03  4.3721e+01]
 [-3.7000e-02 -3.8000e-01 -1.8000e-02  3.5814e+01]
 [ 1.0000e-03 -1.8000e-02  3.8400e-01  2.2627e+01]
 [ 0.0000e+00  0.0000e+00  0.0000e+00  1.0000e+00]]</code></pre>

```python
def read_surface(kind, hemi):
    gifti = nib.load(CORTEX / "surfaces" / f"{kind}_{hemi}.gii")
    return gifti.darrays[0].data.astype(float), gifti.darrays[1].data


def line_samples(hemi, n_points=16):
    wm, _ = read_surface("wm", hemi)
    pia, _ = read_surface("pia", hemi)
    depth = np.linspace(0, 1, n_points)[:, None, None]
    points = wm[None] * (1 - depth) + pia[None] * depth  # (depth, vertex, xyz)
    ijk = np.rint(points @ coord[:3, :3].T + coord[:3, 3]).astype(int)
    x, y, z = ijk[..., 0], ijk[..., 1], ijk[..., 2]
    inside = (x >= 0) & (y >= 0) & (z >= 0)
    inside &= (x < mask.shape[2]) & (y < mask.shape[1]) & (z < mask.shape[0])
    x, y, z = np.where(inside, x, 0), np.where(inside, y, 0), np.where(inside, z, 0)
    return np.where(inside, voxel_number[z, y, x], -1)  # -1: outside the mask


curvature = np.load(CORTEX / "surface-info" / "curvature.npz")
hemis = {}
for hemi, side in [("lh", "left"), ("rh", "right")]:
    flat, faces = read_surface("flat", hemi)
    hemis[hemi] = dict(samples=line_samples(hemi), x=flat[:, 0], y=flat[:, 1], faces=faces,
                       folds=curvature[side])
hemis["lh"]["x"] -= hemis["lh"]["x"].max()  # the left hemisphere ends at x = 0
hemis["rh"]["x"] -= hemis["rh"]["x"].min()  # and the right one starts there, as in pycortex
for hemi in hemis:
    seen = (hemis[hemi]["samples"] >= 0).any(0).mean()
    print(f"{hemi}: {len(hemis[hemi]['x']):,} vertices, {seen:.1%} of them see a voxel")
```

<pre class="tfs-printed" markdown="0"><code>lh: 134,483 vertices, 100.0% of them see a voxel
rh: 134,326 vertices, 100.0% of them see a voxel</code></pre>

El mapa plano trae ya sus puntos de referencia, las regiones que los autores de los datos delinearon en la corteza de esta persona y guardaron en un dibujo de Inkscape, encima del mapa.

El dibujo ocupa exactamente lo mismo que la corteza plana, y para pasar los trazos a coordenadas del mapa basta con cambiar la escala e invertir el eje vertical. Los trazos usan cuatro comandos de SVG, y nuestro código entiende justo esos cuatro.

```python
TOKEN = re.compile(r"[MmLlCcZz]|-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def bezier(points, t):
    while len(points) > 1:  # de Casteljau: mix neighbours until one point is left
        points = [(1 - t) * points[k] + t * points[k + 1] for k in range(len(points) - 1)]
    return points[0]


def step(kind, relative, x, y, values):
    if relative:  # every number of a lowercase command is an offset from the current point
        values = [v + (x if k % 2 == 0 else y) for k, v in enumerate(values)]
    if kind == "C":  # a cubic curve: two control points and an end, drawn as 8 points
        controls = [np.array([x, y])] + [np.array(values[k:k + 2]) for k in (0, 2, 4)]
        points = [tuple(bezier(controls, t)) for t in np.linspace(0, 1, 9)[1:]]
    else:
        points = [(values[0], values[1])]
    return points[-1][0], points[-1][1], points
```

```python
def svg_path(d):
    tokens = TOKEN.findall(d)
    shapes, line = [], []
    x, y, start, command, i = 0.0, 0.0, (0.0, 0.0), "M", 0
    while i < len(tokens):
        if tokens[i].isalpha():
            command = tokens[i]
            i += 1
            if command in "Zz":
                shapes.append(line + [start])
                line = []
                x, y = start
                continue
        kind = command.upper()
        n = 6 if kind == "C" else 2
        values = [float(t) for t in tokens[i:i + n]]
        i += n
        x, y, points = step(kind, command.islower(), x, y, values)
        if kind == "M":
            if line:
                shapes.append(line)
            line, start = [], (x, y)
            command = "l" if command == "m" else "L"  # pairs after a move are lines
        line += points
    if line:
        shapes.append(line)
    return shapes
```

```python
overlay = (CORTEX / "overlays.svg").read_text(encoding="utf-8")
page_w = float(re.search(r'\swidth="([\d.]+)"', overlay).group(1))
page_h = float(re.search(r'\sheight="([\d.]+)"', overlay).group(1))


def read_layer(layer):
    part = overlay.split(f'inkscape:label="{layer}"', 1)[1]
    part = part.split('inkscape:label="labels"')[0]
    found = {}
    for name, body in re.findall(r'inkscape:label="([^"]+)"[^>]*>(.*?)</g>', part, re.S):
        for d in re.findall(r'\sd="([^"]+)"', body):
            found[name] = found.get(name, []) + svg_path(d)
    return found


all_x = np.concatenate([hemis["lh"]["x"], hemis["rh"]["x"]])
all_y = np.concatenate([hemis["lh"]["y"], hemis["rh"]["y"]])


def page_to_flat(points):  # the page spans the flat cortex exactly, with y pointing down
    points = np.array(points)
    x = all_x.min() + points[:, 0] / page_w * (all_x.max() - all_x.min())
    y = all_y.max() - points[:, 1] / page_h * (all_y.max() - all_y.min())
    return x, y


regions = read_layer("rois")
regions.pop("shapes", None)
print("regions outlined by the dataset's authors:", ", ".join(sorted(regions)))
```

<pre class="tfs-printed" markdown="0"><code>regions outlined by the dataset&#x27;s authors: AC, Broca, EBA, FEF, FFA, FO, IFSFP, IPS, M1F, M1H, OFA, PMvh, PPA, RSC, S1F, S1H, S1M, S2F, S2H, S2M, SMFA, TOS, hMT, sPMv</code></pre>

Dibujaremos unas cuantas regiones para orientarnos. AC es la corteza auditiva; Broca, el área de Broca, y sPMv, una región del habla en la corteza premotora ventral.

FEF, los campos oculares frontales, e IPS, el surco intraparietal, se ocupan de la atención y de los movimientos de los ojos. PPA, FFA y RSC son zonas visuales que responden a lugares, caras y escenas.

```python
GAP = 14  # millimetres of page between the hemispheres
SHOWN = ["AC", "Broca", "sPMv", "IPS", "FEF", "PPA", "FFA", "RSC"]


def hex_rgb(code):
    return np.array([int(code[k:k + 2], 16) / 255 for k in (1, 3, 5)])


def course_colormap(color):  # from the page's background to one of the course's colours
    return LinearSegmentedColormap.from_list("course", [COLORS["card"], color])


def mean_of_valid(x, axis):  # NaN where nothing is valid, without numpy's warning
    valid = np.isfinite(x)
    total = np.where(valid, x, 0).sum(axis)
    count = valid.sum(axis)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def vertex_values(hemi, values):  # each vertex: the mean of the voxels its line passes
    samples = hemis[hemi]["samples"]
    picked = np.where(samples >= 0, values[np.maximum(samples, 0)], np.nan)
    return mean_of_valid(picked, 0)


def paint(ax, values, vmin, vmax, color):
    gyrus, sulcus = hex_rgb(COLORS["card_alt"]), hex_rgb(COLORS["grid"])
    ink = hex_rgb(color)
    for hemi, shift in [("lh", -GAP / 2), ("rh", GAP / 2)]:
        h = hemis[hemi]
        face = mean_of_valid(vertex_values(hemi, values)[h["faces"]], 1)
        strength = np.nan_to_num(np.clip((face - vmin) / (vmax - vmin), 0, 1))[:, None]
        folded = (h["folds"][h["faces"]].mean(1) > 0)[:, None]  # sulci a shade darker
        rgb = np.where(folded, sulcus, gyrus) * (1 - strength) + ink * strength
        corners = np.stack([h["x"][h["faces"]] + shift, h["y"][h["faces"]]], -1)
        ax.add_collection(PolyCollection(corners, facecolors=rgb, edgecolors=rgb, lw=0.2))
```

```python
def outline(ax, names):
    for name in names:
        for points in regions.get(name, []):
            x, y = page_to_flat(points)
            x = x + np.where(x < 0, -GAP / 2, GAP / 2)
            ax.plot(x, y, color=COLORS["ink"], lw=0.6, alpha=0.6)
            ax.text(x.mean(), y.mean(), name, fontsize=7.5, ha="center", va="center",
                    color=COLORS["ink"])


def colour_bar(ax, vmin, vmax, color, label):
    bar = ax.inset_axes([0.41, -0.05, 0.18, 0.035])
    ramp = np.linspace(0, 1, 64)[None, :, None]
    bar.imshow(hex_rgb(COLORS["card_alt"]) * (1 - ramp) + hex_rgb(color) * ramp,
               aspect="auto", extent=(vmin, vmax, 0, 1))
    bar.set_yticks([])
    bar.set_xticks([vmin, vmax])
    bar.tick_params(labelsize=8)
    bar.grid(False)
    for spine in bar.spines.values():
        spine.set_visible(False)
    bar.set_title(label, fontsize=8.5, color=COLORS["muted"], loc="center", pad=3)
```

```python
def cortex_map(values, title, vmin, vmax, color, label, ax=None, names=SHOWN):
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4.2))
    paint(ax, values, vmin, vmax, color)
    outline(ax, names)
    x = np.concatenate([hemis["lh"]["x"] - GAP / 2, hemis["rh"]["x"] + GAP / 2])
    left, right = np.quantile(x, [0.0001, 0.9999])  # a few stray triangles lie far out
    ax.set_xlim(left - 4, right + 4)
    ax.set_ylim(all_y.min() - 4, all_y.max() + 4)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(title)
    ax.text(left, all_y.min(), "left hemisphere", fontsize=9, color=COLORS["muted"])
    ax.text(right, all_y.min(), "right hemisphere", fontsize=9, color=COLORS["muted"],
            ha="right")
    colour_bar(ax, vmin, vmax, color, label)
    return ax


cortex_map(ceiling, "How well a perfect model of the story could predict each voxel", 0.2,
           0.8, COLORS["dec"], "noise ceiling, r")
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/es/output-02.png" alt="Hasta dónde podría predecir cada vóxel un modelo perfecto del relato. En los mapas planos de los hemisferios izquierdo y derecho, cuanto más rojo el color, más alto el techo de ruido; la corteza auditiva (AC) es de lo más intenso, y las manchas rojas se extienden mucho más allá" loading="lazy">

Este mapa muestra con cuánta fuerza responde la corteza a un relato, antes de que intervenga ningún modelo. El color más vivo está en la corteza auditiva, como era de esperar, porque es la que sigue el sonido mismo.

Pero las manchas fiables se extienden mucho más allá. Recorren el lóbulo temporal, entran en la corteza parietal, que queda detrás, y alcanzan el lóbulo frontal, y todo ello en los dos hemisferios. Escuchar un relato mantiene ocupada una gran parte de la corteza.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

La correlación entre un modelo y un vóxel solo significa algo si se compara con el techo de ese vóxel. La mayoría de los artículos publican el techo; compruebe que se haya calculado con los mismos datos con los que se puso a prueba el modelo.
</div>

## 5. Las palabras y el escáner van con relojes distintos
{: id="5-words-and-brain-volumes-run-on-different-clocks"}

Las palabras siguen su propio reloj, a razón de dos o tres por segundo y a intervalos irregulares. El escáner sigue otro, con un volumen cada 2 segundos. La regresión necesita, para cada volumen, una fila de rasgos, es decir, de números que describan lo que se estaba oyendo. Por eso lo primero es pasar los rasgos de las palabras al reloj del escáner.

Lo más obvio es sumar las palabras que caen en cada intervalo de 2 segundos. Funciona, pero se pierde *en qué momento* del intervalo llegó cada palabra, y una que cae cerca del borde salta de un volumen al siguiente.

El laboratorio de Huth usa una versión suave. Cada volumen recibe una suma ponderada de las palabras que rodean su centro, y los pesos los da un **filtro de Lanczos**, que es el filtro paso bajo ideal (la función sinc) recortado a tres lóbulos.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/01/es/resample-light.png" width="760" alt="Un filtro de Lanczos pasa las palabras al reloj del escáner. Las palabras llegan a intervalos irregulares, varias por segundo; el escáner toma un volumen cada 2 segundos. Para cada volumen, un filtro de Lanczos, una función sinc con tres lóbulos y con la frecuencia de corte del escáner, pondera las palabras que lo rodean: las próximas al centro cuentan más, las que están a unos segundos cuentan poco, algunas con peso negativo, y las que están a más de 6 segundos no cuentan. Los rasgos del volumen son la suma ponderada de los vectores de sus palabras" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/01/es/resample-dark.png" width="760" alt="Un filtro de Lanczos pasa las palabras al reloj del escáner. Las palabras llegan a intervalos irregulares, varias por segundo; el escáner toma un volumen cada 2 segundos. Para cada volumen, un filtro de Lanczos, una función sinc con tres lóbulos y con la frecuencia de corte del escáner, pondera las palabras que lo rodean: las próximas al centro cuentan más, las que están a unos segundos cuentan poco, algunas con peso negativo, y las que están a más de 6 segundos no cuentan. Los rasgos del volumen son la suma ponderada de los vectores de sus palabras" loading="lazy">

$$L(t) = \frac{a \sin(\pi f t)\,\sin(\pi f t / a)}{\pi^2 f^2 t^2}, \qquad L(0) = 1, \qquad L(t) = 0 \text{ si } \lvert f t\rvert > a$$

$$t$$ es el tiempo, en segundos, que separa la palabra del centro del volumen; $$f$$ es la frecuencia de corte, un ciclo por volumen, $$1/2$$ Hz, y por eso los ceros del filtro caen en los centros de los volúmenes vecinos; $$a = 3$$ es el número de lóbulos que se conservan, de modo que una palabra a más de 6 segundos no recibe peso.

Los pesos no se normalizan, y eso importa, porque así la suma es mayor en un volumen en el que el narrador habla deprisa que en otro en el que hace una pausa.

```python
TR = 2.0  # seconds between volumes


def lanczos(t, window=3, cutoff=1 / TR):
    t = np.asarray(t, dtype=np.float64) * cutoff
    with np.errstate(divide="ignore", invalid="ignore"):
        w = window * np.sin(np.pi * t) * np.sin(np.pi * t / window) / (np.pi ** 2 * t ** 2)
    w[t == 0] = 1.0
    w[np.abs(t) > window] = 0.0
    return w


offsets = np.array([0, 0.5, 1, 2, 3, 4, 5, 6, 7])
print("seconds from the volume:", offsets)
print("weight of a word there: ", lanczos(offsets).round(3))
```

<pre class="tfs-printed" markdown="0"><code>seconds from the volume: [0.  0.5 1.  2.  3.  4.  5.  6.  7. ]
weight of a word there:  [ 1.     0.89   0.608  0.    -0.135 -0.     0.024  0.     0.   ]</code></pre>

Una palabra en el centro del volumen cuenta entera, y una que está a 2 o a 4 segundos no cuenta nada. Entre esos puntos el peso va bajando y, más allá de los 2 segundos, es pequeño y a veces negativo. Con estos pesos construimos una matriz por relato, con una fila por volumen y una columna por palabra.

```python
def volume_times(story):  # the centre of every volume, in seconds from the story's start
    return np.arange(respdict[story]) * TR - 10 + TR / 2  # the story starts 10 s in


def middles(events):
    return np.array([(start + end) / 2 for start, end, _ in events])


TRIM = slice(10, -10)  # the lab cut 10 volumes at each end of every scan; we cut them too
resampler, phone_resampler = {}, {}
for story in stories:
    times = volume_times(story)
    resampler[story] = lanczos(times[:, None] - middles(words[story])[None, :])
    resampler[story] = resampler[story].astype(np.float32)  # half the memory of float64
    phone_resampler[story] = lanczos(times[:, None] - middles(phones[story])[None, :])
    assert resampler[story][TRIM].shape[0] == responses[story].shape[0]
print("volumes x words, the test story:", resampler[TEST].shape)
```

<pre class="tfs-printed" markdown="0"><code>volumes x words, the test story: (311, 1839)</code></pre>

El laboratorio publicó su código, de modo que podemos cotejar el nuestro con él, igual que en las lecciones de arquitecturas cotejamos cada modelo con sus pesos auténticos. El archivo se lee de un commit fijo.

```python
HUTH = "https://raw.githubusercontent.com/HuthLab/deep-fMRI-dataset"
COMMIT = "eaaa5cd186e0222c374f58adf29ed13ab66cc02a"
path = fetch(f"{HUTH}/{COMMIT}/encoding/ridge_utils/interpdata.py", DATA / "interpdata.py")
spec = importlib.util.spec_from_file_location("interpdata", path)
interpdata = importlib.util.module_from_spec(spec)
spec.loader.exec_module(interpdata)
probe = np.random.default_rng(1).standard_normal((len(words[TEST]), 5))
times, mids = volume_times(TEST), middles(words[TEST])
theirs = interpdata.lanczosinterp2D(probe, mids, times, window=3)
ours = lanczos(times[:, None] - mids[None, :]) @ probe
print(f"largest difference from the lab's code: {np.abs(theirs - ours).max():.1e}")
assert np.allclose(theirs, ours, atol=1e-6)
```

<pre class="tfs-printed" markdown="0"><code>largest difference from the lab&#x27;s code: 0.0e+00</code></pre>

## 6. Un primer modelo que solo cuenta palabras
{: id="6-a-first-encoding-model-from-the-rate-of-words"}

El rasgo más sencillo del habla es su cantidad. Si al filtro se le da un 1 por cada palabra, devuelve cuántas palabras corresponden a cada volumen, es decir, el ritmo de palabras; con los fonemas se obtiene, de la misma manera, el ritmo de fonemas. Antes de ajustar ningún modelo, tomemos el vóxel cuya respuesta se repite mejor y veamos cómo sigue al ritmo de palabras con distintos retardos.

```python
word_rate = {s: (resampler[s] @ np.ones(len(words[s])))[TRIM, None] for s in stories}
phone_rate = {}
for s in stories:
    phone_rate[s] = (phone_resampler[s] @ np.ones(len(phones[s])))[TRIM, None]
low_level = {s: np.hstack([word_rate[s], phone_rate[s]]) for s in stories}
lag_r = []
for lag in range(8):  # the most repeatable voxel against the word rate, 0 to 14 s later
    x = word_rate[TEST][: len(test_mean) - lag, 0]
    y = test_mean[lag:, best]
    lag_r.append(np.corrcoef(x, y)[0, 1])
print("lag, s:      ", [2 * k for k in range(8)])
print("correlation: ", np.round(lag_r, 2))
```

<pre class="tfs-printed" markdown="0"><code>lag, s:       [0, 2, 4, 6, 8, 10, 12, 14]
correlation:  [-0.07  0.16  0.62  0.27 -0.1  -0.02  0.08 -0.01]</code></pre>

Sin retardo la correlación es casi cero. Llega al máximo dos volúmenes después de las palabras, unos cuatro segundos, y a los ocho ya se ha apagado. Es el retardo hemodinámico, leído en un solo vóxel sin más instrumento que un recuento de palabras.

### Retardos en lugar de una respuesta fija
{: id="delays-instead-of-a-fixed-haemodynamic-response"}

La correlación llega al máximo unos segundos después de las palabras, como predice la respuesta hemodinámica. Una manera de tenerlo en cuenta es convolucionar los rasgos con una respuesta de forma estándar.

El laboratorio de Huth prefiere un camino más flexible. Le da al modelo varias copias de los rasgos, retrasadas 1, 2, 3 y 4 volúmenes, y deja que cada vóxel pondere los retardos a su manera. Es un modelo de **respuesta finita al impulso** (FIR), y con él cada vóxel encuentra su propio retardo, aunque su sangre responda antes o después que la de otros.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/01/es/delays-light.png" width="760" alt="Con cuatro copias retrasadas, cada vóxel encuentra su propio retardo. Los rasgos de cada volumen se copian cuatro veces, desplazados de uno a cuatro volúmenes, es decir, de 2 a 8 segundos, y se ponen uno al lado del otro. La respuesta de un vóxel en el momento t es entonces una suma ponderada de lo que se oyó 2, 4, 6 y 8 segundos antes. La regresión ridge aprende a la vez los cuatro juegos de pesos, y esos pesos, ordenados por retardo, dibujan la respuesta hemodinámica del vóxel" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/01/es/delays-dark.png" width="760" alt="Con cuatro copias retrasadas, cada vóxel encuentra su propio retardo. Los rasgos de cada volumen se copian cuatro veces, desplazados de uno a cuatro volúmenes, es decir, de 2 a 8 segundos, y se ponen uno al lado del otro. La respuesta de un vóxel en el momento t es entonces una suma ponderada de lo que se oyó 2, 4, 6 y 8 segundos antes. La regresión ridge aprende a la vez los cuatro juegos de pesos, y esos pesos, ordenados por retardo, dibujan la respuesta hemodinámica del vóxel" loading="lazy">

```python
DELAYS = [1, 2, 3, 4]  # volumes: 2, 4, 6 and 8 seconds


def zscore(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-6)


def delayed(x, delays=DELAYS):
    copies = []
    for d in delays:
        shifted = np.zeros_like(x)
        shifted[d:] = x[:len(x) - d]  # the response at t sees the words of t - d
        copies.append(shifted)
    return np.hstack(copies)


print(delayed(np.arange(1, 7, dtype=float)[:, None], [1, 2]))
```

<pre class="tfs-printed" markdown="0"><code>[[0. 0.]
 [1. 0.]
 [2. 1.]
 [3. 2.]
 [4. 3.]
 [5. 4.]]</code></pre>

### Regresión ridge para 81 126 vóxeles a la vez
{: id="ridge-regression-for-81126-voxels-at-once"}

Los rasgos de GPT-2 serán 768 números por volumen, 3072 con los cuatro retardos. Con tantos pesos, los mínimos cuadrados se aprenderían también parte del ruido. La **regresión ridge** añade una penalización $$\alpha$$ por el tamaño de los pesos, que los encoge hacia cero, y la fórmula cerrada apenas cambia:

$$\hat W = \left(X^\top X + \alpha I\right)^{-1} X^\top Y$$

$$X$$ son los rasgos, volúmenes por rasgos (3072 columnas con GPT-2); $$Y$$ son las respuestas, volúmenes por vóxeles (81 126 columnas); $$\hat W$$ son los pesos, una columna por vóxel. Una $$\alpha$$ mayor da pesos más pequeños y una predicción más suave y más cauta. La $$\alpha$$ adecuada cambia de un vóxel a otro, porque en un vóxel ruidoso hay que encoger los pesos más que en uno limpio.

Resolver ese sistema por separado para 81 126 vóxeles y 19 valores de $$\alpha$$ sería lento. La descomposición de $$X^\top X$$ en autovectores y autovalores abarata mucho el cálculo:

$$X^\top X = V \Lambda V^\top \quad\Rightarrow\quad \hat W = V\,(\Lambda + \alpha I)^{-1}\,V^\top X^\top Y$$

$$V$$ contiene los autovectores de $$X^\top X$$ y $$\Lambda$$, sus autovalores. Al cambiar $$\alpha$$ solo cambia la diagonal $$(\Lambda + \alpha I)^{-1}$$, es decir, el número por el que se divide cada fila. Las operaciones costosas, una descomposición y un producto $$V^\top X^\top Y$$, se hacen una sola vez por modelo y sirven para todos los vóxeles y todas las $$\alpha$$.

Tampoco aquí nos fiaremos del álgebra. Resolvamos el mismo problema pequeño de tres maneras y comparemos.

```python
from sklearn.linear_model import Ridge

toy = np.random.default_rng(0)
X = toy.standard_normal((200, 6))
Y = X @ toy.standard_normal((6, 3)) + toy.standard_normal((200, 3))
alpha = 10.0
direct = np.linalg.solve(X.T @ X + alpha * np.eye(6), X.T @ Y)
lam, V = np.linalg.eigh(X.T @ X)
eigen = V @ ((V.T @ X.T @ Y) / (lam + alpha)[:, None])
library = Ridge(alpha=alpha, fit_intercept=False).fit(X, Y).coef_.T
print(f"normal equations vs eigenvectors: {np.abs(direct - eigen).max():.1e}")
print(f"normal equations vs scikit-learn: {np.abs(direct - library).max():.1e}")
assert np.allclose(direct, eigen) and np.allclose(direct, library)
```

<pre class="tfs-printed" markdown="0"><code>normal equations vs eigenvectors: 1.0e-15
normal equations vs scikit-learn: 4.4e-16</code></pre>

Cada vóxel elige su $$\alpha$$ con diez relatos de entrenamiento apartados para eso, los de **validación**. Después los pesos se vuelven a ajustar con todos los relatos de entrenamiento y esa $$\alpha$$, y el modelo se evalúa una sola vez, con el relato de prueba.

El reparto se hace por relatos enteros, nunca por volúmenes barajados. Los volúmenes vecinos están muy correlacionados, y si se barajan, a un modelo le basta con recordar los vecinos para obtener una buena puntuación<sup class="cite">[<a href="#ref-16" id="cite-17" data-ref="16" aria-label="Referencia 16: Feghhi, E., Hadidi, N., Song, B., Blank, I. A., &amp; Kao, J. C. (2024). What are large language models mapping to in the brain? A case against over-reliance on brain scores. arXiv.">16</a>]</sup>.

Las respuestas se apilan una sola vez, en bloques de tantos vóxeles como la GPU puede procesar en cada pasada.

```python
train = [s for s in stories if s != TEST]
VALIDATION = train[::8][:10]  # these pick each voxel's alpha; the test story stays unseen
row_story = np.concatenate([[s] * responses[s].shape[0] for s in train])
on_validation = np.isin(row_story, VALIDATION)
CHUNK = 12288  # voxels on the GPU at a time
Y_train = []
for c in range(0, n_voxels, CHUNK):
    Y_train.append(np.vstack([responses[s][:, c:c + CHUNK] for s in train]))
del responses  # every story now lives in Y_train, about 4.6 GB in float16
print("training volumes:", len(row_story), "of which validation:", on_validation.sum())
print(f"that is {len(row_story) * TR / 3600:.1f} hours of listening")
ALPHAS = np.logspace(0, 6, 19)  # from 1 to a million, three steps per factor of ten
```

<pre class="tfs-printed" markdown="0"><code>training volumes: 27797 of which validation: 3202
that is 15.4 hours of listening</code></pre>

```python
def design(features, delays):
    xs = {s: delayed(zscore(features[s]), delays).astype(np.float32) for s in features}
    X = torch.from_numpy(np.vstack([xs[s] for s in train])).to(device)
    return X, torch.from_numpy(xs[TEST]).to(device)


def eigen(X):
    lam, V = torch.linalg.eigh(X.T @ X)
    return lam.clamp(min=0), V


def choose_alpha(lam, V, X_val, XtY, Y_val):  # per voxel: the alpha with the best val. r
    Z = V.T @ XtY
    XvV = X_val @ V
    best_r = torch.full((Y_val.shape[1],), -2.0, device=device)
    best_a = torch.zeros(Y_val.shape[1], dtype=torch.long, device=device)
    for i, alpha in enumerate(ALPHAS):
        r = correlation((XvV / (lam + alpha)) @ Z, Y_val)
        better = r > best_r
        best_r = torch.where(better, r, best_r)
        best_a = torch.where(better, i, best_a)
    return best_a, best_r
```

```python
def fit(features, delays=DELAYS, only=None, keep_prediction=False, keep_weights=False):
    X, X_test = design(features, delays)
    used = np.ones(len(row_story), bool) if only is None else np.isin(row_story, only)
    rows_fit = torch.from_numpy(used & ~on_validation).to(device)
    rows_val = torch.from_numpy(on_validation).to(device)
    rows_all = torch.from_numpy(used if only is not None else np.ones_like(used)).to(device)
    lam, V = eigen(X[rows_fit])
    lam2, V2 = eigen(X[rows_all])
    XteV = X_test @ V2
    alphas = torch.tensor(ALPHAS, dtype=torch.float32, device=device)
    out = {"r": [], "r_val": [], "alpha": [], "prediction": [], "weights": []}
    for c, chunk in enumerate(Y_train):
        Y = torch.from_numpy(chunk).to(device).float()
        XtY = X[rows_fit].T @ Y[rows_fit]
        best_a, best_r = choose_alpha(lam, V, X[rows_val], XtY, Y[rows_val])
        Z = V2.T @ (X[rows_all].T @ Y[rows_all])
        Z = Z / (lam2[:, None] + alphas[best_a][None, :])  # each voxel with its own alpha
        prediction = XteV @ Z
        truth = torch.from_numpy(test_mean[:, c * CHUNK:(c + 1) * CHUNK]).to(device)
        out["r"].append(correlation(prediction, truth).cpu())
        out["r_val"].append(best_r.cpu())
        out["alpha"].append(alphas[best_a].cpu())
        if keep_prediction:
            out["prediction"].append(prediction.cpu())
        if keep_weights:
            out["weights"].append((V2 @ Z).cpu())
    return {k: torch.cat(v, 1 if k in ("prediction", "weights") else 0).numpy()
            for k, v in out.items() if v}
```

```python
RELIABLE = ceiling > 0.5  # voxels with something to predict, chosen without any model
results = {}


def report(name, result):
    results[name] = result
    r = result["r"]
    top = np.sort(r)[-n_voxels // 100:].mean()
    print(f"{name}: mean r {r.mean():.3f}, on reliable voxels {r[RELIABLE].mean():.3f}, "
          f"best 1% of voxels {top:.3f}")


start = time.time()
report("word rate", fit(word_rate))
report("word and phoneme rate", fit(low_level))
print(f"two fits in {time.time() - start:.0f} s")
```

<pre class="tfs-printed" markdown="0"><code>word rate: mean r 0.033, on reliable voxels 0.077, best 1% of voxels 0.408
word and phoneme rate: mean r 0.042, on reliable voxels 0.106, best 1% of voxels 0.449
two fits in 5 s</code></pre>

Promediadas sobre los 81 126 vóxeles, las correlaciones son pequeñas, porque en la mayoría no hay nada que un recuento de palabras pueda predecir. En los vóxeles fiables son mayores, y en el uno por ciento mejor, que sigue la cadencia del relato, el ritmo de palabras obtiene por sí solo un resultado respetable.

Los fonemas añaden un poco. Ninguno de los dos ritmos sabe nada del significado de las palabras, y por eso marcan el mínimo que tendrá que superar cualquier modelo más rico.

Volvamos a los retardos. Esta vez le damos al modelo once, de 0 a 20 segundos, y miramos qué pesos aprende para el ritmo de palabras en los vóxeles que mejor predice en los relatos de validación.

```python
long_delays = list(range(11))  # 0 to 20 seconds
fir = fit(word_rate, delays=long_delays, keep_weights=True)
voxels = np.argsort(-fir["r_val"])[:500]  # the best by validation, not by the test story
kernel = fir["weights"][:, voxels].mean(1)
kernel = kernel / np.abs(kernel).max()
t = np.arange(0, 20.1, 0.1)
canonical = t ** 5 * np.exp(-t) / 120 - t ** 15 * np.exp(-t) / (6 * 1307674368000)
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(t, canonical / canonical.max(), color=COLORS["muted"], lw=1.5, ls="--",
        label="SPM's canonical response")
ax.plot([2 * d for d in long_delays], kernel, color=COLORS["att"], marker="o",
        label="learned from word rate")
ax.axhline(0, color=COLORS["grid"], lw=1)
ax.set_xlabel("seconds after a word")
ax.set_title("The model finds the haemodynamic response on its own")
ax.legend()
plt.show()
peak = 2 * long_delays[int(np.argmax(kernel))]
print("learned peak:", peak, "s")
```

<img class="tfs-output" src="/assets/posts/cog/01/es/output-03.png" alt="El modelo encuentra por sí solo la respuesta hemodinámica. La línea violeta, aprendida a partir del ritmo de palabras, alcanza el máximo a los 4 segundos y a los 8 ya está por debajo de cero; la discontinua, la respuesta canónica de SPM, llega al máximo a los 5 y baja mucho más despacio" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>learned peak: 4 s</code></pre>

Nadie le habló de sangre al modelo. Con once retardos a su disposición, pone el mayor peso 4 segundos después de la palabra, solo un segundo antes que la curva canónica de SPM, un programa clásico para analizar la fMRI, aunque esa curva se ajustó con experimentos completamente distintos. La del modelo cae antes por debajo de cero. Cuatro retardos, de 2 a 8 segundos, le dejan a cada vóxel margen para su propia versión de esta forma.

```python
title = "Word and phoneme rate predict the auditory cortex and little else"
cortex_map(results["word and phoneme rate"]["r"], title, 0.05, 0.5, COLORS["att"],
           "r on the test story")
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/es/output-04.png" alt="El ritmo de palabras y fonemas predice la corteza auditiva y poco más. En los mapas planos de los dos hemisferios, el violeta marca la correlación en el relato de prueba, y casi todo se concentra dentro y alrededor de la corteza auditiva (AC)" loading="lazy">

El ritmo de palabras y fonemas predice la corteza auditiva de los dos hemisferios y casi nada más. Estas regiones siguen el sonido del habla, y su resultado es la referencia que tendrá que superar todo lo que viene después.

<div class="callout" markdown="1">
<p class="callout-label">Para ingenieros</p>

Este es todo el mecanismo que hay detrás de los *brain scores*. Una sola descomposición por cada conjunto de rasgos sirve para los 81 126 vóxeles y las 19 penalizaciones, porque los vóxeles comparten $$X$$ y solo se distinguen en $$Y$$ y en $$\alpha$$. Ajustar dos veces la corteza entera lleva unos segundos en una GPU gratuita.
</div>

## 7. GPT-2 predice la red del lenguaje
{: id="7-gpt-2s-features-predict-the-language-network"}

Llegamos a los rasgos que hicieron famosos a los modelos de codificación, los que se extraen de un modelo de lenguaje. GPT-2 salió de OpenAI en febrero de 2019<sup class="cite">[<a href="#ref-17" id="cite-18" data-ref="17" aria-label="Referencia 17: Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., &amp; Sutskever, I. (2019). Language models are unsupervised multitask learners. OpenAI.">17</a>]</sup>.

La versión más pequeña tiene 12 capas de 768 números y unos 124 millones de parámetros. El artículo dice 117 millones, y OpenAI reconoció más tarde que había contado mal. Cada capa da un vector por token, y ese vector ya tiene en cuenta todos los tokens anteriores.

A cada palabra le asignamos el vector de su último token, tomado en una sola capa.

Las transcripciones no tienen mayúsculas ni puntuación. GPT-2 lee el relato tal como lo anotó el alineador, en minúsculas y con espacios entre las palabras.

```python
def word_tokens(tokenizer, story):  # token ids of the story, and where each word ends
    ids, ends = [], []
    for i, (_, _, w) in enumerate(words[story]):
        first_word_bare = i == 0 and tokenizer.bos_token_id is None
        text = w if first_word_bare else " " + w
        ids += tokenizer(text, add_special_tokens=False).input_ids
        ends.append(len(ids) - 1)
    return ids, np.array(ends)


tokenizer = AutoTokenizer.from_pretrained("gpt2")
ids, ends = word_tokens(tokenizer, TEST)
shown = ids[:16]
last_of_word = set(ends.tolist())
token_chips([[tokenizer.decode([i]) for i in shown]], ids=[shown],
            strong=lambda row, col, token: col in last_of_word, max_width=700)
print("tokens per word in the test story:", round(len(ids) / len(ends), 2))
```

<pre class="tfs-printed" markdown="0"><code>tokens per word in the test story: 1.07</code></pre>

<img class="tfs-output" src="/assets/posts/cog/01/output-05.png" alt="Los dieciséis primeros tokens del relato de prueba. Debajo de cada token está su número, y el color oscuro señala el último de cada palabra: undid se parte en und e id, y seatbelt, en seat y belt" loading="lazy">

La mayoría de las palabras son un solo token; las largas o raras se parten en dos. El vector de la palabra se toma en su último token, el resaltado, porque es el primer punto en el que el modelo la ha leído entera.

```python
def batch_of(sequences):  # right-padded ids and the mask that hides the padding
    n = max(len(x) for x in sequences)
    ids = torch.zeros((len(sequences), n), dtype=torch.long)
    mask = torch.zeros((len(sequences), n), dtype=torch.long)
    for j, x in enumerate(sequences):
        ids[j, :len(x)] = torch.tensor(x)
        mask[j, :len(x)] = 1
    return ids.to(device), mask.to(device)


def windows(n_tokens, body, stride):  # (start, first kept, end) of every window
    starts = list(range(0, max(1, n_tokens - (body - stride)), stride))
    spans = []
    for k, s in enumerate(starts):
        keep = 0 if k == 0 else body - stride  # later windows keep only their last tokens
        spans.append((s, s + keep, min(s + body, n_tokens)))
    return spans


print(windows(1200, 511, 256))
```

<pre class="tfs-printed" markdown="0"><code>[(0, 0, 511), (256, 511, 767), (512, 767, 1023), (768, 1023, 1200)]</code></pre>

Un relato no cabe en la ventana de GPT-2, de 1024 tokens, y una palabra del final debería seguir viendo lo que vino antes. Por eso el relato pasa por el modelo en ventanas solapadas de 511 tokens más el token inicial de GPT-2, y cada ventana empieza 256 tokens después de la anterior.

De cada ventana, salvo la primera, se aprovechan solo las últimas 256 posiciones. De esta manera cada palabra, excepto las del principio del relato, dispone de al menos 255 tokens anteriores, unas doscientas palabras.

```python
def story_states(model, tokenizer, story, layers, body=511, stride=256, batch=8, half=True):
    ids, ends = word_tokens(tokenizer, story)
    bos = [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
    states = np.zeros((len(layers), len(ids), model.config.hidden_size), np.float32)
    spans = windows(len(ids), body, stride)
    for b in range(0, len(spans), batch):
        group = spans[b:b + batch]
        inputs, mask = batch_of([bos + ids[s:e] for s, _, e in group])
        with torch.autocast("cuda", dtype=torch.float16, enabled=half and device == "cuda"):
            hidden = model(input_ids=inputs, attention_mask=mask, output_hidden_states=True)
        for j, (s, k, e) in enumerate(group):
            for li, layer in enumerate(layers):
                h = hidden.hidden_states[layer][j, len(bos) + k - s:len(bos) + e - s]
                states[li, k:e] = h.float().cpu().numpy()
    return states[:, ends]  # one vector per word: the state at its last token


def features(name, layers, model=None, half=True):
    tokenizer = AutoTokenizer.from_pretrained("gpt2" if model is not None else name)
    if model is None:
        model = AutoModel.from_pretrained(name).to(device).eval()
    out = {layer: {} for layer in layers}
    for story in stories:
        states = story_states(model, tokenizer, story, layers, half=half)
        assert np.isfinite(states).all(), f"{name} overflowed in float16 on {story}"
        for li, layer in enumerate(layers):
            out[layer][story] = (resampler[story] @ states[li])[TRIM]
    return out


start = time.time()
gpt2 = features("gpt2", list(range(13)))
print(f"GPT-2's 13 layers for every word of every story: {time.time() - start:.0f} s")
```

<pre class="tfs-printed" markdown="0"><code>GPT-2&#x27;s 13 layers for every word of every story: 37 s</code></pre>

```python
start = time.time()
for layer in gpt2:
    report(f"GPT-2 layer {layer}", fit(gpt2[layer]))
print(f"13 models of 81,126 voxels in {time.time() - start:.0f} s")
```

<pre class="tfs-printed" markdown="0"><code>GPT-2 layer 0: mean r 0.114, on reliable voxels 0.254, best 1% of voxels 0.586
GPT-2 layer 1: mean r 0.122, on reliable voxels 0.263, best 1% of voxels 0.584
GPT-2 layer 2: mean r 0.126, on reliable voxels 0.271, best 1% of voxels 0.594
GPT-2 layer 3: mean r 0.117, on reliable voxels 0.269, best 1% of voxels 0.589
GPT-2 layer 4: mean r 0.117, on reliable voxels 0.274, best 1% of voxels 0.588
GPT-2 layer 5: mean r 0.113, on reliable voxels 0.275, best 1% of voxels 0.590
GPT-2 layer 6: mean r 0.112, on reliable voxels 0.276, best 1% of voxels 0.587
GPT-2 layer 7: mean r 0.114, on reliable voxels 0.283, best 1% of voxels 0.594
GPT-2 layer 8: mean r 0.113, on reliable voxels 0.282, best 1% of voxels 0.587
GPT-2 layer 9: mean r 0.110, on reliable voxels 0.281, best 1% of voxels 0.584
GPT-2 layer 10: mean r 0.110, on reliable voxels 0.281, best 1% of voxels 0.584
GPT-2 layer 11: mean r 0.106, on reliable voxels 0.273, best 1% of voxels 0.572
GPT-2 layer 12: mean r 0.102, on reliable voxels 0.265, best 1% of voxels 0.562
13 models of 81,126 voxels in 244 s</code></pre>

Todas las capas de GPT-2 superan con mucha ventaja al ritmo de palabras. Para ver cuál es la mejor, y en comparación con qué, las dibujamos junto a dos referencias. Una es la misma red con pesos aleatorios, que nunca se entrenó con ningún texto.

La otra es English1000, el embedding con el que Huth y sus colegas trazaron en 2016 los mapas semánticos de la corteza. Describe cada palabra por la frecuencia con que aparece en las proximidades de cada una de 985 palabras inglesas corrientes<sup class="cite">[<a href="#ref-18" id="cite-19" data-ref="18" aria-label="Referencia 18: Huth, A. G., de Heer, W. A., Griffiths, T. L., Theunissen, F. E., &amp; Gallant, J. L. (2016). Natural speech reveals the semantic maps that tile human cerebral cortex. Nature, 532, 453–458.">18</a>]</sup>.

```python
torch.manual_seed(SEED)
random_gpt2 = GPT2Model(GPT2Config()).to(device).eval()  # the architecture, never trained
UNTRAINED = [0, 2, 4, 6, 8, 10, 12]  # every second layer is enough to see the shape
untrained = features("gpt2-untrained", UNTRAINED, model=random_gpt2)
for layer in untrained:
    report(f"untrained layer {layer}", fit(untrained[layer]))
del random_gpt2, untrained
```

<pre class="tfs-printed" markdown="0"><code>untrained layer 0: mean r 0.067, on reliable voxels 0.163, best 1% of voxels 0.468
untrained layer 2: mean r 0.074, on reliable voxels 0.156, best 1% of voxels 0.493
untrained layer 4: mean r 0.073, on reliable voxels 0.152, best 1% of voxels 0.502
untrained layer 6: mean r 0.074, on reliable voxels 0.148, best 1% of voxels 0.502
untrained layer 8: mean r 0.074, on reliable voxels 0.142, best 1% of voxels 0.488
untrained layer 10: mean r 0.076, on reliable voxels 0.144, best 1% of voxels 0.486
untrained layer 12: mean r 0.075, on reliable voxels 0.141, best 1% of voxels 0.479</code></pre>

```python
path = fetch(f"{S3}/derivatives/english1000sm.hf5", DATA / "english1000sm.hf5")
with h5py.File(path, "r") as f:
    table_1000 = f["data"][:].T.astype(np.float32)  # (words, 985)
    vocab = {w.decode(): i for i, w in enumerate(f["vocab"][:])}
english1000 = {}
for story in stories:
    vectors = np.zeros((len(words[story]), table_1000.shape[1]), np.float32)
    for i, (_, _, w) in enumerate(words[story]):
        if w in vocab:  # a word outside the 10,470 of the vocabulary stays a zero vector
            vectors[i] = table_1000[vocab[w]]
    english1000[story] = (resampler[story] @ vectors)[TRIM]
report("English1000", fit(english1000))
```

<pre class="tfs-printed" markdown="0"><code>English1000: mean r 0.077, on reliable voxels 0.220, best 1% of voxels 0.500</code></pre>

```python
layers = list(range(13))
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(layers, [results[f"GPT-2 layer {k}"]["r"][RELIABLE].mean() for k in layers],
        color=COLORS["enc"], marker="o", label="GPT-2")
random_scores = [results[f"untrained layer {k}"]["r"][RELIABLE].mean() for k in UNTRAINED]
ax.plot(UNTRAINED, random_scores, color=COLORS["muted"], marker="o", ls="--",
        label="the same network, untrained")
baselines = [("English1000", COLORS["data"]), ("word and phoneme rate", COLORS["dec"])]
for name, color in baselines:
    ax.axhline(results[name]["r"][RELIABLE].mean(), color=color, lw=1.5, label=name)
ax.set_xticks(layers)
ax.set_xlabel("layer (0 is the embedding)")
ax.set_ylabel("mean r, reliable voxels")
ax.set_title("Which layer of GPT-2 predicts the brain best")
ax.legend(fontsize=9, ncol=2)
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/es/output-06.png" alt="Qué capa de GPT-2 predice mejor el cerebro. La correlación media en los vóxeles fiables sube desde la capa de embeddings, la 0, hasta la 7 y la 8, y cae en las dos últimas; muy por debajo quedan English1000, la misma red sin entrenar y, en último lugar, el ritmo de palabras y fonemas" loading="lazy">

El gráfico muestra tres cosas. La capa de embeddings, una simple tabla que no sabe nada del contexto, ya supera a English1000. Las capas intermedias superan a las dos, y en las últimas el resultado vuelve a bajar. Donde más se parece la red a la corteza es hacia la mitad de su profundidad.

Caucheteux y King encontraron lo mismo en 100 personas que leían frases en neerlandés: *«la mejor correspondencia con el cerebro se obtiene en las capas intermedias»*<sup class="cite">[<a href="#ref-19" id="cite-20" data-ref="19" aria-label="Referencia 19: Caucheteux, C., &amp; King, J.-R. (2022). Brains and algorithms partially converge in natural language processing. Communications Biology, 5, 134.">19</a>]</sup>. La explicación habitual es que las últimas capas se especializan en adivinar el token siguiente, mientras que las intermedias conservan más información sobre el contenido del texto.

La sorpresa es la red sin entrenar. Nunca ha leído una palabra y aun así supera a los ritmos de palabras y fonemas, porque incluso unas capas con pesos aleatorios mezclan cada palabra con sus vecinas, y esa mezcla recoge el ritmo del habla y las palabras que se repiten.

Schrimpf y sus colegas ya lo habían visto en 43 modelos: *«GPT2-xl sin entrenar alcanza una capacidad predictiva media de ∼51%, solo un ∼20% inferior a la de la red entrenada»*<sup class="cite">[<a href="#ref-20" id="cite-21" data-ref="20" aria-label="Referencia 20: Schrimpf, M., Blank, I. A., Tuckute, G., et al. (2021). The neural architecture of language: integrative modeling converges on predictive processing. PNAS, 118(45), e2105646118.">20</a>]</sup>. Aquí la distancia es mayor, y las capas entrenadas ganan con claridad. Entrenar con texto añade mucho, y la curva de la red sin entrenar muestra cuánta puntuación se consigue sin leer nada.

La mejor capa se elige con los relatos de validación, así que el de prueba sigue sin intervenir en ninguna elección.

```python
scores = {k: results[f"GPT-2 layer {k}"]["r_val"][RELIABLE].mean() for k in layers}
BEST = max(scores, key=scores.get)  # chosen on validation stories, never on the test one
best_fit = fit(gpt2[BEST], keep_prediction=True)
report(f"GPT-2 layer {BEST}", best_fit)
cortex_map(best_fit["r"], f"GPT-2's layer {BEST} predicts most of the cortex a story moves",
           0.05, 0.5, COLORS["att"], "prediction r on the test story")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>GPT-2 layer 8: mean r 0.113, on reliable voxels 0.282, best 1% of voxels 0.587</code></pre>

<img class="tfs-output" src="/assets/posts/cog/01/es/output-07.png" alt="La capa 8 de GPT-2 predice gran parte de la corteza que responde al relato. En los mapas planos de los dos hemisferios, el violeta marca la correlación en el relato de prueba: rodea la corteza auditiva (AC) y se extiende por los lóbulos temporal, parietal y frontal" loading="lazy">

El ritmo de palabras solo predecía la corteza auditiva. GPT-2 predice gran parte de la corteza que en el mapa del techo respondía al relato, es decir, los alrededores de la corteza auditiva, el lóbulo temporal a todo lo largo, la corteza parietal y el lóbulo frontal, en los dos hemisferios. Es el territorio del lenguaje y del significado, que muchos laboratorios han cartografiado con métodos muy distintos.

```python
low_r = results["word and phoneme rate"]["r"]
candidates = np.nonzero(RELIABLE)[0]
auditory = candidates[np.argmax(low_r[candidates])]  # where word rate alone does best
semantic = candidates[np.argmax(best_fit["r"][candidates] - low_r[candidates])]
fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
for ax, voxel, name in [(axes[0], auditory, "a voxel word rate predicts well"),
                        (axes[1], semantic, "a voxel only GPT-2 predicts")]:
    ax.plot(seconds, zscore(test_mean[:, voxel]), color=COLORS["dec"], lw=1.6,
            label="measured")
    ax.plot(seconds, zscore(best_fit["prediction"][:, voxel]), color=COLORS["enc"], lw=1.6,
            label="GPT-2's prediction")
    ax.set_title(f"{name}: r = {best_fit['r'][voxel]:.2f}, ceiling {ceiling[voxel]:.2f}")
axes[0].legend(loc="upper right", ncol=2)
axes[1].set_xlabel("seconds into the test story")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/es/output-08.png" alt="Un vóxel sigue el ritmo del habla y otro, el contenido del relato. La línea roja es la respuesta medida en el relato de prueba, y la verde, la predicción de GPT-2. Arriba, un vóxel que el ritmo de palabras predice bien, con r = 0,71 y el techo en 0,94; abajo, uno que solo predice GPT-2, con r = 0,54 y el techo en 0,73" loading="lazy">

Los dos vóxeles proceden del mapa. El primero es, de todos los fiables, el que mejor se predice con los ritmos de palabras y fonemas, y GPT-2 lo sigue de cerca. Es un vóxel dedicado al sonido de las palabras.

El segundo es el vóxel en el que GPT-2 aventaja más a los ritmos, y su respuesta sigue la predicción del modelo allí donde los ritmos tenían poco que decir. Este vóxel responde a algo de lo que el relato cuenta.

```python
fig, ax = plt.subplots(figsize=(5.4, 4.6))
ax.hexbin(ceiling, best_fit["r"], gridsize=60, bins="log", mincnt=1,
          cmap=course_colormap(COLORS["att"]))
ax.plot([0, 1], [0, 1], color=COLORS["muted"], lw=1, ls="--")
ax.set_xlim(0, 1)
ax.set_ylim(-0.2, 1)
ax.set_xlabel("noise ceiling")
ax.set_ylabel("GPT-2's r on the test story")
ax.set_title("How close the model gets to the ceiling")
plt.show()
share = (best_fit["r"][RELIABLE] ** 2).sum() / (ceiling[RELIABLE] ** 2).sum()
print(f"explainable variance of the reliable voxels that GPT-2 explains: {share:.0%}")
```

<img class="tfs-output" src="/assets/posts/cog/01/es/output-09.png" alt="Cuánto se acerca el modelo al techo. Cada hexágono reúne vóxeles, el techo de ruido en horizontal y la r de GPT-2 en vertical; la nube sube con el techo y, a partir de la mitad, queda por debajo de la diagonal discontinua, donde el modelo igualaría el techo" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>explainable variance of the reliable voxels that GPT-2 explains: 27%</code></pre>

El color de cada hexágono indica cuántos vóxeles reúne. Casi ninguno de los fiables queda por encima de la diagonal, como debe ser, y en los mejores el modelo se acerca a ella. A la izquierda, donde el techo es bajo, la superan bastantes, porque allí tanto el techo como la r se miden con mucho error. El porcentaje que imprime el código se calcula sobre los vóxeles fiables y dice cuánto explica una sola capa del GPT-2 más pequeño de toda la varianza que podría explicar allí un modelo perfecto del relato.

## 8. Qué parte de la puntuación es puro ritmo
{: id="8-how-much-of-the-score-is-the-rate-of-words"}

A una correlación alta le queda una comprobación por superar. Feghhi y sus colegas tomaron un conjunto de frases muy usado y encontraron que la mayor parte de lo que GPT2-XL predecía en él se explicaba con la longitud de la frase, su posición en el pasaje y unos simples embeddings de palabras<sup class="cite">[<a href="#ref-16" id="cite-22" data-ref="16" aria-label="Referencia 16: Feghhi, E., Hadidi, N., Song, B., Blank, I. A., &amp; Kao, J. C. (2024). What are large language models mapping to in the brain? A case against over-reliance on brain scores. arXiv.">16</a>]</sup>.

Nuestros relatos tienen sus propios rasgos triviales, y el primero es el ritmo del habla, que los vectores de GPT-2 recogen en parte.

La comprobación se llama **partición de la varianza**. Se ajustan tres modelos, uno con los ritmos, otro con GPT-2 y otro con los dos juntos. Lo que el modelo conjunto explica por encima de los ritmos es lo que aporta solo GPT-2:

$$R^2_{\text{solo GPT-2}} = R^2_{\text{juntos}} - R^2_{\text{ritmos}}$$

```python
joint = {s: np.hstack([gpt2[BEST][s], low_level[s]]) for s in stories}
report("GPT-2 and the rates together", fit(joint))
del joint


def r2(name):  # signed: a model worse than a constant gets a negative share
    r = results[name]["r"]
    return np.sign(r) * r ** 2


unique = r2("GPT-2 and the rates together") - r2("word and phoneme rate")
both = r2("GPT-2 and the rates together")
shared = r2("word and phoneme rate") + r2(f"GPT-2 layer {BEST}") - both
print(f"reliable voxels, variance explained only by GPT-2: {unique[RELIABLE].mean():.3f}")
print(f"reliable voxels, variance the rates and GPT-2 share: {shared[RELIABLE].mean():.3f}")
cortex_map(unique, "What GPT-2 explains beyond the rate of words and phonemes", 0.0, 0.2,
           COLORS["att"], "unique R², test story")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>GPT-2 and the rates together: mean r 0.113, on reliable voxels 0.282, best 1% of voxels 0.589
reliable voxels, variance explained only by GPT-2: 0.075
reliable voxels, variance the rates and GPT-2 share: 0.027</code></pre>

<img class="tfs-output" src="/assets/posts/cog/01/es/output-10.png" alt="Lo que GPT-2 explica más allá del ritmo de palabras y fonemas. En los mapas planos de los dos hemisferios, el violeta marca la varianza que explica solo GPT-2: rodea la corteza auditiva (AC), casi vacía por dentro, y vuelve a aparecer en la corteza parietal y en la frontal, cerca del área de Broca" loading="lazy">

Los ritmos y GPT-2 comparten solo una pequeña parte de la varianza. La mayor parte de lo que GPT-2 explica en los vóxeles fiables, casi el triple de la parte compartida, la explica él solo.

En el mapa, esa parte queda alrededor de la corteza auditiva, a lo largo del lóbulo temporal, en la corteza parietal y en el lóbulo frontal, cerca del área de Broca. Dentro de la corteza auditiva los ritmos ya habían hecho casi todo el trabajo.

En estos datos, pues, al ritmo del habla le corresponde una parte pequeña de la puntuación de GPT-2. Eso vale para estos relatos y este oyente. Con las frases que estudió Feghhi salió lo contrario, y por eso esta comprobación hace falta en todos los estudios.

## 9. Cuanto más lejos del oído, más contexto
{: id="9-longer-context-helps-the-regions-further-from-the-ear"}

El vector que GPT-2 da a una palabra depende de las que van delante. ¿Cuántas de ellas le importan al cerebro?

Aquí GPT-2 ve exactamente $$n$$ palabras, de 1 a 64, incluida la propia, y para eso lo ejecutamos una vez por cada palabra. El contexto más largo, de unas doscientas palabras, ya lo tenemos de la ventana deslizante anterior. La capa es la misma que antes, la mejor.

El contexto tiene en el cerebro una geografía conocida. Lerner y sus colegas hicieron escuchar un relato con las palabras, las frases o los párrafos desordenados, y encontraron que *«en las cortezas auditivas tempranas (A1+) las respuestas del cerebro dependían sobre todo de lo que entraba en cada momento»*, mientras que las áreas parietales y frontales *«respondían de manera fiable solo cuando se oían párrafos intactos en una secuencia con sentido»*<sup class="cite">[<a href="#ref-21" id="cite-23" data-ref="21" aria-label="Referencia 21: Lerner, Y., Honey, C. J., Silbert, L. J., &amp; Hasson, U. (2011). Topographic mapping of a hierarchy of temporal receptive windows using a narrated story. Journal of Neuroscience, 31(8), 2906–2915.">21</a>]</sup>.

Jain y Huth vieron lo mismo con el contexto de un modelo de lenguaje: *«los vóxeles de las áreas del lenguaje de bajo nivel (AC) prefieren un contexto corto, y los de las áreas del lenguaje de más alto nivel, uno largo»*<sup class="cite">[<a href="#ref-22" id="cite-24" data-ref="22" aria-label="Referencia 22: Jain, S., &amp; Huth, A. G. (2018). Incorporating context into language encoding models for fMRI. NeurIPS 2018.">22</a>]</sup>.

```python
def window_states(model, tokenizer, story, layer, n_words, batch=512):
    pieces = []
    for _, _, w in words[story]:
        pieces.append(tokenizer(" " + w, add_special_tokens=False).input_ids)
    sequences = []
    for i in range(len(pieces)):
        sequence = [tokenizer.bos_token_id]
        for j in range(max(0, i - n_words + 1), i + 1):  # the word and the n - 1 before it
            sequence += pieces[j]
        sequences.append(sequence)
    states = np.zeros((len(sequences), model.config.hidden_size), np.float32)
    for b in range(0, len(sequences), batch):
        group = sequences[b:b + batch]
        inputs, mask = batch_of(group)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            hidden = model(input_ids=inputs, attention_mask=mask, output_hidden_states=True)
        for j, sequence in enumerate(group):
            last = hidden.hidden_states[layer][j, len(sequence) - 1]  # the word's end
            states[b + j] = last.float().cpu().numpy()
    return states


model = AutoModel.from_pretrained("gpt2").to(device).eval()
CONTEXTS = [1, 4, 16, 64] if not SMOKE else [1, 4]
for n_words in CONTEXTS:
    context = {s: (resampler[s] @ window_states(model, tokenizer, s, BEST, n_words))[TRIM]
               for s in stories}
    report(f"context of {n_words} words", fit(context))
del model, context
```

<pre class="tfs-printed" markdown="0"><code>context of 1 words: mean r 0.082, on reliable voxels 0.230, best 1% of voxels 0.536
context of 4 words: mean r 0.091, on reliable voxels 0.250, best 1% of voxels 0.537
context of 16 words: mean r 0.098, on reliable voxels 0.262, best 1% of voxels 0.545
context of 64 words: mean r 0.102, on reliable voxels 0.269, best 1% of voxels 0.561</code></pre>

```python
names = [f"context of {n} words" for n in CONTEXTS] + [f"GPT-2 layer {BEST}"]
labels = [str(n) for n in CONTEXTS] + ["≥ 256"]
by_context = np.stack([results[name]["r"] for name in names])  # (contexts, voxels)
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.plot(range(len(names)), by_context[:, RELIABLE].mean(1), color=COLORS["enc"], marker="o")
ax.set_xticks(range(len(names)), labels)
ax.set_xlabel("words of context GPT-2 sees, ≥ 256 tokens for the sliding window")
ax.set_ylabel("mean r, reliable voxels")
ax.set_title("More context, better predictions")
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/es/output-11.png" alt="Con más contexto, mejores predicciones. La correlación media en los vóxeles fiables sube sin interrupción cuando GPT-2 ve 1, 4, 16 y 64 palabras y, con la ventana deslizante, al menos 256 tokens" loading="lazy">

Cada ampliación ayuda. La predicción mejora al pasar de una palabra a cuatro, de cuatro a dieciséis y de dieciséis a sesenta y cuatro, y la mejor de todas es la de la ventana deslizante, en la que cada palabra lleva delante unas doscientas. La LSTM de Jain y Huth, en cambio, dejaba de mejorar a partir de 10 o 15 palabras de contexto.

GPT-2 sigue mejorando mucho más allá. Las respuestas del cerebro contienen todavía información de palabras oídas un minuto antes, o más, y un modelo que conserva esas palabras predice mejor el cerebro.

## 10. Modelos más grandes y más horas de datos
{: id="10-bigger-models-and-more-hours-of-data"}

Quedan por variar dos cosas, el tamaño del modelo y la cantidad de datos. Antonello, Vaidya y Huth probaron con ambas en los oyentes de este conjunto que más horas pasaron en el escáner.

Al pasar de 125 millones a 30 mil millones de parámetros, los modelos predecían el cerebro alrededor de un 15% mejor. Es más o menos un 4,4% cada vez que el tamaño se multiplica por diez, y a partir de unos 30 mil millones la curva se aplanaba. Cada vez que el número de relatos de entrenamiento se multiplicaba por diez, la predicción mejoraba un 122%<sup class="cite">[<a href="#ref-23" id="cite-25" data-ref="23" aria-label="Referencia 23: Antonello, R., Vaidya, A., &amp; Huth, A. G. (2023). Scaling laws for language encoding models in fMRI. NeurIPS 2023.">23</a>]</sup>.

Nuestro presupuesto es una T4 gratuita, y por eso los tamaños terminan en GPT-2 XL, con 1500 millones de parámetros. De cada modelo mayor tomamos dos capas, a la mitad y a dos tercios de la profundidad, que es donde están las mejores del pequeño.

Qwen2.5, un modelo de 2024 con quinientos millones de parámetros, representa a la generación que vino después de GPT-2.

Para que una T4 acabe en un tiempo razonable, los GPT-2 trabajan con números de 16 bits; Qwen2.5, con números de 32.

```python
# two layers per model, at a half and two thirds of its depth, where GPT-2's best layers lie
SIZES = {"gpt2": (124e6, None), "gpt2-medium": (355e6, [12, 16]),
         "gpt2-large": (774e6, [18, 24]), "gpt2-xl": (1558e6, [24, 32]),
         "Qwen/Qwen2.5-0.5B": (494e6, [12, 16])}
best_by_size = {"gpt2": results[f"GPT-2 layer {BEST}"]["r"][RELIABLE].mean()}
for name, (_, chosen) in SIZES.items():
    if chosen is None or SMOKE:
        continue
    start = time.time()
    model_features = features(name, chosen, half=name.startswith("gpt2"))  # Qwen: float32
    for layer in chosen:
        report(f"{name} layer {layer}", fit(model_features[layer]))
    tried = [results[f"{name} layer {k}"]["r"][RELIABLE].mean() for k in chosen]
    best_by_size[name] = max(tried)
    print(f"{name}: {time.time() - start:.0f} s")
    del model_features
    shutil.rmtree(Path.home() / ".cache" / "huggingface" / "hub", ignore_errors=True)
```

<pre class="tfs-printed" markdown="0"><code>gpt2-medium layer 12: mean r 0.118, on reliable voxels 0.290, best 1% of voxels 0.588
gpt2-medium layer 16: mean r 0.120, on reliable voxels 0.297, best 1% of voxels 0.597
gpt2-medium: 92 s
gpt2-large layer 18: mean r 0.131, on reliable voxels 0.303, best 1% of voxels 0.605
gpt2-large layer 24: mean r 0.128, on reliable voxels 0.303, best 1% of voxels 0.600
gpt2-large: 140 s
gpt2-xl layer 24: mean r 0.124, on reliable voxels 0.303, best 1% of voxels 0.606
gpt2-xl layer 32: mean r 0.119, on reliable voxels 0.298, best 1% of voxels 0.602
gpt2-xl: 213 s
Qwen/Qwen2.5-0.5B layer 12: mean r 0.117, on reliable voxels 0.293, best 1% of voxels 0.596
Qwen/Qwen2.5-0.5B layer 16: mean r 0.117, on reliable voxels 0.296, best 1% of voxels 0.591
Qwen/Qwen2.5-0.5B: 174 s</code></pre>

```python
fig, ax = plt.subplots(figsize=(6.5, 3.4))
gpt2_family = [n for n in ["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"]
               if n in best_by_size]
ax.plot([SIZES[n][0] for n in gpt2_family], [best_by_size[n] for n in gpt2_family],
        color=COLORS["enc"], marker="o", label="GPT-2, best of the layers tried")
for name in best_by_size:
    if name.startswith("Qwen"):
        ax.plot(SIZES[name][0], best_by_size[name], color=COLORS["att"], marker="D", ls="",
                label="Qwen2.5-0.5B, trained in 2024")
ax.set_xscale("log")
ax.set_xlabel("parameters")
ax.set_ylabel("mean r, reliable voxels")
ax.set_title("Bigger language models predict the brain a little better")
ax.legend(fontsize=9)
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/es/output-12.png" alt="Los modelos de lenguaje más grandes predicen el cerebro un poco mejor. La correlación media en los vóxeles fiables sube del GPT-2 más pequeño al Large y se estanca en el XL; Qwen2.5, de 2024, queda junto a un GPT-2 de tamaño parecido" loading="lazy">

Con un modelo doce veces más grande el cerebro se predice un poco mejor, y entre GPT-2 Large y XL la mejora se detiene. Qwen2.5, entrenado con muchísimo más texto, queda donde quedaría un GPT-2 de su tamaño. La ganancia es real y pequeña, en la línea del modesto porcentaje que midió Antonello cada vez que el tamaño se multiplicaba por diez.

Falta variar los datos. Los rasgos son los mismos, los del GPT-2 más pequeño, y las penalizaciones también. Lo que cambia es el conjunto de entrenamiento, que va de 5 a 73 relatos elegidos al azar entre los que no son de validación ni de prueba.

```python
pool = [s for s in train if s not in VALIDATION]
order = list(np.random.default_rng(SEED).permutation(pool))
amounts = [5, 10, 20, 40, len(pool)] if not SMOKE else [2]
by_amount = []
for k in amounts:
    result = fit(gpt2[BEST], only=order[:k])
    hours_used = np.isin(row_story, order[:k]).sum() * TR / 3600
    by_amount.append((hours_used, result["r"][RELIABLE].mean()))
    print(f"{k} stories, {hours_used:.1f} h: r, reliable voxels {by_amount[-1][1]:.3f}")
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.plot(*zip(*by_amount), color=COLORS["enc"], marker="o")
ax.set_xscale("log")
ax.set_xlabel("hours of one person's fMRI in training")
ax.set_ylabel("mean r, reliable voxels")
ax.set_title("Every doubling of the data still helps")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>5 stories, 1.1 h: r, reliable voxels 0.205
10 stories, 2.0 h: r, reliable voxels 0.229
20 stories, 3.8 h: r, reliable voxels 0.255
40 stories, 7.3 h: r, reliable voxels 0.262
73 stories, 13.7 h: r, reliable voxels 0.279</code></pre>

<img class="tfs-output" src="/assets/posts/cog/01/es/output-13.png" alt="Cada duplicación de los datos todavía ayuda. La correlación media en los vóxeles fiables sube de 0,205 con una hora de fMRI de una sola persona a 0,279 con casi catorce, sin llegar a aplanarse" loading="lazy">

Es la curva más empinada de la lección. Cada vez que se duplicaron las horas de fMRI de una misma persona, el resultado siguió subiendo; la curva pierde pendiente, pero no deja de subir. Multiplicar los datos por trece le dio al modelo una ganancia varias veces mayor que multiplicar por doce los parámetros.

<div class="callout" markdown="1">
<p class="callout-label">Para psicólogos</p>

Un modelo de codificación se ajusta a un solo cerebro. El decodificador de Tang y sus colegas necesitó unas dieciséis horas por persona, y con cerebros ajenos apenas superaba el azar. La curva de arriba explica por qué en este campo se prefiere escanear durante muchas horas a unas pocas personas, siempre las mismas, en lugar de escanear menos tiempo a más gente.
</div>

## 11. ¿Qué veinte segundos del relato estaba oyendo?
{: id="11-which-twenty-seconds-of-the-story-were-they-hearing"}

Volvamos a la pregunta del principio. Cortamos el relato de prueba en fragmentos de 10 o de 20 segundos.

Para cada fragmento que oyó la persona, comparamos la respuesta medida con las que el modelo predice para todos los fragmentos y elegimos la más parecida. Si los fragmentos son treinta, por ejemplo, quien elija al azar acertará uno de cada treinta.

Dos precauciones garantizan que la prueba sea justa. Los vóxeles son los 5000 que mejor se predicen en los relatos de validación, así que el relato de prueba no interviene en la elección. Y los datos del cerebro son la media de diez escuchas o una sola, que es lo único que tendría un decodificador de verdad.

```python
chosen = np.argsort(-best_fit["r_val"])[:5000]  # picked on validation stories, not the test


def pieces(x, length):
    n = len(x) // length
    cut = x[:n * length, chosen]
    return [cut[k * length:(k + 1) * length].ravel() for k in range(n)]


def identify(measured, predicted, length):  # every heard piece against every predicted one
    heard, guessed = pieces(measured, length), pieces(predicted, length)
    similarity = np.zeros((len(heard), len(guessed)))
    for i in range(len(heard)):
        for j in range(len(guessed)):
            similarity[i, j] = np.corrcoef(heard[i], guessed[j])[0, 1]
    accuracy = (similarity.argmax(1) == np.arange(len(heard))).mean()
    return similarity, accuracy


rates_fit = fit(low_level, keep_prediction=True)
single = test_repeats[0].astype(np.float32)  # the first listening only
rows = []
for length in [5, 10]:  # 10 and 20 seconds
    n = len(test_mean) // length
    row = {"piece": f"{length * TR:.0f} s", "candidates": n, "chance": f"{1 / n:.1%}"}
    for name, model_fit in [("rates", rates_fit), ("GPT-2", best_fit)]:
        for heard, response in [("one listening", single), ("ten", test_mean)]:
            _, accuracy = identify(response, model_fit["prediction"], length)
            row[f"{name}, {heard}"] = f"{accuracy:.0%}"
    rows.append(row)
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">piece</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">candidates</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">chance</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">rates, one listening</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">rates, ten</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">GPT-2, one listening</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">GPT-2, ten</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">10 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1.7%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">29%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">38%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">79%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">81%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">20 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3.4%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">55%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">69%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">97%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">97%</td></tr></tbody></table></div>

```python
similarity, accuracy = identify(single, best_fit["prediction"], 10)
fig, ax = plt.subplots(figsize=(5.4, 4.8))
ax.imshow(similarity, cmap=course_colormap(COLORS["att"]))
ax.scatter(similarity.argmax(1), range(len(similarity)), s=14, color=COLORS["dec"],
           label="the model's choice")
ax.set_xlabel("predicted piece")
ax.set_ylabel("piece the person heard")
ax.set_title(f"One listening, 20-second pieces: {accuracy:.0%} found")
ax.grid(False)
ax.legend(loc="lower left", fontsize=8)
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/es/output-14.png" alt="Con una sola escucha, el modelo reconoce casi todos los fragmentos de 20 segundos. De arriba abajo, los fragmentos que oyó la persona; de izquierda a derecha, los predichos; el punto rojo marca la elección del modelo. Todos los puntos caen en la diagonal menos el de la última fila, un 97% de aciertos" loading="lazy">

Con una sola escucha, las predicciones de GPT-2 encuentran casi siempre el fragmento correcto de veinte segundos entre 29, y la mayoría de las veces, el de diez segundos entre 58.

Los ritmos también quedan muy por encima del azar, porque la cadencia de un relato es como una huella dactilar, pero en los fragmentos cortos GPT-2 los deja muy atrás. Promediar diez escuchas apenas le ayuda, porque una sola ya contiene la mayor parte de lo que el modelo puede aprovechar.

Esto es identificar, es decir, elegir entre fragmentos que se conocen de antemano, y resulta mucho más fácil que escribir lo que alguien oyó. El decodificador de Tang tenía que generar él mismo los candidatos. Los dos métodos se apoyan, sin embargo, en lo mismo, un modelo de codificación ajustado a las dieciséis horas de una persona, y eso explica también el resultado de los experimentos sobre la privacidad.

<div class="callout" markdown="1">
<p class="callout-label">Privacidad</p>

Sin la colaboración de la persona, el método no funciona. El modelo necesita muchas horas de alguien quieto y atento, se ajusta únicamente al cerebro de esa persona, y en los experimentos de Tang bastaba con que el oyente nombrara animales en silencio para que no se pudiera descifrar casi nada. Conviene recordar, con todo, la advertencia de los propios autores.
</div>

<blockquote class="pull" markdown="1">
Los avances futuros podrían dar lugar a decodificadores capaces de saltarse estos requisitos.

<cite>Tang et al., 2023</cite>
</blockquote>

## Lo que esta lección añade al mapa de la mente
{: id="what-this-lesson-adds-to-the-map-of-the-mind"}

Todas las lecciones del curso terminan con la misma ficha: la tesis que se ha puesto a prueba, lo que habla a favor, lo que habla en contra y en qué estado queda. La tesis de hoy es que los modelos de lenguaje son buenos modelos del sistema del lenguaje en el cerebro.

Los datos a favor son sólidos, y ahora además los ha reproducido usted en su pantalla. Con los rasgos de una red entrenada solo para adivinar la palabra siguiente se predice una gran parte de la corteza que responde a un relato, mucho mejor que con el ritmo de palabras o un embedding clásico, y esos rasgos bastan para decir qué momento de un relato nuevo oyó una persona.

Los modelos más grandes y más nuevos lo hacen un poco mejor, que es lo que cabe esperar si el parecido es real.

Los datos en contra son igual de concretos. Una red con pesos aleatorios obtiene una buena parte de la puntuación. Y algo de lo que predice GPT-2 lo predice también el ritmo del habla.

Cada modelo se ajusta a una sola persona, con horas de datos suyos. Además, un buen ajuste no dice nada de *cómo* calcula el cerebro lo que calcula. Dos sistemas pueden predecir cada uno las salidas del otro y funcionar por dentro de maneras completamente distintas.

El veredicto justo es *en parte*. Los modelos de lenguaje captan mucho de aquello a lo que responde la corteza del lenguaje, y todavía no sabemos cuánto captan de cómo lo hace.

<div class="callout" markdown="1">
<p class="callout-label">Para filósofos</p>

Un modelo de codificación pone a prueba una hipótesis sobre qué información lleva un vóxel. Si la mejor capa de GPT-2 predice un vóxel, ese vóxel lleva información que también llevan los rasgos de GPT-2. Cómo la calcula es otra pregunta. Un termómetro predice muy bien la venta de helados y no dice nada del apetito.
</div>

El mapa de la mente recibe así su primera entrada. El mapa es la estantería de aquí abajo, y el color que hay bajo cada lección indica en qué medida tiene la IA de hoy esa capacidad.

La próxima lección entra en la multitud de neuronas que hay dentro de un vóxel. Una sola neurona de la corteza calcula como una pequeña red profunda, y el cerebro aprende sin los gradientes exactos que necesita la retropropagación. La lección trata de cómo lo consigue.

## Fuentes
{: id="references"}

1. {:#ref-1} Tang, J., LeBel, A., Jain, S., & Huth, A. G. (2023). [Semantic reconstruction of continuous language from non-invasive brain recordings](https://doi.org/10.1038/s41593-023-01304-9). *Nature Neuroscience*, 26, 858–866. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Naselaris, T., Kay, K. N., Nishimoto, S., & Gallant, J. L. (2011). [Encoding and decoding in fMRI](https://doi.org/10.1016/j.neuroimage.2010.07.073). *NeuroImage*, 56(2), 400–410. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Kay, K. N., Naselaris, T., Prenger, R. J., & Gallant, J. L. (2008). [Identifying natural images from human brain activity](https://doi.org/10.1038/nature06713). *Nature*, 452, 352–355. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} LeBel, A., Wagner, L., Jain, S., et al. (2023). [A natural language fMRI dataset for voxelwise encoding models](https://doi.org/10.1038/s41597-023-02437-z). *Scientific Data*, 10, 555. Datos: [OpenNeuro ds003020](https://openneuro.org/datasets/ds003020), CC0; código: [HuthLab/deep-fMRI-dataset](https://github.com/HuthLab/deep-fMRI-dataset), MIT. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Ogawa, S., Lee, T. M., Kay, A. R., & Tank, D. W. (1990). [Brain magnetic resonance imaging with contrast dependent on blood oxygenation](https://doi.org/10.1073/pnas.87.24.9868). *PNAS*, 87(24), 9868–9872. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Kwong, K. K., Belliveau, J. W., Chesler, D. A., et al. (1992). [Dynamic magnetic resonance imaging of human brain activity during primary sensory stimulation](https://doi.org/10.1073/pnas.89.12.5675). *PNAS*, 89(12), 5675–5679. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Ogawa, S., Tank, D. W., Menon, R., et al. (1992). [Intrinsic signal changes accompanying sensory stimulation: functional brain mapping with magnetic resonance imaging](https://doi.org/10.1073/pnas.89.13.5951). *PNAS*, 89(13), 5951–5955. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Bandettini, P. A., Wong, E. C., Hinks, R. S., Tikofsky, R. S., & Hyde, J. S. (1992). [Time course EPI of human brain function during task activation](https://doi.org/10.1002/mrm.1910250220). *Magnetic Resonance in Medicine*, 25(2), 390–397. <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Polimeni, J. R., & Lewis, L. D. (2021). [Imaging faster neural dynamics with fast fMRI: a need for updated models of the hemodynamic response](https://doi.org/10.1016/j.pneurobio.2021.102174). *Progress in Neurobiology*, 207, 102174. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Buxton, R. B. (2013). [The physics of functional magnetic resonance imaging (fMRI)](https://doi.org/10.1088/0034-4885/76/9/096601). *Reports on Progress in Physics*, 76, 096601. <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Logothetis, N. K. (2008). [What we can do and what we cannot do with fMRI](https://doi.org/10.1038/nature06976). *Nature*, 453, 869–878. <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Spearman, C. (1910). [Correlation calculated from faulty data](https://doi.org/10.1111/j.2044-8295.1910.tb00206.x). *British Journal of Psychology*, 3(3), 271–295. <a class="ref-back" href="#cite-13" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Brown, W. (1910). [Some experimental results in the correlation of mental abilities](https://doi.org/10.1111/j.2044-8295.1910.tb00207.x). *British Journal of Psychology*, 3(3), 296–322. <a class="ref-back" href="#cite-14" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Schoppe, O., Harper, N. S., Willmore, B. D. B., King, A. J., & Schnupp, J. W. H. (2016). [Measuring the performance of neural models](https://doi.org/10.3389/fncom.2016.00010). *Frontiers in Computational Neuroscience*, 10. <a class="ref-back" href="#cite-15" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} van Bree, S., Styrnal, M., & Hebart, M. N. (2026). [How much variance does your model explain? A clarifying note on the use of split-half reliability for computing noise ceilings](https://doi.org/10.1371/journal.pcbi.1014999). *PLOS Computational Biology*, 22(12), e1014999. <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Feghhi, E., Hadidi, N., Song, B., Blank, I. A., & Kao, J. C. (2024). [What are large language models mapping to in the brain? A case against over-reliance on brain scores](https://arxiv.org/abs/2406.01538). *arXiv*. <a class="ref-back" href="#cite-17" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). OpenAI. <a class="ref-back" href="#cite-18" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Huth, A. G., de Heer, W. A., Griffiths, T. L., Theunissen, F. E., & Gallant, J. L. (2016). [Natural speech reveals the semantic maps that tile human cerebral cortex](https://doi.org/10.1038/nature17637). *Nature*, 532, 453–458. <a class="ref-back" href="#cite-19" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} Caucheteux, C., & King, J.-R. (2022). [Brains and algorithms partially converge in natural language processing](https://doi.org/10.1038/s42003-022-03036-1). *Communications Biology*, 5, 134. <a class="ref-back" href="#cite-20" aria-label="Volver al texto">&#8617;</a>
20. {:#ref-20} Schrimpf, M., Blank, I. A., Tuckute, G., et al. (2021). [The neural architecture of language: integrative modeling converges on predictive processing](https://doi.org/10.1073/pnas.2105646118). *PNAS*, 118(45), e2105646118. <a class="ref-back" href="#cite-21" aria-label="Volver al texto">&#8617;</a>
21. {:#ref-21} Lerner, Y., Honey, C. J., Silbert, L. J., & Hasson, U. (2011). [Topographic mapping of a hierarchy of temporal receptive windows using a narrated story](https://doi.org/10.1523/JNEUROSCI.3684-10.2011). *Journal of Neuroscience*, 31(8), 2906–2915. <a class="ref-back" href="#cite-23" aria-label="Volver al texto">&#8617;</a>
22. {:#ref-22} Jain, S., & Huth, A. G. (2018). [Incorporating context into language encoding models for fMRI](https://doi.org/10.1101/327601). *NeurIPS 2018*. <a class="ref-back" href="#cite-24" aria-label="Volver al texto">&#8617;</a>
23. {:#ref-23} Antonello, R., Vaidya, A., & Huth, A. G. (2023). [Scaling laws for language encoding models in fMRI](https://arxiv.org/abs/2305.11863). *NeurIPS 2023*. <a class="ref-back" href="#cite-25" aria-label="Volver al texto">&#8617;</a>
24. {:#ref-24} Qwen Team (2024). [Qwen2.5 technical report](https://arxiv.org/abs/2412.15115). *arXiv*. Pesos: [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B), Apache 2.0.
{: .tfs-refs}

{% endraw %}
