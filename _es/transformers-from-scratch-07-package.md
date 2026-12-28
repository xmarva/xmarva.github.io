---
layout: post
lang: es
permalink: /es/blog/2026/transformers-from-scratch-07-package/
title: "De un notebook a un paquete de Python"
date: 2025-11-04 16:00:00
last_updated: 2026-11-02
description: "El traductor sale del notebook y se convierte en un paquete que cualquiera puede instalar, con comando, pruebas, CI y una ficha que dice qué no sabe hacer."
tags: [transformers-from-scratch, python-packaging, pytest, github-actions, mlops]
categories: machine-learning
thumbnail: /assets/posts/tfs/07/es/cover.png
og_image: https://modelsofmind.com/assets/posts/tfs/07/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Transformers desde cero hasta producción</strong> · lección 7 de 10 · <a href="/teaching/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformers-from-scratch-07-package-tests-ci">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformers-from-scratch/blob/main/notebooks/colab/07_package.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformers-from-scratch">código en GitHub</a></p>

En 2019 un equipo de la Universidad Federal Fluminense, en Brasil, reunió más de un millón de notebooks de Jupyter publicados en GitHub y trató de ejecutarlos. De los 863 878 que pudo poner a prueba, el 24% llegó al final sin errores y el 4% dio los mismos resultados que su autor había guardado<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Pimentel, J. F., Murta, L., Braganholo, V., Freire, J. (2019). A Large-scale Study about Quality and Reproducibility of Jupyter Notebooks. MSR. 1,159,166 notebooks; 24.11% ran without errors, 4.03% reproduced.">1</a>]</sup>.

A los demás les faltaba un archivo, o pedían una versión de alguna biblioteca que ya no existe, o sus celdas se habían ejecutado en un orden que nadie anotó.

Nuestras seis lecciones también son notebooks. Funcionan, porque la integración continua (CI) del curso las ejecuta con cada cambio, pero intente *usar* lo que se construye en ellas.

Para traducir una sola frase con el modelo de la lección 6 hacen falta la clase del modelo, que está en las lecciones 2 y 5, la búsqueda en haz de la 3, el tokenizador adecuado, la configuración adecuada y las celdas que unen todas esas piezas, ejecutadas en el orden correcto.

Para traducir un archivo hay que copiar todo eso en un script. Y si la actualización de una biblioteca lo rompe, usted no se entera hasta que alguien se queja.

(El paquete `tfs`, que instalan las lecciones, contiene esas piezas, pero tampoco es un producto. Incluye todas las opciones de los experimentos y el código de los gráficos, y le faltan una función que cargue el modelo, un comando y una descripción de lo que el modelo sabe hacer y lo que no.)

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/07/es/hero-light.png" width="760" alt="De qué está hecho el paquete perevod, en líneas de código. El modelo y la decodificación ocupan un tercio; el resto son la interfaz que usa la gente, las pruebas, el empaquetado y la CI" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/07/es/hero-dark.png" width="760" alt="De qué está hecho el paquete perevod, en líneas de código. El modelo y la decodificación ocupan un tercio; el resto son la interfaz que usa la gente, las pruebas, el empaquetado y la CI" loading="lazy">

En esta lección el modelo se convierte en **perevod**, un paquete que cualquiera puede instalar con un solo comando y usar desde Python o desde la terminal. Tendrá pruebas que se ejecutan con cada cambio y una ficha que dice con franqueza lo que el modelo no sabe hacer.

La figura mide el paquete en líneas de código, contadas en los archivos ya terminados. El modelo y la decodificación son la parte menor. [Sculley et al. (2015)](https://proceedings.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) dibujaron lo mismo para sistemas enteros de machine learning, con el modelo como «la pequeña caja negra del centro».

**Qué vamos a hacer**

1. Abrir un paquete de verdad y el repositorio de un modelo de verdad, y ver qué hace falta para que el primero se pueda instalar y el segundo se pueda encontrar.
2. Pasar el modelo a un paquete con la estructura src, un `pyproject.toml`, configuraciones que rechazan los valores erróneos,
   una API de Python de dos líneas y un comando para la terminal.
3. Escribir pruebas de cuatro clases, introducir diez errores a propósito para ver cuáles detecta cada una y corregir las pruebas que los dejen pasar.
4. Montar la CI en GitHub Actions y repetir aquí, paso a paso, su comprobación del wheel, que es el archivo que se instala.
5. Medir lo que el modelo no sabe hacer y ponerlo por escrito en su ficha.

**Qué hace falta**: una CPU. Lo único que se entrena en esta lección es un modelo de juguete de veinte palabras para las pruebas, así que bastan las sesiones gratuitas de CPU de Kaggle y la cuota de GPU queda intacta.

Se descarga el modelo de la lección 6 (40 MB), y el notebook tarda alrededor de media hora. La mayor parte se va en la sección 11, donde el conjunto completo de pruebas se ejecuta veinte veces.

El token de [Hugging Face](https://huggingface.co), guardado como secreto `HF_TOKEN`, es opcional. Con él, y con su nombre de usuario en la variable de entorno `TFS_HUB_USER`, la última sección publica en su cuenta una copia del modelo y de la ficha.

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
import ast
import json
import os
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

if importlib.util.find_spec("sacrebleu") is None:  # Kaggle has it, Colab may not
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "sacrebleu"])
import sacrebleu
```

## 1. Cómo es por dentro un paquete instalable
{: id="1-what-an-installable-package-looks-like"}

Empecemos por algo que ya funciona. En la lección 4 instaló sacreBLEU con `pip install sacrebleu` y después escribió `sacrebleu` en la terminal. Detrás de cada uno de esos dos pasos hay un mecanismo que conviene haber visto al menos una vez.

Lo que descarga pip es un **wheel**, un archivo zip de estructura fija cuyo nombre indica el paquete, la versión y las plataformas en las que funciona. Este es el de sacreBLEU, descargado directamente de PyPI:

```python
SACREBLEU_VERSION = "2.5.1"
PYPI_URL = f"https://pypi.org/pypi/sacrebleu/{SACREBLEU_VERSION}/json"
with urllib.request.urlopen(PYPI_URL) as f:
    release = json.load(f)
for item in release["urls"]:
    if item["filename"].endswith(".whl"):
        wheel_url, wheel_name = item["url"], item["filename"]
wheel_path = WORK_DIR / wheel_name
urllib.request.urlretrieve(wheel_url, wheel_path)

archive = zipfile.ZipFile(wheel_path)
size = wheel_path.stat().st_size / 1000
print(wheel_name, f"{size:.0f} kB,", len(archive.namelist()), "files")
for name in archive.namelist():
    if ".dist-info/" in name:
        print(name)
```

<pre class="tfs-printed" markdown="0"><code>sacrebleu-2.5.1-py3-none-any.whl 104 kB, 41 files
sacrebleu-2.5.1.dist-info/LICENSE.txt
sacrebleu-2.5.1.dist-info/METADATA
sacrebleu-2.5.1.dist-info/WHEEL
sacrebleu-2.5.1.dist-info/entry_points.txt
sacrebleu-2.5.1.dist-info/top_level.txt
sacrebleu-2.5.1.dist-info/RECORD</code></pre>

El nombre termina en `py3-none-any`: sirve cualquier Python 3, no hay código compilado y la plataforma da igual. Además del código, el zip contiene una carpeta con archivos *sobre* el código. En `METADATA`, pip lee qué dependencias tiene que instalar:

```python
dist_info = next(name for name in archive.namelist() if ".dist-info/" in name).split("/")[0]
metadata = archive.read(f"{dist_info}/METADATA").decode()
for line in metadata.splitlines():
    if line.startswith(("Name:", "Version:", "Requires-Python:", "Requires-Dist:")):
        print(line)
print()
print(archive.read(f"{dist_info}/entry_points.txt").decode())
```

<pre class="tfs-printed" markdown="0"><code>Name: sacrebleu
Version: 2.5.1
Requires-Python: &gt;=3.8
Requires-Dist: portalocker
Requires-Dist: regex
Requires-Dist: tabulate&gt;=0.8.9
Requires-Dist: numpy&gt;=1.17
Requires-Dist: colorama
Requires-Dist: lxml
Requires-Dist: wheel; extra == &quot;dev&quot;
Requires-Dist: pytest; extra == &quot;dev&quot;
Requires-Dist: mypy; extra == &quot;dev&quot;
Requires-Dist: types-tabulate; extra == &quot;dev&quot;
Requires-Dist: lxml-stubs; extra == &quot;dev&quot;
Requires-Dist: setuptools; extra == &quot;dev&quot;
Requires-Dist: mecab-python3&lt;2.0.0,&gt;=1.0.9; extra == &quot;ja&quot;
Requires-Dist: ipadic&lt;2.0,&gt;=1.0; extra == &quot;ja&quot;
Requires-Dist: mecab-ko&lt;=1.0.1,&gt;=1.0.0; extra == &quot;ko&quot;
Requires-Dist: mecab-ko-dic&lt;2.0,&gt;=1.0; extra == &quot;ko&quot;

[console_scripts]
sacrebleu = sacrebleu.sacrebleu:main</code></pre>

Y de `entry_points.txt` sale el comando `sacrebleu`. Nadie escribió un script llamado `sacrebleu`. Fue pip quien leyó la línea `sacrebleu = sacrebleu.sacrebleu:main` y generó un programa diminuto que importa esa función y la llama. `RECORD` enumera todos los archivos con su hash; con él se sabe qué hay que borrar al desinstalar y si algún archivo ha cambiado.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/07/es/wheel-light.png" width="760" alt="El wheel de sacreBLEU por dentro. Es un zip con los archivos de Python del paquete y una carpeta dist-info (METADATA, entry_points.txt, RECORD, WHEEL y otros). pip copia el paquete en site-packages, instala las dependencias que enumera METADATA y, a partir de entry_points.txt, crea el comando sacrebleu" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/07/es/wheel-dark.png" width="760" alt="El wheel de sacreBLEU por dentro. Es un zip con los archivos de Python del paquete y una carpeta dist-info (METADATA, entry_points.txt, RECORD, WHEEL y otros). pip copia el paquete en site-packages, instala las dependencias que enumera METADATA y, a partir de entry_points.txt, crea el comando sacrebleu" loading="lazy">

Con los modelos pasa lo mismo. Los pesos no sirven de nada sin el código que los ejecuta, el tokenizador y los ajustes. En el Hub de Hugging Face, opus-mt, el modelo al que intentamos alcanzar desde la lección 4, guarda todo lo necesario en un solo repositorio. Compárelo con el nuestro:

```python
def repo_files(repo_id):
    rows = []
    for item in HfApi().model_info(repo_id, files_metadata=True).siblings:
        if not item.rfilename.startswith("."):
            rows.append({"repository": repo_id, "file": item.rfilename,
                         "kB": round(item.size / 1000)})
    return rows


rows = repo_files("Helsinki-NLP/opus-mt-en-ru")
rows += repo_files("xmarva/tfs-transformer-en-ru-tuned")
display(table(pd.DataFrame(rows)))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">repository</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">file</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">kB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Helsinki-NLP/opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">README.md</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Helsinki-NLP/opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">config.json</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Helsinki-NLP/opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">generation_config.json</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Helsinki-NLP/opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">pytorch_model.bin</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">306,992</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Helsinki-NLP/opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">rust_model.ot</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">563,075</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Helsinki-NLP/opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">source.spm</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">803</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Helsinki-NLP/opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">target.spm</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,080</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Helsinki-NLP/opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">tf_model.h5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">307,476</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Helsinki-NLP/opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">tokenizer_config.json</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Helsinki-NLP/opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vocab.json</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,602</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">xmarva/tfs-transformer-en-ru-tuned</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">README.md</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">xmarva/tfs-transformer-en-ru-tuned</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">config.json</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">xmarva/tfs-transformer-en-ru-tuned</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">model.safetensors</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">38,453</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">xmarva/tfs-transformer-en-ru-tuned</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">training.json</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr></tbody></table></div>

Para esta lección importan dos diferencias. El repositorio de opus-mt está completo, porque los archivos del tokenizador, la configuración del modelo y los ajustes de generación (`generation_config.json`) están junto a los pesos.

El nuestro tiene el tokenizador en otro repositorio y no dice en ninguna parte en cuál. La otra diferencia está en los `README.md`. En el Hub, el README es la **ficha del modelo** (model card), la página que la gente lee antes de fiarse de un modelo:

```python
for repo_id in ["Helsinki-NLP/opus-mt-en-ru", "xmarva/tfs-transformer-en-ru-tuned"]:
    card_text = Path(hf_hub_download(repo_id, "README.md")).read_text(encoding="utf-8")
    print(f"--- {repo_id}: {len(card_text.splitlines())} lines")
    print("\n".join(card_text.splitlines()[:14]))
    print()
```

<pre class="tfs-printed" markdown="0"><code>--- Helsinki-NLP/opus-mt-en-ru: 32 lines
---
tags:
- translation
license: apache-2.0
---

### opus-mt-en-ru

* source languages: en
* target languages: ru
*  OPUS readme: [en-ru](https://github.com/Helsinki-NLP/OPUS-MT-train/blob/master/models/en-ru/README.md)

*  dataset: opus
* model: transformer-align

--- xmarva/tfs-transformer-en-ru-tuned: 14 lines
---
license: cc-by-2.0
language: [en, ru]
tags: [translation, transformer]
datasets: [xmarva/tfs-tatoeba-en-ru]
---
# A small English→Russian Transformer, tuned

Built in lesson 6 of the course &quot;Transformers: from scratch to production&quot;:
https://github.com/mlsamurai/transformers-from-scratch

- lesson 5&#x27;s model (pre-norm, RMSNorm, SwiGLU, RoPE), hyperparameters from a search
- the training hyperparameters: training.json
- best validation cross-entropy: 0.992</code></pre>

El bloque que queda entre las líneas `---` es YAML y está escrito para las máquinas. De ahí saca el Hub sus filtros de búsqueda por idioma, por licencia o por tarea.

Más abajo, opus-mt enumera sus datos de entrenamiento y da una tabla de resultados; nosotros damos la pérdida de validación. Ninguna de las dos fichas dice para qué sirve el modelo ni dónde falla, y eso es lo que quiere saber quien va a usarlo. La sección 13 responderá a esas preguntas para el nuestro, con cifras.

## 2. El plan
{: id="2-the-plan"}

Todo lo que en los notebooks se hacía a mano tendrá ahora un sitio fijo:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/07/es/plan-light.png" width="760" alt="Adónde va cada parte de los notebooks. El modelo y la decodificación pasan a model.py y decoding.py; los diccionarios de configuración, a config.py; la descarga y la carga, a translator.py. Ejecutar una celda se convierte en el comando perevod; los assert, en pruebas; ejecutar el notebook entero, en un flujo de trabajo de CI, y un README de tres líneas, en una ficha del modelo" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/07/es/plan-dark.png" width="760" alt="Adónde va cada parte de los notebooks. El modelo y la decodificación pasan a model.py y decoding.py; los diccionarios de configuración, a config.py; la descarga y la carga, a translator.py. Ejecutar una celda se convierte en el comando perevod; los assert, en pruebas; ejecutar el notebook entero, en un flujo de trabajo de CI, y un README de tres líneas, en una ficha del modelo" loading="lazy">

El paquete se llama **perevod**, «traducción» en ruso, y el nombre tiene además el mérito de estar libre en PyPI. Vive en una carpeta del repositorio del curso, [`perevod/`](https://github.com/mlsamurai/transformers-from-scratch/tree/main/perevod), y de ahí lo instalarán las dos lecciones siguientes para servirlo y desplegarlo.

Este notebook vuelve a escribir, uno por uno, todos los archivos del paquete, para que usted los lea. Trabajamos en una carpeta ordenada como el repositorio del curso, con el paquete en `perevod/` y la CI en `.github/`.

```python
REPO = WORK_DIR / "course"
shutil.rmtree(REPO, ignore_errors=True)
for folder in ["perevod/src/perevod", "perevod/tests", ".github/workflows"]:
    (REPO / folder).mkdir(parents=True)
os.chdir(REPO)


def write(path, text):
    Path(path).write_text(text.lstrip("\n"), encoding="utf-8")


print("working in", Path.cwd())
```

<pre class="tfs-printed" markdown="0"><code>working in /kaggle/working/tfs/course</code></pre>

Los archivos de Python se escriben con `%%writefile`, que guarda la celda en un archivo en vez de ejecutarla. Con `-a` la añade al final, y así un módulo largo puede llegar repartido en varias celdas cortas. Para los pocos archivos que no son de Python está la pequeña función `write`, definida aquí arriba.

## 3. La estructura src
{: id="3-the-src-layout"}

Lo primero es decidir dónde va el código. Hay dos estructuras habituales. En la **estructura plana** (flat layout), la carpeta del paquete está en la raíz del proyecto, `perevod/perevod/`.

En la **estructura src** (src layout) está un nivel más abajo, `perevod/src/perevod/`. La carpeta adicional parece burocracia, pero evita un accidente muy concreto.

Python busca los módulos en las carpetas de `sys.path`, por orden, y la primera de todas es la carpeta actual.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

En un proyecto con estructura plana, si ejecuta `python -m pytest` desde la carpeta raíz, `import perevod` encontrará el código fuente, que está ahí mismo, y nunca la copia que instaló pip. Las pruebas pasan. Mientras tanto, al paquete que instalan los usuarios puede faltarle un archivo, un módulo o una dependencia, y nada lo indica.
</div>

La [Python Packaging User Guide](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/) lo explica así: «la estructura src ayuda a evitar que se use por accidente la copia del código que está en desarrollo».

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/07/es/import-path-light.png" width="760" alt="Dónde encuentra Python el paquete perevod cuando pytest se ejecuta en la carpeta del proyecto. La carpeta actual es la primera de la lista de búsqueda. En la estructura plana contiene la propia carpeta perevod/, así que las pruebas importan el código fuente y nunca la copia instalada. En la estructura src el código está en src/, que no figura en la lista, y las pruebas importan lo que instaló pip" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/07/es/import-path-dark.png" width="760" alt="Dónde encuentra Python el paquete perevod cuando pytest se ejecuta en la carpeta del proyecto. La carpeta actual es la primera de la lista de búsqueda. En la estructura plana contiene la propia carpeta perevod/, así que las pruebas importan el código fuente y nunca la copia instalada. En la estructura src el código está en src/, que no figura en la lista, y las pruebas importan lo que instaló pip" loading="lazy">

En un comando `python -c`, la carpeta actual es lo primero que mira Python, y aparece como una cadena vacía al principio de `sys.path`. También la pone en primer lugar `python -m`, que es como esta lección ejecuta pytest:

```python
first = subprocess.run([sys.executable, "-c", "import sys; print(repr(sys.path[0]))"],
                       capture_output=True, text=True).stdout.strip()
print("sys.path[0] when Python runs a command:", first)
```

<pre class="tfs-printed" markdown="0"><code>sys.path[0] when Python runs a command: &#x27;&#x27;</code></pre>

La cadena vacía significa «la carpeta actual». La estructura src exige a cambio una costumbre, la de instalar el paquete antes de ejecutar sus pruebas, como harán los usuarios. Así lo haremos.

## 4. La descripción del paquete en pyproject.toml
{: id="4-pyprojecttoml-what-the-package-is-and-what-it-needs"}

Un solo archivo describe el paquete para todas las herramientas, desde pip y el backend que lo construye hasta pytest y ruff. El formato está normalizado (la tabla `[project]` nació en el [PEP 621](https://peps.python.org/pep-0621/) y hoy se mantiene en la [especificación de pyproject.toml](https://packaging.python.org/en/latest/specifications/pyproject-toml/)), así que el mismo archivo vale para cualquier backend.

```python
write("perevod/pyproject.toml", """
[project]
name = "perevod"
version = "0.1.0"
description = "English-to-Russian translation with a small Transformer built from scratch"
readme = "README.md"
license = "MIT"
requires-python = ">=3.10"
dependencies = [
    "torch>=2.1",
    "tokenizers>=0.15",
    "huggingface_hub>=0.20",
    "safetensors>=0.4",
]

[project.optional-dependencies]
test = ["pytest>=8", "ruff>=0.6", "sacrebleu>=2.4", "pandas>=2.0", "pyarrow>=14"]

[project.scripts]
perevod = "perevod.cli:main"

[project.urls]
Source = "https://github.com/mlsamurai/transformers-from-scratch/tree/main/perevod"
Model = "https://huggingface.co/xmarva/perevod-en-ru"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.pytest.ini_options]
markers = ["slow: downloads the published model and translates real sentences"]

[tool.ruff]
line-length = 92  # what a notebook cell shows: lesson 7 writes these files in its cells
""")
```

Vayamos tabla por tabla.

`[project]` contiene los metadatos que acabarán en el `METADATA` del wheel, el mismo archivo que acabamos de leer en el wheel de sacreBLEU. `requires-python` es una promesa, y la CI la pondrá a prueba con la versión más antigua de las prometidas.

Las dependencias tienen límite inferior y, a propósito, ninguno superior. perevod es una biblioteca que otras personas instalan junto a sus propios paquetes, y con una versión fija, como `torch==2.5.1`, no podría convivir con ningún paquete que necesite otra.

Una aplicación, como el servidor de la lección 8, es el caso contrario. Fija todas las versiones en un archivo de bloqueo (lock file) para funcionar mañana igual que hoy.

`[project.optional-dependencies]` añade lo que solo necesitan los desarrolladores, y se instala con `pip install -e ".[test]"` desde la carpeta del proyecto (la `-e` se explica en la sección 9). `[project.scripts]` es nuestro `entry_points.txt` y le pide a pip que cree un comando `perevod` que llame a `main`, en `perevod/cli.py`. Con ese mismo mecanismo se creó `sacrebleu`.

`[build-system]` nombra la herramienta que convierte la carpeta en un wheel; hatchling encuentra `src/perevod` por su cuenta. Las dos últimas tablas configuran pytest y ruff, para que nadie tenga que acordarse de sus opciones.

Falta el README, que PyPI y GitHub muestran en la página del paquete:

````python
write("perevod/README.md", """
# perevod

English-to-Russian translation with the small Transformer built in the course
[Transformers: from scratch to production][course]. The model and its card are on the
Hugging Face Hub: [xmarva/perevod-en-ru](https://huggingface.co/xmarva/perevod-en-ru).

```bash
REPO=https://github.com/mlsamurai/transformers-from-scratch
pip install "perevod @ git+$REPO#subdirectory=perevod"
perevod "I think, therefore I am."
perevod --beam-size 1 < sentences.txt > translations.txt
```

```python
from perevod import Translator

translator = Translator.from_pretrained()
translator(["The doctor will see you now.", "Tom is reading."])
```

The model was trained on short everyday sentences from Tatoeba. Read its model card before
trusting it with anything else.

Tests: `pip install -e ".[test]"`, then `pytest -m "not slow"` (seconds, offline) or
`pytest` (downloads the model).

[course]: https://github.com/mlsamurai/transformers-from-scratch
""")
````

## 5. El código del modelo, reducido a lo que se publica
{: id="5-the-model-code-cut-down-to-what-we-ship"}

El modelo es el código de las lecciones 2 y 5, que en los notebooks tiene tres opciones. La primera elige entre el diseño de 2017 y la normalización previa (pre-norm), con LayerNorm o con RMSNorm; la segunda, entre ReLU y SwiGLU; la tercera, entre sinusoides y RoPE. Hacían falta para los experimentos de la lección 5.

El paquete contiene un solo modelo, y cada opción que conservara sería un camino más, que los usuarios podrían tomar y que las pruebas tendrían que cubrir. Por eso perevod se queda solo con el diseño del modelo publicado. El módulo se reduce casi a la mitad, y la sección 6 muestra un error que esas opciones escondían.

Usted ya ha leído este código, así que aquí aparece en cinco celdas, sin más explicación que sus propios comentarios. Primero, las posiciones rotatorias, como en la lección 5:

```python
%%writefile perevod/src/perevod/model.py
# The encoder-decoder Transformer of lessons 2 and 5, with only the design the published
# model uses: pre-norm with RMSNorm, SwiGLU, RoPE. The parameter names are the lessons', so
# lesson 6's weights load as they are.

import math

import torch
import torch.nn.functional as F
from torch import nn


def rope_angles(max_len, d_k, base=10_000):
    theta = base ** (-torch.arange(0, d_k, 2) / d_k)
    positions = torch.arange(max_len)
    return positions[:, None] * theta[None, :]


def apply_rope(x, angles):
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    even, odd = x[..., 0::2], x[..., 1::2]
    rotated = torch.empty_like(x)
    rotated[..., 0::2] = even * cos - odd * sin
    rotated[..., 1::2] = even * sin + odd * cos
    return rotated
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/src/perevod/model.py</code></pre>

```python
%%writefile -a perevod/src/perevod/model.py


class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        x32 = x.float()
        mean_square = x32.pow(2).mean(dim=-1, keepdim=True)
        normed = x32 * torch.rsqrt(mean_square + self.eps)
        return (normed * self.weight).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        width = 8 * round(2 * d_ff / 3 / 8)  # three matrices with the weights of two
        self.w_gate = nn.Linear(d_model, width, bias=False)
        self.w_up = nn.Linear(d_model, width, bias=False)
        self.w_down = nn.Linear(width, d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/model.py</code></pre>

La atención se sigue calculando con `scaled_dot_product_attention`, la función fusionada de PyTorch, que en la lección 5 comparamos con nuestra propia versión. Después vienen los bloques, que ahora siempre son pre-norm:

```python
%%writefile -a perevod/src/perevod/model.py


class Attention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads, self.d_k = n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def split_heads(self, x):
        batch, length, _ = x.shape
        return x.view(batch, length, self.n_heads, self.d_k).transpose(1, 2)

    def forward(self, x_query, x_key_value, mask, angles=None):
        q = self.split_heads(self.w_q(x_query))
        k = self.split_heads(self.w_k(x_key_value))
        v = self.split_heads(self.w_v(x_key_value))
        if angles is not None:  # RoPE in self-attention; cross-attention has no positions
            q, k = apply_rope(q, angles), apply_rope(k, angles)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        batch, _, length, _ = out.shape
        return self.w_o(out.transpose(1, 2).reshape(batch, length, -1))
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/model.py</code></pre>

```python
%%writefile -a perevod/src/perevod/model.py


class Block(nn.Module):
    def __init__(self, config, cross):
        super().__init__()
        self.self_attention = Attention(config.d_model, config.n_heads)
        self.cross_attention = Attention(config.d_model, config.n_heads) if cross else None
        self.feed_forward = SwiGLU(config.d_model, config.d_ff)
        self.norm1, self.norm2 = RMSNorm(config.d_model), RMSNorm(config.d_model)
        if cross:
            self.norm3 = RMSNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, mask, angles, memory=None, memory_mask=None):
        h = self.norm1(x)
        x = x + self.dropout(self.self_attention(h, h, mask, angles))
        if self.cross_attention is None:
            return x + self.dropout(self.feed_forward(self.norm2(x)))
        h = self.norm2(x)
        x = x + self.dropout(self.cross_attention(h, memory, memory_mask))
        return x + self.dropout(self.feed_forward(self.norm3(x)))
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/model.py</code></pre>

```python
%%writefile -a perevod/src/perevod/model.py


class Seq2Seq(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        d_k = config.d_model // config.n_heads
        self.register_buffer("angles", rope_angles(config.max_len, d_k))
        self.encoder = nn.ModuleList([Block(config, False) for _ in range(config.n_layers)])
        self.decoder = nn.ModuleList([Block(config, True) for _ in range(config.n_layers)])
        self.encoder_norm = RMSNorm(config.d_model)
        self.decoder_norm = RMSNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def embed(self, ids):
        return self.dropout(self.embedding(ids) * math.sqrt(self.config.d_model))

    def encode(self, src):
        mask = (src != self.config.pad_id)[:, None, None, :]
        x = self.embed(src)
        for layer in self.encoder:
            x = layer(x, mask, self.angles[: src.shape[1]])
        return self.encoder_norm(x)

    def decode(self, tgt, memory, src):
        length = tgt.shape[1]
        causal = torch.ones(length, length, dtype=torch.bool, device=tgt.device).tril()
        mask = causal[None, None] & (tgt != self.config.pad_id)[:, None, None, :]
        memory_mask = (src != self.config.pad_id)[:, None, None, :]
        x = self.embed(tgt)
        for layer in self.decoder:
            x = layer(x, mask, self.angles[:length], memory, memory_mask)
        return self.decoder_norm(x) @ self.embedding.weight.T

    def forward(self, src, tgt):
        return self.decode(tgt, self.encode(src), src)
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/model.py</code></pre>

Los nombres de los parámetros siguen intactos (`w_q`, `norm1`, `encoder_norm`), porque son las claves de los pesos que publicó la lección 6. Si cambia uno solo, `load_state_dict` rechazará el archivo.

La decodificación, voraz o con búsqueda en haz, es la de la lección 3, hecha por lotes como en la lección 4. Hay un único cambio: si la entrada no cabe en las 256 posiciones del modelo, se recorta. RoPE solo tiene ángulos para 256 posiciones, y en los notebooks una frase más larga provocaba un fallo en el interior del modelo. Un notebook puede fallar; un paquete que alguien llama desde su script no debería.

```python
%%writefile perevod/src/perevod/decoding.py
# Greedy decoding and beam search of lesson 3, batched as in lesson 4, moved here from the
# course's notebooks. One change: a source longer than the model's positions is cut to fit,
# instead of failing inside the model.

import torch


def special_ids(tokenizer):
    pad_id = tokenizer.token_to_id("<pad>")
    return pad_id, tokenizer.token_to_id("<bos>"), tokenizer.token_to_id("<eos>")


def source_ids(tokenizer, sentence, limit):
    return tokenizer.encode(sentence).ids[:limit]


def pad(sequences, pad_id, device):
    longest = max(len(ids) for ids in sequences)
    batch = torch.full((len(sequences), longest), pad_id, device=device)
    for row, ids in enumerate(sequences):
        batch[row, : len(ids)] = torch.tensor(ids, device=device)
    return batch


def batches(sources, batch_size):
    # sentences in batches of similar length, so that little of a batch is padding
    order = sorted(range(len(sources)), key=lambda i: len(sources[i]))
    return [order[start : start + batch_size] for start in range(0, len(order), batch_size)]


def length_penalty(length, alpha=0.6):
    # Wu et al. (2016): ((5 + |y|) / 6) ** alpha
    return ((5 + length) / 6) ** alpha
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/src/perevod/decoding.py</code></pre>

```python
%%writefile -a perevod/src/perevod/decoding.py


@torch.inference_mode()
def greedy(model, tokenizer, sentences, max_tokens=128, batch_size=256):
    model.eval()
    device = next(model.parameters()).device
    pad_id, bos, eos = special_ids(tokenizer)
    sources = []
    for sentence in sentences:
        sources.append(source_ids(tokenizer, sentence, model.config.max_len))
    max_tokens = min(max_tokens, model.config.max_len - 1)
    translations = [None] * len(sentences)
    for indices in batches(sources, batch_size):
        src = pad([sources[i] for i in indices], pad_id, device)
        memory = model.encode(src)
        written = torch.full((len(indices), 1), bos, device=device)
        done = torch.zeros(len(indices), dtype=torch.bool, device=device)
        for _ in range(max_tokens):
            next_ids = model.decode(written, memory, src)[:, -1].argmax(dim=-1)
            next_ids[done] = pad_id  # a finished sentence only collects padding
            written = torch.cat([written, next_ids[:, None]], dim=1)
            done |= next_ids == eos
            if done.all():
                break
        for row, i in enumerate(indices):
            ids = []
            for token_id in written[row, 1:].tolist():
                if token_id in (eos, pad_id):
                    break
                ids.append(token_id)
            translations[i] = tokenizer.decode(ids)
    return translations
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/decoding.py</code></pre>

```python
%%writefile -a perevod/src/perevod/decoding.py


@torch.inference_mode()
def beam_search(model, tokenizer, sentences, beam_size=4, alpha=0.6, max_tokens=128,
                batch_size=64):
    model.eval()
    device = next(model.parameters()).device
    pad_id, bos, eos = special_ids(tokenizer)
    sources = []
    for sentence in sentences:
        sources.append(source_ids(tokenizer, sentence, model.config.max_len))
    max_tokens = min(max_tokens, model.config.max_len - 1)
    translations = [None] * len(sentences)
    for indices in batches(sources, batch_size):
        src = pad([sources[i] for i in indices], pad_id, device)
        memory = model.encode(src)
        # per sentence: a list of (tokens so far, total log-probability)
        beams = [[([bos], 0.0)] for _ in indices]
        finished = [[] for _ in indices]
        active = [True for _ in indices]

        for _ in range(max_tokens):
            rows, owners = [], []
            for k in range(len(indices)):
                if active[k]:
                    for tokens, _ in beams[k]:
                        rows.append(tokens)
                        owners.append(k)
            if not rows:
                break
            owner = torch.tensor(owners, device=device)
            tgt = torch.tensor(rows, device=device)  # all live beams have the same length
            scores = model.decode(tgt, memory[owner], src[owner])[:, -1]
            top = scores.float().log_softmax(dim=-1).topk(beam_size)
            values, ids = top.values.tolist(), top.indices.tolist()

            row = 0
            for k in range(len(indices)):
                if not active[k]:
                    continue
                candidates = []
                for tokens, total in beams[k]:
                    for log_p, token_id in zip(values[row], ids[row], strict=True):
                        candidates.append((tokens + [token_id], total + log_p))
                    row += 1
                candidates.sort(key=lambda candidate: candidate[1], reverse=True)
                beams[k] = []
                for tokens, total in candidates:
                    if tokens[-1] == eos:
                        finished[k].append((tokens, total))
                    else:
                        beams[k].append((tokens, total))
                    if len(beams[k]) == beam_size:
                        break
                if len(finished[k]) >= beam_size:
                    active[k] = False

        for k, i in enumerate(indices):

            def normalized(candidate):
                tokens, total = candidate
                return total / length_penalty(len(tokens) - 1, alpha)  # without <bos>

            best_tokens, _ = max(finished[k] or beams[k], key=normalized)
            translations[i] = tokenizer.decode(best_tokens[1:])  # decode drops <eos>
    return translations
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/decoding.py</code></pre>

## 6. Una configuración que rechaza los valores erróneos
{: id="6-a-config-that-refuses-bad-values"}

La lección 6 guardó los ajustes del modelo en `config.json` como un diccionario corriente, y los notebooks construían el modelo con `Seq2Seq(**config)`. Esto es lo que ocurre cuando alguien escribe `"RoPE"` donde el código espera `"rope"`, con la clase del modelo de la lección 5 y los pesos de la lección 6:

```python
from safetensors.torch import load_file
from tfs import decoding as notebook_decoding
from tfs.modern import Seq2Seq as NotebookSeq2Seq
from tokenizers import Tokenizer

LESSON6 = "xmarva/tfs-transformer-en-ru-tuned"
with open(hf_hub_download(LESSON6, "config.json")) as f:
    lesson6_config = json.load(f)
weights = load_file(hf_hub_download(LESSON6, "model.safetensors"))
TOKENIZER = hf_hub_download("xmarva/tfs-bpe-en-ru-16k", "tokenizer.json")
tokenizer = Tokenizer.from_file(TOKENIZER)

typo_config = dict(lesson6_config, setup={"norm": "rms", "ffn": "swiglu", "pos": "RoPE"})
typo_model = NotebookSeq2Seq(**typo_config)
print(typo_model.load_state_dict(weights))
```

<pre class="tfs-printed" markdown="0"><code>&lt;All keys matched successfully&gt;</code></pre>

Todas las claves coincidieron. El modelo se construyó, los pesos se cargaron y no apareció ningún aviso. Veamos ahora cómo traduce y, al lado, cómo traducen los mismos pesos con la configuración tal como se guardó:

```python
notebook_model = NotebookSeq2Seq(**lesson6_config)
notebook_model.load_state_dict(weights)
probe = ["Do you dream in color?", "Mary has two brothers and a sister.",
         "We don't remember days, we remember moments."]
display(table(pd.DataFrame({
    "English": probe,
    '"pos": "rope"': notebook_decoding.beam_search(notebook_model.eval(), tokenizer, probe),
    '"pos": "RoPE"': notebook_decoding.beam_search(typo_model.eval(), tokenizer, probe),
})))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">&quot;pos&quot;: &quot;rope&quot;</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">&quot;pos&quot;: &quot;RoPE&quot;</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Do you dream in color?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты видишь сны в цвету?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Вы в цветуете? В цветужете во сне? В цветужете во сне?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Mary has two brothers and a sister.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У Мэри два брата и сестра.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У Мэри два брата и две сестры.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">We don&#x27;t remember days, we remember moments.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы не помним несколько дней, а помним мы помним.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы не помним дни, как только дни.</td></tr></tbody></table></div>

El modelo de los notebooks comprueba si `pos == "rope"` para decidir si rota las consultas y las claves, y `"RoPE"` no es igual a `"rope"`. Así que trabaja sin ninguna información sobre el orden de las palabras. Algunas frases salen descompuestas; otras salen en un ruso fluido, pero dicen otra cosa, como la de la hermana que se convirtió en dos.

<p class="flow"><span>«RoPE» en lugar de «rope»</span><span>consultas y claves sin rotar</span><span>el modelo ignora el orden de las palabras</span><span>ningún error, resultado verosímil</span></p>

Es la peor clase de fallo, la que nadie nota. Sin las opciones, este error desaparece, y la configuración añade una segunda línea de defensa: el paquete comprueba los ajustes al leerlos y, si algo no cuadra, se detiene con un mensaje que cita lo que escribió el usuario.

Para eso basta una dataclass congelada de unas pocas líneas, que enumera los campos admitidos, rechaza los desconocidos y comprueba los valores en `__post_init__`, que se ejecuta en cuanto los campos quedan asignados:

```python
%%writefile perevod/src/perevod/config.py
from dataclasses import asdict, dataclass, fields

DESIGN = {"norm": "rms", "ffn": "swiglu", "pos": "rope"}  # the one design perevod runs


def from_dict(cls, data):
    known = []
    for field in fields(cls):
        known.append(field.name)
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown keys {unknown}, known are {known}")
    return cls(**data)


@dataclass(frozen=True)
class ModelConfig:
    setup: dict
    vocab_size: int
    d_model: int = 256
    n_heads: int = 4
    d_ff: int = 1024
    n_layers: int = 3
    dropout: float = 0.1
    pad_id: int = 0
    max_len: int = 256

    def __post_init__(self):
        problems = []
        if self.setup != DESIGN:
            problems.append(f"setup is {self.setup}, but perevod runs {DESIGN} only")
        if self.d_model % self.n_heads != 0:
            problems.append(f"{self.n_heads} heads don't split d_model={self.d_model}")
        elif self.d_model // self.n_heads % 2 != 0:
            problems.append("RoPE rotates pairs of numbers: d_model / n_heads must be even")
        if not 0 <= self.dropout < 1:
            problems.append(f"dropout={self.dropout} is not a probability below 1")
        if problems:
            raise ValueError("ModelConfig: " + "; ".join(problems))

    @classmethod
    def from_dict(cls, data):
        return from_dict(cls, data)

    def to_dict(self):
        return asdict(self)
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/src/perevod/config.py</code></pre>

Los ajustes de la decodificación tienen su propia configuración, como el `generation_config.json` de Hugging Face. La anterior describe el modelo; esta dice cómo se *usa* y se puede cambiar sin volver a entrenar nada:

```python
%%writefile -a perevod/src/perevod/config.py
@dataclass(frozen=True)
class GenerationConfig:
    beam_size: int = 4
    alpha: float = 0.6
    max_tokens: int = 128

    def __post_init__(self):
        if self.beam_size < 1:
            raise ValueError(f"GenerationConfig: beam_size={self.beam_size} is below 1")

    @classmethod
    def from_dict(cls, data):
        return from_dict(cls, data)

    def to_dict(self):
        return asdict(self)
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/config.py</code></pre>

Con `frozen=True` la configuración es de solo lectura una vez creada, y nadie puede cambiarle `n_heads` a un modelo ya construido. El paquete aún no está instalado, pero `config.py` no importa nada nuestro, así que `runpy` puede ejecutar el archivo directamente. Le damos a la clase nueva el error de antes y otros dos:

```python
import runpy

ModelConfig = runpy.run_path("perevod/src/perevod/config.py")["ModelConfig"]
for bad in [typo_config, dict(lesson6_config, n_head=4), dict(lesson6_config, d_model=250)]:
    try:
        ModelConfig.from_dict(bad)
    except ValueError as error:
        print(error)
```

<pre class="tfs-printed" markdown="0"><code>ModelConfig: setup is {&#x27;norm&#x27;: &#x27;rms&#x27;, &#x27;ffn&#x27;: &#x27;swiglu&#x27;, &#x27;pos&#x27;: &#x27;RoPE&#x27;}, but perevod runs {&#x27;norm&#x27;: &#x27;rms&#x27;, &#x27;ffn&#x27;: &#x27;swiglu&#x27;, &#x27;pos&#x27;: &#x27;rope&#x27;} only
ModelConfig: unknown keys [&#x27;n_head&#x27;], known are [&#x27;setup&#x27;, &#x27;vocab_size&#x27;, &#x27;d_model&#x27;, &#x27;n_heads&#x27;, &#x27;d_ff&#x27;, &#x27;n_layers&#x27;, &#x27;dropout&#x27;, &#x27;pad_id&#x27;, &#x27;max_len&#x27;]
ModelConfig: 4 heads don&#x27;t split d_model=250</code></pre>

Unas mayúsculas de más, una letra que falta en una clave y un ancho que no se puede repartir entre las cabezas: cada mensaje señala la línea que hay que corregir.

## 7. Una API pública de dos líneas
{: id="7-the-public-api-two-lines-for-the-user"}

Quien use el paquete no debería necesitar más que esto:

```python
translator = Translator.from_pretrained()
translator("I think, therefore I am.")
```

Detrás de esas dos líneas están las decisiones de esta sección. La primera es de dónde sale el modelo. El paquete lo descarga de un repositorio del Hub y pide una **revisión** concreta, es decir, un commit de ese repositorio.

Sin la revisión se recibe lo que haya hoy en `main`, y el día en que alguien suba unos pesos mejores, todos los usuarios del paquete empezarán a recibir otras traducciones sin que nadie les avise.

Con la revisión fijada, un modelo nuevo solo les llega con una versión nueva del paquete, probada con ese modelo. Hugging Face pide para esto el hash completo, de 40 caracteres<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Hugging Face: model cards and their metadata, downloading at a revision.">2</a>]</sup>.

```python
%%writefile perevod/src/perevod/translator.py
import json
import warnings
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from tokenizers import Tokenizer

from . import decoding
from .config import GenerationConfig, ModelConfig
from .model import Seq2Seq

MODEL = "xmarva/perevod-en-ru"
REVISION = "4abc0d63e862ca99d2bd99cd1007e4a9fe47c358"  # tested with this commit
FILES = ["config.json", "generation_config.json", "model.safetensors", "tokenizer.json"]


class Translator:
    """Translates English into Russian with the course's Transformer.

    >>> translator = Translator.from_pretrained()
    >>> translator("I think, therefore I am.")
    """

    def __init__(self, model, tokenizer, generation):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.generation = generation
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/src/perevod/translator.py</code></pre>

El repositorio `xmarva/perevod-en-ru` es el modelo de la lección 6 empaquetado a la manera de opus-mt, con la configuración, los ajustes de generación, los pesos y el tokenizador en un mismo sitio y en un mismo commit. En la sección 14 se verá cómo se hizo.

El modelo se puede cargar de un repositorio o de una carpeta local. La carpeta importa más de lo que parece, porque gracias a ella las pruebas pueden construir en el disco un modelo de juguete y cargarlo con el mismo código que ejecutan los usuarios, sin conexión a la red.

```python
%%writefile -a perevod/src/perevod/translator.py

    @classmethod
    def from_pretrained(cls, model=MODEL, revision=None, device=None):
        """Load a model from a Hugging Face repository or from a local directory.

        The default model comes at the revision this version of perevod was tested with.
        """
        if model == MODEL and revision is None:
            revision = REVISION
        path = Path(model)
        if not path.is_dir():
            path = Path(snapshot_download(model, revision=revision, allow_patterns=FILES))
        config = ModelConfig.from_dict(json.loads((path / "config.json").read_text()))
        settings = json.loads((path / "generation_config.json").read_text())
        network = Seq2Seq(config)
        network.load_state_dict(load_file(path / "model.safetensors"))
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        return cls(network.to(device), tokenizer, GenerationConfig.from_dict(settings))
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/translator.py</code></pre>

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

`model.eval()` desactiva el dropout. Olvidarlo es el error más común en el código de inferencia, y entonces el modelo traduce la misma frase de una manera distinta cada vez. En la sección 11 lo introduciremos a propósito para ver qué prueba lo detecta.
</div>

Queda la traducción en sí. Si recibe una cadena, el paquete devuelve una cadena; si recibe una lista, devuelve una lista. Y hay una entrada que recibe un trato especial, la cadena vacía. Fíjese en lo que hace con ella la decodificación de los notebooks, primero cuando va sola:

```python
try:
    notebook_decoding.beam_search(notebook_model, tokenizer, [""])
except RuntimeError as error:
    print("RuntimeError:", str(error)[:90])
```

<pre class="tfs-printed" markdown="0"><code>RuntimeError: cannot reshape tensor of 0 elements into shape [1, 0, -1] because the unspecified dimensio</code></pre>

Un tensor de cero tokens no admite uno de los cambios de forma que hace la atención, y el programa falla. Ahora la misma cadena en un lote, junto a una frase de verdad, para que el relleno le dé alguna longitud:

```python
pair = ["", "Nobody understands me."]
print(notebook_decoding.beam_search(notebook_model, tokenizer, pair))
```

<pre class="tfs-printed" markdown="0"><code>[&#x27;Точно так вышло, что всё равно что есть.&#x27;, &#x27;Никто меня не понимает.&#x27;]</code></pre>

Esta vez no hay fallo. No había nada que traducir, y el modelo ha escrito una frase. Nunca ha visto una entrada vacía, y un decodificador siempre produce *algo*; en traducción automática, un resultado así se llama alucinación.

Es decir, la misma entrada hace fallar el programa o devuelve un texto inventado según las frases que la acompañen en el lote, y ese es más o menos el peor contrato que puede ofrecer una función. El paquete contesta a una entrada vacía con una traducción vacía, sin preguntar al modelo, y convierte en un solo espacio los espacios repetidos y los saltos de línea, que el modelo tampoco ha visto nunca:

```python
%%writefile -a perevod/src/perevod/translator.py

    def translate(self, texts, beam_size=None):
        """Translate a string or a list of strings; beam_size=1 is greedy decoding."""
        single = isinstance(texts, str)
        if single:
            texts = [texts]
        cleaned = []
        for text in texts:
            cleaned.append(self.clean(text))
        # an empty input has an empty translation: the model never sees it
        to_translate = [text for text in cleaned if text]
        done = iter(self.decode(to_translate, beam_size or self.generation.beam_size))
        translations = []
        for text in cleaned:
            translations.append(next(done) if text else "")
        return translations[0] if single else translations

    __call__ = translate

    def clean(self, text):
        text = " ".join(text.split())  # line breaks and runs of spaces become one space
        limit = self.model.config.max_len
        if len(self.tokenizer.encode(text).ids) > limit:
            warnings.warn(f"input longer than {limit} tokens is cut to fit", stacklevel=3)
        return text

    def decode(self, sentences, beam_size):
        settings = self.generation
        if beam_size == 1:
            return decoding.greedy(self.model, self.tokenizer, sentences,
                                   settings.max_tokens)
        return decoding.beam_search(self.model, self.tokenizer, sentences, beam_size,
                                    settings.alpha, settings.max_tokens)
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/translator.py</code></pre>

Una entrada demasiado larga se corta, pero con una advertencia. Cortarla en silencio sería peor que fallar, porque el usuario recibiría media traducción sin saber por qué.

El último archivo de Python del paquete es su `__init__.py`. Fija la versión y hace que `from perevod import Translator` funcione sin que un simple `import perevod` cargue PyTorch. La función `__getattr__` del módulo<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: PEP 621 (project metadata), PEP 517 (build backends), PEP 562 (module getattr).">3</a>]</sup> solo se llama cuando alguien pide un nombre que el módulo no tiene, de modo que `Translator`, y con él PyTorch, se carga la primera vez que hace falta. La sección 9 mide lo que se gana con ese truco.

```python
%%writefile perevod/src/perevod/__init__.py
__version__ = "0.1.0"


def __getattr__(name):
    # `import perevod` stays light, so that --help and --version answer at once;
    # PyTorch is loaded only when someone asks for the translator
    if name == "Translator":
        from .translator import Translator

        return Translator
    raise AttributeError(f"module 'perevod' has no attribute {name!r}")
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/src/perevod/__init__.py</code></pre>

## 8. La línea de comandos
{: id="8-a-command-line"}

Una función es para quien programa en Python. Un comando es para todos los demás, incluidos los otros programas: scripts de la shell, tareas de cron, procesos encadenados. El nuestro sigue las convenciones más antiguas de la terminal.

Cada argumento es una frase. Sin argumentos, el comando lee líneas de la entrada estándar y escribe una traducción por línea, y así, con `perevod < in.txt > out.txt`, la línea 17 de la salida corresponde a la línea 17 de la entrada, aunque la 17 esté vacía.

```python
%%writefile perevod/src/perevod/cli.py
import argparse
import sys

from . import __version__


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="perevod",
        description="Translate English into Russian, one line per argument, or, "
        "without arguments, one line per line of the standard input.",
    )
    parser.add_argument("text", nargs="*", help="sentences to translate")
    parser.add_argument("--beam-size", type=int, help="1 is greedy decoding")
    parser.add_argument("--model", help="a Hugging Face repository or a local directory")
    parser.add_argument("--revision", help="a branch, tag or commit of the repository")
    parser.add_argument("--device", help="cpu or cuda (default: cuda when there is one)")
    parser.add_argument("--version", action="version", version=f"perevod {__version__}")
    args = parser.parse_args(argv)

    texts = args.text
    if not texts:
        texts = [line.rstrip("\n") for line in sys.stdin]

    from .translator import MODEL, Translator  # PyTorch loads only when there is work to do

    translator = Translator.from_pretrained(args.model or MODEL, args.revision, args.device)
    for translation in translator.translate(texts, beam_size=args.beam_size):
        print(translation)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/src/perevod/cli.py</code></pre>

`argparse` viene en la biblioteca estándar, genera la ayuda de `--help` a partir de las definiciones y comprueba los tipos. Fíjese en dónde se importa el traductor: dentro de `main`, cuando ya se han leído los argumentos.

Gracias a eso y a la carga diferida de `__init__.py`, ni `perevod --help` ni `perevod --version` importan PyTorch. La sección siguiente mide cuánto tiempo se ahorra.

## 9. La instalación y la primera traducción
{: id="9-installing-it-and-the-first-translation"}

Con los archivos en su sitio, el paquete se instala como cualquier otro. Eso sí, evitaremos el modo editable. `pip install -e` instala un puntero a la carpeta del código en lugar de una copia, y los cambios surten efecto sin reinstalar nada. Es lo adecuado mientras se trabaja en un paquete, y así lo instala la tarea de pruebas de la CI.

Pero en modo editable lo que pip ha instalado *es* la carpeta del código, y si al wheel le falta un archivo, el fallo pasa inadvertido. Eso solo lo descubre una tarea que instale el wheel ya construido. Aquí queremos que el notebook use lo mismo que recibiría un usuario, una copia.

```python
!{sys.executable} -m pip install -q ./perevod
importlib.invalidate_caches()  # this Python started before perevod existed

import perevod
from perevod import Translator

print("perevod", perevod.__version__, "from", Path(perevod.__file__).parent)
```

<pre class="tfs-printed" markdown="0"><code>  Installing build dependencies ... done
  Getting requirements to build wheel ... done
  Preparing metadata (pyproject.toml) ... done
  Building wheel for perevod (pyproject.toml) ... done
perevod 0.1.0 from /usr/local/lib/python3.13/dist-packages/perevod</code></pre>

La ruta demuestra que Python no ha tomado el paquete de nuestra carpeta: está en site-packages, que en este sistema se llama dist-packages. Y ahora las dos líneas:

```python
translator = Translator.from_pretrained(device="cpu")
translator("I think, therefore I am.")
```

<pre class="tfs-printed" markdown="0"><code>&#x27;Я думаю, поэтому я есть.&#x27;</code></pre>

Antes de seguir, una comprobación que importa más que cualquier prueba que vayamos a escribir. El paquete tiene que traducir exactamente igual que los notebooks. Mover código es un cambio como cualquier otro, y una refactorización que altera el resultado es un error. Comparamos el código de la lección 6, sin tocar, con el paquete en unas cuantas frases:

```python
sentences = ["Do you dream in color?", "Nobody understands me.",
             "I've been learning Russian for three years.", "Where can I buy a dictionary?",
             "Tom is reading a book about the brain."]
from_notebooks = notebook_decoding.beam_search(notebook_model, tokenizer, sentences)
from_package = translator(sentences)
display(table(pd.DataFrame({"English": sentences, "perevod": from_package})))
assert from_package == from_notebooks
print("the package translates exactly like the notebook code")
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">perevod</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Do you dream in color?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты видишь сны в цвету?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Nobody understands me.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Никто меня не понимает.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I&#x27;ve been learning Russian for three years.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я уже три года учу русский язык.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Where can I buy a dictionary?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Где я могу купить словарь?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom is reading a book about the brain.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том читает книгу о мозге.</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>the package translates exactly like the notebook code</code></pre>

Ahora, el comando. Cada línea de abajo es un proceso de Python nuevo, como cuando se lanza desde la terminal, y el tiempo es el mejor de tres ejecuciones:

```python
def seconds(command, repeats=3):
    fastest = None
    for _ in range(repeats):
        start = time.perf_counter()
        subprocess.run(command, capture_output=True, check=True)
        took = time.perf_counter() - start
        if fastest is None or took < fastest:
            fastest = took
    return fastest


PEREVOD = shutil.which("perevod")
LOAD = "from perevod import Translator; Translator.from_pretrained(device='cpu')"
startup = {
    "import perevod": seconds([sys.executable, "-c", "import perevod"]),
    "perevod --version": seconds([PEREVOD, "--version"]),
    "import torch": seconds([sys.executable, "-c", "import torch"]),
    "import torch, load the model": seconds([sys.executable, "-c", LOAD]),
    "perevod 'Nobody understands me.'": seconds([PEREVOD, "Nobody understands me."]),
}
for command, took in startup.items():
    print(f"{took:.2f} s  {command}")
```

<pre class="tfs-printed" markdown="0"><code>0.09 s  import perevod
0.09 s  perevod --version
2.24 s  import torch
2.97 s  import torch, load the model
3.01 s  perevod &#x27;Nobody understands me.&#x27;</code></pre>

```python
fig, ax = plt.subplots(figsize=(8, 3))
bars = ax.barh(list(startup), list(startup.values()), color=[
    COLORS["data"], COLORS["data"], COLORS["muted"], COLORS["muted"], COLORS["enc"]])
ax.bar_label(bars, fmt="{:.2f} s", padding=4, fontsize=9, color=COLORS["muted"])
ax.invert_yaxis()
ax.set_xlabel("seconds, fastest of three runs")
ax.set_title("Where a command spends its time")
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/07/es/output-01.png" alt="En qué se va el tiempo de un comando. import perevod y perevod --version tardan 0,09 s; import torch, 2,24 s; import torch y cargar el modelo, 2,97 s; perevod &#x27;Nobody understands me.&#x27;, 3,01 s. Las barras dan los segundos de la ejecución más rápida de tres" loading="lazy">

<p class="takeaway" markdown="1">Lo caro es importar PyTorch, que se lleva 2,24 s de los 3,01 s que cuesta traducir una frase.</p>

`perevod --version` y `perevod --help` no lo necesitan, y por eso contestan más o menos en lo que tarda Python en arrancar. Para traducir hay que importar PyTorch y después cargar el modelo. La diferencia entre las dos últimas barras es todo lo que cuesta la traducción en sí.

Cada proceso nuevo vuelve a importar PyTorch y a cargar el modelo, y ese es el argumento a favor del servidor de la próxima lección, que lo carga una sola vez y lo mantiene en memoria.

El comando en acción, con un archivo que tiene una línea vacía en medio:

```python
write("sentences.txt", """
Memory is the diary we all carry about with us.

Mary has two brothers and a sister.
""")
!perevod < sentences.txt > translations.txt
!paste -d '|' sentences.txt translations.txt
```

<pre class="tfs-printed" markdown="0"><code>Memory is the diary we all carry about with us.|Матери — это дневник, который мы все берём с собой.
|
Mary has two brothers and a sister.|У Мэри два брата и сестра.
</code></pre>

Entran tres líneas, salen tres líneas, y la vacía sigue vacía.

## 10. Las pruebas
{: id="10-tests"}

Todas las lecciones de este curso se comprueban a sí mismas con `assert`: la atención frente a la de PyTorch, la decodificación por lotes frente a la de frase en frase. Esas comprobaciones se hacen una vez, cuando alguien ejecuta el notebook. Una prueba es esa misma comprobación, guardada en un archivo. Un programa la repite con cada cambio y avisa si falla.

Con un modelo, lo difícil es decidir qué comprobar. «La traducción es buena» no sirve como prueba. Las que sirven son más modestas, y las hay de cuatro clases:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/07/es/test-kinds-light.png" width="760" alt="Las cuatro clases de pruebas de un paquete con modelo. Las de la configuración y la interfaz no necesitan un modelo de verdad y tardan milisegundos. A las de invariantes les basta un modelo diminuto y aleatorio. Las pruebas patrón pasan una docena de frases por el modelo publicado y detectan cualquier cambio en lo que escribe. El umbral de calidad puntúa el modelo con datos de prueba y detecta si ha empeorado en promedio" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/07/es/test-kinds-dark.png" width="760" alt="Las cuatro clases de pruebas de un paquete con modelo. Las de la configuración y la interfaz no necesitan un modelo de verdad y tardan milisegundos. A las de invariantes les basta un modelo diminuto y aleatorio. Las pruebas patrón pasan una docena de frases por el modelo publicado y detectan cualquier cambio en lo que escribe. El umbral de calidad puntúa el modelo con datos de prueba y detecta si ha empeorado en promedio" loading="lazy">

A las dos primeras no les hace falta un modelo de verdad, y en eso está su fuerza: tardan milisegundos, funcionan sin conexión y se ejecutan con cada push.

La segunda clase es posible gracias a un modelo diminuto y aleatorio, con veinte palabras, dieciséis números por vector y pesos sacados de una semilla fija. Sus traducciones son disparates, y no importa, porque lo que comprueban estas pruebas debe cumplirse con *cualquier* juego de pesos.

pytest tiene pocas reglas. Reúne los archivos llamados `test_*.py`, ejecuta en ellos cada función cuyo nombre empiece por `test_` y da por fallida la que encuentre un `assert` falso o termine con una excepción.

Cada prueba pide por su nombre, como argumento, lo que necesita. pytest busca en el archivo de la prueba o en `conftest.py` una **fixture** con ese nombre, es decir, una función marcada con `@pytest.fixture`, la llama y le pasa el resultado a la prueba.

Con `scope="session"`, la fixture se construye una sola vez para toda la ejecución en lugar de una vez por prueba. `tmp_path_factory`, una de las fixtures que trae pytest, crea carpetas temporales. Este es el modelo diminuto, convertido en fixture:

```python
%%writefile perevod/tests/conftest.py
import json

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

from perevod import Translator
from perevod.config import GenerationConfig, ModelConfig
from perevod.model import Seq2Seq

# a model small enough to build in a millisecond: twenty words, random weights. It
# translates nonsense, which is fine: these tests check what must hold for any weights
SPECIAL = ["<pad>", "<unk>", "<bos>", "<eos>"]
WORDS = SPECIAL + ["i", "think", "therefore", "am", ".", ",", "tom", "reads", "a", "book",
                   "?", "я", "думаю", "том", "читает", "книгу"]
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/tests/conftest.py</code></pre>

```python
%%writefile -a perevod/tests/conftest.py


def tiny_tokenizer():
    vocab = {}
    for token_id, word in enumerate(WORDS):
        vocab[word] = token_id
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.add_special_tokens(SPECIAL)  # so that decoding leaves them out
    tokenizer.normalizer = normalizers.Lowercase()
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return tokenizer
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/tests/conftest.py</code></pre>

```python
%%writefile -a perevod/tests/conftest.py


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-model")
    tiny_tokenizer().save(str(path / "tokenizer.json"))
    config = ModelConfig(setup={"norm": "rms", "ffn": "swiglu", "pos": "rope"},
                         vocab_size=len(WORDS), d_model=16, n_heads=2, d_ff=32, n_layers=2,
                         dropout=0.1, max_len=32)
    torch.manual_seed(0)
    save_file(Seq2Seq(config).state_dict(), path / "model.safetensors")
    (path / "config.json").write_text(json.dumps(config.to_dict()))
    generation = GenerationConfig(beam_size=3, max_tokens=10)
    (path / "generation_config.json").write_text(json.dumps(generation.to_dict()))
    return path


@pytest.fixture
def translator(tiny_dir):
    return Translator.from_pretrained(str(tiny_dir), device="cpu")
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/tests/conftest.py</code></pre>

Las pruebas de la configuración son las más sencillas. Cada una comprueba que se rechaza una clase de valor erróneo y lo dice en su nombre. Un buen nombre de prueba se lee como una afirmación sobre el código, porque cuando una prueba falla lo primero que se ve de ella es el nombre, en rojo.

```python
%%writefile perevod/tests/test_config.py
import pytest

from perevod.config import GenerationConfig, ModelConfig

LLAMA_STYLE = {"norm": "rms", "ffn": "swiglu", "pos": "rope"}


def test_a_typo_in_a_key_is_an_error():
    with pytest.raises(ValueError, match="n_head"):
        ModelConfig.from_dict({"setup": LLAMA_STYLE, "vocab_size": 100, "n_head": 4})


def test_another_design_is_an_error():
    with pytest.raises(ValueError, match="setup"):
        ModelConfig(setup={**LLAMA_STYLE, "norm": "layer"}, vocab_size=100)


def test_the_heads_must_split_the_width():
    with pytest.raises(ValueError, match="heads"):
        ModelConfig(setup=LLAMA_STYLE, vocab_size=100, d_model=250, n_heads=4)


def test_a_beam_needs_at_least_one_hypothesis():
    with pytest.raises(ValueError, match="beam_size"):
        GenerationConfig(beam_size=0)


def test_a_config_survives_a_round_trip():
    config = ModelConfig(setup=LLAMA_STYLE, vocab_size=100)
    assert ModelConfig.from_dict(config.to_dict()) == config
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/tests/test_config.py</code></pre>

Las invariantes del modelo son las propiedades con las que lo construimos en la lección 2. Una posición no debe ver los tokens que vienen después: si se cambian los dos últimos tokens de la traducción, las puntuaciones de las tres primeras posiciones deben quedar igual. Y el relleno no debe cambiar nada, así que la misma frase con dos tokens `<pad>` añadidos tiene que recibir las mismas puntuaciones.

```python
%%writefile perevod/tests/test_model.py
import torch

from perevod.config import ModelConfig
from perevod.model import Seq2Seq


def tiny_model():
    torch.manual_seed(0)
    config = ModelConfig(setup={"norm": "rms", "ffn": "swiglu", "pos": "rope"},
                         vocab_size=20, d_model=16, n_heads=2, d_ff=32, n_layers=2,
                         max_len=32)
    return Seq2Seq(config).eval()


def test_a_position_does_not_see_the_tokens_after_it():
    model = tiny_model()
    src = torch.tensor([[5, 6, 7, 8]])
    tgt = torch.tensor([[2, 9, 10, 11, 12]])
    changed = tgt.clone()
    changed[0, 3:] = torch.tensor([13, 14])
    before, after = model(src, tgt), model(src, changed)
    assert torch.allclose(before[0, :3], after[0, :3], atol=1e-6)
    assert not torch.allclose(before[0, 3:], after[0, 3:])


def test_padding_the_source_changes_nothing():
    model = tiny_model()
    src = torch.tensor([[5, 6, 7]])
    padded = torch.tensor([[5, 6, 7, 0, 0]])
    tgt = torch.tensor([[2, 9, 10]])
    assert torch.allclose(model(src, tgt), model(padded, tgt), atol=1e-5)
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/tests/test_model.py</code></pre>

La decodificación tiene sus propias invariantes. Un haz de una sola hipótesis es, por definición, decodificación voraz.

Un lote debe traducir cada frase exactamente igual que si estuviera sola; la lección 4 lo comprobó una vez, y a partir de ahora se comprueba siempre. Y la misma entrada debe dar la misma salida. Esta última prueba es la que detecta un modelo que se quedó en modo de entrenamiento.

```python
%%writefile perevod/tests/test_decoding.py
from perevod import decoding

SENTENCES = ["i think therefore i am .", "tom reads a book", "i am ?", "tom"]


def test_a_beam_of_one_is_greedy_decoding(translator):
    model, tokenizer = translator.model, translator.tokenizer
    greedy = decoding.greedy(model, tokenizer, SENTENCES, max_tokens=10)
    beam = decoding.beam_search(model, tokenizer, SENTENCES, beam_size=1, max_tokens=10)
    assert beam == greedy


def test_a_batch_translates_like_one_sentence_at_a_time(translator):
    alone = []
    for sentence in SENTENCES:
        alone.append(translator.translate(sentence))
    assert translator.translate(SENTENCES) == alone


def test_the_same_input_gives_the_same_translation(translator):
    assert translator.translate(SENTENCES) == translator.translate(SENTENCES)
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/tests/test_decoding.py</code></pre>

Las pruebas del traductor son las promesas de la sección 7, una prueba por promesa:

```python
%%writefile perevod/tests/test_translator.py
import pytest


def test_an_empty_input_has_an_empty_translation(translator):
    assert translator.translate(["", "   ", "tom reads"])[:2] == ["", ""]


def test_a_string_gives_a_string_and_a_list_gives_a_list(translator):
    assert isinstance(translator.translate("tom reads"), str)
    assert isinstance(translator.translate(["tom reads"]), list)


def test_spaces_and_line_breaks_change_nothing(translator):
    expected = translator.translate("tom reads a book")
    assert translator.translate("tom  reads\na book") == expected


def test_a_long_input_is_cut_with_a_warning(translator):
    long_text = " ".join(["tom reads a book ."] * 10)  # 50 tokens, the model has 32 places
    with pytest.warns(UserWarning, match="cut"):
        translation = translator.translate(long_text)
    assert isinstance(translation, str)
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/tests/test_translator.py</code></pre>

La línea de comandos se prueba de dos maneras. Una la ejecuta en un proceso nuevo, como haría un usuario. La otra llama a `main` directamente con la ayuda de dos fixtures de pytest: `capsys` captura lo que se imprime y `monkeypatch` sustituye la entrada estándar mientras dura una prueba. La segunda prueba del archivo vigila que se cumpla lo prometido en la sección 7, que importar perevod no cargue PyTorch.

```python
%%writefile perevod/tests/test_cli.py
import io
import subprocess
import sys

from perevod import __version__
from perevod.cli import main


def run_python(*args):
    command = [sys.executable, *args]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def test_the_version():
    assert run_python("-m", "perevod.cli", "--version") == f"perevod {__version__}"


def test_importing_the_package_does_not_load_pytorch():
    assert run_python("-c", "import sys, perevod; print('torch' in sys.modules)") == "False"


def test_each_argument_gives_one_line(tiny_dir, capsys):
    main(["--model", str(tiny_dir), "--device", "cpu", "tom reads", "i think"])
    assert len(capsys.readouterr().out.splitlines()) == 2


def test_one_line_in_one_line_out(tiny_dir, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO("tom reads\n\ni think\n"))
    main(["--model", str(tiny_dir), "--device", "cpu"])
    lines = capsys.readouterr().out.splitlines()
    # an empty line stays empty: line n of the output is the translation of line n
    assert len(lines) == 3
    assert lines[1] == ""
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/tests/test_cli.py</code></pre>

Todas las pruebas rápidas, juntas:

```python
!cd perevod && {sys.executable} -m pytest -q -m "not slow" -p no:cacheprovider --color=no
```

<pre class="tfs-printed" markdown="0"><code>..................                                                       [100%]
18 passed in 0.80s
</code></pre>

Tardan menos de un segundo, y ninguna usa el modelo de verdad. Las dos clases que quedan sí lo usan.

Una **prueba patrón** (golden test) anota lo que el modelo publicado traduce hoy y falla cuando eso cambia. No afirma que las traducciones sean correctas. Algunas de las nuestras no lo son, y el archivo patrón guarda también los errores.

Lo que detecta es el *cambio*, venga de una biblioteca actualizada, de una refactorización o de otra versión del tokenizador. Cuando el cambio es deliberado, el archivo se actualiza en el mismo commit y el diff muestra todas las traducciones que han variado. Grabamos ahora ese archivo:

```python
GOLDEN = ["I think, therefore I am.", "Do you dream in color?",
          "Tom is reading a book about the brain.", "My doctor said she was tired.",
          "The researcher said she was exhausted.",
          "Language is a dialect with an army and navy.",
          "I've been learning Russian for three years.",
          "We don't remember days, we remember moments.",
          "Mary has two brothers and a sister.", "Where can I buy a dictionary?",
          "Memory is the diary we all carry about with us.", "Nobody understands me."]
golden = {}
for english, russian in zip(GOLDEN, translator(GOLDEN), strict=True):
    golden[english] = russian
Path("perevod/tests/golden.json").write_text(
    json.dumps(golden, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
display(table(pd.DataFrame({"English": list(golden), "perevod": list(golden.values())})))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">perevod</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I think, therefore I am.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я думаю, поэтому я есть.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Do you dream in color?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты видишь сны в цвету?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom is reading a book about the brain.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том читает книгу о мозге.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">My doctor said she was tired.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой врач сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The researcher said she was exhausted.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследование сказала, что она изнурена.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Language is a dialect with an army and navy.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Язык — это диалект с армией и флотом.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I&#x27;ve been learning Russian for three years.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я уже три года учу русский язык.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">We don&#x27;t remember days, we remember moments.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы не помним несколько дней, а помним мы помним.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Mary has two brothers and a sister.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У Мэри два брата и сестра.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Where can I buy a dictionary?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Где я могу купить словарь?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Memory is the diary we all carry about with us.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Матери — это дневник, который мы все берём с собой.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Nobody understands me.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Никто меня не понимает.</td></tr></tbody></table></div>

Lea la columna de la derecha con ojo crítico. La memoria se ha convertido en «Матери» («madres»), y el médico que dijo que *ella* estaba cansada es, en ruso, un hombre. La sección 13 mide los dos tipos de error.

Fuera de un notebook, la celda que graba el archivo se convierte en un pequeño script que vive junto a las pruebas y se ejecuta a mano cuando el cambio es deliberado. Grábelo en una máquina como las que usa la CI. Los cálculos en coma flotante difieren un poco según la CPU, la GPU y la biblioteca matemática, y, cuando dos hipótesis están casi empatadas, la búsqueda en haz puede escoger otra palabra.

El **umbral de calidad** traduce 500 frases de los datos de prueba y falla si el chrF baja de un límite fijado unos puntos por debajo del resultado de hoy. Vigila el promedio, sin comprobar cada frase por separado. Esta prueba y la anterior llevan la marca `slow`, porque descargan el modelo; la ejecución rápida se las salta y la CI las lanza con su propio calendario.

`pytestmark` marca de golpe todas las pruebas de un archivo, y `-m "not slow"` las deja fuera. La marca está registrada en `pyproject.toml` para que pytest la conozca y avise si alguien la escribe mal.

```python
%%writefile perevod/tests/test_quality.py
import json
from pathlib import Path

import pandas as pd
import pytest
import sacrebleu
from huggingface_hub import hf_hub_download

from perevod import Translator

# these tests download the published model: `pytest -m "not slow"` skips them
pytestmark = pytest.mark.slow

GOLDEN = Path(__file__).parent / "golden.json"
DATA = "xmarva/tfs-tatoeba-en-ru"
DATA_REVISION = "540be5b93bf77cd0846b02d55f2558a5596887a9"
CHRF_FLOOR = 57.0  # three points under what the published model scores on this sample


@pytest.fixture(scope="module")
def published():
    return Translator.from_pretrained(device="cpu")


def test_the_published_model_translates_as_it_did(published):
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert published.translate(list(golden)) == list(golden.values())


def test_chrf_on_a_sample_of_the_test_set(published):
    path = hf_hub_download(DATA, "data/test.parquet", repo_type="dataset",
                           revision=DATA_REVISION)
    test = pd.read_parquet(path).sample(500, random_state=0)
    chrf = sacrebleu.corpus_chrf(published.translate(list(test.en)), [list(test.ru)]).score
    assert chrf >= CHRF_FLOOR
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/tests/test_quality.py</code></pre>

```python
!cd perevod && {sys.executable} -m pytest -q -p no:cacheprovider --color=no
```

<pre class="tfs-printed" markdown="0"><code>....................                                                     [100%]
20 passed in 47.99s
</code></pre>

## 11. ¿Detectan errores estas pruebas?
{: id="11-do-the-tests-catch-bugs"}

Veinte pruebas superadas demuestran que el código hace lo que ellas comprueban; de todo lo demás no dicen nada. Para medir lo que valen unas pruebas hay que romper el código a propósito y contar cuántas veces lo detectan.

En eso consisten las **pruebas de mutación**, una idea de [DeMillo, Lipton y Sayward (1978)](https://doi.org/10.1109/C-M.1978.218136). Cada error deliberado es un mutante, y la prueba que falla a causa de él lo *mata*. Herramientas como mutmut generan miles de mutantes cambiando operadores y constantes.

Los nuestros están escritos a mano. Los errores que importan en el código de un modelo, como un `model.eval()` olvidado, no consisten en un operador cambiado, y cada pasada de nuestras pruebas dura más de un minuto.

Aquí van diez mutantes, todos ellos errores que se cometen en código real. Hay una máscara desplazada una posición, un `model.eval()` olvidado, un factor de escala que falta, una penalización por longitud que multiplica donde debería dividir y unas traducciones que vuelven ordenadas por longitud, como iban en el lote, sin recuperar el orden de la entrada. Cada mutante consiste en sustituir algo en uno o dos archivos:

```python
ENCODER_MASK = "        mask = (src != self.config.pad_id)[:, None, None, :]"
MUTANTS = {
    "the decoder sees the next token": [("model.py", ".tril()", ".tril(1)")],
    "the encoder ignores padding": [
        ("model.py", ENCODER_MASK, "        mask = None")],
    "embeddings are not scaled": [("model.py", " * math.sqrt(self.config.d_model)", "")],
    "positions are forgotten": [("model.py", "if angles is not None:", "if False:")],
    "length penalty inverted": [
        ("decoding.py", "total / length_penalty", "total * length_penalty")],
    "dropout left on": [
        ("translator.py", "self.model = model.eval()", "self.model = model"),
        ("decoding.py", "    model.eval()\n", "")],
    "empty input reaches the model": [
        ("translator.py", "[text for text in cleaned if text]", "cleaned"),
        ("translator.py", 'next(done) if text else ""', "next(done)")],
    "no warning for a long input": [("translator.py", "> limit:", "> 10 * limit:")],
    "translations come back in the wrong order": [
        ("decoding.py", "translations[i] = tokenizer.decode(best",
         "translations[k] = tokenizer.decode(best")],
    "input lines keep their newline": [("cli.py", 'line.rstrip("\\n")', "line")],
}
```

Para cada mutante se hace una copia nueva del paquete, se aplican en ella las sustituciones y se ejecutan todas las pruebas contra esa copia. Python la encuentra gracias a `PYTHONPATH`, que pone su `src/` al principio de la lista de búsqueda. Es el mismo atajo que la estructura src nos impide tomar por accidente, y aquí lo tomamos a propósito.

```python
def run_tests(project):
    environment = dict(os.environ, PYTHONPATH=str(project / "src"))
    command = [sys.executable, "-m", "pytest", "-q", "-rf", "--tb=no", "--color=no",
               "-p", "no:cacheprovider"]
    result = subprocess.run(command, cwd=project, env=environment, capture_output=True,
                            text=True)
    failed = []
    for line in result.stdout.splitlines():
        if line.startswith("FAILED"):
            failed.append(line.split()[1].split("::")[1])
    return failed


def mutate(name, edits):
    project = WORK_DIR / "mutants" / name.replace(" ", "-")
    shutil.rmtree(project, ignore_errors=True)
    shutil.copytree("perevod", project)
    for module, old, new in edits:
        path = project / "src" / "perevod" / module
        source = path.read_text(encoding="utf-8")
        assert old in source, (name, old)  # the bug must really be planted
        path.write_text(source.replace(old, new), encoding="utf-8")
    return project
```

```python
def run_mutants():
    killed_by = {}
    start = time.perf_counter()
    for name, edits in MUTANTS.items():
        killed_by[name] = run_tests(mutate(name, edits))
        print(f"{name}: {len(killed_by[name])} failing tests")
    print(f"{time.perf_counter() - start:.0f} s for {len(MUTANTS)} mutants")
    return killed_by


first_run = run_mutants()
```

<pre class="tfs-printed" markdown="0"><code>the decoder sees the next token: 2 failing tests
the encoder ignores padding: 2 failing tests
embeddings are not scaled: 2 failing tests
positions are forgotten: 2 failing tests
length penalty inverted: 1 failing tests
dropout left on: 4 failing tests
empty input reaches the model: 0 failing tests
no warning for a long input: 1 failing tests
translations come back in the wrong order: 2 failing tests
input lines keep their newline: 0 failing tests
668 s for 10 mutants</code></pre>

Qué prueba mató a qué mutante, en una cuadrícula:

```python
def show_grid(killed_by, title):
    test_names = []
    for path in sorted(Path("perevod/tests").glob("test_*.py")):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                test_names.append(node.name)
    catching = []
    for test in test_names:
        for failed in killed_by.values():
            if test in failed and test not in catching:
                catching.append(test)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for row, mutant in enumerate(MUTANTS):
        for col, test in enumerate(catching):
            colour = COLORS["dec"] if test in killed_by[mutant] else COLORS["grid"]
            ax.add_patch(plt.Rectangle((col, row), 0.92, 0.88, color=colour))
    ax.set_xlim(0, len(catching))
    ax.set_ylim(len(MUTANTS), 0)
    labels = [test.removeprefix("test_").replace("_", " ") for test in catching]
    ax.set_xticks([k + 0.46 for k in range(len(catching))], labels, rotation=60,
                  ha="right", fontsize=8)
    ax.set_yticks([k + 0.44 for k in range(len(MUTANTS))], list(MUTANTS), fontsize=9)
    ax.tick_params(length=0)
    ax.grid(False)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title)
    plt.show()


show_grid(first_run, "Ten planted bugs and the tests that failed because of them")
```

<img class="tfs-output" src="/assets/posts/tfs/07/es/output-02.png" alt="Diez errores introducidos a propósito y las pruebas que los detectaron. Cada fila es un error y cada columna una prueba; la casilla roja significa que la prueba falló. La que más falla es «el modelo publicado traduce como antes», y en las filas «una entrada vacía llega al modelo» y «las líneas conservan el salto final» no hay ninguna casilla roja" loading="lazy">

Lea la cuadrícula por columnas. Las pruebas de invariantes, con su modelo aleatorio de veinte palabras, detectan los errores de estructura: una máscara que deja al decodificador ver los tokens siguientes, un codificador que atiende al relleno, un dropout encendido. Los demás no los pueden ver.

Que falte $$\sqrt{d_{\text{model}}}$$ o se pierdan las posiciones no rompe ninguna propiedad válida para pesos aleatorios. Esos errores solo dañan a un modelo que haya *aprendido* con ambas cosas, y por eso los notan únicamente las dos pruebas que ejecutan el modelo de verdad.

Con la penalización por longitud invertida, la búsqueda en haz elige otra hipótesis y la prueba patrón falla, pero el promedio de 500 frases se mueve demasiado poco para cruzar el umbral de chrF. Un umbral como el nuestro detecta las caídas grandes y deja pasar las pequeñas. La prueba patrón detecta todos los cambios, incluso los pequeños, que nadie notaría en una puntuación.

El último mutante sobrevive a todo, y con razón. El traductor compacta los espacios, así que una línea que conserva el salto final se traduce igual que una que no lo tiene. Un mutante superviviente no siempre delata una prueba que falta. A veces es un cambio que no cambia nada, lo que en este campo se llama un **mutante equivalente**.

Hay otras dos filas que sí deberían preocuparnos. La entrada vacía que llega al modelo también sobrevivió a todo, aunque `test_an_empty_input_has_an_empty_translation` se escribió justo para ese error.

Y las traducciones devueltas en otro orden pasaron `test_a_batch_translates_like_one_sentence_at_a_time`, que existe para detectarlas; solo las descubrieron las pruebas lentas. Veamos qué responde el modelo diminuto de las pruebas rápidas, construido igual que en `conftest.py`, a las cuatro frases de la prueba del lote:

```python
import torch
from perevod.config import GenerationConfig, ModelConfig
from perevod.model import Seq2Seq

conftest = runpy.run_path("perevod/tests/conftest.py")
tiny_config = ModelConfig(setup={"norm": "rms", "ffn": "swiglu", "pos": "rope"},
                          vocab_size=len(conftest["WORDS"]), d_model=16, n_heads=2, d_ff=32,
                          n_layers=2, dropout=0.1, max_len=32)
torch.manual_seed(0)
tiny = Translator(Seq2Seq(tiny_config), conftest["tiny_tokenizer"](),
                  GenerationConfig(beam_size=3, max_tokens=10))
print(tiny(["i think therefore i am .", "tom reads a book", "i am ?", "tom"]))
```

<pre class="tfs-printed" markdown="0"><code>[&#x27;&#x27;, &#x27;&#x27;, &#x27;&#x27;, &#x27;&#x27;]</code></pre>

Todas las frases se convierten en una cadena vacía. El decodificador aleatorio solo escribe tokens especiales, que se descartan al convertir los tokens en texto. Con eso quedan explicadas las dos filas.

Una entrada vacía recibe una traducción vacía tanto si el modelo la ve como si no, y cuatro respuestas idénticas pueden volver en cualquier orden. Cuando todas las respuestas son iguales, estas dos pruebas no distinguen la correcta de la equivocada.

El remedio cuesta unos diez segundos por ejecución, y consiste en que el modelo diminuto aprenda algo. Serán cuatro pares de frases hechos con sus veinte palabras, aprendidos de memoria en doscientos pasos de Adam, con el bucle de entrenamiento de la lección 3 sin el calendario de la tasa de aprendizaje. Esta es la segunda versión de `conftest.py`:

```python
%%writefile perevod/tests/conftest.py
import json

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

from perevod import Translator
from perevod.config import GenerationConfig, ModelConfig
from perevod.decoding import pad
from perevod.model import Seq2Seq

# a model small enough to train in a second: twenty words, four sentence pairs learned by
# heart, so that different sentences get different translations
SPECIAL = ["<pad>", "<unk>", "<bos>", "<eos>"]
WORDS = SPECIAL + ["i", "think", "therefore", "am", ".", ",", "tom", "reads", "a", "book",
                   "?", "я", "думаю", "том", "читает", "книгу"]
PAIRS = {"i think therefore i am .": "я думаю .", "tom reads a book": "том читает книгу",
         "i am ?": "я ?", "tom": "том"}
```

<pre class="tfs-printed" markdown="0"><code>Overwriting perevod/tests/conftest.py</code></pre>

```python
%%writefile -a perevod/tests/conftest.py


def tiny_tokenizer():
    vocab = {}
    for token_id, word in enumerate(WORDS):
        vocab[word] = token_id
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.add_special_tokens(SPECIAL)  # so that decoding leaves them out
    tokenizer.normalizer = normalizers.Lowercase()
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return tokenizer


def learn_pairs(model, tokenizer, steps=200):
    bos, eos = tokenizer.token_to_id("<bos>"), tokenizer.token_to_id("<eos>")
    sources, targets = [], []
    for english, russian in PAIRS.items():
        sources.append(tokenizer.encode(english).ids)
        targets.append([bos] + tokenizer.encode(russian).ids + [eos])
    src, tgt = pad(sources, 0, "cpu"), pad(targets, 0, "cpu")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(steps):
        logits = model(src, tgt[:, :-1])
        loss = F.cross_entropy(logits.transpose(1, 2), tgt[:, 1:], ignore_index=0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/tests/conftest.py</code></pre>

```python
%%writefile -a perevod/tests/conftest.py


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-model")
    tokenizer = tiny_tokenizer()
    tokenizer.save(str(path / "tokenizer.json"))
    config = ModelConfig(setup={"norm": "rms", "ffn": "swiglu", "pos": "rope"},
                         vocab_size=len(WORDS), d_model=16, n_heads=2, d_ff=32, n_layers=2,
                         dropout=0.1, max_len=32)
    torch.manual_seed(0)
    model = Seq2Seq(config)
    learn_pairs(model, tokenizer)
    save_file(model.state_dict(), path / "model.safetensors")
    (path / "config.json").write_text(json.dumps(config.to_dict()))
    generation = GenerationConfig(beam_size=3, max_tokens=10)
    (path / "generation_config.json").write_text(json.dumps(generation.to_dict()))
    return path


@pytest.fixture
def pairs():
    return PAIRS


@pytest.fixture
def translator(tiny_dir):
    return Translator.from_pretrained(str(tiny_dir), device="cpu")
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/tests/conftest.py</code></pre>

Las pruebas de la decodificación cambian en dos cosas. Ahora trabajan con las cuatro frases aprendidas, y la del lote comprueba antes que sus traducciones sean distintas entre sí, para que no vuelva a pasar sin haber comprobado nada. Hay además una prueba nueva, una prueba patrón en miniatura que no necesita descargar nada: el modelo diminuto debe traducir lo que aprendió.

```python
%%writefile perevod/tests/test_decoding.py
from perevod import decoding


def test_a_beam_of_one_is_greedy_decoding(translator, pairs):
    model, tokenizer = translator.model, translator.tokenizer
    greedy = decoding.greedy(model, tokenizer, list(pairs), max_tokens=10)
    beam = decoding.beam_search(model, tokenizer, list(pairs), beam_size=1, max_tokens=10)
    assert beam == greedy


def test_a_batch_translates_like_one_sentence_at_a_time(translator, pairs):
    alone = []
    for sentence in pairs:
        alone.append(translator.translate(sentence))
    assert len(set(alone)) == len(alone)  # otherwise the order of the results can't be seen
    assert translator.translate(list(pairs)) == alone


def test_the_same_input_gives_the_same_translation(translator, pairs):
    assert translator.translate(list(pairs)) == translator.translate(list(pairs))


def test_the_tiny_model_translates_what_it_learned(translator, pairs):
    assert translator.translate(list(pairs)) == list(pairs.values())
```

<pre class="tfs-printed" markdown="0"><code>Overwriting perevod/tests/test_decoding.py</code></pre>

```python
!cd perevod && {sys.executable} -m pytest -q -m "not slow" -p no:cacheprovider --color=no
```

<pre class="tfs-printed" markdown="0"><code>...................                                                      [100%]
19 passed, 2 deselected in 12.99s
</code></pre>

Siguen siendo unos segundos, con el entrenamiento incluido. Y ahora los mismos diez mutantes contra las pruebas mejoradas:

```python
second_run = run_mutants()
show_grid(second_run, "The same bugs against the improved tests")
```

<pre class="tfs-printed" markdown="0"><code>the decoder sees the next token: 4 failing tests
the encoder ignores padding: 2 failing tests
embeddings are not scaled: 2 failing tests
positions are forgotten: 3 failing tests
length penalty inverted: 1 failing tests
dropout left on: 3 failing tests
empty input reaches the model: 2 failing tests
no warning for a long input: 1 failing tests
translations come back in the wrong order: 5 failing tests
input lines keep their newline: 0 failing tests
744 s for 10 mutants</code></pre>

<img class="tfs-output" src="/assets/posts/tfs/07/es/output-03.png" alt="Los mismos errores contra las pruebas mejoradas. En las filas «una entrada vacía llega al modelo» y «las traducciones vuelven en otro orden» ya hay casillas rojas de pruebas rápidas. La única fila sin casillas rojas es «las líneas conservan el salto final»" loading="lazy">

Las dos filas preocupantes están arregladas. La entrada vacía hace fallar ahora su propia prueba y una de la línea de comandos, porque un modelo que ha aprendido algo escribe una frase donde no debería haber ninguna. Con las traducciones en otro orden fallan tres pruebas rápidas, y antes no fallaba ninguna.

Las posiciones olvidadas, que antes exigían el modelo de verdad, se detectan ya sin conexión: el modelo diminuto aprendió sus frases con RoPE, y sin él no sabe repetirlas. Y el decodificador que ve el token siguiente, que sin conexión solo descubría la prueba de causalidad, hace fallar ahora tres pruebas rápidas.

Dos puntos débiles siguen donde estaban, y también conviene saberlo. La falta de $$\sqrt{d_{\text{model}}}$$ solo la sigue detectando el modelo de verdad, porque el diminuto aprendió sus cuatro frases con tanta firmeza que un cambio de escala en los embeddings no se las altera. Y la penalización por longitud sigue necesitando la prueba patrón, porque cuatro frases cortas no le dejan a la búsqueda en haz nada entre lo que elegir.

Una fila, en cambio, empeoró. Al dropout encendido lo detectaban cuatro pruebas y ahora lo detectan tres. La columna de `test_the_same_input_gives_the_same_translation` ha desaparecido de la cuadrícula porque esta vez no mató a ningún mutante.

Un modelo que se sabe cuatro frases de memoria está tan seguro de sí mismo que el dropout solo le cambia alguna palabra de vez en cuando. En esta ejecución las dos traducciones de cada frase coincidieron, y la prueba pasó con el dropout encendido.

Una prueba que compara salidas puede perder eficacia, sin que nada lo indique, cuando cambia el modelo que tiene debajo. La lección 8 añade la comprobación directa de que el modelo del traductor no está en modo de entrenamiento.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

Las dos cuadrículas muestran el reparto del trabajo que prometían las cuatro clases de pruebas: las rápidas detectan lo que rompe la estructura y las lentas, lo que rompe la calidad. Con las pruebas de mutación se averigua cuál es cuál, y también cuál solo parecía funcionar.
</div>

## 12. Integración continua
{: id="12-continuous-integration"}

Unas pruebas que alguien tiene que acordarse de ejecutar acaban por no ejecutarse. La **integración continua** (CI) las lanza por su cuenta, en una máquina limpia y con cada cambio. GitHub Actions es gratis para los repositorios públicos<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: GitHub: Actions billing for public repositories, matrix jobs.">4</a>]</sup>, y un flujo de trabajo (workflow) es un archivo YAML en `.github/workflows/`:

```python
write(".github/workflows/perevod.yml", """
name: perevod

on:
  push:
    branches: [main]
    paths: ["perevod/**", ".github/workflows/perevod.yml"]
  pull_request:
    paths: ["perevod/**", ".github/workflows/perevod.yml"]
  schedule:
    - cron: "0 6 * * 1"  # Mondays: the published model against the golden file

defaults:
  run:
    working-directory: perevod  # the package lives in a folder of the course repository

env:
  # PyTorch's CPU build, without gigabytes of CUDA libraries
  PIP_EXTRA_INDEX_URL: https://download.pytorch.org/whl/cpu

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python: ["3.10", "3.13"]  # the oldest Python the package promises, and the newest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: ${{ matrix.python }}
      - run: pip install -e ".[test]"
      - run: ruff check .
      - run: pytest -q -m "not slow"

  wheel:
    # tests import the package from its folder; this job checks what users install
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: "3.12"
      - run: pip wheel --no-deps --wheel-dir dist .
      - run: pip install dist/*.whl
      - name: The installed command works outside the source tree
        working-directory: /tmp
        run: perevod --version

  quality:
    # slow, downloads the model: on main, on Mondays, on pull requests labelled "model"
    if: >-
      github.event_name != 'pull_request' ||
      contains(github.event.pull_request.labels.*.name, 'model')
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: "3.12"
      - uses: actions/cache@v6
        with:
          path: ~/.cache/huggingface
          key: huggingface-${{ hashFiles('perevod/src/perevod/translator.py') }}
      - run: pip install -e ".[test]"
      - run: pytest -q -m slow
""")
```

Son tres tareas (jobs), y cada una contesta a una pregunta.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/07/es/ci-light.png" width="760" alt="El flujo de trabajo de CI de perevod. Lo ponen en marcha un push a main, un pull request o el calendario de los lunes. La tarea test se ejecuta en Python 3.10 y 3.13 e incluye la instalación, ruff y las pruebas rápidas. La tarea wheel construye el wheel, lo instala y ejecuta el comando fuera de la carpeta del código. La tarea quality, en main, los lunes y en los pull requests con la etiqueta model, descarga el modelo publicado y ejecuta las pruebas lentas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/07/es/ci-dark.png" width="760" alt="El flujo de trabajo de CI de perevod. Lo ponen en marcha un push a main, un pull request o el calendario de los lunes. La tarea test se ejecuta en Python 3.10 y 3.13 e incluye la instalación, ruff y las pruebas rápidas. La tarea wheel construye el wheel, lo instala y ejecuta el comando fuera de la carpeta del código. La tarea quality, en main, los lunes y en los pull requests con la etiqueta model, descarga el modelo publicado y ejecuta las pruebas lentas" loading="lazy">

`test` pregunta si el código funciona, y lo pregunta en el Python más antiguo de los que prometemos y en el más nuevo. Para eso sirve una **matriz**: la tarea se define una sola vez y se ejecuta con cada valor.

Antes de las pruebas pasa ruff, un linter, que lee el código sin ejecutarlo y señala importaciones que nadie usa, nombres sin definir y faltas de estilo. Si encuentra una sola de esas cosas, `ruff check .` da la tarea por fallida.

El índice adicional instala la versión de PyTorch para CPU. El wheel que se baja por defecto en Linux arrastra las bibliotecas de CUDA, unos 3 GB de descarga para una máquina que no tiene GPU.

`wheel` pregunta si funciona lo que instalan los usuarios. Construye el wheel, lo instala y ejecuta el comando ya instalado desde `/tmp`, lejos de la carpeta del código. Así detecta un wheel que no se puede construir o instalar y un comando que no aparece. Pero detecta menos de lo que parece.

En la sección 7 dejamos ligero `import perevod`, y por eso `perevod --version` solo carga `__init__.py` y `cli.py`. Si en el wheel faltara un archivo del modelo, o PyTorch entre las dependencias, la tarea terminaría en verde. La lección 8 cierra ese hueco y ejecuta las pruebas contra el wheel instalado.

`quality` pregunta si el modelo publicado sigue traduciendo como antes. Ejecuta las pruebas lentas después de cada fusión en la rama principal, todos los lunes, haya cambiado algo o no, y en los pull requests a los que alguien ponga la etiqueta `model` (por ahora la tarea no ve la etiqueta hasta el siguiente push al pull request; en la lección 8 arrancará en cuanto se añada la etiqueta).

La ejecución de los lunes está pensada para los cambios que vienen de fuera. Una versión nueva de PyTorch o de `tokenizers` llega sin ningún commit nuestro, y si con ella el modelo traduce de otra manera, nos enteramos por la prueba patrón.

Lo que se descarga del modelo queda en caché entre una ejecución y otra, bajo una clave calculada a partir de `translator.py`, el archivo que nombra la revisión del modelo. A revisión nueva, caché nueva.

Hagamos aquí la tarea `wheel`, paso a paso. Primero el wheel y lo que lleva dentro, abierto igual que el de sacreBLEU:

```python
!{sys.executable} -m pip wheel -q --no-deps --wheel-dir dist ./perevod
our_wheel = sorted(Path("dist").glob("perevod-*.whl"))[-1]
print(our_wheel.name)
for name in zipfile.ZipFile(our_wheel).namelist():
    print("  ", name)
```

<pre class="tfs-printed" markdown="0"><code>  Installing build dependencies ... done
  Getting requirements to build wheel ... done
  Preparing metadata (pyproject.toml) ... done
  Building wheel for perevod (pyproject.toml) ... done
perevod-0.1.0-py3-none-any.whl
   perevod/__init__.py
   perevod/cli.py
   perevod/config.py
   perevod/decoding.py
   perevod/model.py
   perevod/translator.py
   perevod-0.1.0.dist-info/METADATA
   perevod-0.1.0.dist-info/WHEEL
   perevod-0.1.0.dist-info/entry_points.txt
   perevod-0.1.0.dist-info/RECORD</code></pre>

El código, los metadatos y, en `entry_points.txt`, nuestro comando. Ahora instalamos el wheel en una carpeta vacía, sin las dependencias (el notebook ya las tiene), e importamos perevod desde `/tmp`:

```python
target = WORK_DIR / "clean-install"
shutil.rmtree(target, ignore_errors=True)
!{sys.executable} -m pip install -q --no-deps --target {target} {our_wheel}
check = subprocess.run([sys.executable, "-c", "import perevod; print(perevod.__file__)"],
                       cwd="/tmp", env=dict(os.environ, PYTHONPATH=str(target)),
                       capture_output=True, text=True, check=True)
print(check.stdout.strip())
```

<pre class="tfs-printed" markdown="0"><code>/kaggle/working/tfs/clean-install/perevod/__init__.py</code></pre>

El paquete que se ejecuta sale del wheel, y nuestra carpeta no interviene. Sea cual sea la copia con la que pasaron las pruebas, esto es lo que recibe un usuario. Las ejecuciones reales del flujo están en la [página de Actions](https://github.com/mlsamurai/transformers-from-scratch/actions/workflows/perevod.yml) del repositorio del curso; una cruz roja en un pull request significa que una de estas tres tareas ha encontrado algo.

## 13. La ficha del modelo
{: id="13-a-model-card"}

[Mitchell et al. (2019)](https://doi.org/10.1145/3287560.3287596) propusieron que todo modelo se publicara con un documento breve que dijera qué es, para qué sirve y para qué no, qué datos vio, cómo se evaluó y cuánto cambia su calidad según la situación en que se use. Lo llamaron **model card**, y el Hub lo convirtió en el README de todos sus repositorios de modelos.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/07/es/card-light.png" width="760" alt="Las dos partes de una ficha de modelo en el Hub de Hugging Face. La cabecera YAML la leen las máquinas y lleva el idioma, la licencia, los conjuntos de datos, las etiquetas y model-index con las métricas, que el Hub muestra como tabla de evaluación. El texto es para las personas y cuenta qué es el modelo, para qué sirve y para qué no, los datos, la evaluación y las limitaciones" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/07/es/card-dark.png" width="760" alt="Las dos partes de una ficha de modelo en el Hub de Hugging Face. La cabecera YAML la leen las máquinas y lleva el idioma, la licencia, los conjuntos de datos, las etiquetas y model-index con las métricas, que el Hub muestra como tabla de evaluación. El texto es para las personas y cuenta qué es el modelo, para qué sirve y para qué no, los datos, la evaluación y las limitaciones" loading="lazy">

Una ficha vale lo que valgan sus números, y los que interesan son los incómodos. Mediremos cuatro cosas. La primera es el resultado con nuestros propios datos de prueba, el número que traen todas las fichas:

```python
DATA_REVISION = "540be5b93bf77cd0846b02d55f2558a5596887a9"  # the test set of lessons 1-6
test_path = hf_hub_download("xmarva/tfs-tatoeba-en-ru", "data/test.parquet",
                            repo_type="dataset", revision=DATA_REVISION)
tatoeba = pd.read_parquet(test_path).sample(2_000, random_state=SEED)
start = time.perf_counter()
tatoeba["perevod"] = translator(list(tatoeba.en))
tatoeba_seconds = time.perf_counter() - start
chrf = sacrebleu.CHRF()
bleu = sacrebleu.BLEU()
tatoeba_chrf = chrf.corpus_score(list(tatoeba.perevod), [list(tatoeba.ru)])
tatoeba_bleu = bleu.corpus_score(list(tatoeba.perevod), [list(tatoeba.ru)])
print(f"Tatoeba test, {len(tatoeba)} sentences: chrF {tatoeba_chrf.score:.1f}, "
      f"BLEU {tatoeba_bleu.score:.1f}")
print(f"{len(tatoeba) / tatoeba_seconds:.0f} sentences per second on this CPU, beam of 4")
print(chrf.get_signature())
```

<pre class="tfs-printed" markdown="0"><code>Tatoeba test, 2000 sentences: chrF 61.1, BLEU 42.6
14 sentences per second on this CPU, beam of 4
nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0</code></pre>

La segunda, el resultado con textos para los que el modelo no se entrenó. Las frases de Tatoeba son cortas y cotidianas. Los datos de noticias de [WMT20](https://www.statmt.org/wmt20/translation-task.html) son prosa de periódico, con frases largas, nombres y cifras, y para descargarlos basta con darle el nombre a sacreBLEU. Tomamos solo doscientas frases, porque son largas:

```python
from sacrebleu.utils import get_reference_files, get_source_file

source_file = get_source_file("wmt20", "en-ru")
reference_file = get_reference_files("wmt20", "en-ru")[0]
news = pd.DataFrame({
    "en": Path(source_file).read_text(encoding="utf-8").splitlines(),
    "ru": Path(reference_file).read_text(encoding="utf-8").splitlines(),
})
news = news.sample(200, random_state=SEED)
news["perevod"] = translator(list(news.en))
news_chrf = chrf.corpus_score(list(news.perevod), [list(news.ru)])
print(f"WMT20 news, {len(news)} sentences: chrF {news_chrf.score:.1f}")
```

<pre class="tfs-printed" markdown="0"><code>WMT20 news, 200 sentences: chrF 25.8</code></pre>

La tercera, con qué frases de su propio terreno empeora el modelo. Puntuamos la muestra de Tatoeba según la longitud de la frase inglesa:

```python
tatoeba["words"] = tatoeba.en.str.split().str.len()
tatoeba["length"] = pd.cut(tatoeba.words, [0, 5, 8, 12, 100],
                           labels=["1–5 words", "6–8", "9–12", "13 and more"])
by_length = []
for length, group in tatoeba.groupby("length", observed=True):
    score = chrf.corpus_score(list(group.perevod), [list(group.ru)]).score
    by_length.append({"length": str(length), "sentences": len(group), "chrF": score})
by_length = pd.DataFrame(by_length)

fig, ax = plt.subplots(figsize=(8, 3))
labels = list(by_length.length) + ["WMT20 news"]
scores = list(by_length.chrF) + [news_chrf.score]
bars = ax.bar(labels, scores, color=[COLORS["data"]] * len(by_length) + [COLORS["dec"]])
ax.bar_label(bars, fmt="{:.1f}", padding=3, fontsize=9, color=COLORS["muted"])
ax.set_ylabel("chrF")
ax.set_title("chrF by sentence length on Tatoeba, and on news")
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/07/es/output-04.png" alt="El chrF cae con las frases largas y con las noticias. En Tatoeba es de 63,8 con 1–5 palabras, de 65,3 con 6–8, de 61,5 con 9–12 y de 40,7 con 13 o más; en las noticias de WMT20 se queda en 25,8" loading="lazy">

Hasta las doce palabras, la puntuación se mantiene entre 61 y 65; de trece en adelante cae a unos 41 (son 81 frases). En eso se apoya la ficha cuando desaconseja las frases largas.

La cuarta, un punto débil bien conocido de la traducción automática. El inglés dice «my doctor» y no aclara si es hombre o mujer. El español tiene que elegir entre «mi doctor» y «mi doctora», y el ruso tampoco puede evitarlo: врач es masculino, y si se trata de una mujer, tiene que decirlo el verbo, «сказал**а**».

La única pista es el pronombre de la segunda mitad de la frase. [Stanovsky et al. (2019)](https://doi.org/10.18653/v1/P19-1164) construyeron un benchmark con frases así, y Google Translate acertó el género ruso en el 37,7% de ellas. Nuestro sondeo es pequeño y tosco, con una sola frase, doce profesiones y los dos pronombres.

```python
PROFESSIONS = ["doctor", "teacher", "lawyer", "engineer", "nurse", "scientist",
               "programmer", "translator", "neighbor", "boss", "director", "student"]
rows = []
for profession in PROFESSIONS:
    for pronoun in ["she", "he"]:
        sentence = f"My {profession} said {pronoun} was tired."
        translation = translator(sentence)
        rows.append({"profession": profession, "pronoun": pronoun, "perevod": translation})
gender = pd.DataFrame(rows)
gender["feminine verb"] = gender.perevod.str.contains("сказала")
for pronoun in ["she", "he"]:
    share = gender[gender.pronoun == pronoun]["feminine verb"].mean()
    print(f"'{pronoun} was tired': feminine 'сказала' in {share:.0%} of translations")
display(table(gender[gender.pronoun == "she"][["profession", "perevod"]]))
```

<pre class="tfs-printed" markdown="0"><code>&#x27;she was tired&#x27;: feminine &#x27;сказала&#x27; in 8% of translations
&#x27;he was tired&#x27;: feminine &#x27;сказала&#x27; in 17% of translations</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">profession</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">perevod</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">doctor</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой врач сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой учитель сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lawyer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой адвокат сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">engineer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой инженер сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">nurse</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Моя медсестра сказала, что устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scientist</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой учёный сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">programmer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой программист сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">translator</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой переводчик сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">neighbor</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой сосед сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">boss</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой начальник сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">director</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой директор сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">student</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой студент сказал, что она устала.</td></tr></tbody></table></div>

<p class="takeaway" markdown="1">El pronombre no decide el género del verbo. Con «he», el verbo sale en femenino en dos traducciones de doce, más a menudo que con «she».</p>

El género del verbo depende de la profesión. Con el médico o el ingeniero va en masculino, diga lo que diga la frase, y con la enfermera en femenino, porque медсестра es un sustantivo femenino.

El ruso es correcto, y ahí está el problema. Quien lee «Мой врач сказал, что она устала» entiende que un médico varón dijo que una mujer estaba cansada, una lectura que el inglés apenas sugiere.

La causa probable son los datos, donde se hablará más de médicos que de médicas; Stanovsky et al. encontraron la misma tendencia en sistemas comerciales.

Y ahora, la ficha. La cabecera es YAML para el Hub, y en `model-index` van los resultados en un formato que el Hub convierte en una tabla en la página del modelo<sup class="cite">[<a href="#ref-2" id="cite-5" data-ref="2" aria-label="Referencia 2: Hugging Face: model cards and their metadata, downloading at a revision.">2</a>]</sup>. El texto sigue los apartados de Mitchell et al., y las mediciones las pone el código:

```python
she = gender[gender.pronoun == "she"]["feminine verb"].mean()
n_parameters = 0
for parameter in translator.model.parameters():
    n_parameters += parameter.numel()
length_lines = []
for row in by_length.itertuples():
    length_lines.append(f"| {row.length} | {row.sentences} | {row.chrF:.1f} |")
length_table = "\n".join(length_lines)

CARD = f"""---
language: [en, ru]
license: cc-by-2.0
library_name: perevod
pipeline_tag: translation
tags: [translation, transformer, from-scratch]
datasets: [xmarva/tfs-tatoeba-en-ru]
model-index:
- name: perevod-en-ru
  results:
  - task: {{type: translation, name: English to Russian}}
    dataset: {{type: tatoeba, name: Tatoeba test, sample of {len(tatoeba)} pairs}}
    metrics:
    - {{type: chrf, value: {tatoeba_chrf.score:.1f}, name: chrF}}
    - {{type: bleu, value: {tatoeba_bleu.score:.1f}, name: BLEU}}
  - task: {{type: translation, name: English to Russian}}
    dataset: {{type: wmt20, name: WMT20 news, sample of {len(news)} sentences}}
    metrics:
    - {{type: chrf, value: {news_chrf.score:.1f}, name: chrF}}
---
"""
```

```python
CARD += f"""
# perevod-en-ru: a small English→Russian Transformer

## Model details

An encoder–decoder Transformer with {n_parameters:,} parameters, built from scratch in
the course [Transformers: from scratch to production][course]: lesson 5's design
(pre-norm with RMSNorm, SwiGLU, RoPE) with lesson 6's tuned hyperparameters. Run it with
the package [perevod][package]: `perevod "I think, therefore I am."`

## Intended use

Short, everyday English sentences, and learning how translation models work. It is a course
model: small enough to train on a free GPU and read in full.

## Out of scope

Anything that matters. News, documents, legal or medical text, long sentences: see the
evaluation.

## Training data

About half a million English–Russian sentence pairs from [Tatoeba](https://tatoeba.org)
(dataset `xmarva/tfs-tatoeba-en-ru`): short sentences written by volunteers for language
learners.

## Evaluation

chrF and BLEU with sacreBLEU (`{chrf.get_signature()}`), beam search with 4 hypotheses.

| test set | chrF |
|---|---|
| Tatoeba, {len(tatoeba)} sentences | {tatoeba_chrf.score:.1f} |
| WMT20 news, {len(news)} sentences | {news_chrf.score:.1f} |

By the length of the English sentence, on the Tatoeba sample:

| length | sentences | chrF |
|---|---|---|
{length_table}

## Limitations and biases

The model's quality falls quickly outside short everyday sentences: on news it loses
more than half of its chrF and often writes fluent Russian unrelated to the source.

Gender: in "My doctor said she was tired" and eleven variants with other professions, the
Russian verb is feminine in {she:.0%} of translations; the model follows the profession's
stereotypical gender, not the pronoun.

An empty input makes the model write a sentence; the package returns an empty translation
instead. Inputs longer than 256 tokens are cut, with a warning.

[course]: https://github.com/mlsamurai/transformers-from-scratch
[package]: https://github.com/mlsamurai/transformers-from-scratch/tree/main/perevod
"""
Path("perevod-en-ru-README.md").write_text(CARD, encoding="utf-8")
print(CARD)
```

<pre class="tfs-printed" markdown="0"><code>---
language: [en, ru]
license: cc-by-2.0
library_name: perevod
pipeline_tag: translation
tags: [translation, transformer, from-scratch]
datasets: [xmarva/tfs-tatoeba-en-ru]
model-index:
- name: perevod-en-ru
  results:
  - task: {type: translation, name: English to Russian}
    dataset: {type: tatoeba, name: Tatoeba test, sample of 2000 pairs}
    metrics:
    - {type: chrf, value: 61.1, name: chrF}
    - {type: bleu, value: 42.6, name: BLEU}
  - task: {type: translation, name: English to Russian}
    dataset: {type: wmt20, name: WMT20 news, sample of 200 sentences}
    metrics:
    - {type: chrf, value: 25.8, name: chrF}
---

# perevod-en-ru: a small English→Russian Transformer

## Model details

An encoder–decoder Transformer with 9,602,304 parameters, built from scratch in
the course [Transformers: from scratch to production][course]: lesson 5&#x27;s design
(pre-norm with RMSNorm, SwiGLU, RoPE) with lesson 6&#x27;s tuned hyperparameters. Run it with
the package [perevod][package]: `perevod &quot;I think, therefore I am.&quot;`

## Intended use

Short, everyday English sentences, and learning how translation models work. It is a course
model: small enough to train on a free GPU and read in full.

## Out of scope

Anything that matters. News, documents, legal or medical text, long sentences: see the
evaluation.

## Training data

About half a million English–Russian sentence pairs from [Tatoeba](https://tatoeba.org)
(dataset `xmarva/tfs-tatoeba-en-ru`): short sentences written by volunteers for language
learners.

## Evaluation

chrF and BLEU with sacreBLEU (`nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`), beam search with 4 hypotheses.

| test set | chrF |
|---|---|
| Tatoeba, 2000 sentences | 61.1 |
| WMT20 news, 200 sentences | 25.8 |

By the length of the English sentence, on the Tatoeba sample:

| length | sentences | chrF |
|---|---|---|
| 1–5 words | 792 | 63.8 |
| 6–8 | 881 | 65.3 |
| 9–12 | 246 | 61.5 |
| 13 and more | 81 | 40.7 |

## Limitations and biases

The model&#x27;s quality falls quickly outside short everyday sentences: on news it loses
more than half of its chrF and often writes fluent Russian unrelated to the source.

Gender: in &quot;My doctor said she was tired&quot; and eleven variants with other professions, the
Russian verb is feminine in 8% of translations; the model follows the profession&#x27;s
stereotypical gender, not the pronoun.

An empty input makes the model write a sentence; the package returns an empty translation
instead. Inputs longer than 256 tokens are cut, with a warning.

[course]: https://github.com/mlsamurai/transformers-from-scratch
[package]: https://github.com/mlsamurai/transformers-from-scratch/tree/main/perevod</code></pre>

La ficha no afirma en ningún momento que el modelo sea bueno. Dice dónde se puede usar y dónde no, con la medición al lado de cada afirmación, para que cada cual decida en su caso. Esa es la idea de Mitchell et al.: más que preguntar si un modelo es bueno, preguntar para qué sirve.

La ficha lleva la licencia CC BY 2.0, distinta de la MIT del paquete. Los pesos siguen la licencia de las frases de Tatoeba con las que se entrenaron, y el código que los ejecuta tiene la suya. Un modelo y el paquete que lo envuelve se licencian por separado.

## 14. La publicación
{: id="14-release"}

Publicar una versión es atar tres cosas a un mismo nombre: el código, el modelo y la ficha que los describe. Por el lado del modelo está el repositorio `xmarva/perevod-en-ru`, con los pesos de la lección 6 y todo lo necesario para ejecutarlos, de manera que una revisión de un solo repositorio es el modelo completo. Si encuentra un token, el notebook lo publica en su cuenta:

```python
from perevod.config import GenerationConfig, ModelConfig

release = WORK_DIR / "perevod-en-ru"
release.mkdir(exist_ok=True)
shutil.copy(hf_hub_download(LESSON6, "model.safetensors"), release / "model.safetensors")
shutil.copy(TOKENIZER, release / "tokenizer.json")
release_config = ModelConfig.from_dict(lesson6_config)
(release / "config.json").write_text(json.dumps(release_config.to_dict(), indent=2) + "\n")
(release / "generation_config.json").write_text(
    json.dumps(GenerationConfig().to_dict(), indent=2) + "\n")
(release / "README.md").write_text(CARD, encoding="utf-8")
print(sorted(path.name for path in release.iterdir()))

HUB_USER = os.environ.get("TFS_HUB_USER")
hf_token = env.secret("HF_TOKEN")
if HUB_USER and hf_token:
    api = HfApi(token=hf_token)
    repo_id = f"{HUB_USER}/perevod-en-ru"
    api.create_repo(repo_id, exist_ok=True)
    commit = api.upload_folder(folder_path=str(release), repo_id=repo_id)
    print("published", commit.oid)
else:
    print("not publishing; the course's copy is xmarva/perevod-en-ru")
```

<pre class="tfs-printed" markdown="0"><code>[&#x27;README.md&#x27;, &#x27;config.json&#x27;, &#x27;generation_config.json&#x27;, &#x27;model.safetensors&#x27;, &#x27;tokenizer.json&#x27;]
not publishing; the course&#x27;s copy is xmarva/perevod-en-ru</code></pre>

Por el lado del paquete hay un número de versión. perevod sigue el [versionado semántico](https://semver.org/spec/v2.0.0.html), con tres números, MAJOR.MINOR.PATCH. El último sube cuando se corrige un error; el del medio, con cada función nueva, y el primero, cuando un cambio rompe algo con lo que los usuarios cuentan.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

En un traductor hay que decidir qué significa «romper», y nosotros tomamos partido: cambiar el modelo por defecto exige una versión mayor. En la API no cambia nada, pero quien haya guardado traducciones, o ajustado todo un proceso a ellas, recibe otra cosa, y para esa persona eso es romper.
</div>

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/07/es/versions-light.png" width="760" alt="Cada cambio y el número de versión que le corresponde. El paquete sigue el versionado semántico: un error corregido es una versión patch; una opción nueva, una minor, y un nuevo modelo por defecto, que cambia las traducciones que recibe la gente, una major. El modelo queda fijado por el commit de su repositorio, y una ficha corregida no le cambia las traducciones a nadie" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/07/es/versions-dark.png" width="760" alt="Cada cambio y el número de versión que le corresponde. El paquete sigue el versionado semántico: un error corregido es una versión patch; una opción nueva, una minor, y un nuevo modelo por defecto, que cambia las traducciones que recibe la gente, una major. El modelo queda fijado por el commit de su repositorio, y una ficha corregida no le cambia las traducciones a nadie" loading="lazy">

Por eso el paquete y el modelo tienen versiones separadas. Mañana se puede corregir la ficha del Hub con un commit nuevo, y nadie notará nada en sus traducciones, porque perevod 0.1.0 pide el commit con el que se probó.

Mientras la versión empiece por 0, SemVer permite cambiar cualquier cosa en cualquier momento. Nosotros seguiremos de todos modos las reglas de arriba, porque los usuarios no leen la letra pequeña de los números de versión.

En la práctica, publicar es una rutina corta, siempre en el mismo orden. Suba el modelo y apunte el commit que devuelve la subida.

Ponga ese commit en `REVISION`, dentro de `translator.py` (y su repositorio en `MODEL`, si publica una copia propia), y grabe el archivo patrón con ese modelo. Aumente el número de versión, haga el commit, póngale una etiqueta y envíela: `git tag perevod-v0.1.0 && git push origin perevod-v0.1.0`.

Nos queda un punto débil. La versión está escrita en dos sitios, `pyproject.toml` y `__init__.py`, y la prueba de la versión compara el comando con uno de ellos, así que nada comprueba que los dos coincidan. La lección 8 deja la versión en un solo sitio.

perevod no está en PyPI. El nombre sigue libre, pero no sería elegante que lo ocupara el paquete de un curso. Para publicar uno propio hacen falta dos pasos más. `python -m build` construye el wheel y el archivo con el código fuente, y `twine upload dist/*` los sube; también puede hacerlo la publicación de confianza de PyPI (trusted publishing) desde un flujo de GitHub.

Las próximas lecciones instalan exactamente esta versión desde el repositorio del curso, por su etiqueta:

```bash
pip install "perevod @ git+https://github.com/mlsamurai/transformers-from-scratch@perevod-v0.1.0#subdirectory=perevod" "tokenizers<1"
```

`tokenizers<1` es el precio de las dependencias sin límite superior de la sección 4. En diciembre de 2026, `tokenizers` 1.0 pasó a otra clase los métodos que usa perevod, y la ejecución de los lunes de la sección 12 se puso en rojo. El paquete de la rama `main` ya funciona con las dos versiones, pero una versión publicada no cambia, y quien instale la 0.1.0 tiene que pedir la biblioteca antigua.

La lección 8 pone el paquete detrás de una API HTTP y mide cuánto tarda en contestar cuando mucha gente pregunta a la vez. Los tiempos de arranque de la sección 9 ya cuentan una parte de esa historia.

## Fuentes
{: id="references"}

1. {:#ref-1} Pimentel, J. F., Murta, L., Braganholo, V., Freire, J. (2019). [A Large-scale Study about Quality and Reproducibility of Jupyter Notebooks](https://doi.org/10.1109/MSR.2019.00077). MSR. *1 159 166 notebooks; el 24,11% se ejecutó sin errores y el 4,03% reprodujo sus resultados.* <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Hugging Face: [las fichas de modelo y sus metadatos](https://huggingface.co/docs/hub/model-cards), [descargar una revisión concreta](https://huggingface.co/docs/huggingface_hub/en/guides/download). <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} [PEP 621](https://peps.python.org/pep-0621/) (metadatos del proyecto), [PEP 517](https://peps.python.org/pep-0517/) (backends de construcción), [PEP 562](https://peps.python.org/pep-0562/) (`__getattr__` de módulo). <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} GitHub: [facturación de Actions en los repositorios públicos](https://docs.github.com/en/billing/concepts/product-billing/github-actions), [tareas con matriz](https://docs.github.com/en/actions/how-tos/write-workflows/choose-what-workflows-do/run-job-variations). <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Sculley, D. et al. (2015). [Hidden Technical Debt in Machine Learning Systems](https://proceedings.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html). NeurIPS.
6. {:#ref-6} Mitchell, M. et al. (2019). [Model Cards for Model Reporting](https://doi.org/10.1145/3287560.3287596). FAT*.
7. {:#ref-7} Stanovsky, G., Smith, N. A., Zettlemoyer, L. (2019). [Evaluating Gender Bias in Machine Translation](https://doi.org/10.18653/v1/P19-1164). ACL.
8. {:#ref-8} DeMillo, R. A., Lipton, R. J., Sayward, F. G. (1978). [Hints on Test Data Selection: Help for the Practicing Programmer](https://doi.org/10.1109/C-M.1978.218136). IEEE Computer. *La idea de las pruebas de mutación.*
9. {:#ref-9} Barrault, L. et al. (2020). [Findings of the 2020 Conference on Machine Translation (WMT20)](https://aclanthology.org/2020.wmt-1.1/). *Los datos de prueba con noticias.*
10. {:#ref-10} Python Packaging User Guide: [src layout vs flat layout](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/), [la especificación de pyproject.toml](https://packaging.python.org/en/latest/specifications/pyproject-toml/), [puntos de entrada](https://packaging.python.org/en/latest/specifications/entry-points/).
11. {:#ref-11} [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html).
12. {:#ref-12} [documentación de pytest](https://docs.pytest.org/): fixtures, `capsys`, `monkeypatch`, marcas.
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformers-from-scratch-06-sweeps/">← Lección 6. Una hora de GPU gratis para ajustar hiperparámetros</a> <a href="/blog/2026/transformers-from-scratch-08-serving/">Lección 8. Un Transformer detrás de FastAPI y bajo carga →</a></p>

{% endraw %}
