---
layout: post
lang: es
permalink: /es/blog/2026/transformers-from-scratch-09-docker/
title: "Una imagen de Docker que arranque igual dentro de un año"
date: 2025-12-31 18:00:00
last_updated: 2026-11-02
description: "Qué hay que fijar para que una imagen de Docker salga igual, byte por byte, cada vez que se construye, y cómo llevar el mismo modelo al navegador."
tags: [transformers-from-scratch, docker, reproducibility, onnx, mlops]
categories: [machine-learning, system-design]
thumbnail: /assets/posts/tfs/09/es/cover.png
og_image: https://modelsofmind.com/assets/posts/tfs/09/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Transformers desde cero hasta producción</strong> · lección 9 de 10 · <a href="/teaching/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformers-from-scratch-09-reproducible-docker">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformers-from-scratch/blob/main/notebooks/colab/09_docker.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformers-from-scratch">código en GitHub</a></p>

El 16 de junio de 2024 salió NumPy 2.0.0 y empezó a fallar código que nadie había tocado. Quien arrancaba su modelo con PyTorch 2.3.1 veía esto al importar la biblioteca, y el programa se detenía<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: NumPy 2.0.0 release notes, and the error in practice: PyTorch issue #129310.">1</a>]</sup>:

```
A module that was compiled using NumPy 1.x cannot be run in
NumPy 2.0.0 as it may crash. To support both 1.x and 2.x
versions of NumPy, modules must be compiled with NumPy 2.0.
Some module may need to rebuild instead e.g. with 'pybind11>=2.12'.
```

En esos proyectos no había cambiado nada. Los requisitos decían `numpy`, o `numpy>=1.24`, y aquel domingo el NumPy más nuevo que cumplía la condición pasó a ser otro programa.

NumPy lo había advertido en las notas de la versión: los paquetes «compilados con una versión 1.xx de NumPy no funcionarán con NumPy 2.0»<sup class="cite">[<a href="#ref-1" id="cite-2" data-ref="1" aria-label="Referencia 1: NumPy 2.0.0 release notes, and the error in practice: PyTorch issue #129310.">1</a>]</sup>. PyTorch se puso al día cinco semanas más tarde, con la 2.4.0. Todos los que reinstalaron en ese intervalo descubrieron de qué estaba hecho en realidad su modelo.

Está hecho de algo más que pesos. Cuando perevod, el traductor del curso, traduce una frase, sus 38 MB de pesos son solo una de las piezas que intervienen. Alrededor están su código, tres docenas de paquetes de Python, el propio Python, las bibliotecas del sistema que cargan Python y PyTorch, y un procesador.

Cambie cualquiera de esas piezas y tendrá otro programa, que quizá dé las mismas traducciones, quizá no, y quizá ni siquiera arranque.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/09/es/hero-light.png" width="760" alt="Las piezas que intervienen cuando perevod traduce y cómo se fija cada una. Una pila con los pesos, el código de perevod, los paquetes de Python, Python con las bibliotecas de Debian, la construcción y el procesador. A los pesos los fija el commit del modelo; al código, una etiqueta de git; a los paquetes, un archivo de bloqueo con hashes; a Python y Debian, el digest de la imagen base; a la construcción, un BuildKit fijado y la hora del commit. Al procesador no puede fijarlo ninguna imagen" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/09/es/hero-dark.png" width="760" alt="Las piezas que intervienen cuando perevod traduce y cómo se fija cada una. Una pila con los pesos, el código de perevod, los paquetes de Python, Python con las bibliotecas de Debian, la construcción y el procesador. A los pesos los fija el commit del modelo; al código, una etiqueta de git; a los paquetes, un archivo de bloqueo con hashes; a Python y Debian, el digest de la imagen base; a la construcción, un BuildKit fijado y la hora del commit. Al procesador no puede fijarlo ninguna imagen" loading="lazy">

En esta lección fijaremos todas las piezas menos el procesador y las reuniremos en una imagen de Docker que tiene los mismos bytes cada vez que se construye. Así cualquiera puede comprobar que se construyó a partir del código publicado.

Después la desarmaremos sin Docker y ejecutaremos el modelo que lleva dentro. Y al final publicaremos el mismo modelo de otra manera, en una página web gratuita que traduce dentro del navegador, en el dispositivo de quien la visita.

**Qué vamos a hacer**

1. Ver cómo una misma lista de requisitos da tres programas distintos en tres fechas diferentes.
2. Congelar la lista en un archivo de bloqueo con hashes y ver cómo pip rechaza una descarga que no coincide.
3. Desarmar a mano una imagen de contenedor y mirar qué son el registro, los manifiestos, las capas y los digests.
4. Averiguar por qué difieren dos construcciones de un mismo Dockerfile y eliminar las causas una por una.
5. Escribir el Dockerfile de perevod y una tarea de GitHub Actions que construya la imagen dos veces y la publique.
6. Descargar sin Docker la imagen publicada, ejecutar el modelo que lleva dentro y comprobar los pesos.
7. Exportar el modelo a ONNX y ejecutarlo en el navegador, desde un Space gratuito de Hugging Face.

**Qué hace falta**: una CPU, como en las lecciones 7 y 8. Docker no hace falta. Kaggle y Colab no lo tienen, así que el notebook hará a mano lo que hace Docker, y no hay mejor manera de entender qué es una imagen.

El notebook descarga la imagen publicada (unos 365 MB) y termina en unos minutos. Si tiene Docker en su computadora, en la lección encontrará también los comandos que construyen la imagen y la ponen en marcha.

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
import gzip
import hashlib
import io
import json
import math
import os
import py_compile
import shutil
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
from huggingface_hub import hf_hub_download

print("Python", sys.version.split()[0], "on", os.uname().machine)
```

<pre class="tfs-printed" markdown="0"><code>Python 3.13.15 on x86_64</code></pre>

## 1. Una lista de requisitos, tres programas
{: id="1-one-requirements-list-three-programs"}

Partimos de la versión 0.2.0 de perevod, la que publicamos en la lección 8. Del repositorio del curso nos basta la carpeta `perevod/`, tal como estaba en la etiqueta de esa versión.

```python
REPO = WORK_DIR / "course"
shutil.rmtree(REPO, ignore_errors=True)
URL = "https://github.com/mlsamurai/transformers-from-scratch"
QUIET = ["-c", "advice.detachedHead=false"]
subprocess.run(["git", *QUIET, "clone", "-q", "--depth", "1", "--branch", "perevod-v0.2.0",
                "--filter=blob:none", "--sparse", URL, str(REPO)], check=True)
subprocess.run(["git", "sparse-checkout", "set", "perevod"], cwd=REPO, check=True)
os.chdir(REPO)


def write(path, text):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text.lstrip("\n"), encoding="utf-8")


def replace(path, old, new):
    text = Path(path).read_text(encoding="utf-8")
    assert text.count(old) == 1, old
    Path(path).write_text(text.replace(old, new), encoding="utf-8")


print(Path("perevod/pyproject.toml").read_text().split("[project.scripts]")[0])
```

<pre class="tfs-printed" markdown="0"><code>[project]
name = &quot;perevod&quot;
dynamic = [&quot;version&quot;]  # read from src/perevod/__init__.py, see [tool.hatch.version]
description = &quot;English-to-Russian translation with a small Transformer built from scratch&quot;
readme = &quot;README.md&quot;
license = &quot;MIT&quot;
requires-python = &quot;&gt;=3.10&quot;
dependencies = [
    &quot;torch&gt;=2.1&quot;,
    &quot;tokenizers&gt;=0.15&quot;,
    &quot;huggingface_hub&gt;=0.20&quot;,
    &quot;safetensors&gt;=0.4&quot;,
]

[project.optional-dependencies]
serve = [&quot;fastapi&gt;=0.110&quot;, &quot;uvicorn&gt;=0.29&quot;]
demo = [&quot;fastapi&gt;=0.110&quot;, &quot;uvicorn&gt;=0.29&quot;, &quot;gradio&gt;=4.40&quot;]
test = [&quot;pytest&gt;=8&quot;, &quot;ruff&gt;=0.6&quot;, &quot;sacrebleu&gt;=2.4&quot;, &quot;pandas&gt;=2.0&quot;, &quot;pyarrow&gt;=14&quot;,
        &quot;fastapi&gt;=0.110&quot;, &quot;httpx&gt;=0.27&quot;]</code></pre>

Las dependencias están escritas como intervalos: `torch>=2.1` significa «cualquier PyTorch a partir de la 2.1». Para un paquete que instalan otros es lo correcto, porque perevod tendrá que convivir con lo que ya haya en cada máquina, y la guía de empaquetado de Python considera «demasiado restrictivo» pedir ahí versiones exactas<sup class="cite">[<a href="#ref-2" id="cite-3" data-ref="2" aria-label="Referencia 2: Python Packaging User Guide: installrequires vs requirements files.">2</a>]</sup>. Pero un intervalo es una pregunta, y pip la contesta el día de la instalación.

La pregunta también se puede hacer con otra fecha. [uv](https://docs.astral.sh/uv/), un sustituto rápido de pip escrito en Rust, puede resolver los requisitos como si estuviéramos en una fecha anterior. Con `--exclude-newer` ignora todos los archivos subidos después del día que se le indique.

Estas son las versiones que se obtienen con los requisitos de perevod, incluido el extra del servidor, un año antes de esta lección, medio año antes y el día en que se hizo el archivo de bloqueo:

```python
!{sys.executable} -m pip install -q uv==0.12.24
UV = [sys.executable, "-m", "uv"]


def resolve(day):
    command = [*UV, "pip", "compile", "perevod/pyproject.toml", "--extra", "serve",
               "--python-version", "3.12", "--python-platform", "x86_64-manylinux_2_28",
               "--torch-backend", "cpu", "--exclude-newer", day,
               "--no-header", "--no-annotate", "--quiet"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    versions = {}
    for line in result.stdout.splitlines():
        name, version = line.split("==")
        versions[name] = version
    return versions


DAYS = ["2025-10-27T00:00:00Z", "2026-04-27T00:00:00Z", "2026-10-27T00:00:00Z"]
resolved = {}
for day in DAYS:
    resolved[day[:10]] = resolve(day)

DIRECT = ["torch", "tokenizers", "huggingface-hub", "safetensors", "fastapi", "uvicorn"]
rows = []
for name in DIRECT:
    row = {"package": name}
    for day, versions in resolved.items():
        row[day] = versions[name]
    rows.append(row)
display(table(pd.DataFrame(rows)))

first, last = resolved["2025-10-27"], resolved["2026-10-27"]
changed = []
for name in first:
    if name in last and first[name] != last[name]:
        changed.append(name)
print(len(first), "packages a year ago,", len(last), "on the release day")
print(len(changed), "packages installed on both days, at different versions")
print("gone:", sorted(set(first) - set(last)))
print("new: ", sorted(set(last) - set(first)))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">package</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">2025-10-27</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">2026-04-27</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">2026-10-27</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">torch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2.9.0+cpu</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2.10.0+cpu</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2.14.1+cpu</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">tokenizers</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.22.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.22.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.23.3</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">huggingface-hub</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.36.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1.12.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2.3.0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">safetensors</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.6.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.7.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.8.0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">fastapi</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.120.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.136.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.162.0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">uvicorn</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.38.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.46.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.54.0</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>34 packages a year ago, 33 on the release day
24 packages installed on both days, at different versions
gone: [&#x27;certifi&#x27;, &#x27;charset-normalizer&#x27;, &#x27;requests&#x27;, &#x27;sniffio&#x27;, &#x27;urllib3&#x27;]
new:  [&#x27;httpcore2&#x27;, &#x27;httpx2&#x27;, &#x27;opentelemetry-api&#x27;, &#x27;truststore&#x27;]</code></pre>

<p class="takeaway" markdown="1">Un solo `pyproject.toml` y tres programas. De los paquetes que se instalaban un año antes y se siguen instalando el día de la publicación, 24 han cambiado de versión.</p>

PyTorch avanza varias versiones, y con cada una cambian rutinas de cálculo, valores por defecto y advertencias. huggingface-hub, que descarga el modelo, salta dos versiones mayores.

Y esos son solo los paquetes que perevod pide por su nombre. De los que se instalan como dependencias de esos paquetes, la mayoría cambió también de versión, y algunos se sustituyeron por completo, como una biblioteca de HTTP que dejó su lugar a otra. Nada de esto es un error, porque eso es lo que pide un intervalo.

Para una biblioteca, ese es el trato. Para un servicio es una apuesta, porque el servidor que se prueba hoy y el que se reinicie el mes que viene instalarán código distinto. Donald Stufft, que mantuvo pip y PyPI durante años, marcó la frontera en 2013<sup class="cite">[<a href="#ref-3" id="cite-4" data-ref="3" aria-label="Referencia 3: Stufft, D. (2013). setup.py vs requirements.txt. Abstract and concrete dependencies.">3</a>]</sup>:

<blockquote class="pull" markdown="1">
Una biblioteca suele preferir intervalos de versiones muy abiertos; una aplicación quiere dependencias muy concretas.

<cite>Donald Stufft</cite>
</blockquote>

perevod es las dos cosas. Conserva los intervalos en `pyproject.toml` para quien lo instala como biblioteca, y el servicio se despliega con un segundo archivo que fija todos los paquetes, el **archivo de bloqueo** (lock file).

## 2. Un archivo de bloqueo con hashes
{: id="2-a-lock-file-with-hashes"}

Antes hay que hacer un cambio cuya necesidad solo se vio al construir la imagen. En una computadora portátil siempre hay algún otro paquete que ya ha instalado NumPy. La imagen contiene solo lo que pide perevod, y ahí NumPy falta. PyTorch, que intenta importarlo al cargarse, imprime `Failed to initialize NumPy: No module named 'numpy'`. perevod nunca llama a NumPy, así que no se rompe nada, pero un servidor que arranca con una advertencia acostumbra a la gente a ignorar las advertencias. Desde ahora perevod pide NumPy de forma explícita:

```python
replace("perevod/pyproject.toml", '    "safetensors>=0.4",\n',
        '    "safetensors>=0.4",\n'
        '    "numpy>=1.24",  # perevod doesn\'t use it, '
        'but PyTorch warns on import without it\n')
```

Y ahora, el archivo de bloqueo. `uv pip compile` resuelve los requisitos una vez y escribe el resultado, con una versión exacta por paquete. Aquí importan tres opciones:

- `--universal` hace un solo archivo para todas las plataformas. Si la respuesta depende de la plataforma, la línea lleva un marcador, como
  `; sys_platform == 'win32'`, y pip se salta las líneas que no corresponden a su plataforma.
- `--torch-backend cpu` toma del índice del propio PyTorch la versión solo para CPU. El wheel de Linux que PyPI da por defecto
  está construido con CUDA y arrastra las bibliotecas de NVIDIA, que a un servidor de traducción sin GPU no le sirven de nada.
  Para torch 2.14.1 son unos 3 GB de descarga, frente a los 196 MB de la versión para CPU.
- `--generate-hashes` anota junto a cada versión el sha256 de todos los archivos desde los que se puede instalar.

Para esta lección añadimos una más, `--exclude-newer`, con el día en que se hizo el bloqueo de perevod 0.3. Así el notebook obtendrá el mismo resultado aunque usted lo ejecute dentro de un año.

```python
LOCKED_ON = "2026-10-27T12:00:00Z"  # the day perevod 0.3's lock was made
COMPILE = [*UV, "pip", "compile", "--universal", "--python-version", "3.12",
           "--generate-hashes", "--exclude-newer", LOCKED_ON, "--quiet"]
subprocess.run([*COMPILE, "pyproject.toml", "--extra", "serve", "--torch-backend", "cpu",
                "-o", "requirements.lock"], cwd="perevod", check=True)

lock = Path("perevod/requirements.lock").read_text()
pins = []
for line in lock.splitlines():
    if "==" in line and not line.startswith((" ", "#")):
        pins.append(line.rstrip(" \\"))
print(len(pins), "pinned lines,", lock.count("--hash=sha256:"), "hashes")
for pin in pins:
    if pin.startswith(("torch==", "numpy==", "huggingface-hub==")):
        print(pin)
```

<pre class="tfs-printed" markdown="0"><code>37 pinned lines, 582 hashes
huggingface-hub==2.3.0
numpy==2.5.4
torch==2.14.1 ; sys_platform == &#x27;darwin&#x27;
torch==2.14.1+cpu ; sys_platform != &#x27;darwin&#x27;</code></pre>

A PyTorch le corresponden dos líneas. En macOS el wheel de PyPI ya es solo para CPU y el índice de PyTorch no tiene versión `+cpu`, de modo que allí el bloqueo toma el wheel normal, y en los demás sistemas, el `+cpu`.

Gracias a los hashes, el bloqueo es algo más que una lista de versiones. Una versión es un nombre, y qué bytes hay detrás de ese nombre lo decide quien controla el índice, un espejo o un proxy que esté en el camino.

El hash, en cambio, se calcula con los propios bytes. Si todas las líneas llevan uno, pip pasa a un modo de comprobación en el que «los hashes son obligatorios para *todos* los requisitos», y cada archivo descargado tiene que coincidir con alguno de ellos<sup class="cite">[<a href="#ref-4" id="cite-5" data-ref="4" aria-label="Referencia 4: pip: secure installs and hash-checking mode; uv: uv pip compile and using uv with PyTorch.">4</a>]</sup>.

Probemos con un paquete pequeño del bloqueo, h11, una biblioteca de HTTP/1.1 que usa el servidor. Primero, tal como quedó fijado:

```python
lines = lock.splitlines()
start = 0
for k, line in enumerate(lines):
    if line.startswith("h11=="):
        start = k
entry = [lines[start]]
for line in lines[start + 1:]:
    if not line.startswith("    --hash"):
        break
    entry.append(line)
good = "\n".join(entry).rstrip(" \\") + "\n"
print(good)

PIP_DOWNLOAD = [sys.executable, "-m", "pip", "download", "--no-deps", "--require-hashes",
                "--no-color", "--disable-pip-version-check"]
shutil.rmtree(WORK_DIR / "downloads", ignore_errors=True)
Path(WORK_DIR / "good.txt").write_text(good)
subprocess.run([*PIP_DOWNLOAD, "-q", "-d", str(WORK_DIR / "downloads"),
                "-r", str(WORK_DIR / "good.txt")], check=True)
for path in sorted((WORK_DIR / "downloads").glob("h11-*")):
    print(path.name, "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest())
```

<pre class="tfs-printed" markdown="0"><code>h11==0.16.0 \
    --hash=sha256:4e35b956cf45792e4caa5885e69fba00bdbc6ffafbfa020300e549b208ee5ff1 \
    --hash=sha256:63cf8bbe7522de3bf65932fda1d9c2772064ffb3dae62d55932da54b31cb6c86

h11-0.16.0-py3-none-any.whl sha256:63cf8bbe7522de3bf65932fda1d9c2772064ffb3dae62d55932da54b31cb6c86</code></pre>

El archivo que descargó pip tiene uno de los hashes del bloqueo. Cambiemos ahora la última cifra hexadecimal de cada hash. Para pip será como si alguien hubiera sustituido el archivo que hay detrás de esa versión:

```python
bad_lines = []
for line in good.splitlines():
    if "--hash=sha256:" in line:
        digest = line.split("sha256:")[1][:64]
        last = "1" if digest[-1] == "0" else "0"
        line = line.replace(digest, digest[:-1] + last)
    bad_lines.append(line)
Path(WORK_DIR / "bad.txt").write_text("\n".join(bad_lines) + "\n")
shutil.rmtree(WORK_DIR / "tampered", ignore_errors=True)
result = subprocess.run([*PIP_DOWNLOAD, "-d", str(WORK_DIR / "tampered"),
                         "-r", str(WORK_DIR / "bad.txt")], capture_output=True, text=True)
print("pip exit code:", result.returncode)
print(result.stderr.strip().replace(str(WORK_DIR) + "/", ""))
print("files downloaded:", list((WORK_DIR / "tampered").glob("*")))
```

<pre class="tfs-printed" markdown="0"><code>pip exit code: 1
ERROR: THESE PACKAGES DO NOT MATCH THE HASHES FROM THE REQUIREMENTS FILE. If you have updated the package versions, please update the hashes. Otherwise, examine the package contents carefully; someone may have tampered with them.
    h11==0.16.0 from https://files.pythonhosted.org/packages/04/4b/29cac41a4d98d144bf5f6d33995617b185d14b22401f75ca86f384e87ff1/h11-0.16.0-py3-none-any.whl (from -r bad.txt (line 1)):
        Expected sha256 4e35b956cf45792e4caa5885e69fba00bdbc6ffafbfa020300e549b208ee5ff0
        Expected     or 63cf8bbe7522de3bf65932fda1d9c2772064ffb3dae62d55932da54b31cb6c80
             Got        63cf8bbe7522de3bf65932fda1d9c2772064ffb3dae62d55932da54b31cb6c86
files downloaded: []</code></pre>

pip se niega, dice de qué paquete se trata y pone los hashes que esperaba junto al que recibió. No guarda el archivo, y mucho menos lo instala. El bloqueo fija ya los bytes de cada archivo, además del número de versión.

En la instalación interviene otro programa que nadie pidió por su nombre, el **backend de construcción** (build backend). Para instalar perevod desde el código fuente, pip construye antes un wheel con hatchling, el backend que figura en `pyproject.toml`, y por defecto lo hace en un entorno recién creado, con el hatchling más nuevo que haya ese día.

Un hatchling más nuevo escribe en el wheel unos metadatos algo distintos. Por eso hatchling tendrá también su archivo de bloqueo, y el Dockerfile prescindirá del entorno recién creado:

```python
write("perevod/build.in", "hatchling\n")
subprocess.run([*COMPILE, "build.in", "-o", "build.lock"], cwd="perevod", check=True)
for line in Path("perevod/build.lock").read_text().splitlines():
    if "==" in line and not line.startswith((" ", "#")):
        print(line.rstrip(" \\"))
```

<pre class="tfs-printed" markdown="0"><code>hatchling==1.32.4
packaging==26.3
pathspec==1.1.1
pluggy==1.7.0
tomlkit==0.15.2
trove-classifiers==2026.9.21.13</code></pre>

## 3. Qué es una imagen
{: id="3-what-an-image-is"}

«Imagen de Docker» suena a imagen de disco, un solo archivo enorme. Por dentro hay unos cuantos documentos JSON pequeños y una pila de archivos tar, guardados en un registro, y el nombre de cada uno es su propio hash sha256. Todo se transmite por HTTP corriente, y descargarlo una vez a mano explica casi todo lo que queda de la lección.

Docker Hub, el registro de GitHub y los demás hablan un mismo protocolo, la especificación de distribución de la OCI. Para descargar una imagen, el cliente pide un **manifiesto** en `/v2/<name>/manifests/<tag>` y después baja de `/v2/<name>/blobs/<digest>` lo que el manifiesto enumera ([especificación de distribución de la OCI](https://github.com/opencontainers/distribution-spec/blob/main/spec.md#pulling-manifests)).

Para las imágenes públicas no hace falta cuenta, basta un token anónimo de corta duración. Estas son las cuatro solicitudes, convertidas en funciones:

```python
INDEX = "application/vnd.oci.image.index.v1+json"
MANIFEST = "application/vnd.oci.image.manifest.v1+json"
DOCKER_LIST = "application/vnd.docker.distribution.manifest.list.v2+json"
DOCKER_MANIFEST = "application/vnd.docker.distribution.manifest.v2+json"


def sha256(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def pull_token(registry, repository):
    scope = f"repository:{repository}:pull"
    if registry == "registry-1.docker.io":
        params = {"service": "registry.docker.io", "scope": scope}
        response = requests.get("https://auth.docker.io/token", params=params)
    else:
        response = requests.get(f"https://{registry}/token", params={"scope": scope})
    return response.json()["token"]


def get_manifest(registry, repository, reference, token):
    accept = ", ".join([INDEX, MANIFEST, DOCKER_LIST, DOCKER_MANIFEST])
    headers = {"Authorization": f"Bearer {token}", "Accept": accept}
    url = f"https://{registry}/v2/{repository}/manifests/{reference}"
    response = requests.get(url, headers=headers)
    response.raise_for_status()
    return response


def get_blob(registry, repository, digest, token):
    headers = {"Authorization": f"Bearer {token}"}
    url = f"https://{registry}/v2/{repository}/blobs/{digest}"
    response = requests.get(url, headers=headers)
    response.raise_for_status()
    assert sha256(response.content) == digest  # the name of a blob is the hash of its bytes
    return response.content
```

La imagen de perevod se construye sobre `python:3.12-slim`, la imagen oficial de Python en Debian. Se la pedimos a Docker Hub:

```python
HUB = "registry-1.docker.io"
hub_token = pull_token(HUB, "library/python")
response = get_manifest(HUB, "library/python", "3.12-slim", hub_token)
print("Content-Type:         ", response.headers["Content-Type"])
print("Docker-Content-Digest:", response.headers["Docker-Content-Digest"])
print("sha256 of the body:   ", sha256(response.content))

index = response.json()
rows = []
attestations = 0
for entry in index["manifests"]:
    platform = entry["platform"]
    if platform["architecture"] == "unknown":
        attestations += 1
        continue
    name = platform["os"] + "/" + platform["architecture"]
    if "variant" in platform:
        name += "/" + platform["variant"]
    rows.append({"platform": name, "manifest": entry["digest"][:19] + "…",
                 "bytes": entry["size"]})
display(table(pd.DataFrame(rows)))
print("and", attestations, "attestation manifests, one per image")
```

<pre class="tfs-printed" markdown="0"><code>Content-Type:          application/vnd.oci.image.index.v1+json
Docker-Content-Digest: sha256:aa943ce411423c7582288f18707ff66eddcbaeb510502d747a72aeb34f30d159
sha256 of the body:    sha256:aa943ce411423c7582288f18707ff66eddcbaeb510502d747a72aeb34f30d159</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">platform</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">manifest</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">bytes</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">linux/amd64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:1148dbb01461…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,746</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">linux/arm/v5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:e353f56390bc…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,748</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">linux/arm/v7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:e3f11fed4d77…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,748</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">linux/arm64/v8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:b224e2fe306f…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,748</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">linux/386</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:0f83099f3138…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,745</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">linux/ppc64le</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:20d5360eb0a6…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,748</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">linux/riscv64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:2628eda9aec1…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,748</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">linux/s390x</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:c806450897d2…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,746</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>and 8 attestation manifests, one per image</code></pre>

El **digest** que anuncia el registro es el sha256 de los bytes que envió, y para la especificación de imágenes de la OCI ese es el nombre del contenido. El digest «actúa como identificador del contenido y hace posible el direccionamiento por contenido» ([especificación de imágenes de la OCI: descriptores](https://github.com/opencontainers/image-spec/blob/main/descriptor.md)). Si cambia un solo byte, es otro objeto, con otro nombre.

Lo que hemos recibido es un **índice de imágenes**, con una imagen por arquitectura de procesador, desde x86-64 hasta los mainframes de IBM, y otras tantas atestaciones, que registran cómo se construyó cada una. `docker pull` toma la entrada que corresponde a su máquina. Sigamos la de x86-64 hasta su **configuración** y sus **capas**:

```python
for entry in index["manifests"]:
    if entry["platform"]["architecture"] == "amd64":
        amd64 = entry
manifest = get_manifest(HUB, "library/python", amd64["digest"], hub_token).json()
config_digest = manifest["config"]["digest"]
config = json.loads(get_blob(HUB, "library/python", config_digest, hub_token))
print("built:", config["created"])
for item in config["config"]["Env"]:
    if item.startswith("PYTHON_VERSION"):
        print(item)

steps = []
for step in config["history"]:
    if not step.get("empty_layer"):
        steps.append(step["created_by"])
rows = []
for layer, step in zip(manifest["layers"], steps, strict=True):
    command = " ".join(step.split())
    rows.append({"layer": layer["digest"][:19] + "…", "MB": layer["size"] / 1e6,
                 "made by": command[:58]})
display(table(pd.DataFrame(rows), digits=1))
```

<pre class="tfs-printed" markdown="0"><code>built: 2026-10-28T02:03:39.583192962Z
PYTHON_VERSION=3.12.16</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">layer</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">MB</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">made by</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:6fc242d221a6…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">29.9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"># debian.sh --arch &#x27;amd64&#x27; out/ &#x27;trixie&#x27; &#x27;@1793059200&#x27;</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:3eb771151506…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">RUN /bin/sh -c set -eux; apt-get update; apt-get install -</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:f574edac59d9…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">RUN /bin/sh -c set -eux; savedAptMark=&quot;$(apt-mark showmanu</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:acca7542dfc7…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">RUN /bin/sh -c set -eux; for src in idle3 pip3 pydoc3 pyth</td></tr></tbody></table></div>

Esa es toda la estructura:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/09/es/anatomy-light.png" width="760" alt="En una imagen, cada nivel nombra al siguiente por su sha256. Una etiqueta apunta al índice de imágenes, que enumera por su digest un manifiesto para cada plataforma. El manifiesto enumera del mismo modo una configuración y las capas. La configuración guarda el entorno, el comando y el hash de cada capa desempaquetada; cada capa es un tar comprimido con los archivos que cambió un paso del Dockerfile. Por eso el digest de arriba fija todos los bytes que hay debajo" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/09/es/anatomy-dark.png" width="760" alt="En una imagen, cada nivel nombra al siguiente por su sha256. Una etiqueta apunta al índice de imágenes, que enumera por su digest un manifiesto para cada plataforma. El manifiesto enumera del mismo modo una configuración y las capas. La configuración guarda el entorno, el comando y el hash de cada capa desempaquetada; cada capa es un tar comprimido con los archivos que cambió un paso del Dockerfile. Por eso el digest de arriba fija todos los bytes que hay debajo" loading="lazy">

Una **capa** es un tar comprimido con gzip que reúne los archivos que añadió o cambió un paso del Dockerfile. La **configuración** es un documento JSON con lo que Docker necesita para arrancar: las variables de entorno, el usuario, el comando y el hash de cada capa desempaquetada.

El **manifiesto** enumera por su digest la configuración y las capas, y el **índice** enumera los manifiestos. Cada nivel nombra al siguiente por su hash, y por eso el digest de arriba fija todos los bytes de abajo. `FROM python:3.12-slim@sha256:…` fija la imagen base entera, hasta el último archivo.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

`FROM python:3.12-slim` no fija nada. Una etiqueta es un puntero, y Docker lo dice con claridad: «Las etiquetas de las imágenes son mutables, de modo que quien publica puede actualizar una etiqueta para que apunte a una imagen nueva» ([Docker: buenas prácticas de construcción](https://docs.docker.com/build/building/best-practices/#pin-base-image-versions)).
</div>

Las imágenes oficiales se reconstruyen cada vez que Debian o Python publican una corrección, y sus responsables «procuran publicar imágenes actualizadas al menos una vez al mes en el caso de Debian»<sup class="cite">[<a href="#ref-5" id="cite-6" data-ref="5" aria-label="Referencia 5: docker-library FAQ and Docker&#x27;s build best practices, on tags and digests.">5</a>]</sup>. Comparemos adónde apunta hoy la etiqueta con el digest que fija el Dockerfile de perevod, que es adonde apuntaba el día en que lo escribí:

```python
PINNED = "sha256:12316debbfb86890f6b2d825820612741ba527ad5a44e3902759141d572bfe8f"
today = response.headers["Docker-Content-Digest"]
if today == PINNED:
    print("python:3.12-slim still points to the image perevod pins")
else:
    print("python:3.12-slim has moved: today it points to", today[:19] + "…")
pinned = get_manifest(HUB, "library/python", PINNED, hub_token)
print("the pinned image is still served by its digest:", sha256(pinned.content) == PINNED)
```

<pre class="tfs-printed" markdown="0"><code>python:3.12-slim has moved: today it points to sha256:aa943ce41142…
the pinned image is still served by its digest: True</code></pre>

## 4. Por qué un Dockerfile da dos imágenes distintas
{: id="4-why-two-builds-of-one-dockerfile-differ"}

La definición con la que trabaja el proyecto reproducible-builds es estricta: «Una construcción es reproducible si, con el mismo código fuente, el mismo entorno de construcción y las mismas instrucciones, cualquiera puede recrear copias idénticas bit a bit de todos los artefactos especificados»<sup class="cite">[<a href="#ref-6" id="cite-7" data-ref="6" aria-label="Referencia 6: reproducible-builds.org: the definition, and SOURCEDATEEPOCH.">6</a>]</sup>.

En una imagen, «bit a bit» quiere decir que el digest del nivel superior es el mismo. El esfuerzo merece la pena, porque así cualquiera puede construir la imagen a partir del código publicado, comparar un solo hash y saber que la nuestra se hizo con ese código.

Docker no garantiza eso por defecto. Si construye dos veces el mismo Dockerfile sin usar la caché, obtendrá dos digests distintos.

Con la imagen de esta lección pasó justo eso en las dos primeras construcciones, y las diferencias estaban en sitios que no tienen nada que ver con el programa. Dos de ellas se pueden reproducir aquí mismo.

La primera es la hora. Una capa es un tar, y un tar guarda la hora de modificación de cada archivo. Empaquetemos el código de perevod como una capa y luego «guardemos» los mismos archivos un minuto más tarde, como si la CI acabara de descargar el repositorio:

```python
commit_time = subprocess.run(["git", "log", "-1", "--format=%ct"], capture_output=True,
                             text=True, check=True)
EPOCH = int(commit_time.stdout)  # the time of the commit the notebook started from


def layer_digest(folder, normalize):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for path in sorted(Path(folder).rglob("*")):
            info = tar.gettarinfo(str(path), arcname=str(path.relative_to(folder)))
            if normalize:
                info.mtime = min(info.mtime, EPOCH)  # no time later than the commit
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
            if path.is_file():
                with open(path, "rb") as file:
                    tar.addfile(info, file)
            else:
                tar.addfile(info)
    return sha256(gzip.compress(buffer.getvalue(), mtime=0))  # gzip stores a time too


def touch(path):
    stat = path.stat()
    os.utime(path, (stat.st_atime, stat.st_mtime + 60))


SOURCE = Path("perevod/src")
as_is = layer_digest(SOURCE, normalize=False)
normalized = layer_digest(SOURCE, normalize=True)
for path in SOURCE.rglob("*.py"):
    touch(path)
print("as on disk:", as_is[:23], "->", layer_digest(SOURCE, normalize=False)[:23])
print("normalized:", normalized[:23], "->", layer_digest(SOURCE, normalize=True)[:23])
```

<pre class="tfs-printed" markdown="0"><code>as on disk: sha256:9e9b126813cbaec2 -&gt; sha256:e673f23034cdb19a
normalized: sha256:c25edb033761b87c -&gt; sha256:c25edb033761b87c</code></pre>

En los archivos no ha cambiado un solo byte, y el digest es otro. El remedio es limitar todas las horas a la del commit, para que ninguna sea posterior, y borrar el nombre del propietario.

BuildKit, el motor que hay detrás de `docker build`, hace exactamente eso si se lo piden. Lee la hora en la variable `SOURCE_DATE_EPOCH`, una convención del proyecto reproducible-builds, y con la opción de exportación `rewrite-timestamp=true` la aplica como límite a todos los archivos de todas las capas<sup class="cite">[<a href="#ref-7" id="cite-8" data-ref="7" aria-label="Referencia 7: BuildKit: reproducible builds; Docker: image exporter options.">7</a>]</sup>.

La segunda causa se esconde dentro de los archivos. pip compila a bytecode cada `.py` que instala, y el resultado, un `.pyc`, queda guardado como caché. Todo `.pyc` empieza con un encabezado de 16 bytes que le dice a Python si esa caché sigue siendo válida. Por defecto, ahí va la hora de modificación del archivo fuente:

```python
module = Path("perevod/src/perevod/config.py")
target = WORK_DIR / "config.pyc"


def compiled():
    py_compile.compile(str(module), cfile=str(target))
    return target.read_bytes()


def header(pyc):
    flags = int.from_bytes(pyc[4:8], "little")
    if flags == 0:
        mtime = int.from_bytes(pyc[8:12], "little")
        size = int.from_bytes(pyc[12:16], "little")
        return f"flags {flags}, source modified at {mtime}, source size {size}"
    return f"flags {flags}, source hash {pyc[8:16].hex()}"


first = compiled()
touch(module)
second = compiled()
print(header(first))
print(header(second))
print("same bytes:", first == second)
```

<pre class="tfs-printed" markdown="0"><code>flags 0, source modified at 1793220667, source size 1856
flags 0, source modified at 1793220727, source size 1856
same bytes: False</code></pre>

Aunque se corrijan las horas del tar, la que está dentro del archivo se conserva, y pip instala miles de `.pyc`. El PEP 552 añadió un segundo tipo de encabezado, con un hash del código fuente en vez de la hora, y `py_compile`, al que pip llama por medio de `compileall`, adopta ese tipo automáticamente cuando `SOURCE_DATE_EPOCH` está definida<sup class="cite">[<a href="#ref-8" id="cite-9" data-ref="8" aria-label="Referencia 8: PEP 552: Deterministic pycs; pycompile.">8</a>]</sup>:

```python
os.environ["SOURCE_DATE_EPOCH"] = str(EPOCH)
first = compiled()
touch(module)
second = compiled()
del os.environ["SOURCE_DATE_EPOCH"]
print(header(first))
print(header(second))
print("same bytes:", first == second)
```

<pre class="tfs-printed" markdown="0"><code>flags 3, source hash 6e4327a19146f24e
flags 3, source hash 6e4327a19146f24e
same bytes: True</code></pre>

Un 3 en los flags significa «hash comprobado». Al importar el módulo, Python compara el hash guardado con el del código fuente, y los bytes ya no dependen de cuándo se guardó el archivo.

En el Dockerfile, sin embargo, hay una trampa. BuildKit le entrega `SOURCE_DATE_EPOCH` a la construcción, pero un paso `RUN` solo ve los argumentos que el Dockerfile declara con `ARG`. Si falta esa línea, el pip de la imagen no ve la variable.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/09/es/pyc-light.png" width="760" alt="Con la hora en el encabezado, los dos .pyc difieren; con el hash, son idénticos. Los primeros 16 bytes de un .pyc compilado dos veces a partir del mismo código, guardado con un minuto de diferencia. Por defecto contienen el número mágico, los flags 0, la hora del código fuente y su tamaño, y como la hora cambia, los archivos difieren. Con SOURCE_DATE_EPOCH definida contienen el número mágico, los flags 3 y un hash del código fuente de 8 bytes, y los dos archivos son iguales" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/09/es/pyc-dark.png" width="760" alt="Con la hora en el encabezado, los dos .pyc difieren; con el hash, son idénticos. Los primeros 16 bytes de un .pyc compilado dos veces a partir del mismo código, guardado con un minuto de diferencia. Por defecto contienen el número mágico, los flags 0, la hora del código fuente y su tamaño, y como la hora cambia, los archivos difieren. Con SOURCE_DATE_EPOCH definida contienen el número mágico, los flags 3 y un hash del código fuente de 8 bytes, y los dos archivos son iguales" loading="lazy">

Esta es la lista de causas, desde las primeras construcciones ingenuas hasta dos idénticas:

| Qué cambiaba | Por qué | Cómo se arregla |
|---|---|---|
| la hora de los archivos, en todas las capas | cada archivo lleva la hora en que se escribió | `SOURCE_DATE_EPOCH` y `rewrite-timestamp=true` |
| las fechas en la configuración de la imagen | salen del reloj en el momento de construir | `SOURCE_DATE_EPOCH` |
| todos los `.pyc` que escribió pip | el encabezado contiene la hora del código fuente | `ARG SOURCE_DATE_EPOCH`, para que pip la vea |
| un archivo de log en la capa del modelo | hf-xet le pone la hora por nombre | borrarlo en el mismo `RUN` |
| la imagen base, al mes siguiente | la etiqueta se mueve | `FROM python:3.12-slim@sha256:…` |
| los paquetes, al mes siguiente | salen versiones nuevas | el archivo de bloqueo, con hashes |
| los metadatos del wheel | pip descarga el hatchling más nuevo | `build.lock` y `--no-build-isolation` |
| los tar y el análisis del Dockerfile | cada versión de BuildKit escribe y analiza a su manera | la versión de BuildKit, fijada en la CI |
| las atestaciones | anotan cuándo y dónde se construyó | `--provenance=false --sbom=false` |

En general también puede variar el orden de las entradas dentro del tar, aunque en eso las construcciones de BuildKit coincidieron. Además, en esta tabla falta una causa. perevod 0.3.0 se publicó con ella, y la veremos en la sección 7.

## 5. El Dockerfile de perevod
{: id="5-perevods-dockerfile"}

Antes de la imagen, dos cambios pequeños en el paquete. Una imagen se ejecuta donde nadie la ve, así que conviene que pueda identificarse. Por eso `/health` informa ahora del commit del modelo, además de la versión del paquete. El traductor anota de dónde salieron los pesos. Lo que se descarga del Hub queda en una carpeta que lleva el nombre de su commit, y de ahí se toma el dato:

```python
TRANSLATOR = "perevod/src/perevod/translator.py"
replace(TRANSLATOR, "        self.generation = generation\n",
        "        self.generation = generation\n"
        "        self.source = None  "
        "# where the weights came from; from_pretrained fills it in\n")
replace(TRANSLATOR,
        "        if not path.is_dir():\n"
        "            path = Path(snapshot_download(model, revision=revision, "
        "allow_patterns=FILES))\n",
        "        if path.is_dir():\n"
        "            source = str(path)\n"
        "        else:\n"
        "            path = Path(snapshot_download(model, revision=revision, "
        "allow_patterns=FILES))\n"
        '            source = f"{model}@{path.name}"  '
        "# a snapshot's folder is named by its commit\n")
replace(TRANSLATOR,
        "        return cls(network.to(device), tokenizer, "
        "GenerationConfig.from_dict(settings))\n",
        "        generation = GenerationConfig.from_dict(settings)\n"
        "        translator = cls(network.to(device), tokenizer, generation)\n"
        "        translator.source = source\n"
        "        return translator\n")
```

El servidor lo devuelve en su respuesta, y una de las pruebas lo comprueba:

```python
replace("perevod/src/perevod/server.py",
        "    async def health():\n"
        '        return {"status": "ok", "version": __version__}\n',
        "    async def health():  "
        "# what is running: the package's version and the model's commit\n"
        "        model = app.state.batcher.translator.source\n"
        '        return {"status": "ok", "version": __version__, "model": model}\n')
replace("perevod/tests/test_server.py",
        "def test_the_health_check(client):\n"
        '    assert client.get("/health").json()["status"] == "ok"\n',
        "def test_the_health_check_names_the_model(client, tiny_dir):\n"
        '    health = client.get("/health").json()\n'
        '    assert health["status"] == "ok"\n'
        '    assert health["model"] == str(tiny_dir)\n')
replace("perevod/src/perevod/__init__.py", '__version__ = "0.2.0"', '__version__ = "0.3.1"')
```

Y ahora el Dockerfile, de arriba abajo.

`FROM` toma la imagen de Python por su digest, como vimos en la sección 3. El analizador del Dockerfile forma parte de BuildKit, de modo que queda fijado en cuanto se fija en la CI la versión de BuildKit. (Una primera línea `# syntax=` puede pedir un analizador más nuevo, que llega como una imagen aparte; en ese caso, fíjela también por su digest.)

`ARG SOURCE_DATE_EPOCH` es la línea de la sección 4, la que hace que pip vea la hora de la construcción. Después se crea un usuario con uid 1000, para no trabajar como root. Un proceso que no tiene motivos para escribir en el sistema no debería poder hacerlo.

Las dependencias se instalan antes que el código y exactamente como están en el bloqueo. `--require-hashes` activa las comprobaciones, y `--no-deps` hace que pip instale solo lo que figura en la lista, donde ya está todo. El orden importa, además, por la velocidad.

Docker guarda en caché cada paso y lo repite solo cuando cambia algo de lo que depende. Por eso va primero el paso lento, el que instala PyTorch, que es también el que menos cambia, y al editar el código de perevod se rehacen únicamente los pasos baratos que vienen detrás.

El paquete se instala con `--no-build-isolation`, para que pip lo construya con el hatchling fijado, el del paso anterior. Después llega el modelo, en una carpeta propia y en el commit que fija perevod.

Además del modelo, la descarga deja otras cosas en `~/.cache`, y todas se borran en el mismo paso, porque un archivo borrado en un paso posterior se queda para siempre en la capa anterior.

Por último, `HF_HUB_OFFLINE=1`. Con el contenedor en marcha «no se hará ninguna llamada HTTP al Hub de Hugging Face» ([huggingface_hub: variables de entorno](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables#hfhuboffline)), así que la imagen funciona donde no hay red y nunca descarga nada más sin avisar. Las líneas LABEL dicen de dónde salió la imagen; GitHub usa `org.opencontainers.image.source` para enlazarla con su repositorio.

```python
write("perevod/Dockerfile", """
# perevod's server with its model inside: one commit builds one image, bit for bit.
# The base image by digest; the Dockerfile's parser comes with BuildKit, pinned in CI.
FROM \\
    python:3.12-slim@sha256:12316debbfb86890f6b2d825820612741ba527ad5a44e3902759141d572bfe8f

# a fixed time instead of the clock: with it pip writes .pyc files that don't record when
ARG SOURCE_DATE_EPOCH
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1
RUN useradd --uid 1000 --create-home perevod
WORKDIR /home/perevod

# dependencies first, exactly as locked: they change least often, so this layer is cached
COPY requirements.lock build.lock ./
RUN pip install --require-hashes --no-deps -r requirements.lock -r build.lock \\
        --extra-index-url https://download.pytorch.org/whl/cpu

# the package itself, built with the locked build backend
COPY pyproject.toml README.md ./src/
COPY src ./src/src
RUN pip install --no-deps --no-build-isolation ./src && rm -rf ./src

# the model, at the commit this version of perevod was tested with, in a folder of its own;
# the rest of what the download leaves in ~/.cache goes: hf-xet's log is named by the time,
# and huggingface_hub caches a list of AI agents that the Hub can change at any moment
ENV HF_HUB_CACHE=/home/perevod/models
USER perevod
RUN python -c "from perevod import Translator; Translator.from_pretrained()" \\
    && rm -rf /home/perevod/.cache
ENV HF_HUB_OFFLINE=1

ARG VERSION=dev REVISION=unknown
LABEL org.opencontainers.image.source=https://github.com/mlsamurai/transformers-from-scratch \\
      org.opencontainers.image.version=$VERSION \\
      org.opencontainers.image.revision=$REVISION
EXPOSE 8000
CMD ["perevod-server", "--host", "0.0.0.0", "--port", "8000"]
""")
assert PINNED in Path("perevod/Dockerfile").read_text()
```

El contexto de construcción, la carpeta que Docker le envía a BuildKit, es `perevod/`. Un `.dockerignore` deja fuera lo que la imagen no necesita y lo que cambiaría sus bytes sin cambiar el programa, como las cachés de Python:

```python
write("perevod/.dockerignore", """
# only what the image needs: the code, its metadata and the lock files
tests
**/__pycache__
.pytest_cache
.ruff_cache
dist
build
*.egg-info
""")
```

En una computadora con Docker, la imagen se construye y se pone en marcha así, con las mismas opciones que usará la CI (Docker Desktop y OrbStack traen BuildKit):

```bash
cd perevod
export SOURCE_DATE_EPOCH=$(git log -1 --format=%ct)
docker buildx build . --build-arg SOURCE_DATE_EPOCH --provenance=false --sbom=false \
    --output type=docker,name=perevod:dev,rewrite-timestamp=true
docker run --rm -p 8000:8000 perevod:dev
```

Y así se ejecuta sin ninguna conexión de red, con el comando de la lección 7:

```bash
docker run --rm --network none perevod:dev perevod "Tom is afraid of the dark."
```

Hay una trampa para quien limite las CPU del contenedor. `docker run --cpus 2` limita el tiempo de CPU, pero deja a la vista todos los procesadores, y PyTorch no tiene en cuenta ese límite. Arranca tantos hilos como núcleos físicos tiene la máquina anfitriona, y todos compiten por el tiempo de dos CPU. Hay que indicárselo aparte, con `-e OMP_NUM_THREADS=2`.

## 6. Construir dos veces, publicar una
{: id="6-build-twice-publish-once"}

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

La reproducibilidad que nadie comprueba se acaba perdiendo. Un día un paso empieza a escribir la hora, y nadie se da cuenta hasta que importa. Por eso la tarea de CI que publica la imagen también comprueba que sea reproducible.
</div>

Cuando un pull request toca el paquete, la tarea construye la imagen dos veces, la segunda sin caché, y compara los dos digests. Cuando llega una etiqueta de versión, hace lo mismo y sube la primera construcción al registro de contenedores de GitHub, `ghcr.io`, con el nombre `ghcr.io/xmarva/perevod:<version>`.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/09/es/ci-light.png" width="760" alt="La tarea construye la imagen dos veces y falla si los digests no coinciden. Es una tarea de GitHub Actions que se pone en marcha con un pull request o con una etiqueta de versión. Construye la imagen para x86-64 y ARM, la vuelve a construir desde cero y compara los dos digests. Con una etiqueta de versión, además, la primera construcción se sube a ghcr.io/xmarva/perevod con la versión del paquete como etiqueta" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/09/es/ci-dark.png" width="760" alt="La tarea construye la imagen dos veces y falla si los digests no coinciden. Es una tarea de GitHub Actions que se pone en marcha con un pull request o con una etiqueta de versión. Construye la imagen para x86-64 y ARM, la vuelve a construir desde cero y compara los dos digests. Con una etiqueta de versión, además, la primera construcción se sube a ghcr.io/xmarva/perevod con la versión del paquete como etiqueta" loading="lazy">

El flujo de trabajo (workflow) está más abajo, y algunos detalles necesitan explicación. `SOURCE_DATE_EPOCH` es la hora del commit, y quien reconstruya ese commit el año que viene usará la misma.

Gracias a QEMU, un emulador, la máquina x86 de la CI construye también la imagen para ARM, que necesitan los Mac con Apple silicon y los servidores ARM. La versión de BuildKit está fijada, `moby/buildkit:v0.34.1`, porque otra podría empaquetar los mismos archivos en bytes distintos.

Las atestaciones están desactivadas, porque anotan cuándo y dónde se hizo una construcción y nunca salen dos iguales. La tarea inicia sesión en el registro con el token que GitHub le da a cada ejecución, y para eso necesita el permiso `packages: write`<sup class="cite">[<a href="#ref-9" id="cite-10" data-ref="9" aria-label="Referencia 9: GitHub: publishing Docker images and the Container registry.">9</a>]</sup>.

```python
write(".github/workflows/image.yml", """
name: image

# perevod's Docker image. On pull requests that touch the package: build it twice and check
# that the two builds are the same, bit for bit. On a release tag: the same, and publish it.
on:
  push:
    tags: ["perevod-v*"]
  pull_request:
    paths: ["perevod/**", ".github/workflows/image.yml"]

env:
  IMAGE: ghcr.io/xmarva/perevod
  PLATFORMS: linux/amd64,linux/arm64
  # OCI media types in both builds, and no attestations: those record when and where a build
  # ran, so no two builds have the same ones
  OUTPUT: oci-mediatypes=true,rewrite-timestamp=true
  PUSH: ${{ github.ref_type == 'tag' }}  # only a release tag publishes

jobs:
  image:
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write
    steps:
      - uses: actions/checkout@v7
      - uses: docker/setup-qemu-action@v4  # runs the arm64 build on an x86 machine
      - uses: docker/setup-buildx-action@v4
        with:
          driver-opts: image=moby/buildkit:v0.34.1  # a pinned builder writes the same bytes
      - name: Settings from the commit
        run: |
          echo "SOURCE_DATE_EPOCH=$(git log -1 --format=%ct)" >> "$GITHUB_ENV"
          init=perevod/src/perevod/__init__.py
          version=$(sed -n 's/^__version__ = "\\(.*\\)"$/\\1/p' "$init")
          echo "VERSION=$version" >> "$GITHUB_ENV"
          echo "REVISION=$GITHUB_SHA" >> "$GITHUB_ENV"
      - name: The tag matches the package's version
        if: github.ref_type == 'tag'
        run: test "$GITHUB_REF_NAME" = "perevod-v$VERSION"
      - uses: docker/login-action@v4
        if: github.ref_type == 'tag'
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}
      - name: Build, and push on a release tag
        run: |
          docker buildx build perevod --platform "$PLATFORMS" \\
            --provenance=false --sbom=false \\
            --build-arg SOURCE_DATE_EPOCH --build-arg VERSION --build-arg REVISION \\
            --output "type=image,name=$IMAGE:$VERSION,push=$PUSH,$OUTPUT" \\
            --metadata-file first.json
      - name: Build again from scratch, and compare
        run: |
          docker buildx build perevod --platform "$PLATFORMS" \\
            --provenance=false --sbom=false --no-cache \\
            --build-arg SOURCE_DATE_EPOCH --build-arg VERSION --build-arg REVISION \\
            --output "type=oci,dest=second.tar,$OUTPUT" --metadata-file second.json
          first=$(jq -r '."containerimage.digest"' first.json)
          second=$(jq -r '."containerimage.digest"' second.json)
          echo "first build:  $first"
          echo "second build: $second"
          test "$first" = "$second"
""")
```

Al README se añaden los comandos que ponen en marcha la imagen y también los del servidor, que en el README de la 0.2.0 no aparecían:

````python
replace("perevod/README.md", 'perevod "I think, therefore I am."',
        'perevod "Tom is afraid of the dark."')
replace("perevod/README.md", "The model was trained on short everyday sentences", """\
As a service, with an HTTP API at `/translate`, its documentation at `/docs`, and with
`--demo` a page at `/`:

```bash
pip install "perevod[demo] @ git+$REPO#subdirectory=perevod"
perevod-server --port 8000 --demo
```

Or from the image of a release, with the model inside, which needs no network to run:

```bash
docker run --rm -p 8000:8000 ghcr.io/xmarva/perevod:0.3.1
curl -X POST localhost:8000/translate -H "Content-Type: application/json" \\
    -d '{"text": "Hello!"}'
```

The model was trained on short everyday sentences""")
````

Una etiqueta de versión pone en marcha el flujo ([sus ejecuciones](https://github.com/mlsamurai/transformers-from-scratch/actions/workflows/image.yml)), y al final del log hay dos digests iguales o una tarea fallida. La imagen que subió es pública, de modo que el notebook puede comprobar el resultado por su cuenta. Esta vez el registro es el de GitHub, pero las cuatro solicitudes son las mismas:

```python
VERSION = "0.3.1"
GHCR = "ghcr.io"
IMAGE = "xmarva/perevod"
ghcr_token = pull_token(GHCR, IMAGE)
response = get_manifest(GHCR, IMAGE, VERSION, ghcr_token)
print(f"{GHCR}/{IMAGE}:{VERSION}", response.headers["Docker-Content-Digest"])

manifests = {}
configs = {}
for entry in response.json()["manifests"]:
    arch = entry["platform"]["architecture"]
    manifests[arch] = get_manifest(GHCR, IMAGE, entry["digest"], ghcr_token).json()
    config_digest = manifests[arch]["config"]["digest"]
    configs[arch] = json.loads(get_blob(GHCR, IMAGE, config_digest, ghcr_token))
for name, value in configs["amd64"]["config"]["Labels"].items():
    print(name, "=", value)
```

<pre class="tfs-printed" markdown="0"><code>ghcr.io/xmarva/perevod:0.3.1 sha256:8b46a084770cc8cd7aac71ca30ffd1c95807ad79af9200f5e7fb28464b27839b
org.opencontainers.image.revision = 1db63fa5a13dd09d00be9b7c6179850a1894500a
org.opencontainers.image.source = https://github.com/mlsamurai/transformers-from-scratch
org.opencontainers.image.version = 0.3.1</code></pre>

Las líneas LABEL dicen de qué commit salió la imagen. Además, las dos arquitecturas se pueden comparar capa por capa:

```python
def short(command):
    command = " ".join(command.split())
    command = command.split(" /bin/sh -c ")[-1].replace(" # buildkit", "")
    return command[:56]


steps = []
for step in configs["amd64"]["history"]:
    if not step.get("empty_layer"):
        steps.append(step["created_by"])
rows = []
for k, step in enumerate(steps):
    x86 = manifests["amd64"]["layers"][k]
    arm = manifests["arm64"]["layers"][k]
    same = "yes" if x86["digest"] == arm["digest"] else "no"
    rows.append({"step": short(step), "MB (x86)": x86["size"] / 1e6, "same on ARM": same})
display(table(pd.DataFrame(rows), digits=1))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">step</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">MB (x86)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">same on ARM</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"># debian.sh --arch &#x27;amd64&#x27; out/ &#x27;trixie&#x27; &#x27;@1792531975&#x27;</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">29.8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">set -eux; apt-get update; apt-get install -y --no-instal</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">set -eux; savedAptMark=&quot;$(apt-mark showmanual)&quot;; apt-get</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">set -eux; for src in idle3 pip3 pydoc3 python3 python3-c</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">useradd --uid 1000 --create-home perevod</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">WORKDIR /home/perevod</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">COPY requirements.lock build.lock ./</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">pip install --require-hashes --no-deps -r requirements.l</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">285.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">COPY pyproject.toml README.md ./src/</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">COPY src ./src/src</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">pip install --no-deps --no-build-isolation ./src &amp;&amp; rm -</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">python -c &quot;from perevod import Translator; Translator.fr</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35.9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td></tr></tbody></table></div>

La mayoría de las capas difieren, y así tiene que ser, porque Debian, Python y PyTorch se compilan para cada procesador. Las filas interesantes son las otras. Los archivos copiados tienen los mismos bytes en las dos arquitecturas. También los tiene la capa del modelo, aunque para crearla hubo que ejecutar Python en cada arquitectura (en ARM, dentro de un emulador) y guardar lo que escribió la descarga.

Dos procesadores distintos, uno de ellos emulado, dieron los mismos bytes, porque nada en esa capa depende de cuándo ni de dónde se hizo.

Otras dos capas nuestras, pequeñas, difieren por una razón que me costó encontrar. Las dos contienen marcas de tiempo heredadas de la imagen base, que se construyó por separado para cada arquitectura, con minutos de diferencia.

En la primera, `useradd` copia de `/etc/skel` los archivos de inicio del nuevo usuario y les deja la hora original. En la segunda, al ejecutarse pip, Python importa unos cuantos módulos de su biblioteca estándar que la imagen base aún no había compilado, y sus `.pyc` quedan en la capa que instala perevod.

El sistema de importación de Python escribe siempre la hora en el encabezado de esos archivos. No tiene en cuenta `SOURCE_DATE_EPOCH`, que solo cambia el comportamiento por defecto de `py_compile` y `compileall`. Y la hora que escribe es la del archivo de cada módulo en la biblioteca estándar.

`rewrite-timestamp` tampoco corrige esas horas, porque solo toca las posteriores a `SOURCE_DATE_EPOCH`, y estas son anteriores. Dentro de una misma arquitectura vienen fijadas con la imagen base, y por eso dos construcciones siguen coincidiendo.

Hay una prueba más exigente que la de la CI, que construye dos veces en la misma máquina, con minutos de diferencia. Lo que de verdad promete una construcción reproducible es que cualquiera, en cualquier lugar y más adelante, obtenga los mismos bytes.

Un día después de la publicación reconstruí el mismo commit en una computadora portátil, un Mac con ARM, con el mismo comando y la misma versión de BuildKit. En una instancia de BuildKit recién creada obtuve el digest publicado.

En otra, que ya había construido versiones anteriores, un directorio de una capa conservó la hora de una construcción anterior, y el digest fue distinto. Reconstruya siempre en una instancia nueva, como hace la CI.

## 7. La imagen sin Docker
{: id="7-the-image-without-docker"}

El notebook no puede ejecutar Docker, pero sí hacer lo que hace Docker cuando descarga una imagen: bajar las capas, cotejar cada una con su digest y desempaquetarlas unas encima de otras en una sola carpeta. Esa carpeta es el sistema de archivos de la imagen.

Al desempaquetar hay un detalle que importa. Una capa no puede modificar otra anterior, así que cuando un paso borra un archivo, su capa lleva una marca vacía llamada `.wh.<name>`, un **whiteout**. Al encontrarla, hay que quitar ese archivo de lo que se haya desempaquetado hasta entonces.

Además, un tar llegado de internet merece desconfianza. El filtro `data` de Python rechaza las entradas que irían a parar fuera de la carpeta, incluidos los enlaces a rutas absolutas, que apuntarían al sistema de esta máquina en lugar del de la imagen<sup class="cite">[<a href="#ref-10" id="cite-11" data-ref="10" aria-label="Referencia 10: Python: tarfile extraction filters; the dynamic loader: ld.so(8).">10</a>]</sup>.

```python
MACHINES = {"x86_64": ("amd64", "x86_64-linux-gnu", "ld-linux-x86-64.so.2"),
            "aarch64": ("arm64", "aarch64-linux-gnu", "ld-linux-aarch64.so.1")}
ARCH, TRIPLET, LOADER = MACHINES[os.uname().machine]
ROOT = WORK_DIR / "rootfs"
shutil.rmtree(ROOT, ignore_errors=True)
ROOT.mkdir()
refused = []


def unpack(member, path):
    name = Path(member.name)
    if name.name.startswith(".wh."):  # a whiteout: a later layer deleted this file
        gone = Path(path) / name.parent / name.name.removeprefix(".wh.")
        if gone.is_dir() and not gone.is_symlink():
            shutil.rmtree(gone)
        elif gone.exists() or gone.is_symlink():
            gone.unlink()
        return None
    try:
        return tarfile.data_filter(member, path)
    except tarfile.FilterError:
        refused.append(member.name)
        return None


start = time.time()
downloaded = 0
for layer in manifests[ARCH]["layers"]:
    data = get_blob(GHCR, IMAGE, layer["digest"], ghcr_token)  # checked against its digest
    downloaded += len(data)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        tar.extractall(ROOT, filter=unpack)
seconds = time.time() - start
print(f"{downloaded / 1e6:.0f} MB downloaded, checked and unpacked in {seconds:.0f} s")
print(len(refused), "links refused, for example", refused[:3])
```

<pre class="tfs-printed" markdown="0"><code>365 MB downloaded, checked and unpacked in 37 s
185 links refused, for example [&#x27;etc/alternatives/awk&#x27;, &#x27;etc/alternatives/awk.1.gz&#x27;, &#x27;etc/alternatives/builtins.7.gz&#x27;]</code></pre>

Las entradas rechazadas son enlaces de Debian, como `/etc/alternatives/awk`, que apuntan a rutas absolutas. Solo tienen sentido dentro del contenedor, y el programa no los necesita. Veamos qué ha quedado en la carpeta:

```python
print(sorted(path.name for path in ROOT.iterdir()))
site = ROOT / "usr/local/lib/python3.12/site-packages"
print(len(list(site.glob("*.dist-info"))), "installed packages")
models = ROOT / "home/perevod/models"
for path in sorted(models.rglob("*")):
    if path.is_file() and "snapshots" in path.parts:
        print(path.relative_to(models), f"{path.stat().st_size:,} bytes")
leftovers = []
if (ROOT / "home/perevod/.cache").exists():
    leftovers = list((ROOT / "home/perevod/.cache").rglob("*"))
print("anything in ~/.cache:", leftovers or "no")
```

<pre class="tfs-printed" markdown="0"><code>[&#x27;bin&#x27;, &#x27;boot&#x27;, &#x27;dev&#x27;, &#x27;etc&#x27;, &#x27;home&#x27;, &#x27;lib&#x27;, &#x27;lib64&#x27;, &#x27;media&#x27;, &#x27;mnt&#x27;, &#x27;opt&#x27;, &#x27;proc&#x27;, &#x27;root&#x27;, &#x27;run&#x27;, &#x27;sbin&#x27;, &#x27;srv&#x27;, &#x27;sys&#x27;, &#x27;tmp&#x27;, &#x27;usr&#x27;, &#x27;var&#x27;]
41 installed packages
models--xmarva--perevod-en-ru/snapshots/4abc0d63e862ca99d2bd99cd1007e4a9fe47c358/config.json 235 bytes
models--xmarva--perevod-en-ru/snapshots/4abc0d63e862ca99d2bd99cd1007e4a9fe47c358/generation_config.json 58 bytes
models--xmarva--perevod-en-ru/snapshots/4abc0d63e862ca99d2bd99cd1007e4a9fe47c358/model.safetensors 38,453,000 bytes
models--xmarva--perevod-en-ru/snapshots/4abc0d63e862ca99d2bd99cd1007e4a9fe47c358/tokenizer.json 1,230,871 bytes
anything in ~/.cache: no</code></pre>

Hay un sistema Linux, los paquetes de Python y el modelo, en el commit que fija perevod. ¿Es el mismo modelo que está en el Hub? El Hub guarda el sha256 de todos los archivos grandes, así que se lo preguntamos y calculamos el del archivo de la imagen:

```python
from huggingface_hub import HfApi

MODEL = "xmarva/perevod-en-ru"
REVISION = "4abc0d63e862ca99d2bd99cd1007e4a9fe47c358"
info = HfApi().model_info(MODEL, revision=REVISION, files_metadata=True)
for file in info.siblings:
    if file.rfilename == "model.safetensors":
        hub_sha = file.lfs.sha256
snapshot = models / "models--xmarva--perevod-en-ru" / "snapshots" / REVISION
weights = snapshot / "model.safetensors"
image_sha = hashlib.sha256(weights.read_bytes()).hexdigest()
print("on the Hub:   ", hub_sha)
print("in the image: ", image_sha)
print("the same:", hub_sha == image_sha)
```

<pre class="tfs-printed" markdown="0"><code>on the Hub:    0b085d1e77815f47b17cbd5b400ec735edff9a222fb9e18c32c00101168e021d
in the image:  0b085d1e77815f47b17cbd5b400ec735edff9a222fb9e18c32c00101168e021d
the same: True</code></pre>

Queda la causa que faltaba en la tabla de la sección 4. perevod 0.3.0 pasó la comprobación de la CI, con dos construcciones idénticas, y aun así su capa del modelo guardaba un archivo que allí no tenía nada que hacer. Abramos esa capa de la imagen 0.3.0:

```python
old_index = get_manifest(GHCR, IMAGE, "0.3.0", ghcr_token).json()
for entry in old_index["manifests"]:
    if entry["platform"]["architecture"] == ARCH:
        old_manifest = get_manifest(GHCR, IMAGE, entry["digest"], ghcr_token).json()
old_model_layer = get_blob(GHCR, IMAGE, old_manifest["layers"][-1]["digest"], ghcr_token)
with tarfile.open(fileobj=io.BytesIO(old_model_layer), mode="r:gz") as tar:
    for member in tar.getmembers():
        if member.isfile() and "/hub/" not in member.name:
            print(member.name, member.size, "bytes")
    found = tar.extractfile("home/perevod/.cache/huggingface/.agent_harnesses.json")
    agents = json.loads(found.read())
names = list(agents["harnesses"])
print(len(names), "AI coding agents, starting with", names[:4])
```

<pre class="tfs-printed" markdown="0"><code>home/perevod/.cache/huggingface/.agent_harnesses.json 5778 bytes
25 AI coding agents, starting with [&#x27;antigravity&#x27;, &#x27;augment-cli&#x27;, &#x27;cline&#x27;, &#x27;cowork&#x27;]</code></pre>

Al lado del modelo había una lista de agentes de IA para programar. huggingface_hub 2.x anota en sus solicitudes qué agente las hizo, si lo hubo, y para reconocer a los agentes descarga la lista del Hub, «como mucho una vez al día», y la guarda en `~/.cache/huggingface`.

La lista vive en el servidor del Hub y cambia cada vez que allí añaden un agente. Las dos construcciones de la 0.3.0 coincidieron porque se hicieron seguidas. Una tercera del mismo commit, hecha después del siguiente cambio de la lista, llevaría otro archivo en la capa del modelo y tendría otro digest.

Un archivo que se descarga de un servidor durante la construcción solo lo puede fijar la propia construcción. perevod 0.3.1 guarda el modelo en una carpeta aparte y borra en el mismo paso todo lo que quede en `~/.cache`. Es la línea que ya vio en el Dockerfile.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

Esto vale para cualquier imagen. Un paso que ejecuta un programa guarda todo lo que ese programa escribe, también lo que nadie le pidió. Mire dentro de una capa al menos una vez.
</div>

Ahora pongamos en marcha la imagen. Un contenedor es, en el fondo, un proceso para el que la carpeta de la imagen es todo el sistema de archivos.

Docker lo consigue con los espacios de nombres del kernel, que un notebook no puede usar, pero aquí basta un truco más sencillo. Consiste en ejecutar el Python de la imagen con el cargador dinámico de la propia imagen, el programa que arranca todos los binarios de Linux y carga sus bibliotecas.

Si se le indican las bibliotecas de la imagen, el cargador arranca ese Python con la biblioteca de C y los paquetes de la imagen, tenga lo que tenga instalado esta máquina. Las variables de entorno salen de la configuración de la imagen, con las rutas trasladadas a la carpeta:

```python
config = configs[ARCH]["config"]
env = {}
for item in config["Env"]:
    name, value = item.split("=", 1)
    if value.startswith("/home/"):
        value = str(ROOT) + value  # a path inside the image
    env[name] = value
env["PATH"] = os.environ["PATH"]
env["HOME"] = str(ROOT / "home/perevod")
env["PYTHONHOME"] = str(ROOT / "usr/local")
env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
libraries = [ROOT / "usr/local/lib", ROOT / "usr/lib" / TRIPLET]
PYTHON = [str(ROOT / "usr/lib" / TRIPLET / LOADER), "--library-path",
          ":".join(str(path) for path in libraries), str(ROOT / "usr/local/bin/python3.12")]
for name in ["HF_HUB_OFFLINE", "HF_HUB_CACHE", "PYTHON_VERSION"]:
    print(name, "=", env[name])

probe = """
import sys, torch, perevod
from perevod import Translator
translator = Translator.from_pretrained(device="cpu")
print("Python", sys.version.split()[0], "| torch", torch.__version__,
      "| perevod", perevod.__version__)
print("model:", translator.source)
"""
result = subprocess.run([*PYTHON, "-c", probe], env=env, capture_output=True, text=True)
print(result.stdout.strip() or result.stderr[-2000:])
```

<pre class="tfs-printed" markdown="0"><code>HF_HUB_OFFLINE = 1
HF_HUB_CACHE = /kaggle/working/tfs/rootfs/home/perevod/models
PYTHON_VERSION = 3.12.16
Python 3.12.16 | torch 2.14.1+cpu | perevod 0.3.1
model: xmarva/perevod-en-ru@4abc0d63e862ca99d2bd99cd1007e4a9fe47c358</code></pre>

Ahí están el Python 3.12 de la imagen, su PyTorch, su perevod y el modelo, cargado desde dentro con el Hub desconectado. El notebook tiene otra versión de Python y otro PyTorch, lo que se presta a un buen experimento. Instalemos el paquete desde el código que hemos ido editando, traduzcamos las mismas frases de las dos maneras y comparemos.

```python
PIP_INSTALL = [sys.executable, "-m", "pip", "install", "-q"]
subprocess.run([*PIP_INSTALL, "./perevod[test,serve]"], check=True)
importlib.invalidate_caches()

import perevod
from perevod import Translator, decoding

DATA_REVISION = "540be5b93bf77cd0846b02d55f2558a5596887a9"
test_path = hf_hub_download("xmarva/tfs-tatoeba-en-ru", "data/test.parquet",
                            repo_type="dataset", revision=DATA_REVISION)
sentences = pd.read_parquet(test_path)["en"].sample(200, random_state=SEED).tolist()

translator = Translator.from_pretrained(device="cpu")
here = translator.translate(sentences)
print("this notebook: Python", sys.version.split()[0], "| torch", torch.__version__,
      "| perevod", perevod.__version__)

job = """
import json, sys
from perevod import Translator
sentences = json.load(sys.stdin)
translations = Translator.from_pretrained(device="cpu").translate(sentences)
print(json.dumps(translations, ensure_ascii=False))
"""
result = subprocess.run([*PYTHON, "-c", job], env=env, input=json.dumps(sentences),
                        capture_output=True, text=True, check=True)
there = json.loads(result.stdout)
same = 0
for a, b in zip(here, there, strict=True):
    if a == b:
        same += 1
print(f"identical translations: {same} of {len(sentences)}")
```

<pre class="tfs-printed" markdown="0"><code>this notebook: Python 3.13.15 | torch 2.11.0+cpu | perevod 0.3.1
identical translations: 200 of 200</code></pre>

Otro Python, otro PyTorch, y aquí todas las traducciones salieron iguales. Eso no está garantizado.

Las rutinas de cálculo de PyTorch cambian de una versión a otra, y con ellas el orden de las operaciones. Cuando dos hipótesis del haz están casi empatadas, basta una diferencia en la última cifra de la puntuación para que gane la otra. Con la imagen ya no hay que preguntarse si eso le pasará a usted.

Falta el comando de la propia imagen, el servidor. Lo arrancamos de la misma manera y le hacemos la pregunta que sabe contestar desde la 0.3:

(En Kaggle y Colab nadie más escucha en el puerto 8009; en su máquina, elija uno que esté libre.)

```python
start_server = "from perevod.server import main; main(['--port', '8009'])"
server = subprocess.Popen([*PYTHON, "-c", start_server], env=env,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for _ in range(120):  # up to a minute for the server to start
    try:
        health = requests.get("http://127.0.0.1:8009/health", timeout=1).json()
        break
    except requests.ConnectionError:
        time.sleep(0.5)
question = {"text": "Tom is afraid of the dark."}
answer = requests.post("http://127.0.0.1:8009/translate", json=question)
server.terminate()
server.wait()
print(health)
print(answer.json())
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;status&#x27;: &#x27;ok&#x27;, &#x27;version&#x27;: &#x27;0.3.1&#x27;, &#x27;model&#x27;: &#x27;xmarva/perevod-en-ru@4abc0d63e862ca99d2bd99cd1007e4a9fe47c358&#x27;}
{&#x27;translation&#x27;: &#x27;Том боится темноты.&#x27;}</code></pre>

Esa es la imagen en marcha, a falta de lo que añade Docker: un árbol de procesos, una red y un nombre de equipo propios (espacios de nombres), límites de CPU y memoria (cgroups) y un sistema de archivos raíz más allá del cual el proceso no ve nada.

Nuestro servidor comparte todo eso con el notebook, algo aceptable para una comprobación, pero no para un servicio. La imagen desempaquetada ocupa más de un gigabyte, así que la borramos:

```python
shutil.rmtree(ROOT)
```

## 8. El mismo modelo en un navegador
{: id="8-the-same-model-in-a-browser"}

Una imagen necesita una máquina, y la máquina, alguien que la pague. Para la demo de un modelo tan pequeño hay un lugar más barato, el dispositivo de quien la visita.

Antes, lo natural para una demo gratuita era un Space de Hugging Face con Gradio y una CPU que no costaba nada. Eso cambió en julio de 2026. Ahora «los Spaces de Gradio y de Docker consumen cómputo y para crearlos hace falta un plan de pago», mientras que «los Spaces estáticos son gratuitos para todos»<sup class="cite">[<a href="#ref-11" id="cite-12" data-ref="11" aria-label="Referencia 11: Hugging Face: Spaces overview and static Spaces.">11</a>]</sup>.

Un Space estático sirve archivos, HTML y JavaScript, y nada impide que uno de esos archivos sea un modelo. [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) ejecuta modelos ONNX en el navegador con WebAssembly, y los pesos de perevod ocupan 38 MB, que en dos archivos ONNX se vuelven 56 (enseguida veremos por qué). La página descarga el modelo una vez, y a partir de ahí cada traducción la hace el procesador del visitante. No hay servidor, y nada de lo que se escribe sale del dispositivo.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/09/es/browser-light.png" width="760" alt="El modelo traduce en el navegador, y el Space solo sirve los archivos. Un Space estático de Hugging Face entrega la página, el tokenizador en JSON y dos archivos ONNX, el codificador y un paso del decodificador. En el navegador, un tokenizador en JavaScript convierte el texto en identificadores, ONNX Runtime Web ejecuta el codificador una vez y el paso del decodificador en cada paso de la búsqueda en haz, y la búsqueda, también en JavaScript, elige la traducción" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/09/es/browser-dark.png" width="760" alt="El modelo traduce en el navegador, y el Space solo sirve los archivos. Un Space estático de Hugging Face entrega la página, el tokenizador en JSON y dos archivos ONNX, el codificador y un paso del decodificador. En el navegador, un tokenizador en JavaScript convierte el texto en identificadores, ONNX Runtime Web ejecuta el codificador una vez y el paso del decodificador en cada paso de la búsqueda en haz, y la búsqueda, también en JavaScript, elige la traducción" loading="lazy">

ONNX es un formato de archivo para grafos de cálculo. Guarda las operaciones de una red y sus pesos, y lo leen muchos entornos de ejecución. El modelo se convierte en dos grafos. El **codificador** se ejecuta una vez por frase.

El **paso del decodificador** toma las hipótesis escritas hasta el momento y devuelve, para cada una, los logaritmos de las probabilidades del token siguiente. La búsqueda en haz de la lección 3 queda así fuera del grafo, en JavaScript, donde es un bucle de cuarenta líneas.

Ese paso no tiene caché KV, de modo que cada vez vuelve a calcular el prefijo entero. Con frases cortas cuesta menos de lo que parece, y el grafo se mantiene sencillo.

La exportación la hace un script del repositorio del curso, guardado junto a los archivos de la página:

```python
write("space/export_onnx.py", '''
# Export perevod's model to the two ONNX graphs of the in-browser demo:
#   encoder.onnx: source ids -> memory
#   decoder.onnx: hypotheses, memory, source ids -> log-probabilities of the next token
# and the tokenizer, which the page loads as it is.
# Usage: python export_onnx.py --out model
import argparse
import logging
from pathlib import Path

import torch
from torch.export import Dim

from perevod import Translator, decoding


class Encoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, src):
        return self.model.encode(src)


class DecoderStep(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tgt, memory, src):
        return self.model.decode(tgt, memory, src)[:, -1].log_softmax(-1)


def main():
    parser = argparse.ArgumentParser(description="Export perevod's model to ONNX")
    parser.add_argument("--out", default="model")
    out = Path(parser.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    logging.getLogger("torch.onnx").setLevel(logging.ERROR)  # the exporter is chatty
    translator = Translator.from_pretrained(device="cpu")
    model = translator.model
    _, bos, _ = decoding.special_ids(translator.tokenizer)
    ids = decoding.source_ids(translator.tokenizer, "Tom is afraid of the dark.", 256)
    src = torch.tensor([ids, ids])  # two rows, three target tokens: any sizes above one do
    tgt = torch.tensor([[bos, bos, bos], [bos, bos, bos]])
    batch = Dim("batch")
    source = Dim("source", max=256)  # the model's positions
    target = Dim("target", max=256)
    # export leaves a module in the mode it found it in, and a new module starts in training
    # mode: without eval() the wrappers would switch the model's dropout back on afterwards
    encoder = Encoder(model).eval()
    step = DecoderStep(model).eval()
    with torch.no_grad():
        memory = model.encode(src)
        torch.onnx.export(encoder, (src,), out / "encoder.onnx", input_names=["src"],
                          output_names=["memory"], external_data=False, verbose=False,
                          dynamic_shapes={"src": {0: batch, 1: source}})
        torch.onnx.export(step, (tgt, memory, src), out / "decoder.onnx",
                          input_names=["tgt", "memory", "src"], output_names=["logp"],
                          external_data=False, verbose=False,
                          dynamic_shapes={"tgt": {0: batch, 1: target},
                                          "memory": {0: batch, 1: source},
                                          "src": {0: batch, 1: source}})
    translator.tokenizer.save(str(out / "tokenizer.json"))  # the page needs it too
    for path in sorted(out.glob("*.onnx")):
        print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
''')
```

```python
ONNX = ["onnx==1.19.1", "onnxscript==0.7.2", "onnxruntime==1.31.1"]
subprocess.run([*PIP_INSTALL, *ONNX], check=True)
result = subprocess.run([sys.executable, "space/export_onnx.py", "--out", "space/model"],
                        capture_output=True, text=True, check=True)
print(result.stdout.strip())
```

<pre class="tfs-printed" markdown="0"><code>decoder.onnx: 29.6 MB
encoder.onnx: 26.3 MB</code></pre>

En PyTorch los dos grafos comparten los embeddings, pero cada archivo lleva su propia copia, y por eso juntos ocupan más que los pesos. `Dim` le dice al exportador qué tamaños pueden cambiar de una llamada a otra: el número de hipótesis, la longitud del original y la de la traducción escrita hasta el momento.

Antes de abrir un navegador, comprobemos que los grafos calculan lo mismo que PyTorch. ONNX Runtime tiene un paquete de Python con el mismo motor:

```python
import onnxruntime as ort

encoder = ort.InferenceSession("space/model/encoder.onnx")
decoder = ort.InferenceSession("space/model/decoder.onnx")
pad_id, bos_id, eos_id = decoding.special_ids(translator.tokenizer)

src = torch.tensor([decoding.source_ids(translator.tokenizer, sentences[0], 256)])
tgt = torch.tensor([[bos_id]])
with torch.no_grad():
    memory = translator.model.encode(src)
    expected = translator.model.decode(tgt, memory, src)[:, -1].log_softmax(-1).numpy()
onnx_memory = encoder.run(None, {"src": src.numpy()})[0]
got = decoder.run(None, {"tgt": tgt.numpy(), "memory": onnx_memory, "src": src.numpy()})[0]
print("largest difference in log-probabilities:", float(np.abs(got - expected).max()))
print("the same first token:", int(got.argmax()) == int(expected.argmax()))
```

<pre class="tfs-printed" markdown="0"><code>largest difference in log-probabilities: 7.62939453125e-06
the same first token: True</code></pre>

Las diferencias están en el quinto o el sexto decimal. Es la misma aritmética hecha en otro orden. Pero lo que importa son las traducciones. Aquí está una vez más la búsqueda en haz de la lección 3, ahora sobre los dos grafos y tal como la hace, paso por paso, el JavaScript de la página. Cada hipótesis se vuelve a procesar entera, y sobreviven las cuatro mejores continuaciones.

```python
def length_penalty(length, alpha=0.6):
    return ((5 + length) / 6) ** alpha


def onnx_translate(sentence, beam_size=4, max_tokens=128):
    ids = decoding.source_ids(translator.tokenizer, sentence, 256)
    src = np.array([ids], dtype=np.int64)
    memory = encoder.run(None, {"src": src})[0]
    beams = [([bos_id], 0.0)]
    finished = []
    for _ in range(max_tokens):
        n = len(beams)
        tgt = np.array([tokens for tokens, score in beams], dtype=np.int64)
        feeds = {"tgt": tgt, "memory": np.repeat(memory, n, axis=0),
                 "src": np.repeat(src, n, axis=0)}
        logp = decoder.run(None, feeds)[0]
        candidates = []
        for (tokens, score), row in zip(beams, logp):
            for token in np.argsort(-row, kind="stable")[:beam_size]:
                candidates.append((tokens + [int(token)], score + float(row[token])))
        candidates.sort(key=lambda candidate: candidate[1], reverse=True)
        beams = []
        for tokens, score in candidates:
            if tokens[-1] == eos_id:
                finished.append((tokens, score))
            else:
                beams.append((tokens, score))
            if len(beams) == beam_size:
                break
        if len(finished) >= beam_size or not beams:
            break
    pool = finished or beams
    best, best_score = pool[0][0], -math.inf
    for tokens, score in pool:
        normalized = score / length_penalty(len(tokens) - 1)
        if normalized > best_score:
            best, best_score = tokens, normalized
    return translator.tokenizer.decode([token for token in best[1:] if token != eos_id])


start = time.time()
through_onnx = []
for sentence in sentences:
    through_onnx.append(onnx_translate(sentence))
same = 0
for a, b in zip(here, through_onnx, strict=True):
    if a == b:
        same += 1
seconds = time.time() - start
print(f"identical to the package: {same} of {len(sentences)}, in {seconds:.0f} s")
for sentence, translation in list(zip(sentences, through_onnx))[:3]:
    print(sentence, "->", translation)
```

<pre class="tfs-printed" markdown="0"><code>identical to the package: 200 of 200, in 35 s
The novel has been translated into German. -&gt; Роман был переведён на немецкий.
I wonder why you never told me about it. -&gt; Интересно, почему ты никогда мне об этом не рассказывал.
Arguing is no way to go about it. -&gt; И спорить об этом нет.</code></pre>

Coinciden palabra por palabra, también cuando el paquete se equivoca, como en la tercera frase. La demo son tres archivos pequeños de la carpeta [`space/`](https://github.com/mlsamurai/transformers-from-scratch/tree/main/space) del repositorio del curso, y solo uno se ocupa de la página en sí.

`translate.js` es la función de arriba en JavaScript. `tokenizer.js` reescribe el tokenizador de la lección 1, cuyo `tokenizer.json` carga la página tal cual, y ahí había una trampa que conviene conocer.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

El tokenizador parte el texto en palabras con la expresión regular `\w+`, y en la biblioteca de Rust que hay detrás de `tokenizers`, el paquete de Hugging Face, `\w` coincide con las letras de todos los alfabetos. En JavaScript coincide solo con `[A-Za-z0-9_]`, incluso con el modificador de Unicode, así que una palabra como «naïve» o «Москва» quedaría partida en trozos.
</div>

Por eso la versión en JavaScript escribe las clases una por una, `[\p{Alphabetic}\p{M}\p{Nd}\p{Pc}\p{Join_Control}]`, y un script de la misma carpeta la coteja con el original en todas las frases inglesas de los datos de prueba, identificador por identificador.

Lo demás es un Space estático, con un `README.md` cuyo encabezado dice `sdk: static`. Se sube junto con los dos grafos:

```bash
python space/export_onnx.py --out space/model
hf upload xmarva/perevod space . --repo-type space
```

Y aquí está, [xmarva/perevod](https://huggingface.co/spaces/xmarva/perevod):

<img class="tfs-figure" src="/assets/posts/tfs/09/space.png" width="700" alt="La página de perevod en Hugging Face Spaces. Un cuadro para el texto inglés con «My brother lives in a small town by the sea.», debajo la traducción rusa, «Мой брат живёт в маленьком городке у моря.», el tiempo que tardó en este dispositivo, un aviso de que el modelo se ejecuta en el dispositivo del visitante y nada de lo escrito sale de él, y cuatro frases de ejemplo" loading="lazy">

En la primera visita se descargan los dos grafos, y el navegador los conserva. Después la página funciona sin red, y la traducción tarda más o menos lo mismo que en este notebook, sea cual sea el dispositivo. El modelo no sabe más allí que aquí, claro. Es el mismo, con las limitaciones que enumera su ficha.

Tenemos, pues, dos maneras de entregar un modelo, cada una con su propósito. La imagen sirve para montar un servicio, con los mismos bytes en todos los servidores, que cualquiera puede comprobar, y sin dejar nada al azar en el arranque.

La página sirve para mostrar el modelo a la gente. Es gratuita y privada, y su único límite es el dispositivo del visitante. Las dos salen de los mismos pesos en el mismo commit, y las dos se cotejaron con el paquete, traducción por traducción.

## 9. La versión 0.3.1
{: id="9-release-031"}

Antes de publicar ejecutamos las pruebas rápidas, entre las que figura ya la que le pide al servidor el nombre de su modelo:

```python
!cd perevod && {sys.executable} -m pytest -q -p no:cacheprovider -m "not slow" --color=no
```

<pre class="tfs-printed" markdown="0"><code>........................                                                 [100%]
24 passed, 2 deselected in 6.97s
</code></pre>

La versión es un commit y una etiqueta, `perevod-v0.3.1`, y la imagen es lo que la CI construya a partir de ellos. Eso le deja al notebook una última comprobación. ¿Son los archivos que escribió y editó iguales a los de la versión publicada?

Cuentan solo el flujo de trabajo y el contexto de construcción, que son los archivos de los que sale la imagen. Los de bloqueo se comparan sin las primeras líneas, donde uv anota el comando, que aquí incluye `--exclude-newer`:

```python
RELEASE = "perevod-v0.3.1"
subprocess.run(["git", "fetch", "-q", "--depth", "1", "origin", "tag", RELEASE], check=True)
listed = subprocess.run(["git", "ls-tree", "-r", "--name-only", RELEASE, "perevod"],
                        capture_output=True, text=True, check=True).stdout.split()
IMAGE_FILES = {"Dockerfile", ".dockerignore", "requirements.lock", "build.lock",
               "pyproject.toml", "README.md"}
context = [".github/workflows/image.yml"]
for name in listed:
    if name.startswith("perevod/src/") or name.removeprefix("perevod/") in IMAGE_FILES:
        context.append(name)


def without_command(text):
    lines = []
    for line in text.splitlines():
        if not line.startswith("#    uv pip compile"):
            lines.append(line)
    return lines


different = []
for name in context:
    released = subprocess.run(["git", "show", f"{RELEASE}:{name}"], capture_output=True,
                              text=True, check=True).stdout
    if without_command(Path(name).read_text()) != without_command(released):
        different.append(name)
print(len(context), "files compared, different:", different or "none")
```

<pre class="tfs-printed" markdown="0"><code>15 files compared, different: none</code></pre>

El notebook rehízo uno por uno los archivos de los que parte la versión, y la CI los convirtió en `ghcr.io/xmarva/perevod:0.3.1`, la imagen que desarmamos en la sección 7. Así se pone en marcha en su computadora:

```bash
docker run --rm -p 8000:8000 ghcr.io/xmarva/perevod:0.3.1
curl localhost:8000/health
```

La 0.3.1 es una versión **patch**, en los términos de la lección 7. El código del paquete es el mismo que en la 0.3.0, y solo cambió la manera de construir la imagen. Fijada por su digest, traducirá igual dentro de un año, en cualquier máquina que tenga Docker, con red o sin ella. De eso se trataba.

## Fuentes
{: id="references"}

1. {:#ref-1} [NumPy 2.0.0 release notes](https://numpy.org/doc/stable/release/2.0.0-notes.html), y el error en la práctica: [PyTorch issue #129310](https://github.com/pytorch/pytorch/issues/129310#issuecomment-2185605356). <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Python Packaging User Guide: [install_requires vs requirements files](https://packaging.python.org/en/latest/discussions/install-requires-vs-requirements/). <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Stufft, D. (2013). [setup.py vs requirements.txt](https://caremad.io/posts/2013/07/setup-vs-requirement/). *Dependencias abstractas y concretas.* <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} pip: [secure installs and hash-checking mode](https://pip.pypa.io/en/stable/topics/secure-installs/); uv: [`uv pip compile`](https://docs.astral.sh/uv/reference/cli/#uv-pip-compile) y [using uv with PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/). <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} [docker-library FAQ](https://github.com/docker-library/faq) y, de Docker, las [build best practices](https://docs.docker.com/build/building/best-practices/), sobre etiquetas y digests. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} [reproducible-builds.org](https://reproducible-builds.org/docs/definition/): la definición, y [`SOURCE_DATE_EPOCH`](https://reproducible-builds.org/docs/source-date-epoch/). <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} BuildKit: [reproducible builds](https://github.com/moby/buildkit/blob/master/docs/build-repro.md); Docker: [image exporter options](https://docs.docker.com/build/exporters/image-registry/). <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} [PEP 552: Deterministic pycs](https://peps.python.org/pep-0552/); [py_compile](https://docs.python.org/3/library/py_compile.html). <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} GitHub: [publishing Docker images](https://docs.github.com/en/actions/tutorials/publish-packages/publish-docker-images) y [the Container registry](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry). <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Python: [tarfile extraction filters](https://docs.python.org/3/library/tarfile.html#tarfile-extraction-filter); el cargador dinámico: [ld.so(8)](https://man7.org/linux/man-pages/man8/ld.so.8.html). <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Hugging Face: [Spaces overview](https://huggingface.co/docs/hub/spaces-overview) y [static Spaces](https://huggingface.co/docs/hub/spaces-sdks-static). <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Open Container Initiative: [image specification](https://github.com/opencontainers/image-spec) (índice, manifiesto, configuración, capas, descriptores) y [distribution specification](https://github.com/opencontainers/distribution-spec/blob/main/spec.md).
13. {:#ref-13} [huggingface_hub environment variables](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables) (`HF_HUB_CACHE`, `HF_HUB_OFFLINE`).
14. {:#ref-14} PyTorch: [exporting to ONNX](https://docs.pytorch.org/docs/stable/onnx_export.html); [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/).
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformers-from-scratch-08-serving/">← Lección 8. Un Transformer detrás de FastAPI y bajo carga</a></p>

{% endraw %}
