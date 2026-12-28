---
layout: post
lang: es
permalink: /es/blog/2026/cognitive-science-02-biological-neuron/
title: "Una sola neurona del cerebro vale por una red entera"
date: 2026-12-23 09:02:00
description: "La neurona biológica y la artificial en Python: un modelo de una célula humana, una red de siete capas que imita otra y aprendizaje sin retropropagación."
tags: [cognitive-science, neuroscience, neurons, dendrites, nmda, integrate-and-fire, temporal-convolutional-network, backpropagation, feedback-alignment, hebbian-learning, sparse-coding]
categories: [machine-learning, cognitive-science]
thumbnail: /assets/posts/cog/02/es/cover.png
og_image: https://modelsofmind.com/assets/posts/cog/02/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Ciencia cognitiva computacional</strong> · lección 2 de 21 · <a href="/teaching/computational-cognitive-science/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/cognitive-science-02-a-neuron-as-a-deep-network">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/computational-cognitive-science/blob/main/notebooks/colab/c02_biological_neuron.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/computational-cognitive-science">código en GitHub</a></p>

En 2021 tres neurocientíficos de Jerusalén, David Beniaguev, Idan Segev y Michael London, intentaron sustituir una célula del cerebro por una red neuronal artificial. La célula era un modelo por computadora, muy detallado, de una neurona piramidal de la corteza de la rata, construido a partir de una gran cantidad de registros de células reales.

La célula simulada recibía impulsos por 1278 sinapsis y respondía con impulsos propios. La pregunta era qué tamaño debía tener una red para dar la misma respuesta, milisegundo a milisegundo.

Hicieron falta siete capas. Una red convolucional temporal con 128 canales en cada capa reprodujo al milisegundo los impulsos y el voltaje de la célula. Después los autores desactivaron un solo tipo de receptor en las dendritas del modelo, el NMDA, y bastó con una red de una única capa oculta<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Beniaguev, D., Segev, I., &amp; London, M. (2021). Single cortical neurons as deep artificial neural networks. Neuron, 109(17), 2727–2739. Preprint: bioRxiv 613141. Data: NMDA test data and NMDA train data, CC BY-SA 4.0.">1</a>]</sup>.

Todas las redes artificiales que usted ha usado, del perceptrón a GPT, están hechas sobre todo de una misma pieza. Esa pieza multiplica cada entrada por su peso, es decir, por un número que dice cuánto cuenta esa entrada, suma los productos en un solo punto y compara el total con un umbral.

McCulloch y Pitts la propusieron en 1943 como modelo de una célula nerviosa. Según el resultado de Jerusalén, la célula real hace el trabajo de toda una pila de esas piezas, y el estudio señala qué parte de la célula es la responsable.

En esta lección desmontamos las dos neuronas, la artificial y la biológica. Empezaremos por ajustar el modelo de los manuales a una célula humana real, y veremos en qué falla exactamente.

Después abriremos la célula simulada, veremos correr los impulsos NMDA por sus ramas, cargaremos la red de Jerusalén en PyTorch y mediremos qué se gana con la profundidad. Luego pasaremos a la otra mitad de la analogía, el aprendizaje.

La retropropagación entrega a cada sinapsis su parte exacta del error, y en el cerebro no se conoce ningún cableado capaz de hacer ese reparto. Hay dos reglas más baratas, la retroalimentación aleatoria y la regla de Hebb, que aun así aprenden, y comprobaremos hasta dónde llega cada una.

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

Una neurona artificial suma sus entradas en un punto; una neurona de la corteza calcula en las dendritas. El modelo de los manuales, el de integración y disparo, produce de 7 a 15 veces más impulsos que una neurona humana real mientras no se le añada una corriente de adaptación.

Para copiar milisegundo a milisegundo una célula piramidal simulada hace falta una red convolucional temporal de siete capas, porque los receptores NMDA vuelven no lineales sus ramas. Sin ellos, una sola capa oculta lo hace casi igual de bien.

El cerebro no puede ejecutar la retropropagación tal como está escrita. Sin embargo, con una retroalimentación aleatoria una red llega casi al mismo resultado, y las reglas de Hebb encuentran la estructura de las fotografías.

<div class="stats">
<div class="stat"><span class="stat-value">0,9917</span><span class="stat-label">es la AUC de la red de siete capas que sustituye a una neurona de la corteza, milisegundo a milisegundo</span></div>
<div class="stat"><span class="stat-value">5 capas</span><span class="stat-label">necesita una red para copiar la célula con receptores NMDA tan bien como una sola capa la copia sin ellos</span></div>
<div class="stat"><span class="stat-value">85,7%</span><span class="stat-label">de aciertos en Fashion-MNIST con retroalimentación aleatoria; la retropropagación llega al 86,6%</span></div>
</div>

</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/cog/02/es/hero-light.png" width="760" alt="Una neurona y la red profunda que la sustituye. A la izquierda, la célula piramidal de la capa 5 de la simulación, con un punto en uno de cada tres de sus 639 segmentos dendríticos. Cada segmento recibe una sinapsis excitatoria y otra inhibitoria, 1278 entradas en total. A la derecha, la red convolucional temporal que Beniaguev, Segev y London entrenaron para reproducir lo que hace esta célula, siete capas de 128 canales que miran 153 milisegundos hacia atrás y predicen, milisegundo a milisegundo, el voltaje del soma y los impulsos" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/02/es/hero-dark.png" width="760" alt="Una neurona y la red profunda que la sustituye. A la izquierda, la célula piramidal de la capa 5 de la simulación, con un punto en uno de cada tres de sus 639 segmentos dendríticos. Cada segmento recibe una sinapsis excitatoria y otra inhibitoria, 1278 entradas en total. A la derecha, la red convolucional temporal que Beniaguev, Segev y London entrenaron para reproducir lo que hace esta célula, siete capas de 128 canales que miran 153 milisegundos hacia atrás y predicen, milisegundo a milisegundo, el voltaje del soma y los impulsos" loading="lazy">

**Qué vamos a hacer**

1. Descargar una neurona humana de la Allen Cell Types Database, con su forma y sus impulsos, y ajustarle un modelo de integración y disparo con fuga escrito desde cero.
2. Abrir una simulación detallada de una célula piramidal de la corteza y ver cómo los impulsos NMDA encienden sus dendritas.
3. Ajustar un modelo lineal del árbol dendrítico y ver hasta dónde llega una suma ponderada de las entradas.
4. Escribir en PyTorch la red convolucional temporal de Beniaguev, Segev y London, cargarle los pesos que entrenaron ellos y comprobar que alcanza la exactitud que publicaron.
5. Comparar 174 redes que los autores entrenaron para copiar células con receptores NMDA y sin ellos, y entrenar dos propias.
6. Entrenar una misma red con retropropagación, con alineación por retroalimentación y con alineación directa, y ver cómo sus pesos hacia adelante se van alineando con matrices aleatorias.
7. Dejar que las reglas de Hebb encuentren las componentes principales de unas fotografías, y que la codificación dispersa encuentre campos receptivos como los de la corteza visual.

**Qué hace falta**: una GPU. En Kaggle, *Settings → Accelerator → GPU*; los datos de la simulación ya van adjuntos al notebook.

En Colab, *Runtime → Change runtime type → T4 GPU*, y además hay que guardar el token de la API de Kaggle en los secretos `KAGGLE_USERNAME` y `KAGGLE_KEY`. El notebook descarga los archivos que necesita, unos 2,5 GB comprimidos y 6 GB en disco. En una T4 tarda unos 15 minutos.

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
import json
import os
import pickle
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

import h5py
import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from scipy.optimize import curve_fit
from sklearn.metrics import roc_auc_score, roc_curve

SMOKE = env.smoke()  # a quick check runs the lesson on a slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
DATA = WORK_DIR / "c02"
DATA.mkdir(parents=True, exist_ok=True)
for name in ["KAGGLE_USERNAME", "KAGGLE_KEY"]:  # Colab and laptops: kagglehub reads these
    if env.secret(name):
        os.environ[name] = env.secret(name)
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. La neurona biológica y la artificial
{: id="1-a-biological-neuron-and-an-artificial-neuron"}

La neurona artificial es una suma ponderada y un umbral. McCulloch y Pitts la formularon en 1943 como modelo lógico de una célula nerviosa, con el argumento de que *«dado el carácter de “todo o nada” de la actividad nerviosa, los sucesos neuronales y las relaciones entre ellos se pueden tratar con la lógica proposicional»*<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: McCulloch, W. S., &amp; Pitts, W. (1943). A logical calculus of the ideas immanent in nervous activity. Bulletin of Mathematical Biophysics, 5(4), 115–133.">2</a>]</sup>.

Sus unidades no podían aprender, porque uno de sus cinco supuestos era que *«la estructura de la red no cambia con el tiempo»*. Rosenblatt hizo entrenables los pesos en 1958, y esa misma unidad, con una función suave en lugar del umbral brusco, forma todas las capas de una red moderna.

La neurona biológica es una célula, y bastante rara. Esta es la anatomía mínima que un ingeniero necesita para seguir la lección. Una neurona recibe sus entradas en las **sinapsis**, los puntos de contacto donde el axón de otra célula libera un transmisor químico.

La mayoría de las sinapsis están en las **dendritas**, un árbol ramificado que brota del cuerpo de la célula, el **soma**. Cada entrada empuja un poco el voltaje de la membrana, hacia arriba si la sinapsis es excitatoria y hacia abajo si es inhibitoria.

Cuando el voltaje cerca del soma cruza un umbral, la célula dispara un **potencial de acción**, o impulso, un pulso de unos cien milivoltios y un milisegundo que recorre el **axón** hasta las células siguientes. Los impulsos son todo o nada, de modo que la información está en cuándo se producen y con qué frecuencia.

La neurona puntual del machine learning trata las dendritas como cables pasivos que llevan todas las entradas a un único punto de suma. Las dendritas reales hacen mucho más. Las sinapsis excitatorias de la corteza liberan glutamato, que abre dos clases de receptores.

Los receptores **AMPA** dejan pasar la corriente enseguida, sea cual sea el voltaje. Los **NMDA** tienen el poro tapado por un ion de magnesio, que solo sale cuando la membrana de alrededor ya está despolarizada, es decir, con el voltaje por encima del de reposo<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Jahr, C. E., &amp; Stevens, C. F. (1990). Voltage dependence of NMDA-activated macroscopic conductances predicted by single-channel kinetics. Journal of Neuroscience, 10(9), 3178–3182.">3</a>]</sup>.

Por un receptor NMDA pasa corriente cuando le llega su propio glutamato *y*, además, la zona que lo rodea ya está excitada. Eso equivale a multiplicar dos señales en un punto de la membrana.

Si en una rama fina se activan bastantes sinapsis cercanas, se desencadena en ella un **impulso NMDA** local, una meseta de voltaje que dura decenas de milisegundos, dispare o no el soma<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Schiller, J., Major, G., Koester, H. J., &amp; Schiller, Y. (2000). NMDA spikes in basal dendrites of cortical pyramidal neurons. Nature, 404, 285–289.">4</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/02/es/point-vs-cell-light.png" width="760" alt="Dos modelos de neurona. A la izquierda, la unidad de las redes artificiales desde McCulloch y Pitts, donde las entradas se ponderan, se suman en un solo punto y el total se compara con un umbral. A la derecha, una célula piramidal de la capa 5 de una simulación de la corteza, con las dendritas basales cerca del cuerpo de la célula y una larga dendrita apical que sube. Cada uno de sus 639 segmentos dendríticos recibe sinapsis excitatorias e inhibitorias, y los receptores NMDA hacen no lineales las propias dendritas: cuando la membrana se despolariza, el magnesio sale del poro del receptor y la corriente crece, de modo que una rama puede disparar un impulso local por su cuenta" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/02/es/point-vs-cell-dark.png" width="760" alt="Dos modelos de neurona. A la izquierda, la unidad de las redes artificiales desde McCulloch y Pitts, donde las entradas se ponderan, se suman en un solo punto y el total se compara con un umbral. A la derecha, una célula piramidal de la capa 5 de una simulación de la corteza, con las dendritas basales cerca del cuerpo de la célula y una larga dendrita apical que sube. Cada uno de sus 639 segmentos dendríticos recibe sinapsis excitatorias e inhibitorias, y los receptores NMDA hacen no lineales las propias dendritas: cuando la membrana se despolariza, el magnesio sale del poro del receptor y la corriente crece, de modo que una rama puede disparar un impulso local por su cuenta" loading="lazy">

<div class="callout" markdown="1">
<p class="callout-label">Para neurocientíficos</p>

Nada de esta sección le sorprenderá. La lección añade una medida de la distancia entre las dos neuronas, en una unidad que un ingeniero acepta: cuántas capas de neuronas artificiales equivalen a una célula.
</div>

## 2. Registros de una neurona humana
{: id="2-a-human-neuron-recorded"}

Las neuronas humanas que se investigan salen del quirófano. Cuando se opera una epilepsia o un tumor, a veces hay que extirpar corteza sana para llegar a la zona enferma, y algunos pacientes la donan. En el Allen Institute for Brain Science mantienen vivo ese tejido durante horas, cortado en láminas finas.

Sobre la membrana de una neurona se sella una pipeta de vidrio, por ella se inyectan escalones de corriente y el voltaje se registra 50 000 veces por segundo. Luego se rellena la célula con un colorante, se fotografía y se traza su forma en tres dimensiones. Todo acaba en una base de datos pública, la [Allen Cell Types Database](https://celltypes.brain-map.org).

Trabajaremos con una célula, el [espécimen 562381210](https://celltypes.brain-map.org/experiment/electrophysiology/562381210), una neurona piramidal de la capa 5 del giro temporal medio de una persona de 34 años. Los registros y la forma ocupan juntos 13 MB, y la API de la base entrega ambas cosas si se le da el identificador del archivo.

```python
def fetch(url, path, attempts=5):
    if path.exists():
        return path
    part = path.with_name(path.name + ".part")
    for attempt in range(attempts):  # servers drop a connection now and then; try again
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                part.write_bytes(response.read())
            part.rename(path)
            return path
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))
    return path


ALLEN = "https://api.brain-map.org/api/v2"
CELL = 562381210
query = (
    f"{ALLEN}/data/query.json?criteria=model::ApiCellTypesSpecimenDetail,"
    f"rma::criteria,%5Bspecimen__id$eq{CELL}%5D"
)
info = json.loads(urllib.request.urlopen(query, timeout=60).read())["msg"][0]
for key in [
    "donor__species",
    "donor__age",
    "structure__name",
    "structure__layer",
    "tag__dendrite_type",
    "tag__apical",
    "nr__reconstruction_type",
]:
    print(f"{key:24} {info[key]}")
nwb = fetch(f"{ALLEN}/well_known_file_download/{info['erwkf__id']}", DATA / "cell.nwb")
swc = fetch(f"{ALLEN}/well_known_file_download/{info['nrwkf__id']}", DATA / "cell.swc")
print(
    f"recordings {nwb.stat().st_size / 1e6:.1f} MB, shape {swc.stat().st_size / 1e6:.2f} MB"
)
```

<pre class="tfs-printed" markdown="0"><code>donor__species           Homo Sapiens
donor__age               34 yrs
structure__name          &quot;middle temporal gyrus&quot;
structure__layer         5
tag__dendrite_type       spiny
tag__apical              intact
nr__reconstruction_type  full
recordings 12.8 MB, shape 0.56 MB</code></pre>

La forma viene en un archivo SWC, el formato de texto en que los neuroanatomistas guardan las células trazadas. Cada fila es un punto del trazado, con su tipo (soma, axón, dendrita basal, dendrita apical), sus coordenadas x, y, z en micrómetros, su radio y el número de fila del punto anterior, al que va unido. Enlazadas así, las filas forman un árbol.

Al cortar las láminas, toda neurona pierde algo, y la peor parte se la lleva el axón, que llega muy lejos. Las dendritas de esta célula están trazadas por completo, y la apical está intacta.

```python
shape = pd.read_csv(
    swc,
    sep=r"\s+",
    comment="#",
    header=None,
    names=["id", "kind", "x", "y", "z", "radius", "parent"],
)
KINDS = {1: "soma", 2: "axon", 3: "basal dendrite", 4: "apical dendrite"}
print(shape["kind"].map(KINDS).value_counts().to_dict())
xy = shape.set_index("id")[["x", "y"]]
links = shape[shape["parent"].isin(xy.index)]
segments = np.stack(
    [xy.loc[links["parent"]].to_numpy(), links[["x", "y"]].to_numpy()], axis=1
)
role = {2: COLORS["line"], 3: COLORS["att"], 4: COLORS["dec"]}
colours = [role.get(kind, COLORS["ink"]) for kind in links["kind"]]
widths = [0.5 if kind == 2 else 1.1 for kind in links["kind"]]
length = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
for kind in [3, 4]:
    print(
        f"{KINDS[kind]:16} "
        f"{length[links['kind'].to_numpy() == kind].sum() / 1000:.1f} mm of cable"
    )

fig, ax = plt.subplots(figsize=(6, 7.2))
ax.add_collection(LineCollection(segments, colors=colours, linewidths=widths))
ax.autoscale()
# the tracing's y grows away from the brain's surface: flip it, apical dendrite up
ax.invert_yaxis()
ax.set_aspect("equal")
ax.set_axis_off()
for k, (label, colour) in enumerate(
    [
        ("apical dendrite", COLORS["dec"]),
        ("basal dendrites", COLORS["att"]),
        ("axon, as far as the slice kept it", COLORS["muted"]),
    ]
):
    ax.text(1.0, 0.12 - 0.045 * k, label, color=colour, transform=ax.transAxes, ha="right")
ax.set_title("A pyramidal neuron from a human temporal lobe")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;axon&#x27;: 6771, &#x27;apical dendrite&#x27;: 3514, &#x27;basal dendrite&#x27;: 1994, &#x27;soma&#x27;: 1}
basal dendrite   2.2 mm of cable
apical dendrite  3.9 mm of cable</code></pre>

<img class="tfs-output" src="/assets/posts/cog/02/es/output-01.png" alt="Una neurona piramidal del lóbulo temporal humano. En rojo, la dendrita apical, que se aleja hacia arriba en un tronco muy largo; en violeta, las dendritas basales, alrededor del soma; en gris, el trozo de axón que quedó en la lámina" loading="lazy">

En esta sola célula caben seis milímetros de dendritas, 2,2 de basales y 3,9 de apicales. La dendrita apical sube hacia la superficie de la corteza, y las basales se abren alrededor del soma. Por todo ese árbol se reparten los miles de sinapsis de la célula.

Los registros están en un archivo NWB, un contenedor HDF5 para neurofisiología. Cada **barrido** (sweep) es un ensayo, con la corriente que se inyectó y el voltaje que produjo.

Los protocolos tienen nombre. *Long Square* es un escalón de corriente constante de un segundo; *Short Square*, un pulso de 3 ms; *Ramp*, una corriente que sube despacio, y *Noise*, una que fluctúa.

```python
recording = h5py.File(nwb, "r")
stimuli = recording["stimulus/presentation"]


def text(value):
    value = value[()]
    return value.decode() if isinstance(value, bytes) else str(value)


sweeps = pd.DataFrame(
    [
        {
            "sweep": name,
            "stimulus": text(stimuli[name]["aibs_stimulus_name"]),
            "pA": round(float(stimuli[name]["aibs_stimulus_amplitude_pa"][()])),
        }
        for name in stimuli
    ]
)
print(sweeps["stimulus"].value_counts().to_dict())
RATE = float(
    recording["acquisition/timeseries"][sweeps["sweep"][0]]["starting_time"].attrs["rate"]
)
print(f"{RATE:,.0f} samples per second")


def sweep(name):
    """Voltage in mV and current in pA of one sweep: the step and the 200 ms before it."""
    voltage = (
        recording["acquisition/timeseries"][name]["data"][:] * 1000
    )  # volts to millivolts
    current = (
        recording["stimulus/presentation"][name]["data"][:] * 1e12
    )  # amperes to picoamperes
    t = np.arange(len(voltage)) / RATE
    on = np.nonzero((np.abs(current) > 1) & (t > 0.5))[
        0
    ]  # the test pulse at the start is skipped
    start, stop = on[0], on[-1] + 1
    return (
        voltage[start - int(0.2 * RATE) : stop],
        current[start - int(0.2 * RATE) : stop],
        int(0.2 * RATE),
    )


def spike_times(voltage, onset):
    """Times of upward crossings of 0 mV, in seconds from the start of the step."""
    above = voltage > 0
    return (np.nonzero(above[1:] & ~above[:-1])[0] - onset) / RATE


steps = []
for row in sweeps[sweeps["stimulus"] == "Long Square"].sort_values("pA").itertuples():
    v, i, onset = sweep(row.sweep)
    steps.append(
        {
            "sweep": row.sweep,
            "pA": row.pA,
            "v": v,
            "onset": onset,
            "spikes": spike_times(v, onset),
            "rest": np.median(v[:onset]),
        }
    )
table(
    pd.DataFrame(
        [
            {
                "sweep": s["sweep"],
                "current, pA": s["pA"],
                "spikes in 1 s": len(s["spikes"]),
                "rest, mV": round(s["rest"], 1),
            }
            for s in steps
        ]
    )
)
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;Short Square&#x27;: 25, &#x27;Long Square&#x27;: 17, &#x27;Ramp&#x27;: 3, &#x27;Noise 1&#x27;: 2, &#x27;Square - 0.5ms Subthreshold&#x27;: 2, &#x27;Noise 2&#x27;: 1, &#x27;Test&#x27;: 1}
50,000 samples per second</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">sweep</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">current, pA</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spikes in 1 s</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">rest, mV</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_44</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_45</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_47</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.80</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-59.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.30</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-61.10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_51</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-61.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">110</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">130</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">150</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.60</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_55</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">170</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.70</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">190</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">210</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.20</td></tr></tbody></table></div>

```python
shown = [s for s in steps if s["pA"] in (50, 110, 210)]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for ax, s, colour in zip(axes, shown, [COLORS["att"], COLORS["dec"], COLORS["data"]]):
    t = (np.arange(len(s["v"])) - s["onset"]) / RATE * 1000
    ax.plot(t, s["v"], color=colour, lw=0.7)
    ax.set_title(f"{s['pA']} pA, {len(s['spikes'])} spikes")
    ax.set_xlabel("ms from the start of the step")
axes[0].set_ylabel("mV")
fig.suptitle("The same cell under three steps of current", y=1.02)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/es/output-02.png" alt="La misma célula con tres escalones de corriente. Con 50 pA el voltaje sube y se queda arriba sin un solo impulso. Con 110 pA salen 11 impulsos en un segundo, cada vez más espaciados. Con 210 pA salen 24, muy seguidos al principio y más separados después" loading="lazy">

Por debajo de 60 pA la célula solo se carga y mantiene ese voltaje. Con 110 pA dispara, y los intervalos entre impulsos se alargan a medida que avanza el segundo.

Con 210 pA, entre los dos primeros impulsos pasan 12 ms, y entre los últimos, unos 50. La célula se frena a sí misma. Los neurofisiólogos lo llaman **adaptación de la frecuencia de disparo**, y es lo primero en lo que va a fallar el modelo de los manuales.

```python
spike = [s for s in steps if s["pA"] == 110][0]
dvdt = np.gradient(spike["v"], 1000 / RATE)  # mV per ms
before, after = int(0.003 * RATE), int(0.02 * RATE)
thresholds, troughs, peaks, widths = [], [], [], []
for t_spike in spike["spikes"]:
    j = int(t_spike * RATE) + spike["onset"]  # where the voltage crosses 0 mV on the way up
    rising = np.nonzero(dvdt[j - before : j] > 20)[0]
    thresholds.append(spike["v"][j - before + rising[0]])
    troughs.append(spike["v"][j : j + after].min())
    shape_of = spike["v"][j - before : j + before]
    half = thresholds[-1] + (shape_of.max() - thresholds[-1]) / 2
    peaks.append(shape_of.max())
    widths.append((shape_of > half).sum() / RATE * 1000)
print(f"peak {np.mean(peaks):+.0f} mV, width at half height {np.mean(widths):.1f} ms")
print(
    "threshold, where the voltage starts rising faster than 20 mV/ms: "
    f"{np.mean(thresholds):.1f} mV"
)
print(f"after each spike the voltage falls to {np.mean(troughs):.1f} mV")
```

<pre class="tfs-printed" markdown="0"><code>peak +38 mV, width at half height 0.8 ms
threshold, where the voltage starts rising faster than 20 mV/ms: -34.7 mV
after each spike the voltage falls to -52.3 mV</code></pre>

## 3. El modelo de integración y disparo con fuga
{: id="3-the-leaky-integrate-and-fire-model"}

El modelo más sencillo que dispara trata la membrana como un condensador con una fuga. La corriente inyectada lo carga, y la fuga devuelve el voltaje hacia el de reposo con una constante de tiempo τ.

Cuando el voltaje alcanza un umbral θ, el modelo anota un impulso y devuelve el voltaje a $$u_\text{reinicio}$$:

$$\tau \frac{du}{dt} = -(u - u_\text{reposo}) + R\,I(t), \qquad u \ge \theta \;\Rightarrow\; \text{impulso},\; u \leftarrow u_\text{reinicio}.$$

$$R$$ es la resistencia de la membrana, y una corriente $$I$$ mantenida el tiempo suficiente cambia el voltaje en $$R I$$. El condensador con fuga es de Louis Lapicque, que lo dedujo en 1907 de sus experimentos con nervios de rana. En su artículo no hay impulso ni reinicio; se añadieron décadas después, junto con el nombre de «integración y disparo»<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Brunel, N., &amp; van Rossum, M. C. W. (2007). Lapicque&#x27;s 1907 paper: from frogs to integrate-and-fire. Biological Cybernetics, 97, 337–339.">5</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/02/es/lif-light.png" width="760" alt="La neurona de integración y disparo con fuga. Con un escalón de corriente el voltaje sube por una curva de carga hacia un umbral; al alcanzarlo, el modelo emite un impulso, el voltaje se reinicia y la carga empieza otra vez. Cuatro impulsos en 160 milisegundos" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/02/es/lif-dark.png" width="760" alt="La neurona de integración y disparo con fuga. Con un escalón de corriente el voltaje sube por una curva de carga hacia un umbral; al alcanzarlo, el modelo emite un impulso, el voltaje se reinicia y la carga empieza otra vez. Cuatro impulsos en 160 milisegundos" loading="lazy">

Todos los parámetros se leen en los registros. La resistencia sale de los escalones pequeños, los que no hacen disparar a la célula, y τ, de la forma de la curva con que se carga el voltaje.

```python
quiet = [s for s in steps if len(s["spikes"]) == 0 and abs(s["pA"]) <= 50]
shift = [np.median(s["v"][-int(0.1 * RATE) :]) - s["rest"] for s in quiet]
R = np.polyfit([s["pA"] for s in quiet], shift, 1)[0]  # mV per pA, i.e. GΩ
small = [s for s in quiet if s["pA"] == -30][0]
t = np.arange(int(0.3 * RATE)) / RATE
charge = small["v"][small["onset"] : small["onset"] + len(t)] - small["rest"]
(amplitude, TAU), _ = curve_fit(
    lambda t, a, tau: a * (1 - np.exp(-t / tau)), t, charge, p0=[-5, 0.02]
)
REST = float(np.median([s["rest"] for s in steps]))
for s, d in zip(quiet, shift):
    print(f"{s['pA']:>4} pA moves the voltage by {d:+5.1f} mV")
print(f"R = {R * 1000:.0f} MΩ, τ = {TAU * 1000:.1f} ms, rest = {REST:.1f} mV")
```

<pre class="tfs-printed" markdown="0"><code> -50 pA moves the voltage by -10.1 mV
 -30 pA moves the voltage by  -6.3 mV
  10 pA moves the voltage by  +3.4 mV
  50 pA moves the voltage by +14.8 mV
R = 250 MΩ, τ = 24.1 ms, rest = -60.4 mV</code></pre>

La membrana no se comporta exactamente como una resistencia. Con una corriente de −30 pA el voltaje baja 6,3 mV, y con una de 50 pA sube 14,8 mV, alrededor de un 40% más por picoamperio, porque los canales iónicos de la membrana se abren y se cierran según el voltaje.

La recta ajustada a los cuatro escalones da una resistencia de 250 MΩ. La curva de carga da τ = 24 ms, lo que tarda la membrana en recorrer el 63% del camino hasta su nuevo voltaje.

El umbral es más delicado. Si lo ponemos donde empiezan los impulsos reales, cerca de −35 mV, el modelo necesita unos 100 pA para disparar, muy por encima de los 60 pA que le bastan a la célula.

Por eso fijamos la θ del modelo a partir de la corriente con la que la célula empieza a disparar, su **reobase**: $$\theta = u_\text{reposo} + R \cdot 60$$ pA. El voltaje de reinicio es el del valle que sigue a cada impulso, y un período refractario de 2 ms impide que el modelo vuelva a disparar de inmediato.

```python
def simulate(
    current,
    b=0.0,
    tau_w=0.1,
    theta=None,
    reset=-52.0,
    seconds=1.0,
    dt=1e-4,
    refractory=0.002,
    record=False,
):
    """Leaky integrate-and-fire neurons under steps of current, many at once.

    The arguments broadcast together, and the spike trains come back as a flat list in
    the broadcast order. b adds an adaptation current: each spike raises w by b pA, w
    decays with time constant tau_w and is subtracted from the input; b = 0 is the
    plain model."""
    current, b, tau_w = np.broadcast_arrays(
        np.asarray(current, float), np.asarray(b, float), np.asarray(tau_w, float)
    )
    current, b, tau_w = current.ravel(), b.ravel(), tau_w.ravel()
    theta = REST + R * 60 if theta is None else theta
    u, w, last = (
        np.full(current.size, REST),
        np.zeros(current.size),
        np.full(current.size, -1.0),
    )
    spikes, trace = [[] for _ in range(current.size)], []
    for k in range(int(seconds / dt)):
        now = k * dt
        free = now - last >= refractory
        u = np.where(free, u + dt / TAU * (-(u - REST) + R * (current - w)), u)
        w = w - dt * w / tau_w
        fired = u >= theta
        for j in np.flatnonzero(fired):
            spikes[j].append(now)
        if record:
            trace.append(np.where(fired, 30.0, u))  # draw a spike as a line up to +30 mV
        u, w, last = np.where(fired, reset, u), w + fired * b, np.where(fired, now, last)
    return [np.array(s) for s in spikes], np.array(trace)


reset = float(
    np.median(
        [
            s["v"][int(t * RATE) + s["onset"] :][: int(0.02 * RATE)].min()
            for s in steps
            for t in s["spikes"]
        ]
    )
)
firing = [s for s in steps if s["pA"] >= 70]
currents = np.array([s["pA"] for s in firing])
plain, _ = simulate(currents, reset=reset)
table(
    pd.DataFrame(
        {
            "current, pA": currents,
            "the cell": [len(s["spikes"]) for s in firing],
            "leaky integrate-and-fire": [len(s) for s in plain],
        }
    )
)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">current, pA</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">the cell</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">leaky integrate-and-fire</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">110</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">86</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">130</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">109</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">150</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">129</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">170</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">146</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">190</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">163</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">210</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">177</td></tr></tbody></table></div>

El modelo simple dispara demasiado con cualquier corriente. Con 70 pA da 31 impulsos frente a los 2 de la célula, y con 210 pA, 177 frente a 24. Además, nunca cambia de ritmo.

Con 210 pA dispara más o menos cada 6 ms, del primer impulso al último, mientras que los intervalos de la célula se estiran de 12 ms a unos 50. La explicación está en los parámetros.

Tras un impulso el modelo cae a −52 mV, unos pocos milivoltios por debajo de su umbral de −45 mV, y nada en él recuerda que acaba de disparar. Por eso sube otra vez de inmediato.

Las neuronas de verdad llevan en la membrana la pieza que falta. Con cada impulso entra calcio, y el calcio abre canales de potasio que durante un rato tiran del voltaje hacia abajo; otros canales de potasio se abren despacio con la propia despolarización.

El efecto se recoge con una sola variable más. Cada impulso suma $$b$$ a una corriente de adaptación $$w$$, que decae con una constante de tiempo $$\tau_w$$ y se resta de la entrada:

$$\tau \frac{du}{dt} = -(u - u_\text{reposo}) + R\,(I - w), \qquad \tau_w \frac{dw}{dt} = -w, \qquad \text{en cada impulso } w \leftarrow w + b.$$

El Allen Institute ha ajustado una familia de modelos de esta clase a muchas células de la base. Son modelos generalizados de integración y disparo con fuga, y en ellos el papel de $$w$$ lo hacen las corrientes que siguen a cada impulso<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Teeter, C., Iyer, R., Menon, V., et al. (2018). Generalized leaky integrate-and-fire models classify multiple neuron types. Nature Communications, 9, 709.">6</a>]</sup>.

Nosotros buscaremos nuestros dos parámetros por fuerza bruta. Probamos 31 valores de $$b$$ por 6 de $$\tau_w$$, con todas las corrientes a la vez, y nos quedamos con la pareja cuyos intervalos y número de impulsos más se acercan a los de la célula.

```python
B = np.linspace(0, 60, 31)
TAU_W = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.8])
grid, _ = simulate(
    currents[None, None, :], b=B[:, None, None], tau_w=TAU_W[None, :, None], reset=reset
)


def mismatch(model, cell):
    """Squared error of the spike count, plus the error of the shared log intervals."""
    error = (len(model) - len(cell)) ** 2
    n = min(len(model), len(cell)) - 1
    if n >= 2:
        error += 20 * np.mean((np.log(np.diff(model)[:n]) - np.log(np.diff(cell)[:n])) ** 2)
    return error


errors = np.array(
    [
        sum(
            mismatch(grid[g * len(currents) + k], firing[k]["spikes"])
            for k in range(len(currents))
        )
        for g in range(len(B) * len(TAU_W))
    ]
).reshape(len(B), len(TAU_W))
i, j = np.unravel_index(errors.argmin(), errors.shape)
b_best, tau_w_best = B[i], TAU_W[j]
adaptive, _ = simulate(currents, b=b_best, tau_w=tau_w_best, reset=reset)
print(f"best: b = {b_best:.0f} pA per spike, τ_w = {tau_w_best * 1000:.0f} ms")
table(
    pd.DataFrame(
        {
            "current, pA": currents,
            "the cell": [len(s["spikes"]) for s in firing],
            "plain model": [len(s) for s in plain],
            "with adaptation": [len(s) for s in adaptive],
        }
    )
)
```

<pre class="tfs-printed" markdown="0"><code>best: b = 36 pA per spike, τ_w = 200 ms</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">current, pA</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">the cell</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">plain model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">with adaptation</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">110</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">86</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">130</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">109</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">150</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">129</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">170</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">146</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">190</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">163</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">210</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">177</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25</td></tr></tbody></table></div>

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].plot(
    currents,
    [len(s["spikes"]) for s in firing],
    "o-",
    color=COLORS["dec"],
    label="the cell",
)
axes[0].plot(
    currents, [len(s) for s in plain], "o--", color=COLORS["muted"], label="plain model"
)
axes[0].plot(
    currents, [len(s) for s in adaptive], "o-", color=COLORS["enc"], label="with adaptation"
)
axes[0].set_xlabel("current, pA")
axes[0].set_ylabel("spikes in one second")
axes[0].set_yscale("log")
axes[0].legend()
axes[0].set_title("How fast each fires")
top = firing[-1]["spikes"]
axes[1].plot(
    np.arange(1, len(top)), np.diff(top) * 1000, "o-", color=COLORS["dec"], label="the cell"
)
axes[1].plot(
    np.arange(1, len(plain[-1])),
    np.diff(plain[-1]) * 1000,
    "--",
    color=COLORS["muted"],
    label="plain model",
)
axes[1].plot(
    np.arange(1, len(adaptive[-1])),
    np.diff(adaptive[-1]) * 1000,
    "o-",
    color=COLORS["enc"],
    label="with adaptation",
)
axes[1].set_xlim(0, len(top) + 1)
axes[1].set_xlabel("interval number")
axes[1].set_ylabel("ms between spikes")
axes[1].set_title(f"How the rhythm slows at {currents[-1]} pA")
axes[1].legend()
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/es/output-03.png" alt="El modelo simple dispara sin freno y el modelo con adaptación sigue a la célula. A la izquierda, cuántos impulsos por segundo produce cada corriente, en escala logarítmica. A la derecha, el tiempo entre un impulso y el siguiente con 210 pA, del primer intervalo al último. En rojo, la célula; en gris discontinuo, el modelo simple; en verde, el modelo con adaptación" loading="lazy">

```python
step = [s for s in firing if s["pA"] == 130][0]
_, trace = simulate(np.array([130.0]), b=b_best, tau_w=tau_w_best, reset=reset, record=True)
fig, ax = plt.subplots(figsize=(12, 3.4))
t = (np.arange(len(step["v"])) - step["onset"]) / RATE * 1000
ax.plot(t, step["v"], color=COLORS["dec"], lw=0.7, label="the cell")
ax.plot(
    np.arange(len(trace)) / 10,
    trace[:, 0],
    color=COLORS["enc"],
    lw=0.8,
    alpha=0.9,
    label="the model",
)
ax.set_xlim(-50, 1000)
ax.set_ylim(-68, 62)
ax.set_xlabel("ms from the start of the step")
ax.set_ylabel("mV")
ax.legend(loc="upper right", ncol=2)
ax.set_title("The adapting model and the cell under 130 pA")
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/es/output-04.png" alt="El modelo con adaptación y la célula con 130 pA. En rojo, el voltaje de la célula; en verde, el del modelo. Los dos llevan un ritmo parecido, pero sus impulsos no coinciden, y el desfase crece de un impulso al siguiente" loading="lazy">

Con 36 pA más por impulso y un tiempo de decaimiento de 200 ms, el número de impulsos del modelo difiere del de la célula en dos, como mucho, con todas las corrientes de 70 a 210 pA. Su ritmo se frena como el de la célula, aunque un poco más tarde.

Con 210 pA, los primeros intervalos del modelo son de 7, 8 y 12 ms, y los de la célula, de 12, 30 y 37; después los dos se estabilizan entre 40 y 50 ms. En el registro del voltaje con 130 pA, los impulsos del modelo y los de la célula se van desfasando, unos veinte milisegundos más en cada impulso, aunque el ritmo es más o menos el mismo.

<div class="callout" markdown="1">
<p class="callout-label">Para ingenieros</p>

La corriente de adaptación es un estado recurrente con una constante de tiempo de 200 ms, larga al lado de un impulso. La respuesta de la célula en cada momento depende de cuánto ha disparado en los últimos cientos de milisegundos. Una neurona puntual de una red feed-forward no tiene ninguna memoria de esa clase.
</div>

Un modelo con dos variables de estado ya reproduce los disparos de una célula humana cuando se le inyectan escalones de corriente en el soma. Es la prueba más fácil que se le puede poner a un modelo de neurona. En el cerebro la entrada llega en miles de pulsos diminutos repartidos por un milímetro de dendrita, y la gran diferencia está en lo que las dendritas hacen con ellos.

## 4. Una neurona de la corteza en la computadora
{: id="4-a-cortical-neuron-in-a-computer"}

Nadie puede registrar a la vez todas las sinapsis de una neurona viva. Por eso Beniaguev y sus colegas usaron una célula de la que se conocen todas, una simulación.

El modelo es la célula piramidal de la capa 5 de la corteza somatosensorial de la rata que construyó Etay Hay<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Hay, E., Hill, S., Schürmann, F., Markram, H., &amp; Segev, I. (2011). Models of neocortical layer 5b pyramidal cells capturing a wide range of dendritic and perisomatic active properties. PLoS Computational Biology, 7(7), e1002107.">7</a>]</sup>. Parte de una forma reconstruida, con las dendritas cortadas en 639 compartimentos, cada uno con una docena de tipos de canales iónicos, y está ajustado para reproducir registros del soma y de las dendritas de células reales.

El simulador NEURON resuelve sus ecuaciones en pasos de una fracción de milisegundo, de manera muy parecida a como Hodgkin y Huxley resolvieron las suyas para el axón del calamar.

Cada uno de los 639 segmentos dendríticos recibe una sinapsis excitatoria, con receptores AMPA y NMDA, y otra inhibitoria, 1278 entradas en total. Las alimentan trenes de impulsos aleatorios cuya frecuencia sumada equivale a la de unas 8000 sinapsis excitatorias a 1 Hz y 2000 inhibitorias a 4 Hz.

La simulación anota una vez por milisegundo lo que ocurre en el soma, el voltaje y los impulsos. Los autores subieron a Kaggle decenas de horas de esa vida simulada, con licencia CC BY-SA 4.0. Usamos dos archivos de prueba, que suman 256 simulaciones de seis segundos, la red que entrenaron los autores y diez archivos de entrenamiento.

Estos datos vienen en dos carpetas grandes, y el notebook lee solo lo que necesita. En Kaggle ya están adjuntas; fuera de allí, `kagglehub` descarga de ellas archivos sueltos.

```python
TEST_SET = "selfishgene/single-neurons-as-deep-nets-nmda-test-data"
TRAIN_SET = "selfishgene/single-neurons-as-deep-nets-nmda-train-data"
TEST_FILES = [
    f"Data_test/sim__saved_InputSpikes_DVTs__{name}__128_simulationRuns"
    f"__6_secDuration__randomSeed_{seed}.p"
    for name, seed in [("561_outSpikes", 100520), ("596_outSpikes", 100511)]
]
TRAIN_FILES = [
    f"full_ergodic_train_batch_1/L5PC_sim__Output_spikes_{name}"
    f"_per100ms__simXsec_128x6_randseed_{seed}.p"
    for name, seed in [
        ("0722__Input_ranges_Exc_[0124,1128]_Inh_[0055,1287]", 600041),
        ("0729__Input_ranges_Exc_[0119,1138]_Inh_[0041,1296]", 800102),
        ("0732__Input_ranges_Exc_[0118,1157]_Inh_[0035,1293]", 500147),
        ("0740__Input_ranges_Exc_[0134,1145]_Inh_[0060,1285]", 500201),
        ("0741__Input_ranges_Exc_[0146,1184]_Inh_[0060,1352]", 400102),
        ("0748__Input_ranges_Exc_[0112,1126]_Inh_[0036,1288]", 800130),
        ("0769__Input_ranges_Exc_[0123,1149]_Inh_[0039,1301]", 1110116),
        ("0771__Input_ranges_Exc_[0121,1162]_Inh_[0047,1308]", 1110273),
        ("0774__Input_ranges_Exc_[0134,1156]_Inh_[0061,1303]", 700135),
        ("0775__Input_ranges_Exc_[0118,1098]_Inh_[0051,1220]", 1110308),
    ]
]
if SMOKE:
    TEST_FILES, TRAIN_FILES = TEST_FILES[1:], TRAIN_FILES[:1]


def dataset_file(handle, path):
    """A file of a Kaggle dataset: from the inputs on Kaggle, or downloaded once."""
    slug = handle.split("/")[1]
    for root in [Path("/kaggle/input") / slug, Path("/kaggle/input/datasets") / handle]:
        if (root / path).exists():
            return root / path
    local = Path(kagglehub.dataset_download(handle, path=path))
    with open(local, "rb") as f:
        zipped = f.read(4) == b"PK\x03\x04"
    if not zipped:
        return local
    unpacked = DATA / Path(path).name  # some files arrive still zipped: unpack them once
    if not unpacked.exists():
        with zipfile.ZipFile(local) as archive, archive.open(archive.namelist()[0]) as src:
            with open(unpacked, "wb") as dst:
                shutil.copyfileobj(src, dst)
    return unpacked


N_SEG, T_SIM = 639, 6000  # dendritic segments; milliseconds in one simulation


def load_simulations(path, keep_dendrites=()):
    """Every simulation of a file: input spikes, output spikes, somatic voltage.

    Input spikes come as (channel, ms) lists. Channels 0-638 are the excitatory
    synapses of the segments, 639-1277 the inhibitory ones."""
    with open(path, "rb") as f:
        data = pickle.load(f, encoding="latin1")
    sims = []
    for k, s in enumerate(data["Results"]["listOfSingleSimulationDicts"]):
        channel, ms = [], []
        for offset, key in [(0, "exInputSpikeTimes"), (N_SEG, "inhInputSpikeTimes")]:
            for segment, times in s[key].items():
                channel.append(np.full(len(times), offset + segment, np.int16))
                ms.append(np.asarray(times, float).astype(np.int16))
        spikes = np.zeros(T_SIM, np.float32)
        spikes[(np.asarray(s["outputSpikeTimes"], float) - 0.5).astype(int)] = (
            1  # spike times sit at x.5 ms
        )
        sim = {
            "channel": np.concatenate(channel),
            "ms": np.concatenate(ms),
            "spikes": spikes,
            "soma": s["somaVoltageLowRes"].astype(np.float32),
        }
        if k in keep_dendrites:
            sim["dendrites"] = s["dendriticVoltagesLowRes"].astype(np.float32)
        sims.append(sim)
    return sims


start = time.time()
test = []
for k, name in enumerate(TEST_FILES):
    sims = load_simulations(
        dataset_file(TEST_SET, name),
        keep_dendrites=(5,) if k == len(TEST_FILES) - 1 else (),
    )
    test += sims[:16] if SMOKE else sims
EXAMPLE = (
    len(test) - (16 if SMOKE else 128) + 5
)  # a simulation with a dozen output spikes, the one the pictures show
example = test[EXAMPLE]
print(
    f"{len(test)} test simulations, "
    f"{sum(s['spikes'].sum() for s in test):.0f} output spikes, "
    f"{np.mean([len(s['ms']) for s in test]):,.0f} input spikes per simulation, "
    f"{time.time() - start:.0f} s"
)
with open(dataset_file(TEST_SET, "Morphology/morphology_dict.pickle"), "rb") as f:
    morphology = pickle.load(f, encoding="latin1")
kind = np.array(morphology["all_segments_type"])
distance = np.array(morphology["all_segments_distance_from_soma"])
print({k: int((kind == k).sum()) for k in ["basal", "apical"]}, "segments")
```

<pre class="tfs-printed" markdown="0"><code>256 test simulations, 1157 output spikes, 81,418 input spikes per simulation, 24 s
{&#x27;basal&#x27;: 262, &#x27;apical&#x27;: 377} segments</code></pre>

```python
def dense(sims, start=0, length=T_SIM, device=device):
    """Input spikes of some simulations as a (batch, 1278, length) tensor of 0s and 1s."""
    b, c, t = [], [], []
    for i, s in enumerate(sims):
        keep = (s["ms"] >= start) & (s["ms"] < start + length)
        b.append(np.full(keep.sum(), i))
        c.append(s["channel"][keep].astype(np.int64))
        t.append(s["ms"][keep].astype(np.int64) - start)
    x = torch.zeros(len(sims), 2 * N_SEG, length, device=device)
    x[tuple(torch.from_numpy(np.concatenate(a)).to(device) for a in (b, c, t))] = 1
    return x


order = np.lexsort(
    (distance, kind == "apical")
)  # basal segments by distance from the soma, then apical
x = dense([example], 1000, 2000, "cpu")[0].numpy()
fig, axes = plt.subplots(
    2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1.1]}
)
for offset, colour in [(0, COLORS["data"]), (N_SEG, COLORS["att"])]:
    rows, ms = np.nonzero(x[offset + order])
    axes[0].scatter(ms + 1000, rows + offset, s=0.4, color=colour, lw=0)
axes[0].set_ylim(2 * N_SEG, 0)
axes[0].set_yticks([N_SEG / 2, 1.5 * N_SEG], ["excitatory", "inhibitory"])
axes[0].set_title("Two seconds of input to 1,278 synapses, and the cell's answer")
axes[1].plot(np.arange(1000, 3000), example["soma"][1000:3000], color=COLORS["dec"], lw=0.9)
axes[1].set_ylabel("soma, mV")
axes[1].set_xlabel("ms")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/es/output-05.png" alt="Dos segundos de entrada por 1278 sinapsis y la respuesta de la célula. Arriba, cada punto es un impulso de entrada, ámbar en las sinapsis excitatorias y violeta en las inhibitorias. Abajo, el voltaje del soma, con seis impulsos en esos dos segundos" loading="lazy">

Cada punto es un impulso presináptico, uno que llega a una sinapsis. Los de color ámbar excitan su segmento y los violeta lo inhiben; en cada franja van primero los segmentos basales, ordenados por su distancia al soma, y después los apicales.

La entrada parece ruido, y estadísticamente lo es, porque son impulsos aleatorios cuya frecuencia varía despacio a lo largo de los seis segundos. La célula la convierte en una docena de impulsos.

Los archivos de prueba guardan también el voltaje dentro de cada uno de los 639 segmentos, algo que ningún experimento podría registrar. Para ver cosas así se hacen las simulaciones.

```python
dendrites = example["dendrites"]
voltage_map = LinearSegmentedColormap.from_list(
    "voltage", [COLORS["line"], COLORS["att"], COLORS["dec"], COLORS["data"]]
)
fig, axes = plt.subplots(
    2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1.1]}
)
image = axes[0].imshow(
    dendrites[order, 1000:3000],
    aspect="auto",
    cmap=voltage_map,
    vmin=-80,
    vmax=0,
    extent=(1000, 3000, N_SEG, 0),
    interpolation="nearest",
)
basal = int((kind == "basal").sum())
axes[0].axhline(basal, color=COLORS["ink"], lw=0.6)
axes[0].set_yticks([basal / 2, basal + (N_SEG - basal) / 2], ["basal", "apical"])
axes[0].grid(False)
axes[0].set_title("Voltage in every segment of the dendrites")
fig.colorbar(image, ax=axes, label="mV", fraction=0.02, pad=0.01)
axes[1].plot(np.arange(1000, 3000), example["soma"][1000:3000], color=COLORS["dec"], lw=0.9)
axes[1].set_ylabel("soma, mV")
axes[1].set_xlabel("ms")
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/es/output-06.png" alt="El voltaje en cada segmento de las dendritas durante los mismos dos segundos. Arriba, los segmentos basales; debajo de la línea negra, los apicales. Los voltajes bajos van en gris y violeta, los altos en rojo y ámbar. En el panel inferior, el voltaje del soma" loading="lazy">

La mayor parte del tiempo las dendritas están en calma, entre −70 y −60 mV, y en la figura forman una neblina violeta. La interrumpen tres clases de sucesos.

Los trazos cortos y brillantes, desperdigados por las ramas finas de las dos franjas, son impulsos NMDA. Una rama salta a unos −30 mV durante decenas de milisegundos mientras sus vecinas no cambian, y el soma apenas lo nota.

Las rayas verticales finas que cruzan todos los segmentos a la vez son los impulsos de la propia célula, que se propagan hacia atrás, del soma a las dendritas. Y justo antes de los 1270 ms nace una onda ancha en las ramas apicales más lejanas, en la parte baja de la franja, y sube hacia el soma. Cuando llega, la célula dispara una ráfaga de tres impulsos.

Los mismos momentos se ven mejor sobre el propio árbol. El conjunto de datos trae la morfología, con las coordenadas de cada segmento, y con ella podemos colorear la célula según su voltaje, fotograma a fotograma, alrededor de uno de sus impulsos.

```python
lines, which = [], []
basal_sections = 1 + max(sec for sec, _ in morphology["all_basal_segment_coords"])
section = np.array(morphology["all_segments_section_index"])
within = np.array(morphology["all_segments_segment_index_within_section_index"])
index_of = {
    (kind[k], section[k] - (basal_sections if kind[k] == "apical" else 0), within[k]): k
    for k in range(N_SEG)
}
for k_name, key in [
    ("basal", "all_basal_segment_coords"),
    ("apical", "all_apical_segment_coords"),
]:
    for (sec, seg), coords in morphology[key].items():
        if (k_name, sec, seg) in index_of:
            lines.append(np.c_[coords["x"], coords["y"]])
            which.append(index_of[(k_name, sec, seg)])
which = np.array(which)
peak = int(np.nonzero(example["spikes"])[0][len(np.nonzero(example["spikes"])[0]) // 2])
frames = [-40, -20, -10, -4, 0, 10, 30]
fig, axes = plt.subplots(1, len(frames), figsize=(13, 4.6))
for ax, lag in zip(axes, frames):
    tree = LineCollection(
        lines, cmap=voltage_map, norm=plt.Normalize(-80, 0), linewidths=1.2
    )
    tree.set_array(dendrites[which, peak + lag])
    ax.add_collection(tree)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(f"{lag:+d} ms" if lag else "spike")
fig.suptitle(f"The cell around its spike at {peak} ms, coloured by voltage", y=0.98)
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/es/output-07.png" alt="La célula alrededor de un impulso, coloreada según el voltaje. Siete fotogramas, de 40 milisegundos antes del impulso a 30 después. Primero se encienden varias ramas del penacho, arriba; en el momento del impulso brilla la zona del soma; diez milisegundos después está encendido todo el tronco apical, y a los treinta el árbol se ha apagado casi del todo" loading="lazy">

Cuarenta milisegundos antes del impulso el árbol está tranquilo. Veinte antes, varias ramas del penacho, en lo más alto, rondan ya los −20 mV. Sus sinapsis han desencadenado impulsos NMDA a un milímetro del soma, que todavía no los nota.

En el momento del impulso el voltaje es máximo alrededor del soma, y el potencial de acción se propaga hacia atrás por las dendritas basales. Diez milisegundos después le toca al largo tronco apical, y a los treinta todo el árbol ha vuelto a la calma.

El modelo de Hay se construyó para reproducir esta clase de conversación entre los dos extremos de la célula.

En neuronas reales de la capa 5, Matthew Larkum y sus colegas vieron qué ocurre cuando un impulso que se propaga hacia atrás desde el soma coincide, con pocos milisegundos de diferencia, con una entrada al penacho. Se desencadena un impulso de calcio cerca del extremo superior del tronco, y la célula emite una ráfaga<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Larkum, M. E., Zhu, J. J., &amp; Sakmann, B. (1999). A new cellular mechanism for coupling inputs arriving at different cortical layers. Nature, 398, 338–341.">8</a>]</sup>.

Cuando la entrada de arriba y la de abajo llegan juntas, provocan una respuesta especial, la ráfaga, que ninguna de las dos consigue por separado.

<div class="callout" markdown="1">
<p class="callout-label">Para psicólogos</p>

Una sola neurona ya toma una decisión. Decide si han llegado suficientes entradas de las que importan, lo bastante seguidas y en los lugares adecuados. Un impulso en el soma es el final de una votación que se hace rama por rama.
</div>

## 5. Hasta dónde llega una suma ponderada
{: id="5-how-far-a-weighted-sum-of-inputs-gets"}

Antes de recurrir a una red profunda hay que darle su oportunidad al modelo más sencillo. Una dendrita pasiva suaviza cada impulso de entrada y lo convierte en una pequeña subida de voltaje que crece y decae en unos milisegundos.

Filtramos, pues, el tren de impulsos de cada sinapsis con dos exponenciales decrecientes, una rápida de 3 ms y otra lenta de 15 ms, y dejamos que la regresión ridge encuentre un peso para cada entrada filtrada. Son 2556 pesos y una constante. Esto es un modelo lineal del árbol, o sea, una neurona puntual con sinapsis que recuerdan un poco de su pasado.

Hay que predecir el voltaje del soma con los impulsos recortados a −55 mV, como en el artículo. La forma de un impulso es siempre la misma, y si dejáramos los picos, dominarían el error. La predicción de los impulsos es entonces el propio voltaje predicho: cuanto más sube, más probable es un impulso.

De aquí en adelante evaluaremos todos los modelos con dos medidas. La **varianza explicada** del voltaje es la parte de su varianza de la que da cuenta la predicción.

Para los impulsos, la **AUC** es la probabilidad de que un milisegundo con impulso reciba una puntuación más alta que otro sin él, elegidos los dos al azar; 0,5 es lo que daría lanzar una moneda, y 1, la perfección.

Como los impulsos escasean, más o menos uno por cada mil milisegundos, contamos también la **proporción de impulsos detectados con un 0,1% de falsas alarmas**, es decir, cuántos de los impulsos verdaderos superan un umbral tan alto que solo lo cruza uno de cada mil milisegundos sin impulso.

```python
CAP, OFFSET, IGNORE = (
    -55.0,
    -67.7,
    500,
)  # the voltage is capped at -55 mV and shifted; the first 500 ms are dropped
TAUS = [3.0, 15.0]
taps = torch.arange(100, dtype=torch.float32)
KERNELS = (
    torch.stack([torch.exp(-taps / tau) for tau in TAUS]).flip(1)[:, None].to(device)
)  # (2, 1, 100)


def smoothed(x):
    """(batch, 1278, T) -> (batch, 2556, T): each synapse through a fast and slow decay."""
    batch, channels, length = x.shape
    y = F.conv1d(F.pad(x.reshape(batch * channels, 1, length), (99, 0)), KERNELS)
    return (
        y.reshape(batch, channels, 2, length)
        .transpose(1, 2)
        .reshape(batch, 2 * channels, length)
    )


def target(sims):
    return np.stack([np.minimum(s["soma"], CAP) - OFFSET for s in sims])


S_TRUE = np.stack([s["spikes"] for s in test])[:, IGNORE:].ravel()
V_TRUE = target(test)[:, IGNORE:].ravel()


def score(spike_score, voltage):
    """Spikes: AUC, share caught at 0.1% false alarms. Voltage: explained variance."""
    spike_score, voltage = spike_score[:, IGNORE:].ravel(), voltage[:, IGNORE:].ravel()
    fpr, tpr, _ = roc_curve(S_TRUE, spike_score)
    return {
        "spikes AUC": round(float(roc_auc_score(S_TRUE, spike_score)), 4),
        "spikes caught at 0.1% false alarms": round(float(np.interp(0.001, fpr, tpr)), 3),
        "voltage explained": round(float(1 - np.var(V_TRUE - voltage) / np.var(V_TRUE)), 3),
    }
```

```python
train = []
start = time.time()
for name in TRAIN_FILES:
    train += load_simulations(dataset_file(TRAIN_SET, name))
print(
    f"{len(train)} training simulations, "
    f"{len(train) * T_SIM / 3.6e6:.1f} hours of the cell's life, "
    f"{time.time() - start:.0f} s"
)

fit_sims, check_sims = (train[:16], train[16:24]) if SMOKE else (train[:64], train[64:96])
n_features = 2 * 2 * N_SEG
xx = torch.zeros(n_features, n_features, dtype=torch.float64, device=device)
xy, x_sum = (
    torch.zeros(n_features, dtype=torch.float64, device=device),
    torch.zeros(n_features, dtype=torch.float64, device=device),
)
y_sum, y_sq, rows = 0.0, 0.0, 0
for k in range(0, len(fit_sims), 8):
    batch = fit_sims[k : k + 8]
    a = smoothed(dense(batch))[:, :, IGNORE::2].transpose(1, 2).reshape(-1, n_features)
    y = torch.from_numpy(target(batch)[:, IGNORE::2].ravel()).to(device)
    xx += (a.T @ a).double()
    xy += (a.T @ y).double()
    x_sum += a.sum(0).double()
    y_sum, rows = y_sum + y.sum().item(), rows + len(y)
mean_x, mean_y = x_sum / rows, y_sum / rows
cov = xx / rows - torch.outer(mean_x, mean_x)
cross = xy / rows - mean_x * mean_y
scale = cov.diagonal().clamp_min(1e-12).sqrt()
corr, cross_scaled = cov / torch.outer(scale, scale), cross / scale
eigval, eigvec = torch.linalg.eigh(corr)
projected = eigvec.T @ cross_scaled


@torch.no_grad()
def linear_predict(sims, weights, batch=8):
    out = []
    for k in range(0, len(sims), batch):
        a = smoothed(dense(sims[k : k + batch])).transpose(1, 2)
        out.append(((a - mean_x.float()) @ weights.float() + mean_y).cpu().numpy())
    return np.concatenate(out)


check_true = target(check_sims)[:, IGNORE:].ravel()
best = None
for penalty in [1e-3, 1e-2, 1e-1, 1.0, 10.0]:
    weights = (eigvec @ (projected / (eigval + penalty))) / scale
    v = linear_predict(check_sims, weights)[:, IGNORE:].ravel()
    explained = 1 - np.var(check_true - v) / np.var(check_true)
    print(f"penalty {penalty:g}: {explained:.3f} of held-out training voltage explained")
    if best is None or explained > best[0]:
        best = (explained, weights)
linear_weights = best[1]
linear_voltage = linear_predict(test, linear_weights)
results = {"linear model of the tree": score(linear_voltage, linear_voltage)}
table(pd.DataFrame(results).T, digits=4)
```

<pre class="tfs-printed" markdown="0"><code>1280 training simulations, 2.1 hours of the cell&#x27;s life, 80 s
penalty 0.001: 0.717 of held-out training voltage explained
penalty 0.01: 0.718 of held-out training voltage explained
penalty 0.1: 0.722 of held-out training voltage explained
penalty 1: 0.710 of held-out training voltage explained
penalty 10: 0.590 of held-out training voltage explained</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spikes AUC</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spikes caught at 0.1% false alarms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">voltage explained</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9373</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0420</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.7310</td></tr></tbody></table></div>

La suma ponderada funciona bien con el voltaje, del que explica un 73% de la varianza, y mal con los impulsos. Una AUC de 0,94 suena a mucho, pero con una falsa alarma por cada mil milisegundos sin impulso el modelo solo detecta el 4% de los impulsos.

La curva que predice, en la próxima figura, muestra por qué. Sigue las subidas y bajadas lentas del voltaje y aplana todos los picos, y los impulsos salen justo de esos picos.

## 6. La red profunda que sustituye a la célula
{: id="6-the-deep-network-that-stands-in-for-the-cell"}

Beniaguev y sus colegas probaron redes totalmente conectadas y redes convolucionales temporales de muchas profundidades y anchuras. Su mejor modelo de la célula completa es una **red convolucional temporal** (TCN), una pila de convoluciones de una dimensión a lo largo del tiempo en la que cada salida solo puede mirar al pasado, como una célula real.

La primera capa mira las 1278 sinapsis durante los últimos 45 ms a través de 128 filtros; cada una de las seis siguientes mira 19 ms hacia atrás en los 128 canales de la capa de abajo.

Las siete juntas abarcan 153 ms de entrada. Dos cabezas leen la última capa. Una predice la probabilidad de un impulso en el milisegundo actual y la otra, el voltaje del soma.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/02/es/tcn-light.png" width="760" alt="El campo receptivo de la red convolucional temporal de siete capas. La salida más reciente de la primera capa depende de los últimos 45 milisegundos de entrada; cada una de las seis capas que tiene encima añade 18, y la última ve 153 milisegundos. Las convoluciones son causales, de modo que ninguna salida depende del futuro" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/02/es/tcn-dark.png" width="760" alt="El campo receptivo de la red convolucional temporal de siete capas. La salida más reciente de la primera capa depende de los últimos 45 milisegundos de entrada; cada una de las seis capas que tiene encima añade 18, y la última ve 153 milisegundos. Las convoluciones son causales, de modo que ninguna salida depende del futuro" loading="lazy">

Los autores la entrenaron en Keras y publicaron los pesos. Su código no lleva licencia, así que escribimos la red en PyTorch por nuestra cuenta y le trasladamos los pesos. Keras guarda el núcleo de una convolución 1-D como (tiempo, entrada, salida) y PyTorch, como (salida, entrada, tiempo), y en el modelo de los autores cada normalización por lotes va después de la ReLU.

```python
class TCN(nn.Module):
    """Causal temporal convolutional network over the 1,278 synaptic inputs.

    Returns spike logits and the somatic voltage, one per millisecond."""

    def __init__(self, depth=7, width=128, first=45, rest=19):
        super().__init__()
        self.sizes = [first] + [rest] * (depth - 1)
        channels = [2 * N_SEG] + [width] * depth
        self.convs = nn.ModuleList(
            [nn.Conv1d(channels[i], channels[i + 1], k) for i, k in enumerate(self.sizes)]
        )
        self.norms = nn.ModuleList([nn.BatchNorm1d(width, eps=1e-3) for _ in self.sizes])
        self.spikes, self.soma = nn.Conv1d(width, 1, 1), nn.Conv1d(width, 1, 1)
        self.window = (
            sum(self.sizes) - len(self.sizes) + 1
        )  # how many ms of input one output sees

    def forward(self, x):
        for conv, norm, k in zip(self.convs, self.norms, self.sizes):
            x = norm(
                F.relu(conv(F.pad(x, (k - 1, 0))))
            )  # pad the past only: the output never sees the future
        return self.spikes(x)[:, 0], self.soma(x)[:, 0]


keras = h5py.File(dataset_file(TEST_SET, "Models/NMDA_TCN__DWT_7_128_153__model.h5"), "r")


def weight(layer, name):
    group = keras["model_weights"][layer]
    return torch.from_numpy(np.array(group[list(group)[0]][name]))


tcn = TCN(depth=7)
with torch.no_grad():
    for k in range(7):
        tcn.convs[k].weight.copy_(weight(f"layer_{k + 1}", "kernel:0").permute(2, 1, 0))
        tcn.convs[k].bias.copy_(weight(f"layer_{k + 1}", "bias:0"))
        for attr, name in [
            ("weight", "gamma:0"),
            ("bias", "beta:0"),
            ("running_mean", "moving_mean:0"),
            ("running_var", "moving_variance:0"),
        ]:
            getattr(tcn.norms[k], attr).copy_(weight(f"layer_{k + 1}_BN", name))
    for head, name in [(tcn.spikes, "spikes"), (tcn.soma, "somatic")]:
        head.weight.copy_(weight(name, "kernel:0").permute(2, 1, 0))
        head.bias.copy_(weight(name, "bias:0"))
tcn = tcn.to(device).eval()
print(
    f"{sum(p.numel() for p in tcn.parameters()):,} parameters, "
    f"{tcn.window} ms of input per output"
)


@torch.no_grad()
def predict(model, sims, batch=8):
    model.eval()
    spikes, voltage = [], []
    for k in range(0, len(sims), batch):
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            s, v = model(dense(sims[k : k + batch]))
        spikes.append(torch.sigmoid(s.float()).cpu().numpy())
        voltage.append(v.float().cpu().numpy())
    return np.concatenate(spikes), np.concatenate(voltage)


start = time.time()
tcn_spikes, tcn_voltage = predict(tcn, test)
seconds = time.time() - start
results["the authors' network, 7 layers"] = score(tcn_spikes, tcn_voltage)
print(f"{len(test) * T_SIM / 1000:,.0f} s of the cell's life predicted in {seconds:.1f} s")
table(pd.DataFrame(results).T, digits=4)
```

<pre class="tfs-printed" markdown="0"><code>9,232,002 parameters, 153 ms of input per output
1,536 s of the cell&#x27;s life predicted in 12.0 s</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spikes AUC</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spikes caught at 0.1% false alarms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">voltage explained</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9373</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0420</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.7310</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9917</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.1830</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9440</td></tr></tbody></table></div>

```python
k = EXAMPLE
span = slice(2000, 3500)
ms = np.arange(T_SIM)[span]
fig, axes = plt.subplots(
    2, 1, figsize=(12, 5.4), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
)
axes[0].plot(
    ms,
    target(test[k : k + 1])[0, span] + OFFSET,
    color=COLORS["dec"],
    lw=1.2,
    label="the simulated cell",
)
axes[0].plot(
    ms, tcn_voltage[k, span] + OFFSET, color=COLORS["enc"], lw=1, label="the network"
)
axes[0].plot(
    ms,
    linear_voltage[k, span] + OFFSET,
    color=COLORS["muted"],
    lw=0.8,
    ls="--",
    label="linear model",
)
axes[0].set_ylabel("mV, capped at −55")
axes[0].legend(loc="upper left", ncol=3)
axes[1].plot(ms, tcn_spikes[k, span], color=COLORS["enc"], lw=1)
for t_spike in np.nonzero(test[k]["spikes"][span])[0]:
    axes[1].axvline(ms[0] + t_spike, color=COLORS["dec"], lw=1, alpha=0.6)
axes[1].set_ylabel("spike probability")
axes[1].set_xlabel("ms")
axes[0].set_title("The network predicts the cell millisecond by millisecond")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/es/output-08.png" alt="La red predice la célula milisegundo a milisegundo. Arriba, el voltaje del soma recortado a −55 mV, en rojo el de la célula simulada, en verde el de la red y en gris discontinuo el del modelo lineal. Abajo, la probabilidad de impulso que predice la red; las líneas rojas verticales marcan los impulsos verdaderos" loading="lazy">

El trasplante ha salido bien. En nuestras 256 simulaciones de prueba, la copia en PyTorch de la red de los autores logra una AUC de 0,9917 y explica el 94,4% del voltaje; el preprint del artículo da 0,9911 y 94,6%. Con un 0,1% de falsas alarmas detecta el 18% de los impulsos, cuatro veces más que el modelo lineal.

En la figura, la red sube hasta los picos que el modelo lineal aplana. Su probabilidad de impulso salta donde hay impulsos verdaderos y una vez más, cerca del final, donde no hay ninguno. Además es rápida, porque una T4 predice en 12 segundos los 1536 segundos de vida de la célula.

## 7. Para qué hace falta la profundidad
{: id="7-where-the-depth-comes-from"}

Que una red grande acierte demuestra poco por sí solo, porque una red lo bastante grande puede ajustarse a muchísimas cosas. El verdadero argumento del artículo es una comparación.

Los autores entrenaron redes de todas las profundidades con dos versiones de la misma célula, la completa y otra cuyas sinapsis excitatorias solo tienen receptores AMPA. Junto con los datos publicaron los mejores resultados de 174 de esas redes.

Como todas las AUC se apiñan cerca de 1, el gráfico muestra lo que les falta para llegar a ese valor, 1 − AUC, en escala logarítmica.

```python
runs = pd.read_csv(dataset_file(TEST_SET, "Auxiliary/best_results_test_174_models.csv"))
runs = runs[runs["biophysical_model_type"].isin(["AMPA", "NMDA"])]
best_runs = runs.loc[
    runs.groupby(["biophysical_model_type", "NN_model_type", "NN_depth"])[
        "spikes AUC"
    ].idxmax()
]
fig, ax = plt.subplots(figsize=(8.6, 4.4))
styles = {
    ("NMDA", "TCN"): (COLORS["dec"], "-"),
    ("NMDA", "FCN"): (COLORS["dec"], ":"),
    ("AMPA", "TCN"): (COLORS["att"], "-"),
    ("AMPA", "FCN"): (COLORS["att"], ":"),
}
for (cell, net), group in best_runs.groupby(["biophysical_model_type", "NN_model_type"]):
    colour, style = styles[(cell, net)]
    receptors = "with NMDA" if cell == "NMDA" else "AMPA only"
    label = f"{receptors}, {'temporal conv' if net == 'TCN' else 'fully connected'}"
    ax.plot(
        group["NN_depth"],
        1 - group["spikes AUC"],
        style,
        marker="o",
        color=colour,
        label=label,
    )
one_layer = (
    1
    - best_runs.query(
        "biophysical_model_type == 'AMPA' and NN_model_type == 'FCN' and NN_depth == 1"
    )["spikes AUC"].item()
)
ax.axhline(one_layer, color=COLORS["att"], lw=0.8, ls="--")
ax.text(
    2.6,
    one_layer * 0.97,
    "AMPA only, one hidden layer",
    color=COLORS["att"],
    va="top",
    fontsize=9,
)
ax.set_yscale("log")
ax.set_xlabel("layers")
ax.set_ylabel("1 − AUC of the spikes")
ax.legend()
ax.set_title("The cell with NMDA receptors needs depth")
plt.show()
table(
    best_runs.pivot_table(
        index="NN_depth",
        columns=["biophysical_model_type", "NN_model_type"],
        values="spikes AUC",
    ),
    digits=4,
)
```

<img class="tfs-output" src="/assets/posts/cog/02/es/output-09.png" alt="La célula con receptores NMDA necesita profundidad. De izquierda a derecha crece el número de capas; de abajo arriba, 1 − AUC de los impulsos, en escala logarítmica. En rojo, la célula con receptores NMDA; en violeta, la que solo tiene AMPA. La línea continua es de las redes convolucionales temporales, y la de puntos, de las totalmente conectadas. La línea discontinua fina marca el error de una sola capa oculta en la célula sin NMDA, y las redes para la célula completa no bajan hasta ella antes de las cinco capas" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;AMPA&#x27;, &#x27;FCN&#x27;)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;AMPA&#x27;, &#x27;TCN&#x27;)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;NMDA&#x27;, &#x27;FCN&#x27;)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;NMDA&#x27;, &#x27;TCN&#x27;)</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9913</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9802</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9934</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9946</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9830</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9884</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9943</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9953</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9873</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9899</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9943</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9960</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9876</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9902</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9945</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9961</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9880</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9913</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9956</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9898</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9960</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9926</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9964</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9924</td></tr></tbody></table></div>

Cuando la célula solo tiene receptores AMPA, una red totalmente conectada de una capa oculta llega ya a una AUC de 0,9913, y las capas de más aportan poco. Al devolverle a la célula los receptores NMDA, esa misma red se equivoca más del doble (0,9802).

Hacen falta cinco capas de convolución temporal para que el error baje al nivel que una sola capa alcanza en la célula AMPA. Incluso la mejor red para la célula completa, con siete capas (0,9926), queda por detrás de una de dos capas en la célula sin NMDA. Lo que exige profundidad es el receptor que multiplica señales en las dendritas.

Aquellas redes se entrenaron durante días. Nosotros podemos permitirnos minutos, y el siguiente experimento es una carrera en igualdad de condiciones, con los mismos datos y los mismos cinco minutos de una T4 para una red de una sola capa y otra de siete.

Las dos parten de pesos aleatorios, ven los mismos diez archivos de entrenamiento, 2,1 horas de la vida de la célula, y aprenden con AdamW y una tasa de aprendizaje que decae siguiendo un coseno. La pérdida es la del artículo, entropía cruzada binaria para los impulsos más 0,02 veces el error cuadrático del voltaje.

```python
def train_tcn(model, sims, minutes, lr=3e-3, batch=64, length=500):
    """Train on random 500 ms windows of the training simulations for a fixed time."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    budget, start, steps, curve = minutes * 60, time.time(), 0, []
    model.train()
    while (elapsed := time.time() - start) < budget:
        for group in opt.param_groups:
            group["lr"] = lr * 0.5 * (1 + np.cos(np.pi * elapsed / budget))
        chosen = [sims[i] for i in np.random.randint(0, len(sims), batch)]
        t0 = np.random.randint(0, T_SIM - length)
        x = dense(chosen, t0, length)
        spikes = torch.from_numpy(
            np.stack([s["spikes"][t0 : t0 + length] for s in chosen])
        ).to(device)
        voltage = torch.from_numpy(target(chosen)[:, t0 : t0 + length]).to(device)
        w = (
            model.window
        )  # the first outputs of a window see zeros where the past should be: skip them
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            s, v = model(x)
        loss = F.binary_cross_entropy_with_logits(
            s.float()[:, w:], spikes[:, w:]
        ) + 0.02 * F.mse_loss(v.float()[:, w:], voltage[:, w:])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        steps += 1
        if steps % 25 == 0:
            curve.append((elapsed / 60, loss.item()))
    return steps, np.array(curve)


MINUTES = 0.2 if SMOKE else 5
curves = {}
for depth in [1, 7]:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = TCN(depth=depth).to(device)
    steps, curves[depth] = train_tcn(model, train, MINUTES)
    results[f"trained here, {depth} layer{'s' if depth > 1 else ''}"] = score(
        *predict(model, test)
    )
    print(
        f"depth {depth}: {steps} steps, "
        f"{sum(p.numel() for p in model.parameters()):,} parameters"
    )
    del model
table(pd.DataFrame(results).T, digits=4)
```

<pre class="tfs-printed" markdown="0"><code>depth 1: 3499 steps, 7,361,922 parameters
depth 7: 2690 steps, 9,232,002 parameters</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spikes AUC</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spikes caught at 0.1% false alarms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">voltage explained</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9373</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0420</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.7310</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9917</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.1830</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9440</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8297</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0340</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8360</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9507</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.1170</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9180</td></tr></tbody></table></div>

```python
fig, ax = plt.subplots(figsize=(8.6, 3.6))
for depth, colour in [(1, COLORS["muted"]), (7, COLORS["enc"])]:
    c = curves[depth]
    if len(c) < 9:  # a smoke run trains for seconds only
        continue
    smooth = np.convolve(c[:, 1], np.ones(8) / 8, mode="valid")
    ax.plot(
        c[7:, 0], smooth, color=colour, label=f"{depth} layer{'s' if depth > 1 else ''}"
    )
ax.set_xlabel("minutes of training")
ax.set_ylabel("training loss")
ax.legend()
ax.set_title("Two networks race on the same minutes")
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/es/output-10.png" alt="Una carrera entre dos redes con los mismos minutos. De izquierda a derecha, los minutos de entrenamiento; de abajo arriba, la pérdida en los datos de entrenamiento. La línea gris, de la red de una capa, apenas baja a partir del segundo minuto; la verde, de la red de siete, sigue bajando casi hasta el final" loading="lazy">

Gana la profundidad. A los cinco minutos la red de siete capas llega a una AUC de 0,951 y detecta el 12% de los impulsos con un 0,1% de falsas alarmas, y su pérdida todavía baja al final. La pérdida de la red de una capa ronda el mismo nivel desde el segundo minuto.

La red profunda tiene 9,2 millones de pesos, y la de una capa, 7,4. Esta última aprende el voltaje mejor que el modelo lineal (84% frente a 73%), pero sigue sin saber cuándo va a disparar la célula. Su AUC de impulsos, 0,83, queda por debajo de la del modelo lineal.

Las redes del artículo se entrenaron durante días, y las de una capa llegan a 0,98 con esta célula. Lo que muestra la carrera es cuánto más fácil le resulta a una red con profundidad encontrar las reglas de la célula. Con los mismos datos y el mismo tiempo de cálculo, la red profunda recorre casi todo el camino mientras la otra todavía está buscando.

## 8. Qué ha aprendido la primera capa
{: id="8-what-the-first-layer-learned"}

La primera capa de la red de los autores tiene 128 filtros, y cada uno es un patrón sobre las 1278 sinapsis y los últimos 45 ms. La salida de un filtro es alta cuando la entrada reciente se parece a su patrón.

Debajo hay tres de los filtros más fuertes, cada uno partido en su mitad excitatoria y su mitad inhibitoria. Las filas son los segmentos dendríticos, en el mismo orden que en la nube de puntos de más arriba, y las columnas, los milisegundos hacia el pasado.

```python
kernel = (
    tcn.convs[0].weight.detach().float().cpu().numpy()
)  # (128 filters, 1278 synapses, 45 ms)
strength = np.abs(kernel).sum((1, 2))
print("the eight strongest filters:", np.argsort(-strength)[:8])
chosen = [89, 4, 66]  # three of them with the clearest structure
fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True, sharey=True)
pattern_map = LinearSegmentedColormap.from_list(
    "weights", [COLORS["att"], COLORS["card"], COLORS["data"]]
)
for col, f in enumerate(chosen):
    limit = np.abs(kernel[f]).max()
    for row, (offset, label) in enumerate([(0, "excitatory"), (N_SEG, "inhibitory")]):
        ax = axes[row, col]
        ax.imshow(
            kernel[f, offset + order, ::-1],
            aspect="auto",
            cmap=pattern_map,
            vmin=-limit,
            vmax=limit,
            extent=(0, 45, N_SEG, 0),
            interpolation="nearest",
        )
        ax.axhline(basal, color=COLORS["ink"], lw=0.5)
        ax.grid(False)
        if col == 0:
            ax.set_ylabel(f"{label}\nbasal ↑  apical ↓")
        if row == 0:
            ax.set_title(f"filter {f}")
        if row == 1:
            ax.set_xlabel("ms into the past")
fig.suptitle("Three spatiotemporal templates of the first layer", y=1.0)
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>the eight strongest filters: [  8 114  85  66   6   4  89 116]</code></pre>

<img class="tfs-output" src="/assets/posts/cog/02/es/output-11.png" alt="Tres plantillas espaciotemporales de la primera capa. En columnas, los filtros 89, 4 y 66; arriba, las sinapsis excitatorias, y abajo, las inhibitorias. De izquierda a derecha van los milisegundos hacia el pasado; de arriba abajo, los segmentos dendríticos, los basales por encima de la línea negra y los apicales por debajo. El ámbar indica pesos positivos y el violeta, negativos" loading="lazy">

Cada plantilla es un patrón que abarca el árbol entero. El filtro 89 da peso positivo a la excitación reciente y negativo a la inhibición reciente, y cuánto tiempo mira hacia atrás depende de dónde esté la sinapsis.

Cerca del soma solo cuentan los últimos milisegundos; en las puntas de la dendrita apical todavía importa lo que llegó hace 30 o 40 ms. Es lo que cabe esperar de un cable largo, que retrasa y emborrona lo que entra por el extremo lejano.

Los filtros 4 y 66 leen sobre todo la inhibición, cada uno con su propia distribución de pesos por el árbol, y apenas tienen en cuenta la excitación. Los autores interpretan así la primera capa entera, y dicen que la integración sináptica en las ramas dendríticas *«podría entenderse como una comparación de patrones con un conjunto de plantillas espaciotemporales»*<sup class="cite">[<a href="#ref-1" id="cite-9" data-ref="1" aria-label="Referencia 1: Beniaguev, D., Segev, I., &amp; London, M. (2021). Single cortical neurons as deep artificial neural networks. Neuron, 109(17), 2727–2739. Preprint: bioRxiv 613141. Data: NMDA test data and NMDA train data, CC BY-SA 4.0.">1</a>]</sup>.

## 9. Aprender sin retropropagación
{: id="9-learning-without-backpropagation"}

Hasta aquí las redes se han entrenado con retropropagación, el algoritmo que hay detrás de todas las redes modernas. Calcula, para cada peso, cuánto cambiaría el error si ese peso cambiara, y para eso propaga el error hacia atrás por la red, capa a capa. En la pasada hacia atrás, cada capa multiplica el error por la traspuesta de los mismos pesos con los que calculó su salida.

Ese último paso choca con la biología. En el cerebro una sinapsis lleva las señales en un solo sentido, y una neurona no tiene manera de conocer la fuerza de las sinapsis que su axón forma en el otro extremo.

Para que la retropropagación funcionara en el cerebro haría falta una vía de retorno aparte, con una conexión de la misma fuerza por cada conexión hacia adelante, y cada pareja tendría que seguir igualada mientras el aprendizaje la cambia. Stephen Grossberg lo llamó en 1987 el **problema del transporte de pesos** (weight transport problem).

Dos años después Francis Crick señaló que la retropropagación, tomada al pie de la letra, necesita que la información viaje hacia atrás por los axones<sup class="cite">[<a href="#ref-9" id="cite-10" data-ref="9" aria-label="Referencia 9: Crick, F. (1989). The recent excitement about neural networks. Nature, 337, 129–132.">9</a>]</sup>, y esa señalización retrógrada es demasiado lenta para la tarea. La corteza no tiene un cableado recíproco, punto a punto, como el que la retropropagación exige<sup class="cite">[<a href="#ref-10" id="cite-11" data-ref="10" aria-label="Referencia 10: Lillicrap, T. P., Santoro, A., Marris, L., Akerman, C. J., &amp; Hinton, G. (2020). Backpropagation and the brain. Nature Reviews Neuroscience, 21, 335–346.">10</a>]</sup>.

En 2016 Timothy Lillicrap y sus colegas probaron el sustituto más burdo. El error vuelve por una matriz $$B$$ *fija y aleatoria*, en lugar de $$W^\top$$, y $$B$$ no aprende nunca. Lo llamaron **alineación por retroalimentación** (feedback alignment), y funcionó. En MNIST se quedó en un 2,1% de error en la prueba, frente al 2,4% de la retropropagación<sup class="cite">[<a href="#ref-11" id="cite-12" data-ref="11" aria-label="Referencia 11: Lillicrap, T. P., Cownden, D., Tweed, D. B., &amp; Akerman, C. J. (2016). Random synaptic feedback weights support error backpropagation for deep learning. Nature Communications, 7, 13276.">11</a>]</sup>.

Ese mismo año Arild Nøkland fue más lejos con la **alineación directa por retroalimentación** (direct feedback alignment), que envía el error de la salida directamente a cada capa oculta, a través de una matriz aleatoria propia de cada una y sin ninguna cadena de capa en capa<sup class="cite">[<a href="#ref-12" id="cite-13" data-ref="12" aria-label="Referencia 12: Nøkland, A. (2016). Direct feedback alignment provides learning in deep neural networks. NeurIPS 2016.">12</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/02/es/transport-light.png" width="760" alt="Tres maneras de devolver el error por una red con dos capas ocultas. La retropropagación lo propaga por las traspuestas de los pesos hacia adelante, y para eso el camino de retorno tiene que conocer esos pesos. La alineación por retroalimentación lo propaga por matrices B fijas y aleatorias. La alineación directa envía el error de la salida directamente a cada capa oculta, por una matriz propia, fija y aleatoria, D1 o D2" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/02/es/transport-dark.png" width="760" alt="Tres maneras de devolver el error por una red con dos capas ocultas. La retropropagación lo propaga por las traspuestas de los pesos hacia adelante, y para eso el camino de retorno tiene que conocer esos pesos. La alineación por retroalimentación lo propaga por matrices B fijas y aleatorias. La alineación directa envía el error de la salida directamente a cada capa oculta, por una matriz propia, fija y aleatoria, D1 o D2" loading="lazy">

¿Por qué habría de enseñar algo una retroalimentación aleatoria? La respuesta de Lillicrap es geométrica. Sirve cualquier retroalimentación, con tal de que la señal que entrega forme un ángulo de menos de 90° con la que entregaría la retropropagación, porque entonces el ajuste sigue yendo, en promedio, cuesta abajo.

Al principio, con una $$B$$ aleatoria, el ángulo es de unos 90°. Pero los pesos hacia adelante aprenden de esa señal y acaban alineados con $$B$$, hasta que la retroalimentación se parece al gradiente verdadero lo bastante para servir.

Escribimos a mano las cuatro reglas de aprendizaje, sin autograd, para una red con dos capas ocultas de 256 unidades tanh entrenada en Fashion-MNIST, 70 000 fotos pequeñas de ropa en diez clases. La cuarta regla es un control. Solo entrena la capa de salida y deja las dos ocultas con sus pesos aleatorios del principio, y así se ve cuánto aporta el aprendizaje de las capas ocultas.

```python
FASHION = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com"


def idx_file(name, offset):
    """One of the four gzipped files of Fashion-MNIST: a short header, then bytes."""
    raw = gzip.decompress(fetch(f"{FASHION}/{name}.gz", DATA / f"{name}.gz").read_bytes())
    return torch.from_numpy(np.frombuffer(raw, np.uint8, offset=offset).copy()).to(device)


x_train = idx_file("train-images-idx3-ubyte", 16).view(-1, 784).float() / 255
y_train = idx_file("train-labels-idx1-ubyte", 8).long()
x_test = idx_file("t10k-images-idx3-ubyte", 16).view(-1, 784).float() / 255
y_test = idx_file("t10k-labels-idx1-ubyte", 8).long()
if SMOKE:
    x_train, y_train = x_train[:6000], y_train[:6000]
SIZES = [784, 256, 256, 10]


def angle(a, b):
    """The angle between two arrays, read as long vectors, in degrees."""
    cos = F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


@torch.no_grad()
def learn(rule, epochs=20, lr=0.05, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = [
        (torch.randn(SIZES[i + 1], SIZES[i], generator=g) / SIZES[i] ** 0.5).to(device)
        for i in range(3)
    ]
    b = [torch.zeros(SIZES[i + 1], device=device) for i in range(3)]
    B = [
        (torch.randn(SIZES[i + 1], SIZES[i], generator=g) / SIZES[i] ** 0.5).to(device)
        for i in range(3)
    ]
    D = [
        (torch.randn(10, SIZES[i + 1], generator=g) / 10**0.5).to(device) for i in range(2)
    ]
    history = []
    for epoch in range(epochs):
        signal = []
        for k, batch in enumerate(torch.randperm(len(x_train), device=device).split(128)):
            h0 = x_train[batch]
            h1 = torch.tanh(h0 @ W[0].T + b[0])
            h2 = torch.tanh(h1 @ W[1].T + b[1])
            error = (
                torch.softmax(h2 @ W[2].T + b[2], 1) - F.one_hot(y_train[batch], 10).float()
            ) / len(batch)
            true_signal = (error @ W[2]) * (
                1 - h2**2
            )  # what backprop sends to the last hidden layer
            if rule == "backprop":
                d2 = true_signal
                d1 = (d2 @ W[1]) * (1 - h1**2)
            elif rule == "feedback alignment":
                d2 = (error @ B[2]) * (1 - h2**2)
                d1 = (d2 @ B[1]) * (1 - h1**2)
            elif rule == "direct feedback alignment":
                d2 = (error @ D[1]) * (1 - h2**2)
                d1 = (error @ D[0]) * (1 - h1**2)
            else:  # output layer only
                d2 = d1 = None
            if rule in ("feedback alignment", "direct feedback alignment") and k % 50 == 0:
                signal.append(angle(d2, true_signal))
            W[2] -= lr * error.T @ h2
            b[2] -= lr * error.sum(0)
            if d2 is not None:
                W[1] -= lr * d2.T @ h1
                b[1] -= lr * d2.sum(0)
                W[0] -= lr * d1.T @ h0
                b[0] -= lr * d1.sum(0)
        logits = (
            torch.tanh(torch.tanh(x_test @ W[0].T + b[0]) @ W[1].T + b[1]) @ W[2].T + b[2]
        )
        feedback = {"feedback alignment": B[2], "direct feedback alignment": D[1]}.get(rule)
        history.append(
            {
                "epoch": epoch + 1,
                "accuracy": (logits.argmax(1) == y_test).float().mean().item(),
                "forward vs feedback, °": angle(W[2], feedback)
                if feedback is not None
                else np.nan,
                "signal vs backprop, °": np.mean(signal) if signal else np.nan,
            }
        )
    return pd.DataFrame(history)


RULES = ["backprop", "feedback alignment", "direct feedback alignment", "output layer only"]
histories = {rule: learn(rule, epochs=2 if SMOKE else 20) for rule in RULES}
final = pd.DataFrame({rule: h.iloc[-1] for rule, h in histories.items()}).T.drop(
    columns="epoch"
)
final["accuracy"] *= 100
table(final.rename(columns={"accuracy": "test accuracy, %"}), digits=1)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">test accuracy, %</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">forward vs feedback, °</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">signal vs backprop, °</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">86.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">85.7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">87.7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">46.9</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">81.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td></tr></tbody></table></div>

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
palette = dict(zip(RULES, [COLORS["enc"], COLORS["att"], COLORS["data"], COLORS["muted"]]))
for rule, h in histories.items():
    axes[0].plot(h["epoch"], h["accuracy"] * 100, color=palette[rule], label=rule)
    if rule in ("feedback alignment", "direct feedback alignment"):
        axes[1].plot(
            h["epoch"],
            h["forward vs feedback, °"],
            color=palette[rule],
            label=f"{rule}, weights",
        )
        axes[1].plot(
            h["epoch"],
            h["signal vs backprop, °"],
            color=palette[rule],
            ls="--",
            label=f"{rule}, teaching signal",
        )
for ax in axes:
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
axes[0].set_xlabel("epoch")
axes[0].set_ylabel("test accuracy, %")
axes[0].legend()
axes[0].set_title("Four learning rules on Fashion-MNIST")
axes[1].axhline(90, color=COLORS["line"], lw=1)
axes[1].set_xlabel("epoch")
axes[1].set_ylabel("degrees")
axes[1].legend(fontsize=8)
axes[1].set_title("Random feedback and the forward weights align")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/es/output-12.png" alt="Cuatro reglas de aprendizaje en Fashion-MNIST. A la izquierda, la exactitud en la prueba, época a época: en verde la retropropagación, en violeta la alineación por retroalimentación, en ámbar la alineación directa y en gris el control, que solo entrena la capa de salida. A la derecha, en grados, la línea continua da el ángulo entre los pesos hacia adelante y la matriz de retroalimentación, y la discontinua, el que hay entre la señal de enseñanza y la que habría enviado la retropropagación. Los cuatro ángulos se van cerrando" loading="lazy">

Las tres reglas que entrenan las capas ocultas terminan muy juntas al cabo de 20 épocas, la retropropagación con un 86,6%, la alineación por retroalimentación con un 85,7% y la directa con un 87,7%. Si solo se entrena la capa de salida y las ocultas conservan sus pesos aleatorios, la red se queda en el 81,2%, así que las capas ocultas sí aprenden algo de la retroalimentación aleatoria.

Los ángulos muestran cómo. Dos matrices aleatorias de este tamaño forman al principio un ángulo de unos 90°. Tras una época, los pesos hacia adelante de la capa de salida se han acercado a la matriz de retroalimentación hasta los 71°, y con la alineación directa, hasta los 63°. Tras veinte épocas quedan a 56° y 48°.

La señal de enseñanza que llega a la última capa oculta gira con ellos y termina a 52° y 47° de la que habría enviado la retropropagación, muy por debajo de los 90° que el aprendizaje tolera. La red va girando sus propios pesos hacia adelante hasta que una retroalimentación fija y aleatoria se convierte en una aproximación útil del gradiente.

El truco tiene límites. El grupo de Lillicrap, al repasar la idea cuatro años después, advirtió de que *«los pesos de retroalimentación aleatorios pueden no bastar para aprender en redes más profundas»*.

Los mismos autores propusieron que las conexiones de retroalimentación podrían cambiar la actividad de las neuronas, y que las diferencias en esa actividad, calculadas localmente, podrían llevar señales de error como las de la retropropagación<sup class="cite">[<a href="#ref-10" id="cite-14" data-ref="10" aria-label="Referencia 10: Lillicrap, T. P., Santoro, A., Marris, L., Akerman, C. J., &amp; Hinton, G. (2020). Backpropagation and the brain. Nature Reviews Neuroscience, 21, 335–346.">10</a>]</sup>. Cómo reparte la corteza el mérito entre sus sinapsis sigue siendo una pregunta abierta.

## 10. Lo que encuentra la regla de Hebb en las fotografías
{: id="10-hebbs-rule-finds-the-structure-of-the-input"}

La alineación por retroalimentación todavía necesita una señal de error que llegue por alguna vía de retorno. La regla de aprendizaje más antigua de la neurociencia no necesita ninguna.

La escribió Donald Hebb en 1949: *«Cuando un axón de la célula A está lo bastante cerca de una célula B para excitarla y participa de manera repetida o persistente en hacerla disparar, en una de las dos células, o en ambas, se produce algún proceso de crecimiento o cambio metabólico que aumenta la eficacia de A como una de las células que hacen disparar a B»* (Hebb, 1949, p. 62).

El lema «cells that fire together wire together», las células que disparan juntas se conectan entre sí, llegó 43 años después, de la mano de Löwel y Singer y luego de Carla Shatz<sup class="cite">[<a href="#ref-13" id="cite-15" data-ref="13" aria-label="Referencia 13: Löwel, S., &amp; Singer, W. (1992). Selection of intrinsic horizontal connections in the visual cortex by correlated neuronal activity. Science, 255, 209–212.">13</a>, <a href="#ref-14" id="cite-16" data-ref="14" aria-label="Referencia 14: Shatz, C. J. (1992). The developing brain. Scientific American, 267(3), 60–67.">14</a>]</sup>. Desde entonces los experimentos han encontrado la regla en las sinapsis, con un matiz que tiene que ver con el tiempo.

En neuronas de hipocampo en cultivo, las entradas que disparaban en los 20 ms anteriores al impulso de la célula, más o menos, se reforzaban, y las que disparaban en los 20 ms siguientes se debilitaban<sup class="cite">[<a href="#ref-15" id="cite-17" data-ref="15" aria-label="Referencia 15: Bi, G., &amp; Poo, M. (1998). Synaptic modifications in cultured hippocampal neurons: dependence on spike timing, synaptic strength, and postsynaptic cell type. Journal of Neuroscience, 18(24), 10464–10472.">15</a>]</sup>.

En su versión más simple, $$\Delta w = \eta\, x\, y$$ para una entrada $$x$$ y una salida $$y$$, la regla hace crecer los pesos sin límite. Erkki Oja le añadió un término de olvido que los mantiene acotados y demostró que una sola neurona lineal entrenada así encuentra la primera componente principal de su entrada<sup class="cite">[<a href="#ref-16" id="cite-18" data-ref="16" aria-label="Referencia 16: Oja, E. (1982). Simplified neuron model as a principal component analyzer. Journal of Mathematical Biology, 15, 267–273.">16</a>]</sup>, la dirección en la que más varía.

$$\Delta w = \eta\, y\,(x - y\,w), \qquad y = w^\top x.$$

Todo lo que aparece en la fórmula es local. A la sinapsis le bastan su propia entrada, la salida de la célula y su propio peso. A nuestra neurona le daremos parches de 12×12 píxeles de las 24 fotografías de prueba de Kodak. Según la página que las aloja, de donde las descarga el notebook, Kodak las cedió para que cualquiera las use sin restricciones.

```python
kodak = []
for n in range(1, 4 if SMOKE else 25):
    path = fetch(
        f"https://r0k.us/graphics/kodak/kodak/kodim{n:02d}.png", DATA / f"kodim{n:02d}.png"
    )
    kodak.append(np.asarray(Image.open(path).convert("L"), np.float32) / 255)
rng = np.random.default_rng(SEED)
P = 12


def patches(images, n=60000):
    rows = []
    for _ in range(n):
        image = images[rng.integers(len(images))]
        y, x = rng.integers(0, image.shape[0] - P), rng.integers(0, image.shape[1] - P)
        rows.append(image[y : y + P, x : x + P].ravel())
    return torch.from_numpy(np.stack(rows)).to(device)


raw = patches(kodak)
raw = raw - raw.mean(1, keepdim=True)  # each patch loses its mean brightness
raw = raw / raw.std()
components = torch.linalg.svd(raw, full_matrices=False)
share = (components.S**2 / (components.S**2).sum()).cpu().numpy()
print("variance share of the first eight components:", share[:8].round(3))

torch.manual_seed(SEED)
w = torch.randn(P * P, device=device)
w /= w.norm()
plane = components.Vh[:2]  # the first two principal components
track = []
for k in range(20000 if SMOKE else 120000):
    x = raw[k % len(raw)]
    y = x @ w
    w += 0.0002 / (1 + k / 20000) * y * (x - y * w)
    if k % 1000 == 0:
        unit = w / w.norm()
        track.append(
            (k, abs(float(plane[0] @ unit)), float((plane @ unit).norm()), float(w.norm()))
        )
track = np.array(track)
print(f"after {k + 1:,} patches the weights have length {track[-1, 3]:.3f}")
print(
    f"cosine with the first component {track[-1, 1]:.2f}, "
    f"with the plane of the first two {track[-1, 2]:.2f}"
)

fig, axes = plt.subplots(
    1, 4, figsize=(12, 3), gridspec_kw={"width_ratios": [2.4, 1, 1, 1]}
)
axes[0].plot(
    track[:, 0] / 1000,
    track[:, 2],
    color=COLORS["enc"],
    label="in the plane of components 1 and 2",
)
axes[0].plot(
    track[:, 0] / 1000, track[:, 1], color=COLORS["muted"], label="along component 1 alone"
)
axes[0].set_xlabel("thousands of patches")
axes[0].set_ylabel("cosine")
axes[0].set_ylim(0, 1.05)
axes[0].legend(loc="lower right", fontsize=8)
for ax, image, name in zip(
    axes[1:], [w, plane[0], plane[1]], ["Oja's neuron", "component 1", "component 2"]
):
    limit = image.abs().max().item()
    ax.imshow(
        image.reshape(P, P).cpu().numpy(),
        cmap="gray",
        vmin=-limit,
        vmax=limit,
        interpolation="nearest",
    )
    ax.set_axis_off()
    ax.set_title(name)
fig.suptitle("One Hebbian neuron finds the first principal component", y=1.04)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>variance share of the first eight components: [0.177 0.157 0.064 0.057 0.042 0.033 0.031 0.023]
after 120,000 patches the weights have length 1.003
cosine with the first component 0.99, with the plane of the first two 1.00</code></pre>

<img class="tfs-output" src="/assets/posts/cog/02/es/output-13.png" alt="Una sola neurona hebbiana encuentra la primera componente principal. A la izquierda, a medida que pasan miles de parches, los pesos se acercan al plano de las componentes 1 y 2 (en verde, el coseno con ese plano) y a la primera sola (en gris). A la derecha, los pesos de la neurona de Oja y las dos primeras componentes, dibujados como imágenes. La neurona parece el negativo de la componente 1" loading="lazy">

Al cabo de mil o dos mil parches los pesos de la neurona caen en el plano de las dos primeras componentes, y hacia los diez mil apuntan ya a lo largo de la primera, con algunas oscilaciones por el camino.

Después de 120 000 parches los pesos tienen longitud 1,003, sin que en la regla haya normalización alguna, y su coseno con la primera componente principal es de 0,99. La imagen de la neurona es la componente con el signo cambiado, y para una neurona lineal esa es la misma dirección.

La primera componente es un degradado suave de brillo, de lo alto del parche a la base. La segunda, el mismo degradado girado 90°, es casi igual de fuerte, un 15,7% de la varianza frente a un 17,7%. Las dos se disputan la neurona, y gana la primera porque recoge un poco más de varianza.

La neurona de Oja solo encuentra la primera componente. La regla que Terence Sanger publicó en 1989 entrena de una vez una fila de estas neuronas, y cada una resta lo que ya explican las anteriores. Así la fila encuentra las componentes por orden<sup class="cite">[<a href="#ref-17" id="cite-19" data-ref="17" aria-label="Referencia 17: Sanger, T. D. (1989). Optimal unsupervised learning in a single-layer linear feedforward neural network. Neural Networks, 2(6), 459–473.">17</a>]</sup>. La regla sigue siendo local, porque a cada neurona le bastan su entrada, su propia salida y las salidas de las que van delante.

```python
K = 16
torch.manual_seed(SEED)
W_hebb = torch.randn(K, P * P, device=device) * 0.05
for k in range(6000):
    X = raw[torch.randint(0, len(raw), (128,), device=device)]
    Y = X @ W_hebb.T
    W_hebb += 0.02 / (1 + k / 1500) * (Y.T @ X - torch.tril(Y.T @ Y) @ W_hebb) / 128
match = (W_hebb * components.Vh[:K]).sum(1).abs() / W_hebb.norm(dim=1)
print("cosine of each neuron with its principal component:", match.cpu().numpy().round(2))
print("variance share of each component, %:", (share[:K] * 100).round(1))


def tiles(filters, columns, title, size=0.9):
    filters = filters.reshape(len(filters), P, P)
    rows = int(np.ceil(len(filters) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * size, rows * size + 0.6))
    for ax, f in zip(np.ravel(axes), filters):
        limit = np.abs(f).max()
        ax.imshow(f, cmap="gray", vmin=-limit, vmax=limit, interpolation="nearest")
    for ax in np.ravel(axes):
        ax.set_axis_off()
    fig.suptitle(title, y=1.0)
    plt.show()


tiles(
    np.concatenate([W_hebb.cpu().numpy(), components.Vh[:K].cpu().numpy()]),
    K,
    "Sixteen Hebbian neurons above, the principal components below",
)
```

<pre class="tfs-printed" markdown="0"><code>cosine of each neuron with its principal component: [0.99 1.   0.99 0.99 1.   1.   0.99 0.99 1.   0.99 0.99 0.98 0.97 0.69
 0.68 1.  ]
variance share of each component, %: [17.7 15.7  6.4  5.7  4.2  3.3  3.1  2.3  2.2  2.1  2.   1.5  1.5  1.4
  1.3  1.3]</code></pre>

<img class="tfs-output" src="/assets/posts/cog/02/es/output-14.png" alt="Dieciséis neuronas hebbianas arriba y las componentes principales debajo. Casi todas las parejas coinciden, alguna con el signo cambiado; solo la decimocuarta y la decimoquinta se apartan" loading="lazy">

Dieciséis neuronas con dieciséis reglas locales reproducen las dieciséis primeras componentes principales, catorce de ellas con un coseno de 0,97 o más. Las componentes decimocuarta y decimoquinta llevan casi la misma varianza, un 1,4% y un 1,3%, y las dos neuronas correspondientes se las reparten, con cosenos de 0,69 y 0,68.

Las componentes son las de siempre en las imágenes naturales, primero degradados y luego franjas cada vez más finas, todas extendidas por el parche entero. La red de Sanger comprime su entrada tan bien como puede hacerlo un código lineal, en el sentido de los mínimos cuadrados, y a eso se refiere el *optimal* del título de su artículo.

Las neuronas de la corteza visual primaria no se parecen en nada a estas. David Hubel y Torsten Wiesel descubrieron, en gatos, que una célula típica de esa zona responde a un borde o una barra en un solo lugar y con una sola orientación<sup class="cite">[<a href="#ref-18" id="cite-20" data-ref="18" aria-label="Referencia 18: Hubel, D. H., &amp; Wiesel, T. N. (1959). Receptive fields of single neurones in the cat&#x27;s striate cortex. Journal of Physiology, 148, 574–591.">18</a>, <a href="#ref-19" id="cite-21" data-ref="19" aria-label="Referencia 19: Hubel, D. H., &amp; Wiesel, T. N. (1962). Receptive fields, binocular interaction and functional architecture in the cat&#x27;s visual cortex. Journal of Physiology, 160, 106–154.">19</a>]</sup>.

En 1996 Bruno Olshausen y David Field se preguntaron qué objetivo de aprendizaje daría células así, y encontraron una respuesta que cabe en una frase: describir bien cada parche con el menor número posible de neuronas activas. Su algoritmo de aprendizaje *«desarrolla una familia completa de campos receptivos localizados, orientados y de paso de banda, parecidos a los que se encuentran en la corteza visual primaria»*<sup class="cite">[<a href="#ref-20" id="cite-22" data-ref="20" aria-label="Referencia 20: Olshausen, B. A., &amp; Field, D. J. (1996). Emergence of simple-cell receptive field properties by learning a sparse code for natural images. Nature, 381, 607–609.">20</a>]</sup>.

El objetivo es un código disperso. Cada parche $$x$$ se escribe como una suma de elementos de un diccionario, $$x \approx \Phi a$$, y cada coeficiente de $$a$$ distinto de cero tiene su precio:

$$\min_{a}\; \tfrac12 \lVert x - \Phi a\rVert^2 + \lambda \lVert a\rVert_1 .$$

Para cada lote de parches buscamos los coeficientes dispersos con ISTA, que da un paso de gradiente y luego encoge todos los coeficientes hacia cero, y después movemos un poco el diccionario para que reconstruya mejor.

Ese ajuste, que multiplica el residuo por la actividad, es también un producto de tipo hebbiano. Como en el artículo, antes blanqueamos las fotografías, es decir, les aplanamos el espectro para que dejen de dominar las variaciones lentas, de gran escala.

```python
whitened = []
for image in kodak:
    fy, fx = np.meshgrid(
        np.fft.fftfreq(image.shape[0]), np.fft.fftfreq(image.shape[1]), indexing="ij"
    )
    f = np.sqrt(fx**2 + fy**2)
    flat = np.real(
        np.fft.ifft2(np.fft.fft2(image - image.mean()) * f * np.exp(-((f / 0.4) ** 4)))
    )
    whitened.append((flat / flat.std()).astype(np.float32))
white = patches(whitened)
ATOMS, LAMBDA = 144, 0.5
torch.manual_seed(SEED)
Phi = torch.randn(P * P, ATOMS, device=device)
Phi /= Phi.norm(dim=0, keepdim=True)
for k in range(200 if SMOKE else 2000):
    x = white[torch.randint(0, len(white), (256,), device=device)]
    a = torch.zeros(256, ATOMS, device=device)
    step = 1 / torch.linalg.matrix_norm(Phi, 2) ** 2
    for _ in range(60):  # ISTA: a gradient step, then shrink towards zero
        a = a - step * (a @ Phi.T - x) @ Phi
        a = torch.sign(a) * torch.clamp(a.abs() - LAMBDA * step, min=0)
    Phi += 0.2 / (1 + k / 1000) * (x - a @ Phi.T).T @ a / 256
    Phi /= Phi.norm(dim=0, keepdim=True)
active = (a.abs() > 1e-6).float().mean().item()
residual = ((x - a @ Phi.T).pow(2).sum() / x.pow(2).sum()).item()
print(
    f"{active:.0%} of the {ATOMS} coefficients active per patch, "
    f"{residual:.1%} of the patch left unexplained"
)
tiles(
    Phi.T.cpu().numpy(),
    18,
    "A sparse code for photographs, 144 learned elements",
    size=0.62,
)
```

<pre class="tfs-printed" markdown="0"><code>17% of the 144 coefficients active per patch, 7.8% of the patch left unexplained</code></pre>

<img class="tfs-output" src="/assets/posts/cog/02/es/output-15.png" alt="Un código disperso para fotografías, con 144 elementos aprendidos. En casi todas las casillas hay un borde corto o una barra, cada uno en su sitio y con su inclinación; en unas pocas, solo una mancha suave" loading="lazy">

Con λ = 0,5, en un parche típico está activo alrededor del 17% de los 144 coeficientes, y la reconstrucción deja sin explicar un 8% del parche. Lo interesante es el diccionario que resulta.

Casi todos los elementos son un borde corto o una barra, cada uno en su zona del parche y con su orientación, claro por un lado y oscuro por el otro. Son los campos receptivos localizados, orientados y de paso de banda de los que hablaba el artículo.

El algoritmo no sabe nada de bordes. Salen de las fotografías y de la exigencia de que unas pocas unidades basten para describir cada una. Algunos elementos se quedan en manchas suaves y recogen las variaciones lentas que dejó el blanqueo.

## 11. Veinte vatios
{: id="11-twenty-watts"}

Los códigos dispersos importan porque los impulsos cuestan energía, algo que el cerebro no puede pasar por alto. El cerebro humano es el 2% del peso del cuerpo y quema cerca del 20% de su energía, unos 20 W<sup class="cite">[<a href="#ref-21" id="cite-23" data-ref="21" aria-label="Referencia 21: Balasubramanian, V. (2021). Brain power. PNAS, 118(32), e2107022118.">21</a>]</sup>.

En la corteza, la mitad de la energía que se gasta en señales se va en los receptores de glutamato postsinápticos, un 21% en los potenciales de acción y un 20% en mantener el potencial de reposo<sup class="cite">[<a href="#ref-22" id="cite-24" data-ref="22" aria-label="Referencia 22: Howarth, C., Gleeson, P., &amp; Attwell, D. (2012). Updated energy budgets for neural computation in the neocortex and cerebellum. Journal of Cerebral Blood Flow &amp; Metabolism, 32(7), 1222–1232.">22</a>]</sup>.

Peter Lennie calculó que el costo de un impulso limita, *«posiblemente a menos del 1%, el número de neuronas que pueden estar muy activas a la vez»*<sup class="cite">[<a href="#ref-23" id="cite-25" data-ref="23" aria-label="Referencia 23: Lennie, P. (2003). The cost of cortical computation. Current Biology, 13(6), 493–497.">23</a>]</sup>. Un código denso, con la mayoría de las neuronas ocupadas la mayor parte del tiempo, se sale del presupuesto.

Nuestro sustituto de una neurona da idea de la escala. Calculemos lo que cuesta mantenerlo en marcha.

```python
macs_per_ms = sum(
    conv.in_channels * conv.out_channels * conv.kernel_size[0] for conv in tcn.convs
)
speed = len(test) * T_SIM / 1000 / seconds
cortex = 0.19 * 86.1e9  # neurons in the human cerebral cortex (Azevedo et al., 2009)
print(f"one neuron, one millisecond: {macs_per_ms / 1e6:.1f} million multiply-adds")
print(f"this GPU runs the network {speed:,.0f} times faster than the cell lives")
print(
    f"a cortex of {cortex / 1e9:.1f} billion such neurons: "
    f"{cortex * macs_per_ms * 1000 * 2:.1e} operations per second"
)
```

<pre class="tfs-printed" markdown="0"><code>one neuron, one millisecond: 9.2 million multiply-adds
this GPU runs the network 128 times faster than the cell lives
a cortex of 16.4 billion such neurons: 3.0e+20 operations per second</code></pre>

Un milisegundo de una neurona le cuesta a la red 9,2 millones de operaciones de multiplicar y sumar, y una T4 la ejecuta 128 veces más rápido de lo que vive la célula.

Pasemos ahora a los 16 mil millones de neuronas de la corteza humana, suponiendo que cada una sea tan compleja como esta célula de la capa 5 y no más. La cuenta sube a unas 3 × 10²⁰ operaciones por segundo.

Una T4 llega, en el mejor de los casos, a 65 billones de operaciones de media precisión por segundo. Para la corteza entera harían falta unos cinco millones de tarjetas, con un consumo de más de 300 megavatios. La corteza real funciona con unos 3 de los 20 vatios del cerebro<sup class="cite">[<a href="#ref-21" id="cite-26" data-ref="21" aria-label="Referencia 21: Balasubramanian, V. (2021). Brain power. PNAS, 118(32), e2107022118.">21</a>]</sup>.

La comparación es burda en los dos sentidos. La red está lejos de ser el modelo más barato de una neurona, y muchas células de la corteza son más sencillas que una piramidal de la capa 5; por otro lado, una corteza real, además de funcionar, aprende.

Aun así, la distancia es de unos ocho órdenes de magnitud. Una parte se debe a que la GPU y la corteza gastan la energía de manera distinta. La GPU paga todas las multiplicaciones de todas las unidades en todos los milisegundos.

La corteza paga por impulso y por sinapsis activa, y mantiene en silencio a casi todas sus neuronas. Según el cálculo de Lennie, menos del 1% están muy activas a la vez, mientras que nuestro código disperso para fotografías usa todavía el 17% de sus unidades en cada parche.

## Lo que esta lección añade al mapa de la mente
{: id="what-this-lesson-adds-to-the-map-of-the-mind"}

La tesis que se ha puesto a prueba es que las unidades de las redes artificiales y su regla de aprendizaje son modelos de las neuronas del cerebro y de su manera de aprender.

Los datos en contra llenan casi toda la lección. La neurona puntual no tiene dendritas, y la célula de la corteza hace en ellas buena parte de sus cálculos. En ramas aisladas se desencadenan impulsos NMDA, el penacho y el soma detectan que sus entradas han coincidido, y una corriente de adaptación le da a la célula memoria de sus últimos cientos de milisegundos.

Para copiar una sola célula simulada hizo falta una red de siete capas, y son los receptores NMDA los que exigen esa profundidad. La retropropagación, con la que se entrenaron todas las redes que imitan a la célula, exige una vía de retorno simétrica que la corteza no tiene.

Los datos a favor son reales y más modestos. Una red artificial lo bastante profunda es un modelo excelente de una neurona, y por eso funciona el trasplante.

Las reglas de aprendizaje que el cerebro sí podría ejecutar aprenden cosas de verdad. La retroalimentación aleatoria quedó a un punto o dos de la retropropagación en Fashion-MNIST, y las reglas de Hebb encontraron la estructura de las fotografías. En redes profundas todavía se quedan atrás, como advierten sus propios autores.

A la IA de hoy, por tanto, esta pieza *le falta*. Sus redes están hechas de unidades mucho más simples que una neurona y se entrenan con una regla que el cerebro no podría ejecutar tal como está escrita. El parecido al que alude el nombre de «red neuronal» se da en el nivel de la red; por dentro, una unidad artificial y una célula tienen poco en común.

<div class="callout" markdown="1">
<p class="callout-label">Para filósofos</p>

La red de siete capas predice la célula casi a la perfección y, por sí sola, explica poco. Un modelo puede reproducir un sistema sin decir por qué se comporta como se comporta. En esta historia, lo que hemos entendido salió de una comparación. Los autores quitaron una pieza de la célula, los receptores NMDA, y vieron que hacía falta mucha menos profundidad.
</div>

La próxima lección pasa de una célula a lo que la corteza hace con lo que recibe. Para percibir, el cerebro combina lo que le cuentan los sentidos con lo que ya espera, y en las ilusiones visuales se ve cómo actúan esas expectativas.

## Fuentes
{: id="references"}

1. {:#ref-1} Beniaguev, D., Segev, I., & London, M. (2021). [Single cortical neurons as deep artificial neural networks](https://doi.org/10.1016/j.neuron.2021.07.002). *Neuron*, 109(17), 2727–2739. Preprint en [bioRxiv 613141](https://doi.org/10.1101/613141). Datos: [NMDA test data](https://www.kaggle.com/datasets/selfishgene/single-neurons-as-deep-nets-nmda-test-data) y [NMDA train data](https://www.kaggle.com/datasets/selfishgene/single-neurons-as-deep-nets-nmda-train-data), CC BY-SA 4.0. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} McCulloch, W. S., & Pitts, W. (1943). [A logical calculus of the ideas immanent in nervous activity](https://doi.org/10.1007/BF02478259). *Bulletin of Mathematical Biophysics*, 5(4), 115–133. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Jahr, C. E., & Stevens, C. F. (1990). [Voltage dependence of NMDA-activated macroscopic conductances predicted by single-channel kinetics](https://doi.org/10.1523/JNEUROSCI.10-09-03178.1990). *Journal of Neuroscience*, 10(9), 3178–3182. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Schiller, J., Major, G., Koester, H. J., & Schiller, Y. (2000). [NMDA spikes in basal dendrites of cortical pyramidal neurons](https://doi.org/10.1038/35005094). *Nature*, 404, 285–289. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Brunel, N., & van Rossum, M. C. W. (2007). [Lapicque's 1907 paper: from frogs to integrate-and-fire](https://doi.org/10.1007/s00422-007-0190-0). *Biological Cybernetics*, 97, 337–339. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Teeter, C., Iyer, R., Menon, V., et al. (2018). [Generalized leaky integrate-and-fire models classify multiple neuron types](https://doi.org/10.1038/s41467-017-02717-4). *Nature Communications*, 9, 709. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Hay, E., Hill, S., Schürmann, F., Markram, H., & Segev, I. (2011). [Models of neocortical layer 5b pyramidal cells capturing a wide range of dendritic and perisomatic active properties](https://doi.org/10.1371/journal.pcbi.1002107). *PLoS Computational Biology*, 7(7), e1002107. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Larkum, M. E., Zhu, J. J., & Sakmann, B. (1999). [A new cellular mechanism for coupling inputs arriving at different cortical layers](https://doi.org/10.1038/18686). *Nature*, 398, 338–341. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Crick, F. (1989). [The recent excitement about neural networks](https://doi.org/10.1038/337129a0). *Nature*, 337, 129–132. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Lillicrap, T. P., Santoro, A., Marris, L., Akerman, C. J., & Hinton, G. (2020). [Backpropagation and the brain](https://doi.org/10.1038/s41583-020-0277-3). *Nature Reviews Neuroscience*, 21, 335–346. <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Lillicrap, T. P., Cownden, D., Tweed, D. B., & Akerman, C. J. (2016). [Random synaptic feedback weights support error backpropagation for deep learning](https://doi.org/10.1038/ncomms13276). *Nature Communications*, 7, 13276. <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Nøkland, A. (2016). [Direct feedback alignment provides learning in deep neural networks](https://arxiv.org/abs/1609.01596). *NeurIPS 2016*. <a class="ref-back" href="#cite-13" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Löwel, S., & Singer, W. (1992). [Selection of intrinsic horizontal connections in the visual cortex by correlated neuronal activity](https://doi.org/10.1126/science.1372754). *Science*, 255, 209–212. <a class="ref-back" href="#cite-15" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Shatz, C. J. (1992). [The developing brain](https://doi.org/10.1038/scientificamerican0992-60). *Scientific American*, 267(3), 60–67. <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Bi, G., & Poo, M. (1998). [Synaptic modifications in cultured hippocampal neurons: dependence on spike timing, synaptic strength, and postsynaptic cell type](https://doi.org/10.1523/JNEUROSCI.18-24-10464.1998). *Journal of Neuroscience*, 18(24), 10464–10472. <a class="ref-back" href="#cite-17" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Oja, E. (1982). [Simplified neuron model as a principal component analyzer](https://doi.org/10.1007/BF00275687). *Journal of Mathematical Biology*, 15, 267–273. <a class="ref-back" href="#cite-18" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Sanger, T. D. (1989). [Optimal unsupervised learning in a single-layer linear feedforward neural network](https://doi.org/10.1016/0893-6080%2889%2990044-0). *Neural Networks*, 2(6), 459–473. <a class="ref-back" href="#cite-19" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Hubel, D. H., & Wiesel, T. N. (1959). [Receptive fields of single neurones in the cat's striate cortex](https://doi.org/10.1113/jphysiol.1959.sp006308). *Journal of Physiology*, 148, 574–591. <a class="ref-back" href="#cite-20" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} Hubel, D. H., & Wiesel, T. N. (1962). [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex](https://doi.org/10.1113/jphysiol.1962.sp006837). *Journal of Physiology*, 160, 106–154. <a class="ref-back" href="#cite-21" aria-label="Volver al texto">&#8617;</a>
20. {:#ref-20} Olshausen, B. A., & Field, D. J. (1996). [Emergence of simple-cell receptive field properties by learning a sparse code for natural images](https://doi.org/10.1038/381607a0). *Nature*, 381, 607–609. <a class="ref-back" href="#cite-22" aria-label="Volver al texto">&#8617;</a>
21. {:#ref-21} Balasubramanian, V. (2021). [Brain power](https://doi.org/10.1073/pnas.2107022118). *PNAS*, 118(32), e2107022118. <a class="ref-back" href="#cite-23" aria-label="Volver al texto">&#8617;</a>
22. {:#ref-22} Howarth, C., Gleeson, P., & Attwell, D. (2012). [Updated energy budgets for neural computation in the neocortex and cerebellum](https://doi.org/10.1038/jcbfm.2012.35). *Journal of Cerebral Blood Flow & Metabolism*, 32(7), 1222–1232. <a class="ref-back" href="#cite-24" aria-label="Volver al texto">&#8617;</a>
23. {:#ref-23} Lennie, P. (2003). [The cost of cortical computation](https://doi.org/10.1016/S0960-9822%2803%2900135-0). *Current Biology*, 13(6), 493–497. <a class="ref-back" href="#cite-25" aria-label="Volver al texto">&#8617;</a>
24. {:#ref-24} Allen Institute for Brain Science (2015). Allen Cell Types Database, human morphology and electrophysiology. [celltypes.brain-map.org](https://celltypes.brain-map.org/data). La célula de la lección es el [espécimen 562381210](https://celltypes.brain-map.org/experiment/electrophysiology/562381210). Crédito de las figuras hechas con ella: Allen Institute.
25. {:#ref-25} Berg, J., Sorensen, S. A., Ting, J. T., et al. (2021). [Human neocortical expansion involves glutamatergic neuron diversification](https://doi.org/10.1038/s41586-021-03813-8). *Nature*, 598, 151–158.
26. {:#ref-26} Rosenblatt, F. (1958). [The perceptron: a probabilistic model for information storage and organization in the brain](https://doi.org/10.1037/h0042519). *Psychological Review*, 65(6), 386–408.
27. {:#ref-27} Major, G., Larkum, M. E., & Schiller, J. (2013). [Active properties of neocortical pyramidal neuron dendrites](https://doi.org/10.1146/annurev-neuro-062111-150343). *Annual Review of Neuroscience*, 36, 1–24.
28. {:#ref-28} Lapicque, L. (1907). Recherches quantitatives sur l'excitation électrique des nerfs traitée comme une polarisation. *Journal de Physiologie et de Pathologie Générale*, 9, 620–635.
29. {:#ref-29} Gerstner, W., Kistler, W. M., Naud, R., & Paninski, L. (2014). [*Neuronal Dynamics*](https://neuronaldynamics.epfl.ch/online/). Cambridge University Press.
30. {:#ref-30} Grossberg, S. (1987). [Competitive learning: from interactive activation to adaptive resonance](https://doi.org/10.1111/j.1551-6708.1987.tb00862.x). *Cognitive Science*, 11(1), 23–63.
31. {:#ref-31} Xiao, H., Rasul, K., & Vollgraf, R. (2017). [Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms](https://arxiv.org/abs/1708.07747). *arXiv*.
32. {:#ref-32} Hebb, D. O. (1949). *The Organization of Behavior: A Neuropsychological Theory*. Wiley.
33. {:#ref-33} Azevedo, F. A. C., Carvalho, L. R. B., Grinberg, L. T., et al. (2009). [Equal numbers of neuronal and nonneuronal cells make the human brain an isometrically scaled-up primate brain](https://doi.org/10.1002/cne.21974). *Journal of Comparative Neurology*, 513(5), 532–541.
{: .tfs-refs}

Las figuras y los gráficos hechos con las simulaciones de Beniaguev et al. (la figura del comienzo, la célula de la sección 1, la portada y los resultados de las secciones 4 a 8) son adaptaciones de sus datos, que tienen licencia CC BY-SA 4.0, y se comparten con esa misma licencia, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Los gráficos de las secciones 2 y 3 muestran datos de la Allen Cell Types Database; crédito de las imágenes, Allen Institute.

{% endraw %}
