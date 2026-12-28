---
layout: post
lang: es
permalink: /es/blog/2026/cognitive-science-05-attention-binding/
title: "Cómo confunden colores y formas las personas y las redes neuronales"
date: 2026-12-25 09:05:00
description: "Búsqueda visual, conjunciones ilusorias y errores de la memoria de trabajo en las personas y en Qwen3-VL, medidos en Python con datos abiertos."
tags: [cognitive-science, attention, visual-search, binding-problem, working-memory, vision-language-models, illusory-conjunctions, guided-search]
categories: [machine-learning, cognitive-science]
thumbnail: /assets/posts/cog/05/es/cover.png
og_image: https://modelsofmind.com/assets/posts/cog/05/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Ciencia cognitiva computacional</strong> · lección 5 de 21 · <a href="/teaching/computational-cognitive-science/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/cognitive-science-05-attention-and-binding">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/computational-cognitive-science/blob/main/notebooks/colab/c05_attention_binding.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/computational-cognitive-science">código en GitHub</a></p>

En 2024 Declan Campbell, Taylor Webb y sus colegas sometieron a GPT-4o, Claude 3.5 Sonnet y Gemini Ultra 1.5 a la prueba clásica de la psicología de la atención.

Hay que encontrar una L verde entre varias L rojas y T verdes. Con cinco objetos en la pantalla los modelos acertaban unas nueve veces de cada diez, y con más objetos acertaban cada vez menos.

En cambio, encontraban sin fallar un círculo verde entre círculos rojos aunque hubiera cincuenta. Contaban casi a la perfección hasta cinco y mal de seis en adelante, y al describir una escena se equivocaban sobre todo cuando varios objetos compartían formas y colores<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Campbell, D., Rane, S., Giallanza, T., De Sabbata, C. N., Ghods, K., Joshi, A., Ku, A., Frankland, S. M., Griffiths, T. L., Cohen, J. D., &amp; Webb, T. W. (2024). Understanding the limits of vision language models through the lens of the binding problem. Advances in Neural Information Processing Systems, 37, 113436–113460.">1</a>]</sup>.

Anne Treisman habría reconocido uno por uno todos estos errores. A principios de los años ochenta mostraba a los participantes filas de letras de colores durante una o dos décimas de segundo, y descubrió que atribuían a algunas letras un color que no tenían, el de otra letra de la misma fila.

Estaban seguros de lo que habían visto y «se sorprendían mucho al enterarse de que habían cometido tantos errores de conjunción» ([Treisman y Schmidt, 1982](https://doi.org/10.1016/0010-0285(82)90006-8)).

La teoría de Treisman, publicada dos años antes, predecía esos errores, y llegó a ser una de las ideas más influyentes de la ciencia cognitiva. Según ella, el cerebro registra los colores, las formas y las orientaciones en paralelo y por separado, y solo los une la atención, que visita los objetos de uno en uno.

Campbell y sus colegas concluyeron que los modelos de visión y lenguaje fallan donde fallan las personas cuando no hay tiempo para esa visita.

Es mucho decir de una máquina entrenada con miles de millones de imágenes, y se puede comprobar como es debido.

En esta lección contrastamos la idea con cuatro conjuntos de datos humanos, y en todos consta el tiempo: búsquedas visuales cronometradas al milisegundo, con personas que miraban cuanto querían; puntos contados después de verlos entre 40 y 640 ms; las letras de colores de Treisman, visibles durante 150 ms, y colores vistos entre 100 ms y 2 s que luego había que retener en la memoria.

Al otro lado están un modelo abierto, Qwen3-VL-4B, cuyos pesos de atención podemos leer, y cinco parientes suyos de entre 2 y 9 mil millones de parámetros.

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

Qwen3-VL-4B busca como una persona a la que no le dan tiempo para recorrer la pantalla.

Encuentra una barra roja entre barras verdes sin un solo error, haya las que haya. La barra roja vertical entre rojas horizontales y verdes verticales se le escapa cada vez más a medida que se llena la pantalla, y la caída sigue la misma curva que se obtiene con los tiempos de reacción de las personas cuando se les pone un plazo de 575 ms. Si le preguntan el color de una letra, contesta con el de otra en cuanto varias letras comparten un token de la imagen, y lo hace mucho más a menudo que con un color ausente de la pantalla. Son las conjunciones ilusorias que Anne Treisman encontró en las personas.

Un objetivo que se distingue por un solo rasgo recibe 44 veces la atención de un distractor; uno que se define por dos, apenas 2,5 veces. Cuando se le muestra la pantalla elemento por elemento, como la recorre la atención humana, el modelo busca a la perfección, a cambio de una pasada de la red por cada elemento.

<div class="stats">
<div class="stat"><span class="stat-value">575 ms</span><span class="stat-label">el plazo de respuesta con el que las personas más se parecen a Qwen3-VL-4B cuando buscan una barra roja vertical, con entre 3 y 18 elementos en la pantalla</span></div>
<div class="stat"><span class="stat-value">38%</span><span class="stat-label">de la probabilidad del modelo va a los colores de las otras dos letras cuando hay tres, separadas 12 píxeles entre sí; con 48 píxeles de separación, el 0,1%. Las personas, tras ver la fila 150 ms, dan uno de esos colores el 26% de las veces</span></div>
<div class="stat"><span class="stat-value">0,79 → 3,64</span><span class="stat-label">la sensibilidad d′ del modelo en la búsqueda por conjunción con 48 elementos, primero con una sola mirada a la pantalla y después con una mirada por elemento</span></div>
</div>

</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/cog/05/es/hero-light.png" width="760" alt="Las personas y un modelo de visión y lenguaje confunden de qué letra es cada color. A la izquierda, una fila con un dígito, tres letras de colores y otro dígito, 7 H X T 4, visible durante 150 ms; al preguntarles por el color de la X, 200 personas dieron el correcto el 51% de las veces, el de otra letra de la pantalla el 26% y uno que no estaba el 23%. A la derecha, una fila parecida, 5 S X O 2, que se le muestra a Qwen3-VL-4B con las letras a 12 píxeles, de modo que cada token de la imagen, de 32 por 32 píxeles, reúne dos o tres caracteres: el modelo da el color de la X el 52% de las veces, el de otra letra el 38% y uno ausente el 11%; con las letras a 48 píxeles acierta el 98,9% de las veces" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/05/es/hero-dark.png" width="760" alt="Las personas y un modelo de visión y lenguaje confunden de qué letra es cada color. A la izquierda, una fila con un dígito, tres letras de colores y otro dígito, 7 H X T 4, visible durante 150 ms; al preguntarles por el color de la X, 200 personas dieron el correcto el 51% de las veces, el de otra letra de la pantalla el 26% y uno que no estaba el 23%. A la derecha, una fila parecida, 5 S X O 2, que se le muestra a Qwen3-VL-4B con las letras a 12 píxeles, de modo que cada token de la imagen, de 32 por 32 píxeles, reúne dos o tres caracteres: el modelo da el color de la X el 52% de las veces, el de otra letra el 38% y uno ausente el 11%; con las letras a 48 píxeles acierta el 98,9% de las veces" loading="lazy">

**Qué vamos a hacer**

1. Medir la búsqueda visual de 29 personas en 116 000 ensayos y ver cuándo cuesta tiempo encontrar el objetivo.
2. Construir la búsqueda guiada, el modelo de referencia de cómo recorre la atención una pantalla, y ajustarla a esas personas.
3. Poner a las personas contra el reloj y ver en qué queda su búsqueda cuando se acaba el tiempo.
4. Dar las mismas pantallas a un modelo abierto de visión y lenguaje y mirar adónde va su atención.
5. Contar puntos con personas que los vieron entre 40 y 640 ms, y con el modelo.
6. Mostrar letras de colores durante un instante, como hacía Anne Treisman, y contar las conjunciones ilusorias de las personas y las del modelo.
7. Ajustar un modelo de mezclas a la memoria de trabajo y encontrar los errores de intercambio, la forma que toman en la memoria los fallos de integración.
8. Darle al modelo un foco de atención y ver cuánto cuesta y qué se gana.
9. Repetir las pruebas con seis modelos, de Qwen3-VL-2B a Qwen3.5-9B.

**Qué hace falta**: una GPU. En Kaggle, *Settings → Accelerator → GPU T4 x2*; en Colab, *Runtime → Change runtime type → T4 GPU*.

El notebook descarga los datos humanos de sus fuentes originales, unos 75 MB, y los pesos de los modelos de visión y lenguaje, 9 GB los de Qwen3-VL-4B y unos 65 GB los de los seis; cada modelo se borra después de usarlo. Con dos T4 todo tarda unos 55 minutos; con una, se saltan los dos modelos más grandes.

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
import gc
import math
import time
import urllib.request
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.io import loadmat
from scipy.optimize import minimize
from scipy.special import i0e
from scipy.stats import norm
import torch
from huggingface_hub import scan_cache_dir

warnings.filterwarnings(
    "ignore", category=FutureWarning
)  # library deprecations, not the lesson
SMOKE = env.smoke()  # a quick check runs the lesson on a slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0), "x", torch.cuda.device_count())
DATA = WORK_DIR / "c05"
DATA.mkdir(parents=True, exist_ok=True)


def fetch(url, name, attempts=5):
    """Download a file once into the lesson's folder; servers drop connections at times."""
    path = DATA / name
    if path.exists():
        return path
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=600) as response:
                path.write_bytes(response.read())
            return path
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))
    return path
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4 x 2</code></pre>

## 1. Dos significados de la palabra atención
{: id="1-two-meanings-of-attention"}

«Todo el mundo sabe qué es la atención», escribió William James en 1890, y a renglón seguido explicó qué es: «que la mente tome posesión, de forma clara y vívida, de uno solo entre los varios objetos o hilos de pensamiento que parecen posibles a la vez»<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: James, W. (1890). The Principles of Psychology, Vol. 1, Chapter XI, Attention. Henry Holt.">2</a>]</sup>.

La palabra que importa es *uno*. Para un psicólogo la atención es un cuello de botella. El mundo ofrece más de lo que la mente puede procesar de una vez, y la atención decide qué entra y en qué orden.

El machine learning tomó prestada la palabra en 2014. Dzmitry Bahdanau, Kyunghyun Cho y Yoshua Bengio dejaron que una red de traducción volviera a mirar las palabras de la frase original y les asignara un peso a cada una, y a esa ponderación la llamaron atención<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Bahdanau, D., Cho, K., &amp; Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. ICLR 2015.">3</a>]</sup>.

Tres años después se construyó sobre ella el Transformer<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., &amp; Polosukhin, I. (2017). Attention is all you need. Advances in Neural Information Processing Systems, 30.">4</a>]</sup>. Esta segunda atención es una media ponderada.

Cada token puntúa a todos los demás, convierte las puntuaciones en pesos que suman uno y se queda con algo de todos a la vez, mucho de unos y un poco de los otros. Decenas de cabezas en decenas de capas hacen lo mismo en paralelo, y nadie espera su turno.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/05/es/two-attentions-light.png" width="760" alt="La atención en la psicología y en un Transformer. A la izquierda, seis objetos en una pantalla y un foco de atención que pasa de uno a otro y los visita por orden, uno, dos, tres; los rasgos que caen dentro del foco quedan unidos en un solo objeto. A la derecha, un token del Transformer mira seis tokens a la vez, y el grosor de las líneas indica los pesos de la atención, 0,41; 0,22; 0,14; 0,10; 0,08 y 0,05, que suman uno; en Qwen3-VL-4B lo hacen al mismo tiempo las 32 cabezas de cada una de las 36 capas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/05/es/two-attentions-dark.png" width="760" alt="La atención en la psicología y en un Transformer. A la izquierda, seis objetos en una pantalla y un foco de atención que pasa de uno a otro y los visita por orden, uno, dos, tres; los rasgos que caen dentro del foco quedan unidos en un solo objeto. A la derecha, un token del Transformer mira seis tokens a la vez, y el grosor de las líneas indica los pesos de la atención, 0,41; 0,22; 0,14; 0,10; 0,08 y 0,05, que suman uno; en Qwen3-VL-4B lo hacen al mismo tiempo las 32 cabezas de cada una de las 36 capas" loading="lazy">

Los dos significados se encuentran en un viejo problema del cerebro. La visión descompone muy pronto la escena en rasgos. Unas células responden al color, otras a la orientación y otras al movimiento, y están en zonas en parte separadas.

Muéstrele a alguien una barra roja vertical junto a otra verde horizontal, y se activarán a la vez las células del rojo, las del verde, las de lo vertical y las de lo horizontal. En esa lista nada dice qué color va con qué barra. Es el problema de la integración, *binding problem* en inglés ([Treisman, 1996](https://doi.org/10.1016/S0959-4388(96)80070-5)), y las redes también lo tienen.

El ejemplo favorito de Christoph von der Malsburg sale de un informe que Frank Rosenblatt escribió en 1961. Es una red con una unidad para el triángulo, otra para el cuadrado, otra para «arriba» y otra para «abajo».

Si se encienden las cuatro, «no queda claro si lo que está en la posición superior es el triángulo o el cuadrado» ([von der Malsburg, 1999](https://doi.org/10.1016/S0896-6273(00)80825-9)). El propio Rosenblatt tenía una solución, y la llamó atención selectiva.

Anne Treisman atribuyó a la atención la tarea de unir los rasgos. En su teoría de la integración de rasgos, todos se registran en paralelo en el campo visual entero, cada uno en su mapa, y la atención, que va de un lugar a otro, une los que encuentra en cada sitio y forma con ellos un objeto ([Treisman y Gelade, 1980](https://doi.org/10.1016/0010-0285(80)90005-5)). Donde la atención no ha estado, los rasgos quedan sueltos, y la mente puede unirlos mal.

Un modelo de visión y lenguaje tiene de sobra la primera mitad de esta arquitectura. Su codificador visual convierte cada parche de la imagen en un vector, y lo hace con todos los parches a la vez. La pregunta de esta lección es si tiene además algo parecido a la segunda mitad, una manera de tratar los objetos de uno en uno.

## 2. Cómo buscamos las personas
{: id="2-visual-search-in-people"}

Treisman puso a prueba su teoría con la búsqueda visual. Hay que encontrar un objetivo entre distractores y pulsar una tecla si está y otra si no, lo más rápido posible.

Si el objetivo se distingue de todo lo demás en un solo rasgo, como una barra roja entre barras verdes, salta a la vista. Los mapas de rasgos lo encuentran en paralelo, y el tiempo de respuesta apenas depende de cuántos distractores haya.

Si lo define una conjunción de rasgos, como una barra roja *y* vertical entre rojas horizontales y verdes verticales, ningún mapa puede encontrarlo por sí solo. La atención tiene que visitar los elementos, y cada elemento de más cuesta tiempo.

Treisman y Gelade encontraron ese costo, y también algo más preciso. Cuando el objetivo no estaba, cada elemento costaba más o menos el doble que cuando estaba. Es lo que se espera de quien revisa los elementos de uno en uno y se detiene al dar con el objetivo: si está, revisa en promedio la mitad; si no está, todos.

Jeremy Wolfe, Evan Palmer y Todd Horowitz repitieron las tres búsquedas clásicas con unos 4000 ensayos por persona, suficientes para ver, además de la media, la distribución entera de los tiempos de reacción<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Wolfe, J. M., Palmer, E. M., &amp; Horowitz, T. S. (2010). Reaction time distributions constrain models of visual search. Vision Research, 50(14), 1304–1311. Data: Wolfe lab data sets.">5</a>]</sup>.

En la búsqueda por un rasgo hay que encontrar una barra roja vertical entre barras verdes verticales. En la búsqueda por conjunción, la misma barra se esconde entre rojas horizontales y verdes verticales. La tercera, la búsqueda por disposición espacial, consiste en encontrar un 2 de reloj digital entre varios 5, hechos con los mismos trazos colocados de otra manera.

La pantalla no desaparecía hasta que la persona contestaba. El laboratorio publica los ensayos para quien quiera usarlos y solo pide que se diga de dónde salieron, así que el notebook los descarga de su página. Quitamos los tiempos de reacción de menos de 200 ms y de más de 4 s (8 s en los dígitos), como hicieron los autores.

```python
WOLFE = "https://search.bwh.harvard.edu/new/data_sets/"
FILES = {
    "feature": "FeatureSearch4000trials.csv",
    "conjunction": "Full%20Data%20Sets%20to%20Post/ConjunctionSearch4000trials.csv",
    "spatial": "Full%20Data%20Sets%20to%20Post/2_vs_5_4000trials.csv",
}
parts = []
for task, name in FILES.items():
    raw = pd.read_csv(fetch(WOLFE + name, task + ".csv"), encoding="utf-8-sig")
    raw.columns = [c.strip() for c in raw.columns]
    if "BlockReport" in raw:  # the feature file keeps its practice trials
        raw = raw[raw["BlockReport"] == "experiment"]
    part = pd.DataFrame(
        {
            "task": task,
            "person": task + "-" + raw.iloc[:, 0].astype(str),
            "set size": raw["setsize"],
            "present": raw["message"].isin(["HIT", "MISS"]),
            "said yes": raw["message"].isin(["HIT", "FA"]),
            "rt": raw["RT"] if "RT" in raw else raw["RT(ms)"],
        }
    )
    parts.append(part)
search = pd.concat(parts, ignore_index=True)
search["correct"] = search["present"] == search["said yes"]
longest = np.where(search["task"] == "spatial", 8000, 4000)  # Wolfe's own cut-offs
search = search[(search["rt"] >= 200) & (search["rt"] <= longest)]
print(f"{search['person'].nunique()} people, {len(search):,} trials")
display(table(search.groupby("task")["person"].nunique().rename("people").reset_index()))
search.head()
```

<pre class="tfs-printed" markdown="0"><code>29 people, 115,696 trials</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">task</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">people</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">conjunction</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">feature</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">spatial</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td></tr></tbody></table></div>

<div class="tfs-table-wrap"><div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>task</th>
      <th>person</th>
      <th>set size</th>
      <th>present</th>
      <th>said yes</th>
      <th>rt</th>
      <th>correct</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>feature</td>
      <td>feature-mp</td>
      <td>18</td>
      <td>True</td>
      <td>True</td>
      <td>388</td>
      <td>True</td>
    </tr>
    <tr>
      <th>1</th>
      <td>feature</td>
      <td>feature-mp</td>
      <td>3</td>
      <td>False</td>
      <td>False</td>
      <td>713</td>
      <td>True</td>
    </tr>
    <tr>
      <th>2</th>
      <td>feature</td>
      <td>feature-mp</td>
      <td>6</td>
      <td>True</td>
      <td>True</td>
      <td>405</td>
      <td>True</td>
    </tr>
    <tr>
      <th>3</th>
      <td>feature</td>
      <td>feature-mp</td>
      <td>6</td>
      <td>True</td>
      <td>True</td>
      <td>326</td>
      <td>True</td>
    </tr>
    <tr>
      <th>4</th>
      <td>feature</td>
      <td>feature-mp</td>
      <td>6</td>
      <td>False</td>
      <td>False</td>
      <td>351</td>
      <td>True</td>
    </tr>
  </tbody>
</table>
</div></div>

```python
correct_rt = (
    search[search["correct"]]
    .groupby(["task", "present", "set size", "person"])["rt"]
    .mean()
    .groupby(["task", "present", "set size"])
    .mean()
)
SIZES = [3, 6, 12, 18]
TASKS = ["feature", "conjunction", "spatial"]
TASK_NAMES = {
    "feature": "Feature search\nred among green",
    "conjunction": "Conjunction search\nred vertical among red horizontal\n"
    "and green vertical",
    "spatial": "Spatial configuration search\na 2 among 5s",
}
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
slopes = []
for ax, task in zip(axes, TASKS):
    for present, style in [(True, "o-"), (False, "s--")]:
        rts = correct_rt[task, present].reindex(SIZES)
        slope = np.polyfit(SIZES, rts.values, 1)[0]
        slopes.append([task, "present" if present else "absent", round(slope, 1)])
        which = "target present" if present else "target absent"
        label = f"{which}, {slope:.0f} ms per item"
        ax.plot(SIZES, rts.values, style, color=COLORS["dec"], label=label)
    ax.set_title(TASK_NAMES[task], fontsize=9)
    ax.set_xlabel("items on the screen")
    ax.set_xticks(SIZES)
    ax.legend(fontsize=7, loc="upper left")
axes[0].set_ylabel("mean correct reaction time, ms")
plt.tight_layout()
plt.show()
slopes = pd.DataFrame(slopes, columns=["task", "target", "ms per item"])
slopes = slopes.pivot(index="task", columns="target", values="ms per item")
table(slopes.loc[TASKS].reset_index())
```

<img class="tfs-output" src="/assets/posts/cog/05/es/output-01.png" alt="Cuánto tardan las personas en las tres búsquedas. Tiempo medio de las respuestas correctas con 3, 6, 12 y 18 elementos en la pantalla, con objetivo (línea continua) y sin él (discontinua). Con la barra roja entre verdes las líneas son planas, por debajo de medio segundo; en la búsqueda por conjunción suben 9 y 26 ms por elemento; en la del 2 entre varios 5, 43 y 95 ms, y sin objetivo pasan de los dos segundos" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">task</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">absent</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">present</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">feature</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">conjunction</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">spatial</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.10</td></tr></tbody></table></div>

La barra roja salta a la vista. Un elemento más cuesta alrededor de 1 ms, o sea, nada. La búsqueda por conjunción cuesta 9 ms por elemento si el objetivo está y 26 ms si no está.

Un 2 entre varios 5 cuesta 43 y 95 ms, y con dieciocho elementos una persona mira durante bastante más de dos segundos antes de decir que no. En las dos búsquedas difíciles la pendiente sin objetivo es más del doble que con él, 2,8 veces en la conjunción y 2,2 en los dígitos. Es una proporción cercana o superior a la de dos a uno que daría una búsqueda que se detiene al encontrarlo.

La búsqueda por conjunción de Wolfe es mucho más rápida que la original de Treisman, y eso es lo habitual. Al juntar las pendientes de muchos estudios, Wolfe encontró un continuo que va de la más plana a la más empinada, sin ningún hueco entre un grupo «en paralelo» y otro «en serie»<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Wolfe, J. M. (1998). What can 1 million trials tell us about visual search? Psychological Science, 9(1), 33–39.">6</a>]</sup>.

Roja y vertical es una conjunción fácil, porque tanto el color como la orientación pueden guiar la atención hacia el objetivo. La sección siguiente trata de cómo la guían.

```python
errors = 1 - search.groupby(["task", "present", "set size"])["correct"].mean()
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
for task, colour in zip(TASKS, [COLORS["data"], COLORS["dec"], COLORS["att"]]):
    axes[0].plot(SIZES, errors[task, True].values * 100, "o-", color=colour, label=task)
    false_alarms = errors[task, False].values * 100
    axes[0].plot(SIZES, false_alarms, "s--", color=colour, alpha=0.6)
axes[0].set_xlabel("items on the screen")
axes[0].set_ylabel("errors, %")
axes[0].set_xticks(SIZES)
axes[0].set_title("Misses (solid) and false alarms (dashed)", fontsize=10)
axes[0].legend(fontsize=8)
conj = search[search["correct"] & search["present"] & (search["task"] == "conjunction")]
for size, alpha in zip(SIZES, [1, 0.75, 0.5, 0.3]):
    axes[1].hist(
        conj.loc[conj["set size"] == size, "rt"],
        bins=np.arange(200, 2000, 40),
        histtype="step",
        density=True,
        color=COLORS["dec"],
        alpha=alpha,
        lw=1.6,
        label=f"{size} items",
    )
axes[1].set_xlabel("reaction time, ms")
axes[1].set_ylabel("density")
axes[1].set_title("Conjunction search, target present", fontsize=10)
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/es/output-02.png" alt="Con más elementos la gente pasa por alto más objetivos y tarda más en encontrarlos. A la izquierda, omisiones (líneas continuas) y falsas alarmas (discontinuas) con 3, 6, 12 y 18 elementos: las omisiones suben hasta el 9% en la búsqueda del 2 y hasta el 5% en la conjunción, y las falsas alarmas no pasan del 2%. A la derecha, los tiempos de reacción de la búsqueda por conjunción con objetivo, con una cola derecha más larga cuantos más elementos hay" loading="lazy">

Los errores cuentan la misma historia. En las búsquedas difíciles las omisiones crecen con el número de elementos, del 2 al 5% en la conjunción y del 2 al 9% en los dígitos, y las falsas alarmas siguen siendo pocas. Cuando la gente falla, lo normal es que se le haya escapado el objetivo; rara vez ve uno donde no lo hay.

En el gráfico de la derecha, la distribución de los tiempos de reacción en la búsqueda por conjunción se ensancha cada vez que se añaden elementos, y la cola derecha se alarga, porque en algunos ensayos la búsqueda tarda en llegar al objetivo.

## 3. Búsqueda guiada desde cero
{: id="3-guided-search-from-scratch"}

Datos como estos eran un problema para la teoría de la integración de rasgos. Si la atención eligiera los elementos al azar, la búsqueda por conjunción costaría tanto como cualquier otra búsqueda en serie, y a menudo cuesta mucho menos.

Wolfe, Kyle Cave y Susan Franzel propusieron que la etapa paralela hace algo más que encontrar lo que salta a la vista. A partir de los rasgos, y según lo que uno esté buscando, calcula un mapa de prioridad, y la atención visita los elementos en ese orden<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Wolfe, J. M., Cave, K. R., &amp; Franzel, S. L. (1989). Guided search: an alternative to the feature integration model for visual search. Journal of Experimental Psychology: Human Perception and Performance, 15(3), 419–433.">7</a>]</sup>.

Cuando se busca una barra roja vertical, todo lo rojo gana puntos y todo lo vertical también, de modo que el objetivo, que es las dos cosas, suele recibir pronto la visita. El mapa tiene ruido, y por eso la guía es imperfecta. El modelo se llama Guided Search, *búsqueda guiada*, y va por la sexta versión<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Wolfe, J. M. (2021). Guided Search 6.0: an updated model of visual search. Psychonomic Bulletin &amp; Review, 28(4), 1060–1092.">8</a>]</sup>.

Lo construiremos en dos mitades. La paralela trabaja con los píxeles de una pantalla como las de Wolfe, dibujada a 448 × 448, el tamaño que más adelante recibirá el modelo de visión y lenguaje. La mitad en serie trabaja con elementos, y es la que ajustaremos a las personas.

```python
def search_display(task, n, present, rng, size=448, grid=8):
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    step = size / grid
    centres = []
    for k in rng.choice(grid * grid, n, replace=False):
        row, col = divmod(int(k), grid)
        x = (col + 0.5) * step + rng.uniform(-8, 8)
        y = (row + 0.5) * step + rng.uniform(-8, 8)
        centres.append((x, y))
    for i, (x, y) in enumerate(centres):
        target = present and i == 0
        if task == "feature":
            draw_bar(draw, x, y, "red" if target else "green", vertical=True)
        elif task == "conjunction":
            if target:
                draw_bar(draw, x, y, "red", vertical=True)
            elif i % 2 == 0:
                draw_bar(draw, x, y, "red", vertical=False)
            else:
                draw_bar(draw, x, y, "green", vertical=True)
        else:
            draw_digit(draw, x, y, "2" if target else "5")
    return image, centres


BAR_COLOURS = {"red": (215, 35, 35), "green": (35, 155, 60)}
SEGMENTS = {  # a seven-segment digit on a 1 x 2 box
    "top": (0, 0, 1, 0),
    "upper left": (0, 0, 0, 1),
    "upper right": (1, 0, 1, 1),
    "middle": (0, 1, 1, 1),
    "lower left": (0, 1, 0, 2),
    "lower right": (1, 1, 1, 2),
    "bottom": (0, 2, 1, 2),
}
DIGITS = {
    "2": ["top", "upper right", "middle", "lower left", "bottom"],
    "5": ["top", "upper left", "middle", "lower right", "bottom"],
}


def draw_bar(draw, x, y, colour, vertical, long=30, short=9):
    w, h = (short, long) if vertical else (long, short)
    draw.rectangle([x - w / 2, y - h / 2, x + w / 2, y + h / 2], fill=BAR_COLOURS[colour])


def draw_digit(draw, x, y, digit, scale=13):
    for name in DIGITS[digit]:
        x0, y0, x1, y1 = SEGMENTS[name]
        start = (x + (x0 - 0.5) * scale, y + (y0 - 1) * scale)
        end = (x + (x1 - 0.5) * scale, y + (y1 - 1) * scale)
        draw.line([start, end], fill=(25, 25, 25), width=4)


rng = np.random.default_rng(SEED)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
examples = {}
for ax, task in zip(axes, TASKS):
    image, centres = search_display(task, 18, True, rng)
    examples[task] = (image, centres)
    ax.imshow(image)
    ax.set_title(TASK_NAMES[task], fontsize=9)
    ax.set_axis_off()
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/es/output-03.png" alt="Una pantalla de cada búsqueda, con 18 elementos. A la izquierda, una barra roja entre barras verdes verticales; en el centro, una barra roja vertical entre rojas horizontales y verdes verticales; a la derecha, un 2 entre varios 5, dibujados con los trazos rectos de un reloj digital" loading="lazy">

La etapa paralela descompone la imagen en mapas de rasgos, como en los esquemas de Treisman: uno del rojo, otro del verde, otro de lo vertical y otro de lo horizontal. Para el color basta con poner un umbral a los valores de los píxeles.

Para la orientación usamos una apertura morfológica, que conserva las partes de una figura por las que puede deslizarse una sonda larga y fina. Una sonda vertical cabe en las barras verticales y no cabe en las horizontales.

Cada mapa se calcula de una vez para toda la imagen, y ninguno sabe nada de los demás. Después los píxeles se agrupan en elementos, y a cada elemento le toca su parte de cada mapa.

```python
def feature_maps(image):
    pixels = np.asarray(image).astype(float)
    red = (pixels[..., 0] > 150) & (pixels[..., 1] < 100)
    green = (pixels[..., 1] > 120) & (pixels[..., 0] < 100)
    ink = red | green
    # a bar survives an opening with a long thin structure only along its own direction
    vertical = ndimage.binary_opening(ink, structure=np.ones((21, 1)))
    horizontal = ndimage.binary_opening(ink, structure=np.ones((1, 21)))
    return {"red": red, "green": green, "vertical": vertical, "horizontal": horizontal}


def items_of(image):
    maps = feature_maps(image)
    labels, count = ndimage.label(maps["red"] | maps["green"])
    rows = []
    for k in range(1, count + 1):
        pixels = labels == k
        ys, xs = np.nonzero(pixels)
        row = {"x": xs.mean(), "y": ys.mean()}
        for name, m in maps.items():
            row[name] = m[pixels].mean()
        rows.append(row)
    return pd.DataFrame(rows)


image, centres = examples["conjunction"]
items = items_of(image)
print(len(items), "items found in the picture")
items.round(2).head()
```

<pre class="tfs-printed" markdown="0"><code>18 items found in the picture</code></pre>

<div class="tfs-table-wrap"><div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>x</th>
      <th>y</th>
      <th>red</th>
      <th>green</th>
      <th>vertical</th>
      <th>horizontal</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>366.5</td>
      <td>24.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>422.5</td>
      <td>27.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>143.0</td>
      <td>26.5</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>366.5</td>
      <td>84.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>306.5</td>
      <td>89.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
    </tr>
  </tbody>
</table>
</div></div>

```python
maps = feature_maps(image)
fig, axes = plt.subplots(1, 6, figsize=(12, 2.4))
axes[0].imshow(image)
axes[0].set_title("the display", fontsize=9)
for ax, name in zip(axes[1:], ["red", "green", "vertical", "horizontal"]):
    ax.imshow(maps[name], cmap="Greys")
    ax.set_title(f"{name} map", fontsize=9)
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
priority = ndimage.gaussian_filter(
    maps["red"].astype(float) + maps["vertical"].astype(float), 6
)
axes[5].imshow(priority, cmap="magma")
axes[5].set_title("priority, red + vertical", fontsize=9)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/es/output-04.png" alt="Los mapas de rasgos de una pantalla y su mapa de prioridad. De izquierda a derecha, la pantalla; los mapas del rojo, del verde, de lo vertical y de lo horizontal, cada uno con las barras que tienen ese rasgo, y el mapa de prioridad, suma del rojo y lo vertical, donde la barra roja vertical brilla más que ninguna" loading="lazy">

Por separado, ninguno de estos mapas sirve para esta búsqueda. En el del rojo se encienden el objetivo y todas las barras rojas horizontales; en el de lo vertical, el objetivo y todas las verdes verticales.

Si se suman los dos mapas que le interesan al observador, el objetivo obtiene un 2 y cada distractor un 1, y en el mapa de prioridad el objetivo destaca. En un cerebro real los mapas tienen ruido, y del ruido depende cuánto queda de esa ventaja, que es el único dato que necesita la etapa en serie.

La etapa en serie le da a cada elemento una prioridad. La de un distractor es puro ruido; la del objetivo es ruido más la guía, `guidance`, que se mide en desviaciones estándar de ese ruido.

La atención visita los elementos de mayor a menor prioridad. Si el objetivo está por encima del umbral, `threshold`, la búsqueda lo encuentra, y el número de visitas es el puesto que ocupa en la lista.

Los elementos que quedan por debajo del umbral no se visitan nunca. Por eso, si no hay objetivo, la búsqueda termina cuando se acaban los que lo superan. Lo mismo ocurre si el objetivo quedó por debajo, y entonces se cuenta como una omisión. Cada visita cuesta un tiempo fijo, que se suma a un tiempo base, uno para decir que sí y otro para decir que no.

Antes de ajustar nada, una comprobación que se puede hacer de cabeza. Sin guía y sin umbral, el objetivo tiene la misma probabilidad de ocupar cualquier puesto de 1 a n, lo que da (n + 1)/2 visitas en promedio, y sin objetivo hacen falta las n. Cada elemento de más añade media visita si el objetivo está y una entera si no está, la proporción de dos a uno de Treisman y Gelade. Con tres elementos salen dos visitas si está y tres si no.

```python
def visit_counts(guidance, threshold, n, trials, rng):
    noise = rng.normal(size=(trials, n))
    target = noise.copy()
    target[:, 0] += guidance  # item 0 is the target
    above = target > threshold
    found = above[:, 0]
    rank = 1 + (target[:, 1:] > target[:, :1]).sum(axis=1)
    present = np.where(found, rank, np.maximum(above.sum(axis=1), 1))
    absent = np.maximum((noise > threshold).sum(axis=1), 1)
    return present, absent, found


rng = np.random.default_rng(SEED)
present, absent, found = visit_counts(0, -np.inf, 3, 100_000, rng)
print("no guidance, three items, every item checked when the target is absent")
print(f"  target present: {present.mean():.2f} items visited on average")
print(f"  target absent:  {absent.mean():.2f}")
```

<pre class="tfs-printed" markdown="0"><code>no guidance, three items, every item checked when the target is absent
  target present: 2.00 items visited on average
  target absent:  3.00</code></pre>

La simulación da lo mismo, así que pasamos al ajuste. Cada búsqueda tiene cinco parámetros, la guía, el umbral, el tiempo por visita y los dos tiempos base, y buscamos los valores que mejor reproducen las omisiones del grupo y su tiempo medio de respuesta correcta con cada número de elementos.

Todos los candidatos se evalúan con los mismos números aleatorios. Así la función de error es lo bastante suave para el símplex de Nelder–Mead, un optimizador que no necesita gradientes.

Las barras son iguales en la búsqueda por un rasgo y en la búsqueda por conjunción, de modo que, con la atención ya puesta en una barra, comprobarla debería costar lo mismo en las dos. Ajustamos primero la conjunción y usamos ese mismo tiempo por visita en la búsqueda por un rasgo.

```python
observed = {}
for task in TASKS:
    rows = search[search["task"] == task]
    miss = 1 - rows[rows["present"]].groupby("set size")["correct"].mean()
    observed[task] = (correct_rt[task], miss)


def predict(params, task, trials=4000):
    guidance, threshold, per_item, base_yes, base_no = params
    rows = []
    for n in SIZES:
        rng = np.random.default_rng(n)
        present, absent, found = visit_counts(guidance, threshold, n, trials, rng)
        rows.append(
            {
                "set size": n,
                "present": base_yes + per_item * present[found].mean(),
                "absent": base_no + per_item * absent.mean(),
                "misses": 1 - found.mean(),
            }
        )
    return pd.DataFrame(rows).set_index("set size")


def misfit(params, task):
    rts, miss = observed[task]
    pred = predict(params, task)
    error_yes = (pred["present"] - rts[True]) / 20  # 20 ms of reaction time
    error_no = (pred["absent"] - rts[False]) / 20
    error_miss = (pred["misses"] - miss) / 0.01  # weigh as much as 1% of misses
    return (error_yes**2 + error_no**2 + error_miss**2).sum()


def fit(task, bounds):
    best = None
    for guidance in [0.5, 1.5, 3.0]:
        for threshold in [-1.0, 0.0, 1.0]:
            per_item = min(max(50, bounds[2][0]), bounds[2][1])
            start = [guidance, threshold, per_item, 450, 500]
            options = {"maxiter": 3000, "xatol": 1e-3, "fatol": 1e-3}
            result = minimize(
                misfit,
                start,
                args=(task,),
                method="Nelder-Mead",
                bounds=bounds,
                options=options,
            )
            if best is None or result.fun < best.fun:
                best = result
    return best.x


# guidance, threshold, ms per visit, base times for yes and no; time can't run backwards
BOUNDS = [(0, 10), (-4, 4), (0, 300), (200, 1000), (200, 1000)]
fits = {"conjunction": fit("conjunction", BOUNDS), "spatial": fit("spatial", BOUNDS)}
# the same bars in both searches take the same time to check once attention is on them
same_visit = fits["conjunction"][2]
fits["feature"] = fit("feature", BOUNDS[:2] + [(same_visit, same_visit)] + BOUNDS[3:])
for task in TASKS:
    guidance, threshold, per_item, base_yes, base_no = fits[task]
    print(
        f"{task}: guidance {guidance:.2f}, threshold {threshold:.2f}, "
        f"{per_item:.1f} ms per item, base {base_yes:.0f} / {base_no:.0f} ms"
    )
```

<pre class="tfs-printed" markdown="0"><code>feature: guidance 4.45, threshold 2.48, 29.1 ms per item, base 402 / 445 ms
conjunction: guidance 0.59, threshold -1.26, 29.1 ms per item, base 463 / 480 ms
spatial: guidance 0.11, threshold -1.62, 99.1 ms per item, base 507 / 603 ms</code></pre>

```python
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
for ax, task in zip(axes, TASKS):
    pred = predict(fits[task], task)
    rts, miss = observed[task]
    ax.plot(SIZES, rts[True].values, "o", color=COLORS["dec"], label="people, present")
    ax.plot(SIZES, rts[False].values, "s", color=COLORS["dec"], label="people, absent")
    ax.plot(SIZES, pred["present"], "-", color=COLORS["att"], label="Guided Search")
    ax.plot(SIZES, pred["absent"], "--", color=COLORS["att"])
    ax.set_title(TASK_NAMES[task], fontsize=9)
    ax.set_xlabel("items on the screen")
    ax.set_xticks(SIZES)
axes[0].set_ylabel("mean correct reaction time, ms")
axes[0].legend(fontsize=7, loc="upper left")
plt.tight_layout()
plt.show()
comparison = []
for task in TASKS:
    pred = predict(fits[task], task)
    rts, miss = observed[task]
    for n in SIZES:
        model_miss = pred.loc[n, "misses"]
        comparison.append([task, n, round(100 * miss[n], 1), round(100 * model_miss, 1)])
comparison = pd.DataFrame(comparison, columns=["task", "set size", "misses, %", "model, %"])
comparison = comparison.pivot(
    index="task", columns="set size", values=["misses, %", "model, %"]
)
table(comparison.loc[TASKS].reset_index())
```

<img class="tfs-output" src="/assets/posts/cog/05/es/output-05.png" alt="La búsqueda guiada, ajustada a los tiempos de las personas. Los círculos son las respuestas de las personas con objetivo y los cuadrados sin él; las líneas son el modelo. En las tres búsquedas las líneas pasan por los datos o muy cerca, planas con la barra roja entre verdes, algo inclinadas en la conjunción y empinadas con el 2 entre varios 5" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">(&#x27;task&#x27;, &#x27;&#x27;)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;misses, %&#x27;, 3)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;misses, %&#x27;, 6)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;misses, %&#x27;, 12)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;misses, %&#x27;, 18)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;model, %&#x27;, 3)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;model, %&#x27;, 6)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;model, %&#x27;, 12)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;model, %&#x27;, 18)</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">feature</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">conjunction</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.70</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">spatial</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.80</td></tr></tbody></table></div>

La búsqueda guiada explica las tres búsquedas con un solo mecanismo y tres niveles de guía. La barra roja entre verdes queda 4,5 unidades de ruido por encima del resto y casi siempre recibe la primera visita, así que da igual cuántos elementos haya.

La barra roja vertical recibe 0,59 unidades de guía. Eso basta para adelantarla respecto al azar, pero no para ponerla en primer lugar, y cada visita cuesta 29 ms.

El 2 entre varios 5 no recibe casi nada, 0,11, porque los 2 y los 5 comparten todos los rasgos y solo los separa la colocación de los trazos. Cada visita dura 99 ms, que es lo que se tarda en distinguir un 2 de un 5 cuando ya se lo está mirando.

Treisman y Gelade dedujeron de sus pendientes unos 60 ms por elemento, y en la versión 6 de la búsqueda guiada la atención elige un elemento nuevo «unas 20 veces por segundo»<sup class="cite">[<a href="#ref-8" id="cite-9" data-ref="8" aria-label="Referencia 8: Wolfe, J. M. (2021). Guided Search 6.0: an updated model of visual search. Psychonomic Bulletin &amp; Review, 28(4), 1060–1092.">8</a>]</sup>.

Nuestra versión, más simple, se queda corta en las omisiones. Predice que apenas cambian con la pantalla, entre el 2 y el 4%, y las personas omiten más cuantos más elementos ven.

En la versión 6 la búsqueda termina cuando una señal de abandono, que se acumula con el tiempo, alcanza un umbral, y ese umbral crece con el número de elementos y se mueve después de cada error. El nuestro es fijo y no puede hacerlo. Este es uno de los recorridos que hace nuestro modelo por una pantalla, con la guía y el ruido que salieron del ajuste.

```python
guidance = fits["conjunction"][0]
rng = np.random.default_rng(3)
image, centres = search_display("conjunction", 24, True, rng)
items = items_of(image)
signal = items["red"] + items["vertical"]  # the target scores 2, every distractor 1
noisy = signal + rng.normal(scale=1 / guidance, size=len(items))
order = np.argsort(-noisy.values)
target = int(np.argmax(signal.values))
visited = []
for k in order:
    visited.append(k)
    if k == target:
        break
path = items.loc[visited, ["x", "y"]].values
fig, ax = plt.subplots(figsize=(4.6, 4.6))
ax.imshow(image)
ax.plot(path[:, 0], path[:, 1], "-", color=COLORS["att"], lw=1.2, alpha=0.7)
for step, (x, y) in enumerate(path):
    ax.text(x + 9, y - 9, str(step + 1), fontsize=9, color=COLORS["att"], fontweight="bold")
ax.set_title(f"Attention reaches the target on visit {len(visited)}", fontsize=10)
ax.set_xticks([])
ax.set_yticks([])
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/es/output-06.png" alt="La atención llega al objetivo en la sexta visita. Una línea une las barras visitadas por orden de prioridad, numeradas del 1 al 6: primero cinco distractores, unos verdes verticales y otros rojos horizontales, y al final la barra roja vertical" loading="lazy">

## 4. Buscar contra el reloj
{: id="4-search-against-the-clock"}

Los observadores de Wolfe podían mirar cuanto quisieran, y las búsquedas difíciles les costaban tiempo. Las conjunciones ilusorias de Treisman, que veremos en la sección 8, aparecen cuando no hay tiempo que gastar, porque la imagen dura una fracción de segundo y enseguida la tapa una máscara.

Los mismos tiempos de reacción dejan ver cómo es la búsqueda con prisas, si se acepta un supuesto. Imaginemos que cada persona tuviera un plazo para responder y que todo ensayo en el que habría contestado más tarde se decidiera lanzando una moneda.

Entonces un acierto puede ser un sí dado a tiempo o un sí decidido por la moneda, y una falsa alarma también. Con las proporciones de unos y otras se calcula la sensibilidad d′, que es la distancia entre los ensayos con objetivo y sin él, en unidades de ruido. Un 0 es puro azar, y un 3 equivale a unos siete errores de cada cien en un observador sin sesgo.

Un plazo real cambia también la manera de buscar, y esta aritmética no lo recoge. Solo mide el efecto del reloj sobre la misma búsqueda.

```python
def rates_by(deadline, rows):
    present = rows[rows["present"]]
    absent = rows[~rows["present"]]
    late_p = present["rt"] > deadline
    late_a = absent["rt"] > deadline
    # an answer that would come after the deadline becomes a coin toss
    hit = (present["said yes"] & ~late_p).mean() + 0.5 * late_p.mean()
    false_alarm = (absent["said yes"] & ~late_a).mean() + 0.5 * late_a.mean()
    return hit, false_alarm


def d_prime(hit, false_alarm, floor=0.005):
    hit = min(max(hit, floor), 1 - floor)
    false_alarm = min(max(false_alarm, floor), 1 - floor)
    return norm.ppf(hit) - norm.ppf(false_alarm)


DEADLINES = [400, 500, 700, 1000, 1500]
against_clock = []
for task in TASKS:
    for n in SIZES:
        rows = search[(search["task"] == task) & (search["set size"] == n)]
        for deadline in DEADLINES:
            hit, false_alarm = rates_by(deadline, rows)
            against_clock.append([task, n, deadline, d_prime(hit, false_alarm)])
against_clock = pd.DataFrame(against_clock, columns=["task", "set size", "deadline", "d'"])
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
for ax, task in zip(axes, TASKS):
    rows = against_clock[against_clock["task"] == task]
    for deadline, alpha in zip(DEADLINES, [0.25, 0.4, 0.6, 0.8, 1.0]):
        line = rows[rows["deadline"] == deadline]
        label = f"{deadline} ms"
        ax.plot(SIZES, line["d'"], "o-", color=COLORS["dec"], alpha=alpha, label=label)
    ax.set_title(TASK_NAMES[task], fontsize=9)
    ax.set_xlabel("items on the screen")
    ax.set_xticks(SIZES)
axes[0].set_ylabel("sensitivity d′")
axes[0].legend(fontsize=7, title="answer by", title_fontsize=7)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/es/output-07.png" alt="Con prisas la gente conserva la búsqueda por un rasgo y pierde las otras dos. Sensibilidad d′ con cinco plazos, de 400 a 1500 ms, más oscuros cuanto más largos. En la búsqueda por un rasgo las líneas son planas con cualquiera de ellos; en la conjunción bajan a medida que hay más elementos, y con 700 ms caen de 3,0 a 1,4; con el 2 entre varios 5 se hunden, y con los dos plazos más cortos quedan pegadas al cero" loading="lazy">

Con un plazo, lo que costaba tiempo empieza a costar errores. La búsqueda por un rasgo mantiene la línea plana con todos los plazos, y a los 500 ms la gente acierta tanto con dieciocho elementos como con tres.

La búsqueda por conjunción pierde precisión con cada elemento que se añade, y la caída más fuerte es la del plazo de 700 ms, en el que d′ baja de 3,0 con tres elementos a 1,4 con dieciocho. Con plazos más cortos la sensibilidad es baja desde el principio y le queda poco que perder.

La búsqueda por disposición espacial se desmorona. Un sistema visual sin tiempo para la atención en serie conserva la búsqueda por un rasgo y pierde la búsqueda por conjunción en cuanto la pantalla se llena.

Con este criterio mediremos a un modelo de visión y lenguaje. Si se le pide que conteste sí o no con una sola palabra, como haremos aquí, responde en una pasada y no tiene forma de dedicarle más tiempo a una pantalla más difícil. Si solo cuenta con la mitad paralela de la visión, debería buscar como una persona con un plazo para responder.

## 5. Cómo busca el modelo
{: id="5-a-vision-language-model-searches"}

Ahora le mostramos las mismas pantallas a una máquina. Qwen3-VL es la familia abierta de modelos de visión y lenguaje de Alibaba, que salió a finales de 2025 con tamaños de entre 2 y 235 mil millones de parámetros<sup class="cite">[<a href="#ref-9" id="cite-10" data-ref="9" aria-label="Referencia 9: Bai, S., Cai, Y., Chen, R., et al. (2025). Qwen3-VL technical report. arXiv:2511.21631.">9</a>]</sup>.

El modelo *instruct* de 4 mil millones, con números de 16 bits, cabe en una T4 gratuita y contesta a una pregunta sobre una imagen en una fracción de segundo. Lo cargamos con el código de atención más sencillo («eager») para que en la sección siguiente pueda entregarnos sus pesos de atención.

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

VLM = "Qwen/Qwen3-VL-4B-Instruct"  # Apache-2.0; in float16 it fits one T4
if device == "cuda":
    processor = AutoProcessor.from_pretrained(VLM)
    processor.tokenizer.padding_side = (
        "left"  # in a batch, every prompt ends at the last position
    )
    vlm = AutoModelForImageTextToText.from_pretrained(
        VLM, dtype=torch.float16, device_map="cuda", attn_implementation="eager"
    ).eval()
    text_config = vlm.config.text_config
    print(
        f"{VLM}: {sum(p.numel() for p in vlm.parameters()) / 1e9:.1f} billion parameters, "
        f"{text_config.num_hidden_layers} layers of {text_config.num_attention_heads} heads"
    )
else:
    print("the vision language model needs a GPU; the people's half runs without one")
```

<pre class="tfs-printed" markdown="0"><code>Qwen/Qwen3-VL-4B-Instruct: 4.4 billion parameters, 36 layers of 32 heads</code></pre>

```python
def conversation(image, question):
    content = [{"type": "image", "image": image}, {"type": "text", "text": question}]
    return [{"role": "user", "content": content}]


def prompts(images, questions):
    conversations = [conversation(im, q) for im, q in zip(images, questions)]
    options = {}
    if (
        "enable_thinking" in processor.chat_template
    ):  # Qwen3.5 thinks aloud unless told not to
        options["enable_thinking"] = False
    return processor.apply_chat_template(
        conversations,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={"padding": True},
        **options,
    ).to(vlm.device)


SEARCH_QUESTIONS = {
    "feature": "Is there a red bar in this image? Answer yes or no.",
    "conjunction": "Is there a red vertical bar in this image? Answer yes or no.",
    "spatial": "Is there a digit 2 in this image? Answer yes or no.",
}
if device == "cuda":
    image, centres = examples["conjunction"]
    inputs = prompts([image], [SEARCH_QUESTIONS["conjunction"]])
    ids = inputs["input_ids"][0]
    image_tokens = (ids == vlm.config.image_token_id).sum().item()
    print(
        "patches of 16 x 16 pixels:",
        inputs["image_grid_thw"][0].tolist(),
        "(frames, rows, columns)",
    )
    print("image tokens after merging 2 x 2 patches:", image_tokens)
    print("tokens in the whole prompt:", len(ids))
    text = processor.tokenizer.decode(ids)
    print(text.replace("<|image_pad|>" * image_tokens, f"<|image_pad|> x {image_tokens}"))
```

<pre class="tfs-printed" markdown="0"><code>patches of 16 x 16 pixels: [1, 28, 28] (frames, rows, columns)
image tokens after merging 2 x 2 patches: 196
tokens in the whole prompt: 221
&lt;|im_start|&gt;user
&lt;|vision_start|&gt;&lt;|image_pad|&gt; x 196&lt;|vision_end|&gt;Is there a red vertical bar in this image? Answer yes or no.&lt;|im_end|&gt;
&lt;|im_start|&gt;assistant</code></pre>

```python
def first_token(word):
    return processor.tokenizer(word, add_special_tokens=False).input_ids[0]


@torch.no_grad()
def next_token_logprobs(images, questions):
    inputs = prompts(images, questions)
    logits = vlm(**inputs).logits[:, -1].float()
    return torch.log_softmax(logits, dim=-1)


if device == "cuda":
    logprobs = next_token_logprobs([image], [SEARCH_QUESTIONS["conjunction"]])[0]
    top = torch.topk(logprobs, 5)
    for lp, k in zip(top.values, top.indices):
        print(f"{processor.tokenizer.decode([k])!r:10} {lp.exp().item():.3f}")
    YES = [first_token("Yes"), first_token("yes")]
    NO = [first_token("No"), first_token("no")]
```

<pre class="tfs-printed" markdown="0"><code>&#x27;yes&#x27;      0.630
&#x27;Yes&#x27;      0.370
&#x27; yes&#x27;     0.000
&#x27;YES&#x27;      0.000
&#x27; Yes&#x27;     0.000</code></pre>

```python
def yes_margins(images, question, batch=16):
    margins = []
    for i in range(0, len(images), batch):
        chunk = images[i : i + batch]
        logprobs = next_token_logprobs(chunk, [question] * len(chunk))
        yes = torch.logsumexp(logprobs[:, YES], dim=1)
        no = torch.logsumexp(logprobs[:, NO], dim=1)
        margins.extend((yes - no).tolist())
    return np.array(margins)


def auc(present, absent):
    # how often a target-present display gets a higher yes margin than a target-absent one
    above = (present[:, None] > absent[None, :]).mean()
    ties = (present[:, None] == absent[None, :]).mean()
    return above + 0.5 * ties


def d_prime_from_auc(area, floor=0.005):
    return math.sqrt(2) * norm.ppf(min(max(area, floor), 1 - floor))


if device == "cuda":
    rng = np.random.default_rng(SEED)
    check = [search_display("conjunction", 12, k % 2 == 0, rng)[0] for k in range(8)]
    one_by_one = np.array(
        [yes_margins([im], SEARCH_QUESTIONS["conjunction"])[0] for im in check]
    )
    batched = yes_margins(check, SEARCH_QUESTIONS["conjunction"])
    print("one at a time:", one_by_one.round(2))
    print("in one batch: ", batched.round(2))
```

<pre class="tfs-printed" markdown="0"><code>one at a time: [ 20.11  10.96 -10.37  15.77  -3.07  -7.97  19.56   0.73]
in one batch:  [ 20.14  11.24 -10.53  15.71  -3.16  -8.07  19.68   0.7 ]</code></pre>

```python
MODEL_SIZES = [3, 6, 12, 18, 24, 36, 48]
REPEATS = 4 if SMOKE else 40
if device == "cuda":
    rng = np.random.default_rng(SEED)
    start = time.time()
    rows = []
    for task in TASKS:
        for n in MODEL_SIZES:
            present = [search_display(task, n, True, rng)[0] for _ in range(REPEATS)]
            absent = [search_display(task, n, False, rng)[0] for _ in range(REPEATS)]
            yes_p = yes_margins(present, SEARCH_QUESTIONS[task])
            yes_a = yes_margins(absent, SEARCH_QUESTIONS[task])
            area = auc(yes_p, yes_a)
            hits, false_alarms = (yes_p > 0).mean(), (yes_a > 0).mean()
            rows.append([task, n, area, d_prime_from_auc(area), hits, false_alarms])
    model_search = pd.DataFrame(
        rows, columns=["task", "set size", "AUC", "d'", "hits", "false alarms"]
    )
    shown = len(TASKS) * len(MODEL_SIZES) * 2 * REPEATS
    print(f"{shown} displays in {time.time() - start:.0f} s")
    display(
        table(
            model_search.pivot(index="task", columns="set size", values="AUC")
            .loc[TASKS]
            .round(2)
            .reset_index()
        )
    )
```

<pre class="tfs-printed" markdown="0"><code>1680 displays in 339 s</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">task</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">3</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">6</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">12</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">18</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">24</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">36</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">48</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">feature</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">conjunction</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.98</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.83</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.65</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.72</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">spatial</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.89</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.82</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td></tr></tbody></table></div>

```python
def people_d_prime(task, deadline):
    curve = []
    for n in SIZES:
        rows = search[(search["task"] == task) & (search["set size"] == n)]
        curve.append(d_prime(*rates_by(deadline, rows)))
    return np.array(curve)


FINE = range(300, 2001, 25)
if device == "cuda":
    matches = {}
    for task in TASKS:
        model_curve = model_search[model_search["task"] == task].set_index("set size")["d'"]
        model_curve = model_curve.loc[SIZES].values
        errors = [((people_d_prime(task, d) - model_curve) ** 2).mean() for d in FINE]
        matches[task] = list(FINE)[int(np.argmin(errors))]
        if model_search[model_search["task"] == task]["AUC"].min() > 0.99:
            print(f"{task}: the model is at ceiling at every set size")
        else:
            closest = matches[task]
            print(
                f"{task}: the model's d′ at 3 to 18 items is closest to people "
                f"answering by {closest} ms"
            )
```

<pre class="tfs-printed" markdown="0"><code>feature: the model is at ceiling at every set size
conjunction: the model&#x27;s d′ at 3 to 18 items is closest to people answering by 575 ms
spatial: the model&#x27;s d′ at 3 to 18 items is closest to people answering by 1150 ms</code></pre>

```python
if device == "cuda":
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, task in zip(axes, TASKS):
        rows = model_search[model_search["task"] == task]
        ax.plot(
            rows["set size"], rows["d'"], "o-", color=COLORS["enc"], label=VLM.split("/")[1]
        )
        deadline = matches[task]
        if model_search[model_search["task"] == task]["AUC"].min() <= 0.99:
            label = f"people, answer by {deadline} ms"
            curve = people_d_prime(task, deadline)
            ax.plot(SIZES, curve, "s--", color=COLORS["dec"], label=label)
        ax.plot(
            SIZES,
            people_d_prime(task, 4000),
            "s:",
            color=COLORS["dec"],
            alpha=0.5,
            label="people, no deadline",
        )
        ax.set_title(TASK_NAMES[task], fontsize=9)
        ax.set_xlabel("items on the screen")
        ax.set_xticks(MODEL_SIZES)
    axes[0].set_ylabel("sensitivity d′")
    for ax in axes:
        ax.legend(fontsize=7, loc="upper right")
    plt.tight_layout()
    plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/es/output-08.png" alt="El modelo falla en la búsqueda por conjunción igual que las personas con prisa. Sensibilidad d′ de Qwen3-VL-4B-Instruct, de 3 a 48 elementos, y de las personas, de 3 a 18. En la búsqueda por un rasgo el modelo se mantiene en una línea plana. En la conjunción se hunde ya con doce elementos y va cerca de las personas con un plazo de 575 ms; con el 2 entre varios 5, cerca de las que tienen un plazo de 1150 ms. Sin plazo, las personas quedan muy por encima" loading="lazy">

El modelo encuentra la barra roja entre las verdes sin un solo error, haya en la pantalla 3 elementos o haya 48. La AUC, que es la probabilidad de que una pantalla con objetivo reciba un sí más firme que otra sin él, vale 1,00.

(A d′ le ponemos un tope de 3,64, el valor que corresponde a una AUC de 0,995, para que un resultado perfecto no se vaya al infinito.)

La búsqueda por conjunción empieza casi igual de bien, con una AUC de 0,98 para tres elementos, cae a 0,65 con doce y desde ahí se queda entre 0,60 y 0,72, más cerca de una moneda al aire que de una persona. Con el 2 entre varios 5 ocurre lo mismo, de 1,00 con tres elementos a 0,59 con dieciocho.

Las curvas del modelo encajan con las de las personas que contestan contra el reloj. De 3 a 18 elementos, el plazo que más acerca a las personas al modelo es el de 575 ms en la búsqueda por conjunción y el de 1150 ms en la del 2, contados desde que aparece la pantalla. En la búsqueda por un rasgo de Wolfe las respuestas correctas tardaban en promedio entre 420 y 480 ms, así que en 575 ms cabe la etapa paralela de la visión y muy poco más.

El modelo busca como una persona que ha visto la pantalla y no ha tenido tiempo de recorrerla.

## 6. Adónde mira el modelo
{: id="6-where-the-model-looks"}

La atención de un Transformer deja una huella que se puede leer. En la última posición del prompt, justo cuando el modelo va a decir sí o no, cada cabeza de cada capa reparte su atención entre los 196 tokens de la imagen.

Si esa atención funcionara como el foco de Treisman, se posaría en el objetivo. Si funciona como el mapa de prioridad de la búsqueda guiada, debería favorecer mucho al objetivo que se define con un rasgo y poco al que necesita dos.

Cada token de la imagen cubre 32 × 32 píxeles, y cada barra cae en uno de ellos, así que podemos comparar, capa por capa, la atención que recibe el token del objetivo con la que recibe en promedio el de un distractor. Lo hacemos con 30 pantallas de 24 elementos por cada búsqueda. El código de atención «eager» devuelve de una vez los pesos de las 36 capas.

```python
TOKEN = 32  # pixels per image token: 16-pixel patches merged two by two


def token_of(x, y, columns):
    return int(y // TOKEN) * columns + int(x // TOKEN)


@torch.no_grad()
def attention_to_image(image, question):
    inputs = prompts([image], [question])
    outputs = vlm(**inputs, output_attentions=True)
    where = (inputs["input_ids"][0] == vlm.config.image_token_id).nonzero()[:, 0]
    columns = inputs["image_grid_thw"][0, 2].item() // 2
    # for every layer: how the last position spreads its attention over the image tokens
    per_layer = torch.stack(
        [a[0, :, -1, where].float().mean(0) for a in outputs.attentions]
    )
    return per_layer.cpu().numpy(), columns


if device == "cuda":
    rng = np.random.default_rng(SEED + 1)
    looks = []
    trials = 3 if SMOKE else 30
    for task in ["feature", "conjunction"]:
        for _ in range(trials):
            image, centres = search_display(task, 24, True, rng)
            per_layer, columns = attention_to_image(image, SEARCH_QUESTIONS[task])
            target = token_of(*centres[0], columns)
            others = [token_of(x, y, columns) for x, y in centres[1:]]
            # attention on the target's token and on the average distractor's token
            looks.append(
                {
                    "task": task,
                    "target": per_layer[:, target],
                    "target xy": centres[0],
                    "other": per_layer[:, others].mean(axis=1),
                    "map": per_layer,
                    "image": image,
                }
            )
    layers = len(looks[0]["target"])
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for task, colour in [("feature", COLORS["data"]), ("conjunction", COLORS["att"])]:
        target = np.mean([look["target"] for look in looks if look["task"] == task], axis=0)
        other = np.mean([look["other"] for look in looks if look["task"] == task], axis=0)
        ax.plot(
            range(1, layers + 1),
            np.log2(target / other),
            "o-",
            color=colour,
            ms=3,
            label=task,
        )
    ax.axhline(0, color=COLORS["line"], lw=0.8)
    ax.set_xlabel("layer of the language model")
    ax.set_ylabel("log2 of target / distractor attention")
    ax.set_title(
        "How much more the answer looks at the target than at a distractor", fontsize=10
    )
    ax.legend(fontsize=8)
    plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/es/output-09.png" alt="Cuánta más atención recibe el objetivo que un distractor, capa por capa. En el eje vertical, el logaritmo en base 2 de la relación entre las dos. En la búsqueda por un rasgo la ventaja crece a partir de la capa 16, más o menos, y tiene un pico en la 24, por encima de 5; en la conjunción ronda el cero y solo pasa de 1 en las capas 24 y 25" loading="lazy">

```python
if device == "cuda":
    target = np.mean(
        [look["target"] for look in looks if look["task"] == "feature"], axis=0
    )
    other = np.mean([look["other"] for look in looks if look["task"] == "feature"], axis=0)
    best_layer = int(np.argmax(target / other))  # where the feature target stands out most
    feature_ratio = target[best_layer] / other[best_layer]
    print(
        f"layer {best_layer + 1}: the feature target gets {feature_ratio:.0f} times the "
        "attention of an average distractor"
    )
    conj_target = np.mean(
        [lk["target"] for lk in looks if lk["task"] == "conjunction"], axis=0
    )
    conj_other = np.mean(
        [lk["other"] for lk in looks if lk["task"] == "conjunction"], axis=0
    )
    ratio = conj_target[best_layer] / conj_other[best_layer]
    print(f"           the conjunction target gets {ratio:.1f} times")
```

<pre class="tfs-printed" markdown="0"><code>layer 24: the feature target gets 44 times the attention of an average distractor
           the conjunction target gets 2.5 times</code></pre>

```python
def around_target(look, layer, reach=3):
    # the attention on the tokens around the target, the target in the middle
    grid = look["map"][layer].reshape(-1, columns)
    x, y = look["target xy"]
    row, col = int(y // TOKEN), int(x // TOKEN)
    patch = np.full((2 * reach + 1, 2 * reach + 1), np.nan)
    for dr in range(-reach, reach + 1):
        for dc in range(-reach, reach + 1):
            if 0 <= row + dr < grid.shape[0] and 0 <= col + dc < grid.shape[1]:
                patch[dr + reach, dc + reach] = grid[row + dr, col + dc]
    return patch / np.nanmean(grid)  # 1 is the average image token


if device == "cuda":
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), layout="constrained")
    for k, task in enumerate(["feature", "conjunction"]):
        group = [look for look in looks if look["task"] == task]
        # a typical display: the one whose target gets the median share at this layer
        shares = [look["target"][best_layer] / look["other"][best_layer] for look in group]
        look = group[int(np.argsort(shares)[len(shares) // 2])]
        grid = look["map"][best_layer].reshape(-1, columns)
        heat = np.kron(grid / grid.max(), np.ones((TOKEN, TOKEN)))  # one square per token
        glow = np.zeros(heat.shape + (4,))
        glow[..., :3] = matplotlib.colors.to_rgb(COLORS["att"])
        glow[..., 3] = 0.85 * heat  # the more attention, the less transparent
        axes[k].imshow(look["image"])
        axes[k].imshow(glow)
        x, y = look["target xy"]
        axes[k].add_patch(plt.Circle((x, y), 24, fill=False, color=COLORS["dec"], lw=1.5))
        axes[k].set_title(f"a typical {task} display", fontsize=9)
        average = np.nanmean([around_target(look, best_layer) for look in group], axis=0)
        shown = axes[k + 2].imshow(average, cmap="magma", vmin=0, vmax=8)
        middle = average.shape[0] // 2
        box = plt.Rectangle(
            (middle - 0.5, middle - 0.5), 1, 1, fill=False, color=COLORS["dec"], lw=1.5
        )
        axes[k + 2].add_patch(box)
        axes[k + 2].set_title(f"{task}, around the target", fontsize=9)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(shown, ax=list(axes[2:]), shrink=0.9, label="× an average token")
    plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/es/output-10.png" alt="La atención del modelo sobre la pantalla y alrededor del objetivo. A la izquierda, una pantalla típica de la búsqueda por un rasgo y otra de la conjunción, con el objetivo dentro de un círculo; los tokens con más atención, en violeta, caen en el fondo vacío. A la derecha, la atención que reciben los tokens que rodean al objetivo, medida en veces la atención media: con un rasgo hay un centro brillante; con la conjunción el centro queda oscuro y destacan dos tokens sueltos, lejos de él" loading="lazy">

En las primeras capas, y en las dos búsquedas, el modelo apenas distingue el objetivo de los distractores. Cuando basta un rasgo, la preferencia va creciendo desde la capa 16, más o menos, y llega a su máximo en la 24 de 36, donde la barra roja recibe 44 veces la atención que recibe en promedio una verde.

Cuando hace falta la conjunción, el objetivo recibe en esa capa 2,5 veces la atención de un distractor medio, otro tanto en la siguiente y menos en todas las demás. El promedio de las 30 pantallas lo muestra con claridad. Alrededor de un objetivo definido por un rasgo hay un centro brillante, y alrededor de uno definido por una conjunción, nada en particular.

Pantalla por pantalla, la imagen es más confusa. Buena parte de la atención se va a unos pocos tokens de fondo vacío, que los Transformers usan como borrador; en los Transformers de visión los describieron Timothée Darcet y sus colegas<sup class="cite">[<a href="#ref-10" id="cite-11" data-ref="10" aria-label="Referencia 10: Darcet, T., Oquab, M., Mairal, J., &amp; Bojanowski, P. (2024). Vision transformers need registers. ICLR 2024.">10</a>]</sup>. Para la búsqueda, lo importante es cómo se reparte el resto entre las barras.

Esta atención se comporta como la etapa paralela de la búsqueda guiada, y pone las dos búsquedas en el mismo orden. Con un rasgo que basta para separarlo del resto, el objetivo saca mucha ventaja. Con una conjunción, de la que cada distractor ya tiene la mitad, saca poca. Es lo mismo que salió del ajuste a las personas, 4,5 unidades de ruido en un caso y 0,59 en el otro.

A las personas les sirve hasta un mapa de prioridad débil, porque después vienen las visitas en serie, que comprueban los elementos de uno en uno. Al modelo se le pide un solo sí o no, sin visitas, y una ventaja pequeña se convierte en una respuesta poco firme.

## 7. Cuántos puntos hay
{: id="7-how-many-dots"}

En 1871 el economista William Stanley Jevons se dedicó a tirar puñados de frijoles negros en una caja, echarles una ojeada y decir en voz alta cuántos había. Lo hizo 1027 veces. Con tres o cuatro frijoles no falló nunca; con cinco falló el 5% de las veces, y a partir de ahí los errores fueron en aumento<sup class="cite">[<a href="#ref-11" id="cite-12" data-ref="11" aria-label="Referencia 11: Jevons, W. S. (1871). The power of numerical discrimination. Nature, 3(67), 281–282.">11</a>]</sup>.

Casi ochenta años después E. L. Kaufman y sus colegas le pusieron nombre al rango en el que contamos sin esfuerzo, *subitización*, del latín *subitus*, repentino<sup class="cite">[<a href="#ref-12" id="cite-13" data-ref="12" aria-label="Referencia 12: Kaufman, E. L., Lord, M. W., Reese, T. W., &amp; Volkmann, J. (1949). The discrimination of visual number. American Journal of Psychology, 62(4), 498–525.">12</a>]</sup>. La gente capta de un vistazo hasta unos cuatro objetos, y si hay más los calcula a ojo, con errores que crecen con la cantidad.

Los modelos de visión y lenguaje tienen fama de contar mal, y Campbell y sus colegas vieron que la precisión de los suyos se hundía por encima de cinco objetos. Samuel Cheyette y Steven Piantadosi hicieron la medición en personas, con el tiempo controlado.

Los participantes veían entre 1 y 15 puntos durante 40, 80, 160, 320 o 640 ms, después una máscara de ruido, y tecleaban cuántos habían visto<sup class="cite">[<a href="#ref-13" id="cite-14" data-ref="13" aria-label="Referencia 13: Cheyette, S. J., &amp; Piantadosi, S. T. (2020). A unified account of numerosity perception. Nature Human Behaviour, 4(12), 1265–1272. Data: OSF.">13</a>]</sup>.

Los ensayos están en el repositorio OSF, sin licencia, de modo que el notebook los descarga y muestra solo resúmenes. El archivo tiene una fila por punto; nos quedamos con una por ensayo.

```python
columns = ["uniqueid", "cond", "trial_id", "exp_dur", "n_shown", "n_guess"]
path = fetch("https://osf.io/download/2r96z/", "numerosity.csv")
dots = pd.read_csv(path, usecols=columns)
trials = dots.drop_duplicates(["uniqueid", "trial_id"])  # the file has one row per dot
timed = trials[trials["cond"] == "DURATION"]
exposures = sorted(int(t) for t in timed["exp_dur"].unique())
people = timed["uniqueid"].nunique()
print(f"{people} people, {len(timed):,} trials, exposures {exposures} ms")
exact = timed["n_guess"] == timed["n_shown"]
people_count = exact.groupby([timed["exp_dur"], timed["n_shown"]]).mean().unstack("exp_dur")
EXPOSURES = list(people_count.columns)
fig, ax = plt.subplots(figsize=(7.6, 3.8))
for exposure, alpha in zip(EXPOSURES, [0.25, 0.4, 0.6, 0.8, 1.0]):
    ax.plot(
        people_count.index,
        people_count[exposure] * 100,
        "o-",
        color=COLORS["dec"],
        alpha=alpha,
        label=f"{exposure} ms",
    )
ax.set_xlabel("dots shown")
ax.set_ylabel("exact answers, %")
ax.set_xticks(range(1, 16))
ax.legend(fontsize=8, title="dots visible for", title_fontsize=8)
ax.set_title("People count small sets at a glance and estimate the rest", fontsize=10)
plt.show()
table((people_count * 100).round(0).astype(int).reset_index())
```

<pre class="tfs-printed" markdown="0"><code>379 people, 52,995 trials, exposures [40, 80, 160, 320, 640] ms</code></pre>

<img class="tfs-output" src="/assets/posts/cog/05/es/output-11.png" alt="La gente cuenta unos pocos puntos de un vistazo y el resto lo calcula a ojo. Porcentaje de respuestas exactas con entre 1 y 15 puntos, visibles durante 40, 80, 160, 320 o 640 ms. Con 640 ms la curva se mantiene por encima del 90% hasta cuatro puntos y después cae deprisa; cuanto más corta la exposición, más abajo queda, y con 40 ms ni siquiera un solo punto llega al 70%" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">n_shown</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">40</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">80</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">160</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">320</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">640</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">68</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">86</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">94</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">96</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">63</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">86</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">93</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">96</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">51</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">78</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">94</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">97</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">63</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">75</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">87</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">94</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">45</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">74</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">84</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">68</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">53</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">45</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17</td></tr></tbody></table></div>

Con 640 ms la gente cuenta casi sin error hasta cuatro puntos, con entre un 94 y un 97% de aciertos. Con cinco baja al 84% y con seis, al 68%. De once en adelante, dar con el número exacto es cuestión de suerte, y ocurre entre el 11 y el 19% de las veces.

Si se acorta la exposición, el rango se reduce por arriba. Con 320 ms todavía se cuentan bien cuatro puntos (el 87% de las veces); con 160 ms, tres (el 90%), y con 80 ms, dos (el 86%). Con 40 ms, hasta un único punto da problemas, y se cuenta bien solo el 68% de las veces.

Para Cheyette y Piantadosi, el rango de la subitización «responde con flexibilidad a la cantidad de información visual disponible».

El modelo recibe la misma tarea, entre 1 y 15 puntos sobre un fondo gris y la pregunta «¿Cuántos puntos hay en esta imagen?».

Campbell y sus colegas encontraron que a sus modelos les costaba menos contar cuando cada objeto tenía un color distinto. Por eso dibujamos los puntos de dos maneras, todos oscuros y en ocho colores, con 20 imágenes de cada clase para cada número, y leemos las respuestas cortas del modelo.

```python
# the eight colours of the letter study in section 8: tab10 without grey and olive
PALETTE = {
    "blue": "#1f77b4",
    "orange": "#ff7f0e",
    "green": "#2ca02c",
    "red": "#d62728",
    "purple": "#9467bd",
    "brown": "#8c564b",
    "pink": "#e377c2",
    "cyan": "#17becf",
}


def dot_display(n, rng, coloured=False):
    image = Image.new("RGB", (448, 448), (128, 128, 128))
    draw = ImageDraw.Draw(image)
    step = 448 / 8
    for k in rng.choice(64, n, replace=False):
        row, col = divmod(int(k), 8)
        x = (col + 0.5) * step + rng.uniform(-12, 12)
        y = (row + 0.5) * step + rng.uniform(-12, 12)
        r = rng.uniform(7, 13)
        colour = list(PALETTE.values())[rng.integers(8)] if coloured else (26, 26, 26)
        draw.ellipse([x - r, y - r, x + r, y + r], fill=colour)
    return image


@torch.no_grad()
def short_answers(images, question, batch=16, tokens=4):
    answers = []
    for i in range(0, len(images), batch):
        chunk = images[i : i + batch]
        inputs = prompts(chunk, [question] * len(chunk))
        out = vlm.generate(**inputs, max_new_tokens=tokens, do_sample=False)
        new = out[:, inputs["input_ids"].shape[1] :]
        answers.extend(processor.tokenizer.batch_decode(new, skip_special_tokens=True))
    return answers


def as_number(answer):
    digits = "".join(ch for ch in answer if ch.isdigit())
    return int(digits) if digits else -1


COUNT_QUESTION = "How many dots are in this image? Answer with a number."
if device == "cuda":
    rng = np.random.default_rng(SEED + 2)
    rows = []
    repeats = 2 if SMOKE else 20
    for coloured in [False, True]:
        for n in range(1, 16):
            images = [dot_display(n, rng, coloured) for _ in range(repeats)]
            for answer in short_answers(images, COUNT_QUESTION):
                rows.append([coloured, n, as_number(answer)])
    model_count = pd.DataFrame(rows, columns=["coloured", "dots", "answer"])
    model_exact = (
        (model_count["answer"] == model_count["dots"])
        .groupby([model_count["coloured"], model_count["dots"]])
        .mean()
        .unstack("coloured")
    )
    errors = []
    for exposure in EXPOSURES:
        errors.append(((people_count[exposure] - model_exact[False]) ** 2).mean())
    closest = EXPOSURES[int(np.argmin(errors))]
    print(
        f"the model's exact answers are closest to people who saw the dots for {closest} ms"
    )
```

<pre class="tfs-printed" markdown="0"><code>the model&#x27;s exact answers are closest to people who saw the dots for 640 ms</code></pre>

```python
if device == "cuda":
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, coloured in zip(axes, [False, True]):
        for exposure, alpha in zip(EXPOSURES, [0.2, 0.3, 0.45, 0.6, 0.8]):
            ax.plot(
                people_count.index,
                people_count[exposure] * 100,
                "-",
                color=COLORS["dec"],
                alpha=alpha,
                lw=1.2,
            )
        ax.plot(
            model_exact.index,
            model_exact[coloured] * 100,
            "o-",
            color=COLORS["enc"],
            label=VLM.split("/")[1],
        )
        ax.plot([], [], "-", color=COLORS["dec"], label="people, 40 to 640 ms")
        ax.set_xlabel("dots shown")
        ax.set_xticks(range(1, 16))
        ax.set_title("dark dots" if not coloured else "dots in eight colours", fontsize=10)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("exact answers, %")
    plt.tight_layout()
    plt.show()
    for coloured, label in [(False, "dark"), (True, "coloured")]:
        group = model_count[model_count["coloured"] == coloured]
        for low, high in [(1, 6), (7, 15)]:
            rows = group[(group["dots"] >= low) & (group["dots"] <= high)]
            exact = (rows["answer"] == rows["dots"]).mean()
            print(f"{low} to {high} {label} dots: {exact:.0%} exact")
    dark = model_count[~model_count["coloured"]]
    for n in [9, 11, 12, 13, 14]:
        common = dark[dark["dots"] == n]["answer"].value_counts().head(3).to_dict()
        print(f"{n} dark dots, the model's most common answers: {common}")
```

<img class="tfs-output" src="/assets/posts/cog/05/es/output-12.png" alt="Hasta seis puntos el modelo cuenta casi sin error, y luego acierta unos números y falla otros. A la izquierda, puntos oscuros; a la derecha, puntos de ocho colores. La línea de Qwen3-VL-4B-Instruct va casi siempre más alta que las curvas de las personas, cae a cero con 11 puntos y tiene picos con 10 y con 15; las de las personas bajan poco a poco" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>1 to 6 dark dots: 99% exact
7 to 15 dark dots: 44% exact
1 to 6 coloured dots: 98% exact
7 to 15 coloured dots: 59% exact
9 dark dots, the model&#x27;s most common answers: {8: 10, 9: 7, 10: 3}
11 dark dots, the model&#x27;s most common answers: {10: 17, 12: 2, 13: 1}
12 dark dots, the model&#x27;s most common answers: {13: 11, 12: 4, 14: 3}
13 dark dots, the model&#x27;s most common answers: {14: 13, 13: 4, 15: 2}
14 dark dots, the model&#x27;s most common answers: {15: 12, 14: 6, 16: 1}</code></pre>

Hasta seis puntos el modelo es casi perfecto, con un 99% de respuestas exactas para los oscuros y un 98% para los de colores, mejor que las personas con cualquier exposición. Más allá de seis calcula a ojo, y en sus cálculos hay números favoritos.

Con once puntos oscuros dice «diez» 17 veces de 20, entre doce y catorce suele decir uno de más, y con diez y con quince acierta mucho más a menudo que con los números vecinos.

El color ayuda, como habían visto Campbell y sus colegas. De 7 a 15 puntos las respuestas exactas suben del 44% con los oscuros al 59% con los de colores.

Por respuestas exactas, el modelo se parece sobre todo a las personas que vieron los puntos durante 640 ms, la exposición más larga del estudio. Sus errores, en cambio, siguen otro patrón. Los números redondos atraen sus estimaciones, mientras que las de las personas solo se dispersan más a medida que crece la cantidad.

## 8. Conjunciones ilusorias
{: id="8-illusory-conjunctions"}

Anne Treisman y Hilary Schmidt mostraban durante un instante una fila de letras de colores entre dos dígitos negros, y lo primero que preguntaban eran los dígitos ([Treisman y Schmidt, 1982](https://doi.org/10.1016/0010-0285(82)90006-8)).

Los dígitos retenían la atención, la fila duraba muy poco, y cuando la gente pasaba a describir las letras, a menudo atribuía a una letra el color de la vecina. A esos errores los llamaron conjunciones ilusorias. La gente había visto los rasgos, pero los había unido mal.

Cuarenta años más tarde Lukas Gunschera y sus colegas repitieron la tarea en línea con 200 hombres, dentro de un estudio sobre la psicopatía (los rasgos psicopáticos resultaron no tener nada que ver), y publicaron los datos en OSF con licencia CC BY 4.0<sup class="cite">[<a href="#ref-14" id="cite-15" data-ref="14" aria-label="Referencia 14: Gunschera, L. J., Verschuere, B., Murphy, R. A., Temple-McCune, A., Dutton, K., &amp; Fox, E. (2023). No impaired integration in psychopathy: evidence from an illusory conjunction paradigm. Personality Disorders: Theory, Research, and Treatment, 14(5), 479–489. Data: OSF, CC BY 4.0.">14</a>]</sup>.

Primero aparecía una cruz durante 250 ms y luego, durante 150 ms, una fila como 7 H X T 4, con tres letras en tres de ocho colores posibles. Una era la letra buscada, X o N, y las otras se elegían entre H, S, T y O. La persona tecleaba los dos dígitos y después marcaba con un clic el color de la letra buscada.

```python
path = fetch("https://osf.io/download/vs8qw/", "conjunctions.csv")
raw = pd.read_csv(path, low_memory=False)
flashes = raw[raw["blockcode"].astype(str).str.startswith("ICT")]
flashes = flashes[flashes["trialcode"] == "colorResponse"]
# the response buttons follow the order of PALETTE
button = flashes["colorResponse"].str.replace("shape", "").astype(int)
answer = button.map(lambda k: list(PALETTE.values())[k - 1])
others = (answer == flashes["d1_color"]) | (answer == flashes["d2_color"])
people_letters = pd.DataFrame(
    {
        "person": flashes["subject"],
        "right colour": answer == flashes["t_color"],
        "another letter's colour": others,
        "a colour not on the screen": (answer != flashes["t_color"]) & ~others,
    }
)
print(
    f"{people_letters['person'].nunique()} people, {len(people_letters):,} flashes of "
    f"{flashes['targetDuration'].iloc[0]} ms"
)
digits_right = (flashes["digitResponse"] == flashes["correctdigit"]).mean()
print(f"both digits right on {digits_right:.0%} of trials")
table(
    people_letters.drop(columns="person")
    .mean()
    .mul(100)
    .round(1)
    .rename("% of answers")
    .reset_index()
    .rename(columns={"index": "answer"})
)
```

<pre class="tfs-printed" markdown="0"><code>200 people, 20,000 flashes of 150 ms
both digits right on 90% of trials</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">answer</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">% of answers</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">right colour</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50.80</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">another letter&#x27;s colour</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">a colour not on the screen</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22.80</td></tr></tbody></table></div>

```python
def mixture_from_rates(right, others, absent, colours, distractors):
    # right, others, absent: shares of answers; the model: knows (a), swaps (b), guesses (g)
    per_colour_guess = absent / (colours - 1 - distractors)
    guess = per_colour_guess * colours
    swap = others - distractors * per_colour_guess
    know = right - per_colour_guess
    return know, swap, guess


people_shares = people_letters.drop(columns="person").mean()
people_other = people_shares["another letter's colour"]
errors = people_other + people_shares["a colour not on the screen"]
print(
    f"of the wrong answers, {people_other / errors:.0%} are another letter's colour; "
    f"a blind guess would give {2 / 7:.0%}"
)
know, swap, guess = mixture_from_rates(*people_shares.values, colours=8, distractors=2)
print(
    f"people after 150 ms: know the colour {know:.1%}, take another letter's {swap:.1%}, "
    f"guess {guess:.1%}"
)
```

<pre class="tfs-printed" markdown="0"><code>of the wrong answers, 54% are another letter&#x27;s colour; a blind guess would give 29%
people after 150 ms: know the colour 46.3%, take another letter&#x27;s 17.3%, guess 36.5%</code></pre>

La gente se equivoca la mitad de las veces. Si contestara al azar, el 29% de los errores, 2 de cada 7, coincidiría con el color de una de las otras dos letras; aquí coincide el 54%.

La proporción de cada clase de respuesta se obtiene con una versión discreta del modelo de mezclas que Paul Bays y sus colegas ajustaron a la memoria del color (sección 9), que aquí se resuelve con una fórmula cerrada. Con probabilidad $$\alpha$$ la persona sabe el color, con $$\beta$$ da el de otra letra y con $$\gamma$$ elige al azar entre los ocho.

Entonces el color correcto sale con probabilidad $$\alpha+\gamma/8$$, el de cada una de las otras letras con $$\beta/2+\gamma/8$$ y cada color ausente con $$\gamma/8$$. Son tres ecuaciones, y de ellas salen las tres proporciones.

Tras 150 ms la gente sabe el color el 46% de las veces; en otro 17% atribuye a la letra buscada el color de otra, y en el resto contesta al azar.

Ahora, el modelo. Dibujamos filas como las que vieron los participantes de Gunschera, sobre el mismo gris claro y con los mismos ocho colores, y preguntamos «¿De qué color es la letra X?», con la lista de los ocho nombres.

El primer token de la respuesta da una probabilidad para cada nombre, así que con cada fila vemos cómo reparte el modelo sus preferencias entre los ocho colores, y eso es lo que promediamos.

Variamos dos cosas que en el estudio de Gunschera eran fijas. Una es el número de letras, 3, 5 o 7. La otra es la distancia entre letras vecinas, que va de 48 píxeles a 12, con letras cada vez más pequeñas para que quepan. Un token de la imagen mide 32 píxeles de ancho, de modo que por debajo de esa distancia caen dos o tres letras en el mismo token.

```python
from matplotlib import font_manager
from PIL import ImageFont

FONT = font_manager.findfont("DejaVu Sans:bold")
TARGETS, OTHER_LETTERS = ["X", "N"], list("HSTOKL")


def letter_string(n, spacing, rng):
    target = TARGETS[rng.integers(2)]
    letters = [target] + list(rng.choice(OTHER_LETTERS, n - 1, replace=False))
    order = rng.permutation(n)
    letters = [letters[i] for i in order]
    colours = list(rng.choice(list(PALETTE), n, replace=False))
    digits = [str(d) for d in rng.integers(1, 10, 2)]
    image = Image.new("RGB", (448, 224), "#fafaf9")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(FONT, int(round(spacing * 1.15)))
    marks = [(digits[0], "#000000")]
    marks += [(letter, PALETTE[c]) for letter, c in zip(letters, colours)]
    marks += [(digits[1], "#000000")]
    x = 224 - spacing * (len(marks) - 1) / 2
    for mark, colour in marks:
        draw.text((x, 112), mark, fill=colour, font=font, anchor="mm")
        x += spacing
    where = letters.index(target)
    rest = [c for i, c in enumerate(colours) if i != where]
    return image, target, colours[where], rest


rng = np.random.default_rng(SEED)
fig, axes = plt.subplots(1, 3, figsize=(10, 1.9))
for ax, (n, spacing) in zip(axes, [(3, 48), (5, 24), (7, 16)]):
    image, target, colour, rest = letter_string(n, spacing, rng)
    ax.imshow(image)
    ax.set_title(f"{n} letters, {spacing} px apart; {target} is {colour}", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/es/output-13.png" alt="Tres de las filas de letras que ve el modelo. Con tres letras a 48 píxeles, la X es azul; con cinco a 24 píxeles, la N es morada; con siete a 16 píxeles, la N es cian. Cada fila va entre dos dígitos negros, y cuanto más juntas están las letras, más pequeñas son" loading="lazy">

```python
NAMES = list(PALETTE)
ANSWER_COLOURS = "Answer with one word: " + ", ".join(NAMES[:-1]) + " or " + NAMES[-1] + "."
if device == "cuda":
    COLOUR_TOKENS = [first_token(name) for name in NAMES]
    print("first tokens:", [processor.tokenizer.decode([t]) for t in COLOUR_TOKENS])
    assert len(set(COLOUR_TOKENS)) == len(NAMES)  # each colour starts with its own token


def colour_probabilities(images, questions, batch=16):
    out = []
    for i in range(0, len(images), batch):
        logprobs = next_token_logprobs(images[i : i + batch], questions[i : i + batch])
        out.append(torch.softmax(logprobs[:, COLOUR_TOKENS], dim=1).cpu().numpy())
    return np.concatenate(out)


def answer_shares(probabilities, right, rest):
    # the model's probability for the right colour, the other items' colours and the rest
    shares = []
    for p, colour, others in zip(probabilities, right, rest):
        k = NAMES.index(colour)
        on_screen = [NAMES.index(c) for c in others]
        shares.append([p[k], p[on_screen].sum(), 1 - p[k] - p[on_screen].sum()])
    return np.array(shares).mean(axis=0)


SPACINGS = [12, 16, 24, 32, 48]
if device == "cuda":
    rng = np.random.default_rng(SEED + 3)
    rows = []
    repeats = 4 if SMOKE else 40
    for n in [3, 5, 7]:
        for spacing in SPACINGS:
            if (n + 2) * spacing > 440:
                continue  # the string wouldn't fit the picture
            strings = [letter_string(n, spacing, rng) for _ in range(repeats)]
            questions = [
                f"What colour is the letter {s[1]}? {ANSWER_COLOURS}" for s in strings
            ]
            p = colour_probabilities([s[0] for s in strings], questions)
            right, others, absent = answer_shares(
                p, [s[2] for s in strings], [s[3] for s in strings]
            )
            rows.append([n, spacing, right, others, absent])
    columns = [
        "letters",
        "spacing",
        "right colour",
        "another letter's",
        "not on the screen",
    ]
    model_letters = pd.DataFrame(rows, columns=columns)
    display(table(model_letters.round(3)))
```

<pre class="tfs-printed" markdown="0"><code>first tokens: [&#x27;blue&#x27;, &#x27;orange&#x27;, &#x27;green&#x27;, &#x27;red&#x27;, &#x27;purple&#x27;, &#x27;brown&#x27;, &#x27;pink&#x27;, &#x27;cyan&#x27;]</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">letters</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spacing</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">right colour</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">another letter&#x27;s</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">not on the screen</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.11</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.35</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.09</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.84</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.02</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.04</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.99</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.37</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.04</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.09</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.83</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.89</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.19</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.09</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.46</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.88</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.98</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.02</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr></tbody></table></div>

```python
if device == "cuda":
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    for n, alpha in zip([3, 5, 7], [0.45, 0.7, 1.0]):
        rows = model_letters[model_letters["letters"] == n]
        ax.plot(
            rows["spacing"],
            rows["another letter's"] * 100,
            "o-",
            color=COLORS["enc"],
            alpha=alpha,
            label=f"{VLM.split('/')[1]}, {n} letters",
        )
    ax.axhline(
        people_other * 100,
        color=COLORS["dec"],
        ls="--",
        lw=1.2,
        label="people, 3 letters flashed for 150 ms",
    )
    ax.axvline(TOKEN, color=COLORS["line"], lw=0.8)
    ax.text(
        TOKEN + 0.6,
        ax.get_ylim()[1] * 0.92,
        "one image token",
        fontsize=8,
        color=COLORS["muted"],
    )
    ax.set_xlabel("distance between neighbouring letters, pixels")
    ax.set_ylabel("answers with another letter's colour, %")
    ax.set_xticks(SPACINGS)
    ax.legend(fontsize=8)
    plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/es/output-14.png" alt="Cuanto más juntas están las letras, más veces responde el modelo con el color de otra. Con 12 píxeles entre vecinas, el 38% con tres letras, el 59% con cinco y el 71% con siete; a 32 píxeles, el ancho de un token de la imagen, un 10% o menos, y a 48, casi cero. La línea roja discontinua marca el 26% de las personas, que vieron tres letras durante 150 ms" loading="lazy">

Con las letras a 48 píxeles, una por token, el modelo da el color correcto el 99% de las veces o más, sea cual sea el número de letras. Al acercarlas empieza a hacer lo que hacían los participantes de Treisman.

A 12 píxeles cada token reúne dos o tres letras. Con tres letras en la fila, el modelo pone el 38% de su probabilidad en los colores de las otras dos y el 11% en los cinco que no están. Eso es un 19% por cada color de otra letra y un 2% por cada color ausente, muy lejos del reparto uniforme que daría contestar al azar. Son conjunciones ilusorias.

Con más letras crece la probabilidad que va a los colores de las demás, el 59% con cinco y el 71% con siete, aunque con siete solo queda un color ausente, de manera que ese caso dice poco sobre el origen de los errores.

Todas las curvas caen con fuerza hasta que hay más o menos una letra por token, y más allá rozan el cero. A 12 píxeles las letras miden solo 14 píxeles de alto, y es posible que algunos errores se deban a que el modelo ni siquiera encuentra la X.

Las personas cometen el mismo tipo de error por un motivo parecido. Asher Cohen y Richard Ivry mostraron durante un instante dos letras de colores fuera del foco de la atención y encontraron conjunciones ilusorias «solo si las letras estaban a menos de 1 grado una de otra»; dentro del foco, la distancia daba igual<sup class="cite">[<a href="#ref-15" id="cite-16" data-ref="15" aria-label="Referencia 15: Cohen, A., &amp; Ivry, R. (1989). Illusory conjunctions inside and outside the focus of attention. Journal of Experimental Psychology: Human Perception and Performance, 15(4), 650–663.">15</a>]</sup>.

Según su explicación, donde no llega la atención los rasgos se registran con una información muy imprecisa sobre el lugar que ocupan. En un modelo de visión y lenguaje, esa localización imprecisa es el token de la imagen. Dos letras en un mismo token se vuelven un solo vector, una mezcla de dos colores y dos formas, y nada de lo que viene después en este modelo vuelve a separarlas.

La misma pregunta vale para las figuras, esta vez con el otro procedimiento de Treisman, la descripción libre de todo lo que hay en la pantalla. Usaremos ocho formas en ocho colores, dibujadas grandes en una cuadrícula de 4 × 4 o pequeñas en una de 8 × 8.

```python
SHAPE_NAMES = [
    "circle",
    "square",
    "triangle",
    "star",
    "diamond",
    "hexagon",
    "cross",
    "heart",
]


def polygon(cx, cy, r, points, start=-math.pi / 2, inner=None):
    corners = []
    steps = points * 2 if inner else points
    for k in range(steps):
        a = start + 2 * math.pi * k / steps
        radius = inner * r if inner and k % 2 else r
        corners.append((cx + radius * math.cos(a), cy + radius * math.sin(a)))
    return corners


def draw_shape(draw, x, y, kind, colour, r):
    if kind == "circle":
        draw.ellipse([x - r, y - r, x + r, y + r], fill=colour)
    elif kind == "square":
        draw.rectangle(
            [x - 0.85 * r, y - 0.85 * r, x + 0.85 * r, y + 0.85 * r], fill=colour
        )
    elif kind == "triangle":
        draw.polygon(polygon(x, y + 0.2 * r, 1.1 * r, 3), fill=colour)
    elif kind == "star":
        draw.polygon(polygon(x, y, 1.1 * r, 5, inner=0.45), fill=colour)
    elif kind == "diamond":
        draw.polygon(
            [(x, y - r), (x + 0.75 * r, y), (x, y + r), (x - 0.75 * r, y)], fill=colour
        )
    elif kind == "hexagon":
        draw.polygon(polygon(x, y, r, 6, start=0), fill=colour)
    elif kind == "cross":
        t = 0.38 * r
        draw.rectangle([x - r, y - t, x + r, y + t], fill=colour)
        draw.rectangle([x - t, y - r, x + t, y + r], fill=colour)
    else:  # a heart: two circles and a triangle
        a = 0.55 * r
        draw.ellipse([x - 2 * a, y - 1.6 * a, x, y + 0.4 * a], fill=colour)
        draw.ellipse([x, y - 1.6 * a, x + 2 * a, y + 0.4 * a], fill=colour)
        draw.polygon(
            [(x - 1.95 * a, y - 0.3 * a), (x + 1.95 * a, y - 0.3 * a), (x, y + 1.9 * a)],
            fill=colour,
        )


def scene(objects, rng, grid, r):
    image = Image.new("RGB", (448, 448), "white")
    draw = ImageDraw.Draw(image)
    step = 448 / grid
    for (colour, kind), k in zip(
        objects, rng.choice(grid * grid, len(objects), replace=False)
    ):
        row, col = divmod(int(k), grid)
        x = (col + 0.5) * step + rng.uniform(-(step / 2 - r - 3), step / 2 - r - 3)
        y = (row + 0.5) * step + rng.uniform(-(step / 2 - r - 3), step / 2 - r - 3)
        draw_shape(draw, x, y, kind, PALETTE[colour], r)
    return image


rng = np.random.default_rng(SEED)
fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
for ax, (grid, r) in zip(axes, [(4, 22), (8, 11)]):
    objects = list(
        zip(rng.choice(NAMES, 6, replace=False), rng.choice(SHAPE_NAMES, 6, replace=False))
    )
    ax.imshow(scene(objects, rng, grid, r))
    ax.set_title(
        "large, on a 4 x 4 grid" if grid == 4 else "small, on an 8 x 8 grid", fontsize=10
    )
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/es/output-15.png" alt="Las figuras de colores, grandes y pequeñas. A la izquierda, en una cuadrícula de 4 × 4, un hexágono rosa, un corazón rojo, un triángulo azul, una cruz verde, una estrella cian y un rombo morado; a la derecha, más pequeñas, en una de 8 × 8, un hexágono naranja, un círculo rosa, una estrella roja, un corazón marrón, una cruz cian y un cuadrado verde" loading="lazy">

Empezamos por la descripción libre, con escenas de 4, 6 y 8 figuras grandes repartidas por la imagen. Los colores y las formas se eligen al azar, de modo que a menudo varios objetos comparten color o forma. En esas condiciones, los modelos de Campbell cometían la mayoría de sus errores.

El modelo enumera las figuras, y cada una de las que nombra se cuenta como correcta, como conjunción ilusoria (un color y una forma que estaban en la escena, en objetos distintos) o como error de rasgo (un color o una forma que no estaban).

Una respuesta errónea dada al azar también coincidiría a veces con una conjunción, así que calculamos con qué frecuencia ocurriría en cada escena.

```python
DESCRIBE = (
    "List every shape in the image, one per line, as its colour and its shape, for example "
    "'red circle'. Colours: "
    + ", ".join(NAMES)
    + ". Shapes: "
    + ", ".join(SHAPE_NAMES)
    + "."
)


def read_list(answer):
    found = []
    for line in answer.lower().splitlines():
        colour = [c for c in NAMES if c in line]
        kind = [k for k in SHAPE_NAMES if k in line]
        if len(colour) == 1 and len(kind) == 1:
            found.append((colour[0], kind[0]))
    return found


def chance_conjunction(objects):
    # if a wrong answer were a random colour and shape, how often would it be a conjunction?
    colours = {c for c, k in objects}
    kinds = {k for c, k in objects}
    wrong = len(NAMES) * len(SHAPE_NAMES) - len(set(objects))
    conjunctions = len(colours) * len(kinds) - len(set(objects))
    return conjunctions / wrong


def classify(reported, objects):
    colours = {c for c, k in objects}
    kinds = {k for c, k in objects}
    if reported in objects:
        return "right"
    if reported[0] in colours and reported[1] in kinds:
        return "illusory conjunction"  # both features were there, on different objects
    return "feature error"  # a colour or a shape that wasn't there at all


if device == "cuda":
    rng = np.random.default_rng(SEED + 4)
    rows = []
    repeats = 2 if SMOKE else 24
    for n in [4, 6, 8]:
        scenes = []
        for _ in range(repeats):
            # colours and shapes repeat, so objects share features
            colours = rng.choice(NAMES, n)
            kinds = rng.choice(SHAPE_NAMES, n)
            objects = list(zip(colours, kinds))
            scenes.append((scene(objects, rng, 4, 22), objects))
        answers = short_answers([s[0] for s in scenes], DESCRIBE, batch=8, tokens=12 * n)
        for (_, objects), answer in zip(scenes, answers):
            for reported in read_list(answer):
                rows.append([n, classify(reported, objects), chance_conjunction(objects)])
    reports = pd.DataFrame(rows, columns=["objects", "report", "chance"])
    shares = pd.crosstab(reports["objects"], reports["report"], normalize="index") * 100
    display(table(shares.round(1).reset_index()))
    wrong = reports[reports["report"] != "right"]
    for n, group in wrong.groupby("objects"):
        observed = (group["report"] == "illusory conjunction").mean()
        print(
            f"{n} objects: {observed:.0%} of wrong reports are illusory conjunctions, "
            f"{group['chance'].mean():.0%} if errors were random"
        )
    print("one description:", answers[-1].replace("\n", "; "))
    print("what was there:  ", "; ".join(f"{c} {k}" for c, k in scenes[-1][1]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">objects</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">feature error</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">illusory conjunction</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">right</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">92.60</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">87.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">85.90</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>4 objects: 14% of wrong reports are illusory conjunctions, 8% if errors were random
6 objects: 24% of wrong reports are illusory conjunctions, 28% if errors were random
8 objects: 54% of wrong reports are illusory conjunctions, 39% if errors were random
one description: cyan heart; brown triangle; blue square; orange star; red circle; orange cross
what was there:   blue square; brown hexagon; red circle; red cross; orange cross; cyan heart; orange star; brown diamond</code></pre>

En la descripción libre el modelo funciona bien con las figuras grandes. De las que nombra, acierta el 93% cuando hay cuatro y el 86% cuando hay ocho. Lo que cambia, a medida que la escena se llena, es la clase de error.

Con cuatro o seis figuras predominan los errores de rasgo, y las conjunciones ilusorias no se alejan mucho de lo que daría el azar. Con cuatro, donde hay pocos errores, son el 14% de ellos, frente al 8% del azar; con seis, el 24%, frente al 28%. Con ocho figuras suben al 54%, frente al 39% del azar. El código imprime la descripción de una de esas escenas de ocho, y en ella hay un error de rasgo, un triángulo marrón donde lo que había era un hexágono y un rombo marrones.

A los participantes de Treisman y Schmidt les fue peor. En su cuarto experimento, con cuatro figuras de colores entre dos dígitos, visibles unos 200 ms, el 18% de las respuestas eran conjunciones ilusorias y el 6% incluían un rasgo que no estaba en la pantalla.

El modelo, que mira figuras grandes y separadas durante todo lo que dura una pasada, une los rasgos mejor que una persona a la que le dan un quinto de segundo. Empieza a fallar solo cuando hay muchos objetos con rasgos en común, que es también lo que más les costaba a los modelos de Campbell.

## 9. Errores de intercambio en la memoria de trabajo
{: id="9-swap-errors-in-working-memory"}

Lo que la vista ha unido tiene que seguir unido en la memoria. Steven Luck y Edward Vogel mostraban unos cuantos cuadrados de colores durante una décima de segundo y, tras una breve pausa en blanco, preguntaban si algo había cambiado.

La gente retenía unos cuatro elementos, y cuatro elementos con cuatro rasgos cada uno se retenían igual de bien que cuatro colores<sup class="cite">[<a href="#ref-16" id="cite-17" data-ref="16" aria-label="Referencia 16: Luck, S. J., &amp; Vogel, E. K. (1997). The capacity of visual working memory for features and conjunctions. Nature, 390(6657), 279–281.">16</a>]</sup>. Los objetos, por lo tanto, se guardan con los rasgos ya unidos, al menos hasta cierto punto.

Paul Bays, Raquel Catalao y Masud Husain miraron qué pasa más allá de ese punto, con una medida más fina. Los participantes veían de uno a seis cuadrados de colores, luego se marcaba un lugar y había que elegir en una rueda de colores el que estaba allí. Es una respuesta continua, que indica cuánto se ha desviado cada participante<sup class="cite">[<a href="#ref-17" id="cite-18" data-ref="17" aria-label="Referencia 17: Bays, P. M., Catalao, R. F. G., &amp; Husain, M. (2009). The precision of visual working memory is set by allocation of a shared resource. Journal of Vision, 9(10):7, 1–11. Data: OSF.">17</a>]</sup>.

Hay tres maneras de equivocarse. El color se puede recordar con poca precisión, y entonces la respuesta cae cerca del verdadero. La persona puede dar, con bastante exactitud, el color de *otro* cuadrado; es un error de intercambio, en el que la memoria ha perdido el vínculo entre un color y su lugar. O puede contestar al azar, sin más.

Bays y sus colegas separaron las tres con un modelo de mezclas, que es el segundo modelo clave de la lección:

$$\begin{aligned} p(\hat\theta) \;=\; {} & \alpha\,\phi_\kappa(\hat\theta-\theta) \\ & +\; \beta\,\frac{1}{m}\sum_{j=1}^{m}\phi_\kappa(\hat\theta-\varphi_j) \\ & +\; \gamma\,\frac{1}{2\pi}. \end{aligned}$$

Aquí $$\hat\theta$$ es el color que da la persona, como ángulo en la rueda; $$\theta$$, el color verdadero del cuadrado señalado, y $$\varphi_1,\dots,\varphi_m$$, los de los otros $$m$$ cuadrados. $$\phi_\kappa$$ es una distribución de von Mises, la versión circular de la normal, centrada en cero y con precisión $$\kappa$$. Con probabilidad $$\alpha$$ la persona da el color correcto con ruido, con probabilidad $$\beta$$ uno de los otros con el mismo ruido y con probabilidad $$\gamma$$ un color al azar; $$\alpha+\beta+\gamma=1$$.

El ajuste cabe en unas pocas líneas de esperanza-maximización (EM). El paso E calcula, en cada ensayo, qué parte de la probabilidad viene de cada componente. Una respuesta cercana al color de otro cuadrado es sobre todo un intercambio, y una respuesta alejada de todos los colores, sobre todo azar.

El paso M iguala cada proporción a la media de esas partes, que se llaman responsabilidades, y busca el $$\kappa$$ con el que la von Mises tiene el mismo coseno medio que los errores ponderados. Antes de fiarnos del ajuste con personas, lo probamos con respuestas simuladas cuya solución conocemos.

```python
def von_mises(x, kappa):
    # exp(kappa * cos x) / (2 pi I0(kappa)), written so that large kappa doesn't overflow
    return np.exp(kappa * (np.cos(x) - 1)) / (2 * np.pi * i0e(kappa))


def kappa_from(r):
    # the inverse of the mean resultant length of a von Mises distribution (Fisher, 1993)
    if r < 0.53:
        return 2 * r + r**3 + 5 * r**5 / 6
    if r < 0.85:
        return -0.4 + 1.39 * r + 0.43 / (1 - r)
    return 1 / (r**3 - 4 * r**2 + 3 * r)


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def fit_mixture(error, swap_error, steps=300):
    # error: response minus target; swap_error: response minus each non-target, trials x m
    m = swap_error.shape[1]
    know, swap, guess, kappa = 0.8, (0.1 if m else 0.0), 0.1, 5.0
    for _ in range(steps):
        # E step: how much each trial looks like each kind of answer
        like_know = know * von_mises(error, kappa)
        like_swap = swap / max(m, 1) * von_mises(swap_error, kappa)
        like_guess = guess / (2 * np.pi)
        total = like_know + like_swap.sum(axis=1) + like_guess
        w_know = like_know / total
        w_swap = like_swap / total[:, None]
        w_guess = like_guess / total
        # M step: the shares, and the precision from the answers that remembered something
        know, swap, guess = w_know.mean(), w_swap.sum(axis=1).mean(), w_guess.mean()
        aligned = (w_know * np.cos(error)).sum() + (w_swap * np.cos(swap_error)).sum()
        kappa = kappa_from(aligned / (w_know.sum() + w_swap.sum()))
    return know, swap, guess, kappa
```

```python
def simulate_reports(n_trials, items, know, swap, kappa, rng):
    colours = rng.uniform(-np.pi, np.pi, size=(n_trials, items))  # column 0 is the target
    kind = rng.choice(3, size=n_trials, p=[know, swap, 1 - know - swap])
    centre = colours[:, 0].copy()
    swapped = kind == 1
    centre[swapped] = colours[swapped, rng.integers(1, items, swapped.sum())]
    response = wrap(centre + rng.vonmises(0, kappa, n_trials))
    response[kind == 2] = rng.uniform(-np.pi, np.pi, (kind == 2).sum())
    return colours, response


rng = np.random.default_rng(SEED)
colours, response = simulate_reports(3000, 4, know=0.6, swap=0.25, kappa=8, rng=rng)
error = wrap(response - colours[:, 0])
swap_error = wrap(response[:, None] - colours[:, 1:])
recovered = fit_mixture(error, swap_error)
print("true:      know 0.60, swap 0.25, guess 0.15, kappa 8.0")
print("recovered: know {:.2f}, swap {:.2f}, guess {:.2f}, kappa {:.1f}".format(*recovered))
```

<pre class="tfs-printed" markdown="0"><code>true:      know 0.60, swap 0.25, guess 0.15, kappa 8.0
recovered: know 0.59, swap 0.25, guess 0.16, kappa 8.5</code></pre>

```python
bays = loadmat(fetch("https://osf.io/download/dfhys/", "bays2009.mat"), squeeze_me=True)
memory = pd.DataFrame(
    {
        "person": bays["subject"],
        "items": bays["n_items"],
        "shown for": bays["delay"],  # the field holds how long the colours were visible
    }
)
error = wrap(bays["response"] - bays["target"])
swap_error = wrap(bays["response"][:, None] - np.atleast_2d(bays["nontarget"]))
squares = sorted(int(n) for n in memory["items"].unique())
durations = sorted(int(t) for t in memory["shown for"].unique())
print(
    f"{memory['person'].nunique()} people, {len(memory):,} trials, {squares} squares, "
    f"shown for {durations} ms"
)
rows = []
for (person, items), group in memory.groupby(["person", "items"]):
    k = group.index.values
    shares = fit_mixture(error[k], swap_error[k, : items - 1])
    rows.append([person, items, *shares])
columns = ["person", "items", "know", "swap", "guess", "kappa"]
people_memory = pd.DataFrame(rows, columns=columns)
by_items = people_memory.groupby("items")[["know", "swap", "guess", "kappa"]].mean()
table(by_items.round(3).reset_index())
```

<pre class="tfs-printed" markdown="0"><code>12 people, 7,271 trials, [1, 2, 4, 6] squares, shown for [100, 500, 2000] ms</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">items</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">know</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">swap</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">guess</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">kappa</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.99</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19.28</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.92</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.03</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.05</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11.04</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.16</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.83</td></tr></tbody></table></div>

```python
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
bottom = np.zeros(len(by_items))
labels = {"know": "remembered", "swap": "another square's colour", "guess": "a guess"}
part_colours = {"know": COLORS["dec"], "swap": COLORS["att"], "guess": COLORS["line"]}
for part, colour in part_colours.items():
    axes[0].bar(
        by_items.index.astype(str),
        by_items[part],
        bottom=bottom,
        color=colour,
        label=labels[part],
    )
    bottom += by_items[part].values
axes[0].set_xlabel("coloured squares to remember")
axes[0].set_ylabel("share of answers")
axes[0].set_ylim(0, 1.32)
axes[0].legend(fontsize=8, loc="upper center", ncol=3)
for items, alpha in zip([2, 4, 6], [0.4, 0.7, 1.0]):
    k = memory.index[memory["items"] == items]
    bins = np.linspace(-np.pi, np.pi, 37)
    axes[1].hist(
        error[k],
        bins=bins,
        density=True,
        histtype="step",
        color=COLORS["dec"],
        alpha=alpha,
        lw=1.6,
        label=f"{items} squares",
    )
axes[1].set_xlabel("reported colour minus true colour, radians")
axes[1].set_ylabel("density")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/es/output-16.png" alt="Con más cuadrados la gente recuerda menos colores y los intercambia más. A la izquierda, las respuestas con 1, 2, 4 y 6 cuadrados, repartidas en color recordado, color de otro cuadrado y azar: lo recordado baja de casi todo a poco más de la mitad, y los colores de otro cuadrado crecen hasta más de la cuarta parte. A la derecha, la distancia en radianes entre el color que se da y el verdadero, con un pico en cero más bajo cuantos más cuadrados hay" loading="lazy">

Con un solo cuadrado la gente recuerda el color casi a la perfección, con un $$\kappa$$ de alrededor de 19, y no puede intercambiarlo, porque no hay otro. Cada cuadrado que se añade le quita precisión a la memoria y trae más intercambios, el 3% de las respuestas con dos cuadrados, el 10% con cuatro y el 27% con seis.

Con seis, más de la cuarta parte de todas las respuestas son un color bien recordado y atribuido al cuadrado equivocado.

Bays y sus colegas variaron también el tiempo que los cuadrados pasaban en la pantalla, y encontraron que mirar más rato reduce sobre todo las respuestas al azar. Para ver qué efecto tiene en cada clase de respuesta, juntamos los ensayos de todos con cuatro y con seis cuadrados.

```python
rows = []
for (items, shown), group in memory[memory["items"] >= 4].groupby(["items", "shown for"]):
    k = group.index.values
    know, swap, guess, kappa = fit_mixture(error[k], swap_error[k, : items - 1])
    rows.append([items, shown, know, swap, guess])
by_duration = pd.DataFrame(
    rows, columns=["items", "shown for, ms", "know", "swap", "guess"]
)
table(by_duration.round(3))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">items</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">shown for, ms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">know</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">swap</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">guess</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.65</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.07</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.28</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.18</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.81</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.09</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.47</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.21</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.13</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td></tr></tbody></table></div>

Cuanto más dura la mirada, más colores entran en la memoria. Con cuatro cuadrados, las respuestas al azar bajan del 28% tras 100 ms al 9% tras 2 s. Los intercambios no bajan con ellas.

Se quedan entre el 7 y el 11% con cuatro cuadrados y entre el 27 y el 32% con seis, tanto si los cuadrados se vieron una décima de segundo como si se vieron dos segundos enteros. Quien mira más tiempo capta más colores, pero al retener varios sigue confundiendo cuál iba en cada sitio.

Un modelo de visión y lenguaje nunca tiene que recordar una imagen, porque la imagen sigue en el contexto y cada capa puede volver a mirarla.

Lo justo, entonces, es preguntarle al modelo por lo que ve, «¿De qué color es la estrella?», en imágenes con una a seis figuras de formas y colores distintos, grandes o pequeñas, cada una en su celda de la cuadrícula y sin compartir nunca un token. La fórmula cerrada de las letras da también aquí las tres proporciones.

```python
if device == "cuda":
    rng = np.random.default_rng(SEED + 5)
    rows = []
    repeats = 4 if SMOKE else 40
    for grid, r in [(4, 22), (8, 11)]:
        for n in [1, 2, 4, 6]:
            images, questions, right, rest = [], [], [], []
            for _ in range(repeats):
                colours = list(rng.choice(NAMES, n, replace=False))
                kinds = list(rng.choice(SHAPE_NAMES, n, replace=False))
                images.append(scene(list(zip(colours, kinds)), rng, grid, r))
                questions.append(f"What colour is the {kinds[0]}? {ANSWER_COLOURS}")
                right.append(colours[0])
                rest.append(colours[1:])
            p = colour_probabilities(images, questions)
            shares = answer_shares(p, right, rest)
            know, swap_share, guess = mixture_from_rates(*shares, 8, n - 1)
            # a share can't be negative; a little below zero is noise
            swap_share = max(swap_share, 0)
            rows.append(
                [
                    "large" if grid == 4 else "small",
                    n,
                    know,
                    swap_share,
                    guess,
                ]
            )
    model_swaps = pd.DataFrame(rows, columns=["layout", "items", "know", "swap", "guess"])
    display(table(model_swaps.round(3)))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">layout</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">items</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">know</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">swap</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">guess</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">large</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.99</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">large</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.92</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.09</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">large</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.95</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.04</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">large</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.93</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.07</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.99</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.93</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.03</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.03</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.98</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td></tr></tbody></table></div>

```python
if device == "cuda":
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.plot(
        by_items.index,
        by_items["swap"] * 100,
        "s--",
        color=COLORS["dec"],
        label="people, remembering coloured squares",
    )
    for layout, alpha in [("large", 0.5), ("small", 1.0)]:
        rows = model_swaps[model_swaps["layout"] == layout]
        ax.plot(
            rows["items"],
            rows["swap"] * 100,
            "o-",
            color=COLORS["enc"],
            alpha=alpha,
            label=f"{VLM.split('/')[1]}, {layout} shapes",
        )
    ax.set_xlabel("items")
    ax.set_ylabel("swap errors, % of answers")
    ax.set_xticks([1, 2, 4, 6])
    ax.legend(fontsize=8)
    plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/es/output-17.png" alt="Las personas, que contestan de memoria, intercambian colores mucho más que el modelo. Errores de intercambio con 1, 2, 4 y 6 elementos. Los de las personas suben de cero a más del 25%; los de Qwen3-VL-4B-Instruct no llegan al 10% con las figuras grandes y, con seis pequeñas, vuelven casi a cero" loading="lazy">

El modelo contesta bien entre el 92 y el 100% de estas preguntas, con figuras grandes y con pequeñas, y sus intercambios no pasan nunca del 7%, frente al 27% de las personas cuando recuerdan seis colores.

Los objetos separados, cada uno en sus propios tokens, no le plantean ninguna dificultad, al menos hasta seis. Sus errores de integración tienen las dos causas que ya hemos visto, los rasgos apiñados en un token y la pasada única en la que hay que encontrar un objeto por una combinación de rasgos.

## 10. Un foco para el modelo
{: id="10-a-spotlight-for-the-model"}

Si lo que le falta al modelo es la etapa en serie, se le puede añadir desde fuera. Se corta la pantalla en ventanas, se hace la misma pregunta sobre cada una en una pasada aparte y, con que una diga que sí, la respuesta es sí. Probaremos con cuatro ventanas, con dieciséis y, por último, con un elemento por mirada, que es como recorre la pantalla la atención de las personas.

En cada mirada hay menos elementos, y por tanto compiten menos rasgos dentro de una pasada. El precio es el número de pasadas, que crece con el de elementos, igual que el tiempo de búsqueda de las personas.

A los ingenieros se les ha ocurrido el mismo truco. Izadi y sus colegas trazaron tres líneas horizontales sobre las imágenes y le pidieron a GPT-4o que las recorriera línea por línea, y en sus escenas sintéticas la precisión al contar subió del 12 al 39%<sup class="cite">[<a href="#ref-18" id="cite-19" data-ref="18" aria-label="Referencia 18: Izadi, A., Banayeeanzade, M. A., Askari, F., Rahimiakbar, A., Vahedi, M. M., Hasani, H., &amp; Soleymani Baghshah, M. (2025). Visual structures helps visual reasoning: addressing the binding problem in VLMs. Advances in Neural Information Processing Systems, 38.">18</a>]</sup>.

Los modelos o3 y o4-mini de OpenAI recortan, amplían y giran imágenes en mitad del razonamiento<sup class="cite">[<a href="#ref-19" id="cite-20" data-ref="19" aria-label="Referencia 19: OpenAI (2025). Thinking with images. Blog post, 16 April 2025.">19</a>]</sup>. Nosotros probamos la versión más sencilla del truco, con las pantallas de la búsqueda por conjunción. Cada ventana conserva su sitio en un lienzo vacío de tamaño completo; un elemento suelto va en la imagen más pequeña que admite el modelo, de 256 píxeles de lado.

```python
def windows(image, k):
    # the k x k windows of a display, each pasted back in place on an empty canvas
    step = image.width // k
    out = []
    for i in range(k):
        for j in range(k):
            box = (j * step, i * step, (j + 1) * step, (i + 1) * step)
            canvas = Image.new("RGB", image.size, "white")
            canvas.paste(image.crop(box), box[:2])
            out.append(canvas)
    return out


def item_windows(image, centres, cell=56):
    # one look per item: its cell of the display, alone on a small empty canvas
    looks = []
    for x, y in centres:
        col, row = int(x // cell), int(y // cell)
        canvas = Image.new("RGB", (256, 256), "white")  # the model's smallest picture
        piece = image.crop((col * cell, row * cell, (col + 1) * cell, (row + 1) * cell))
        canvas.paste(piece, (100, 100))
        looks.append(canvas)
    return looks


rng = np.random.default_rng(SEED)
image, centres = search_display("conjunction", 36, True, rng)
fig, axes = plt.subplots(1, 6, figsize=(12, 2.3))
axes[0].imshow(image)
axes[0].set_title("the whole display", fontsize=9)
x, y = centres[0]  # the target
shown = []
for k in [2, 4]:
    step = 448 // k
    with_target = int(y // step) * k + int(x // step)
    shown += [(k, with_target), (k, (with_target + k + 1) % (k * k))]
for ax, (k, part) in zip(axes[1:], shown):
    ax.imshow(windows(image, k)[part])
    ax.set_title(f"window {part + 1} of {k * k}", fontsize=9)
axes[5].imshow(item_windows(image, centres[:1])[0])
axes[5].set_title("one item, 256 px", fontsize=9)
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/es/output-18.png" alt="La pantalla entera, por ventanas y elemento por elemento. De izquierda a derecha, la pantalla completa, las ventanas 2 y 1 de cuatro, las ventanas 7 y 12 de dieciséis y un solo elemento en una imagen de 256 píxeles. Cada ventana conserva su sitio, y la barra roja vertical está en la 2 de cuatro, en la 7 de dieciséis y en la última imagen" loading="lazy">

```python
def scan(displays, how):
    # yes if any look says yes: the margin of the most convincing look
    best = []
    for image, centres in displays:
        looks = item_windows(image, centres) if how == "items" else windows(image, how)
        best.append(yes_margins(looks, SEARCH_QUESTIONS["conjunction"]).max())
    return np.array(best)


GRIDS = [1, 2, 4]
if device == "cuda":
    rng = np.random.default_rng(SEED + 6)
    repeats = 3 if SMOKE else 24
    rows = []
    for n in [24, 48]:
        present = [search_display("conjunction", n, True, rng) for _ in range(repeats)]
        absent = [search_display("conjunction", n, False, rng) for _ in range(repeats)]
        for how in GRIDS + ["items"]:
            area = auc(scan(present, how), scan(absent, how))
            looks = n if how == "items" else how * how
            rows.append(
                [
                    n,
                    looks,
                    "one item per look" if how == "items" else f"{how} x {how}",
                    area,
                    d_prime_from_auc(area),
                ]
            )
    spotlight = pd.DataFrame(rows, columns=["items", "looks", "windows", "AUC", "d'"])
    display(table(spotlight.round(2)))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">items</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">looks</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">windows</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">AUC</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">d&#x27;</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1 x 1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.72</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.83</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2 x 2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.72</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">4 x 4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.51</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one item per look</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1 x 1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.79</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2 x 2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.72</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">4 x 4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.88</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.69</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one item per look</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td></tr></tbody></table></div>

```python
if device == "cuda":
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for n, alpha in [(24, 0.55), (48, 1.0)]:
        rows = spotlight[spotlight["items"] == n]
        ax.plot(
            rows["looks"],
            rows["d'"],
            "o-",
            color=COLORS["enc"],
            alpha=alpha,
            label=f"{n} items",
        )
    ax.axhline(
        people_d_prime("conjunction", 4000)[-1],
        color=COLORS["dec"],
        ls=":",
        label="people with 18 items, no deadline",
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 24, 48])
    ax.set_xticklabels(["1", "4", "16", "24", "48"])
    ax.set_xlabel("looks per display, one forward pass each")
    ax.set_ylabel("sensitivity d′, conjunction search")
    ax.legend(fontsize=8)
    plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/es/output-19.png" alt="Con una mirada por elemento el modelo llega casi a la altura de las personas. Sensibilidad d′ en la búsqueda por conjunción con 24 y con 48 elementos, según el número de miradas por pantalla. Con una y con cuatro no llega a 1; con dieciséis sube a 2,5 y a 1,7, y con una por elemento pasa de 3,5. La línea roja de puntos marca a las personas con 18 elementos y sin plazo" loading="lazy">

Cuatro ventanas no sirven de nada. En cada una quedan en promedio 6 o 12 elementos, o sea, una búsqueda por conjunción completa, y el sí más convincente de los cuatro es tan poco fiable como el sí a la pantalla entera.

Con dieciséis ventanas, de cuatro elementos como mucho, d′ sube de 0,83 a 2,51 cuando hay 24 elementos y de 0,79 a 1,69 cuando hay 48. Con una mirada por elemento la búsqueda llega al máximo que permite la medida, con una AUC de 1,00 en los dos casos.

Una mirada por elemento son 24 o 48 pasadas donde antes bastaba una, esté o no esté el objetivo, porque se hacen todas antes de contestar.

Un recorrido que se detuviera en el primer sí convincente costaría la mitad cuando el objetivo está, como les pasaba a los observadores de Treisman y Gelade. Los pesos del modelo no se han tocado en ningún momento; solo ha cambiado la manera de mostrarle la pantalla.

## 11. Seis modelos de dos familias
{: id="11-six-models-of-two-families"}

¿Será todo esto un problema de los modelos pequeños? Para averiguarlo les pasamos las mismas pruebas a Qwen3-VL, en tamaños de 2, 4 y 8 mil millones de parámetros, y a Qwen3.5, que salió en febrero de 2026, en los de 2, 4 y 9 mil millones<sup class="cite">[<a href="#ref-20" id="cite-21" data-ref="20" aria-label="Referencia 20: Qwen Team (2026). Qwen3.5: towards native multimodal agents. Blog post, February 2026.">20</a>]</sup>.

Qwen3.5 se entrenó desde el principio con imágenes y texto a la vez, y en tres de cada cuatro capas una recurrencia lineal, Gated DeltaNet, sustituye a la atención con softmax. Procesa las imágenes, por tanto, de otra manera que Qwen3-VL, y esa diferencia puede pesar más que el tamaño.

Los modelos 8B y 9B necesitan dos T4 en float16 y se ejecutan en Kaggle; con una sola GPU el bucle se los salta.

Cada modelo recibe 32 pantallas por condición en las tres búsquedas, con 3, 12, 24 y 48 elementos, y 10 imágenes de puntos por cada número de 1 a 15. Las pantallas son nuevas, así que las cifras del 4B difieren un poco de las que vimos en las secciones 5 y 7.

```python
# the lesson's model comes first and is measured while it's still loaded
FAMILY = [
    ("Qwen/Qwen3-VL-4B-Instruct", 1),
    ("Qwen/Qwen3-VL-2B-Instruct", 1),
    ("Qwen/Qwen3-VL-8B-Instruct", 2),  # 17 GB in float16: two T4s, as on Kaggle
    ("Qwen/Qwen3.5-2B", 1),
    ("Qwen/Qwen3.5-4B", 1),
    ("Qwen/Qwen3.5-9B", 2),
]
FAMILY_SIZES = [3, 12, 24, 48]


def load_vlm(name, gpus):
    loaded = AutoProcessor.from_pretrained(name)
    loaded.tokenizer.padding_side = "left"
    placement = "cuda" if gpus == 1 else "auto"
    model = AutoModelForImageTextToText.from_pretrained(
        name, dtype=torch.float16, device_map=placement
    ).eval()
    return loaded, model


def forget(name):
    # the weights of six models don't fit the disk together
    cache = scan_cache_dir()
    for repo in cache.repos:
        if repo.repo_id == name:
            hashes = [revision.commit_hash for revision in repo.revisions]
            cache.delete_revisions(*hashes).execute()


def measure(rng, repeats):
    row = {}
    for task in TASKS:
        for n in FAMILY_SIZES:
            present = [search_display(task, n, True, rng)[0] for _ in range(repeats)]
            absent = [search_display(task, n, False, rng)[0] for _ in range(repeats)]
            question = SEARCH_QUESTIONS[task]
            area = auc(yes_margins(present, question), yes_margins(absent, question))
            row[(task, n)] = d_prime_from_auc(area)
    counts, answers = [], {}
    for n in range(1, 16):
        images = [dot_display(n, rng) for _ in range(repeats // 3)]
        answers[n] = short_answers(images, COUNT_QUESTION)
        counts += [as_number(a) == n for a in answers[n]]
    row["counting"] = np.mean(counts)
    row["answers to 12 dots"] = answers[12]
    return row
```

```python
if device == "cuda":
    gpus = torch.cuda.device_count()
    family = {}
    repeats = 3 if SMOKE else 32
    for name, needs in FAMILY:
        if needs > gpus:
            print(f"{name}: needs {needs} GPUs, skipped")
            continue
        start = time.time()
        if name != VLM:  # the lesson's model is still loaded
            del vlm
            gc.collect()
            torch.cuda.empty_cache()
            processor, vlm = load_vlm(name, needs)
        YES = [first_token("Yes"), first_token("yes")]
        NO = [first_token("No"), first_token("no")]
        family[name.split("/")[1]] = measure(np.random.default_rng(SEED + 7), repeats)
        if name != VLM:
            forget(name)
        print(f"{name}: {time.time() - start:.0f} s")
```

<pre class="tfs-printed" markdown="0"><code>Qwen/Qwen3-VL-4B-Instruct: 191 s
Qwen/Qwen3-VL-2B-Instruct: 139 s
Qwen/Qwen3-VL-8B-Instruct: 412 s
Qwen/Qwen3.5-2B: 161 s
Qwen/Qwen3.5-4B: 286 s
Qwen/Qwen3.5-9B: 483 s</code></pre>

```python
if device == "cuda":
    rows = []
    for name, row in family.items():
        rows.append(
            [name]
            + [row[("conjunction", n)] for n in FAMILY_SIZES]
            + [row[("feature", 48)], row[("spatial", 48)], row["counting"] * 100]
        )
    columns = (
        ["model"]
        + [f"conjunction, {n}" for n in FAMILY_SIZES]
        + ["feature, 48", "2 among 5s, 48", "counting 1-15, % exact"]
    )
    display(table(pd.DataFrame(rows, columns=columns).round(2)))
    for name, row in family.items():
        print(
            f"{name}, answers to 12 dots:", [a.strip() for a in row["answers to 12 dots"]]
        )
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    for name, row in family.items():
        colour = COLORS["enc"] if name.startswith("Qwen3-VL") else COLORS["att"]
        size = float(name.split("-")[-2 if name.startswith("Qwen3-VL") else -1].rstrip("B"))
        alpha = {2: 0.4, 4: 0.7}.get(int(size), 1.0)  # paler for smaller models
        style = "o-" if name.startswith("Qwen3-VL") else "s--"
        curve = [row[("conjunction", n)] for n in FAMILY_SIZES]
        ax.plot(FAMILY_SIZES, curve, style, color=colour, alpha=alpha, label=name)
    ax.plot(SIZES, people_d_prime("conjunction", 4000), "k:", label="people, no deadline")
    ax.set_xlabel("items on the screen")
    ax.set_ylabel("sensitivity d′, conjunction search")
    ax.set_xticks(FAMILY_SIZES)
    ax.legend(fontsize=7)
    plt.show()
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">conjunction, 3</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">conjunction, 12</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">conjunction, 24</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">conjunction, 48</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">feature, 48</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">2 among 5s, 48</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">counting 1-15, % exact</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3-VL-4B-Instruct</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.77</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.94</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.68</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">66.67</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3-VL-2B-Instruct</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.07</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.21</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">45.33</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3-VL-8B-Instruct</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">78.67</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3.5-2B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.87</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.95</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.09</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64.67</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3.5-4B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.99</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.63</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">77.33</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3.5-9B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.99</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.93</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.04</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41.33</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>Qwen3-VL-4B-Instruct, answers to 12 dots: [&#x27;14&#x27;, &#x27;13&#x27;, &#x27;12&#x27;, &#x27;13&#x27;, &#x27;10&#x27;, &#x27;13&#x27;, &#x27;13&#x27;, &#x27;14&#x27;, &#x27;13&#x27;, &#x27;10&#x27;]
Qwen3-VL-2B-Instruct, answers to 12 dots: [&#x27;10&#x27;, &#x27;9&#x27;, &#x27;10&#x27;, &#x27;10&#x27;, &#x27;9&#x27;, &#x27;9&#x27;, &#x27;10&#x27;, &#x27;10&#x27;, &#x27;10&#x27;, &#x27;9&#x27;]
Qwen3-VL-8B-Instruct, answers to 12 dots: [&#x27;13&#x27;, &#x27;13&#x27;, &#x27;13&#x27;, &#x27;13&#x27;, &#x27;11&#x27;, &#x27;13&#x27;, &#x27;12&#x27;, &#x27;12&#x27;, &#x27;12&#x27;, &#x27;12&#x27;]
Qwen3.5-2B, answers to 12 dots: [&#x27;13&#x27;, &#x27;10&#x27;, &#x27;10&#x27;, &#x27;13&#x27;, &#x27;13&#x27;, &#x27;10&#x27;, &#x27;10&#x27;, &#x27;10&#x27;, &#x27;10&#x27;, &#x27;10&#x27;]
Qwen3.5-4B, answers to 12 dots: [&#x27;12&#x27;, &#x27;12&#x27;, &#x27;13&#x27;, &#x27;12&#x27;, &#x27;12&#x27;, &#x27;12&#x27;, &#x27;12&#x27;, &#x27;12&#x27;, &#x27;12&#x27;, &#x27;11&#x27;]
Qwen3.5-9B, answers to 12 dots: [&#x27;12&#x27;, &#x27;13&#x27;, &#x27;14&#x27;, &#x27;13&#x27;, &#x27;13&#x27;, &#x27;12&#x27;, &#x27;14&#x27;, &#x27;13&#x27;, &#x27;12&#x27;, &#x27;12&#x27;]</code></pre>

<img class="tfs-output" src="/assets/posts/cog/05/es/output-20.png" alt="Los seis modelos fallan más en la búsqueda por conjunción a medida que la pantalla se llena. Sensibilidad d′ con 3, 12, 24 y 48 elementos. Con 48, los tres Qwen3-VL y Qwen3.5-2B quedan por debajo de 1, mientras que Qwen3.5-4B y Qwen3.5-9B se mantienen entre 1,5 y 2. La línea negra de puntos, muy por encima, son las personas sin plazo, hasta 18 elementos" loading="lazy">

Los seis modelos encuentran sin fallar la barra roja entre las verdes con 48 elementos, y los seis fallan cada vez más en la conjunción a medida que la pantalla se llena.

El tamaño ayuda al principio. Con tres elementos, Qwen3-VL-8B y los dos Qwen3.5 mayores alcanzan el tope de la medida, Qwen3-VL-4B llega a 2,1 y los dos modelos 2B rondan el 1.

Con 48 elementos la familia Qwen3-VL queda cerca del azar sea cual sea el tamaño, incluido el 8B, con d′ entre 0,10 y 0,68. Los dos Qwen3.5 mayores resisten mejor, con 1,63 el 4B y 1,93 el 9B, mientras que el 2B de la misma familia contesta al azar. Aun así, están muy por debajo de las personas con tiempo para mirar.

Este experimento no puede decir de dónde viene la diferencia, si de las capas de atención lineal, de haber aprendido imágenes y texto a la vez desde el principio o de tener más datos y otros distintos.

El 2 entre varios 5 divide a los modelos de otra manera. Para las personas es la búsqueda más difícil de las tres. Qwen3-VL-8B lo encuentra entre 48 elementos casi a la perfección, con un d′ de 3,30; Qwen3.5-9B se queda en 1,04, y los demás están en el nivel del azar o cerca de él.

Una conjetura es que el 8B haya aprendido el 2 como un rasgo único gracias al texto que aparece dentro de las imágenes. Queda por explicar por qué no lo han aprendido los demás, que también se entrenaron con esa clase de texto.

Qwen3-VL cuenta mejor cuanto mayor es, y pasa del 45 al 79% de respuestas exactas. En Qwen3.5 el tamaño no ayuda, y el 9B es el peor de los seis, con un 41%.

## Lo que esta lección añade al mapa de la mente
{: id="what-this-lesson-adds-to-the-map-of-the-mind"}

La tesis que poníamos a prueba es que los modelos de visión y lenguaje fallan al unir los rasgos como fallan las personas cuando no hay tiempo de atender a los objetos de uno en uno<sup class="cite">[<a href="#ref-1" id="cite-22" data-ref="1" aria-label="Referencia 1: Campbell, D., Rane, S., Giallanza, T., De Sabbata, C. N., Ghods, K., Joshi, A., Ku, A., Frankland, S. M., Griffiths, T. L., Cohen, J. D., &amp; Webb, T. W. (2024). Understanding the limits of vision language models through the lens of the binding problem. Advances in Neural Information Processing Systems, 37, 113436–113460.">1</a>]</sup>, porque para unir los rasgos de un objeto la atención tiene que visitarlo ([Treisman y Gelade, 1980](https://doi.org/10.1016/0010-0285(80)90005-5)).

A favor hay datos de peso.

Qwen3-VL-4B encuentra entre 48 elementos, sin un error, un objetivo que se distingue en un solo rasgo. La búsqueda por conjunción, en cambio, se deteriora a medida que crece el número de elementos, y lo hace con la misma curva que la de las personas cuando se corta a los 575 ms. Si las letras se apiñan en los tokens de la imagen, atribuye a una letra el color de otra mucho más a menudo que un color ausente. Son las conjunciones ilusorias de Treisman, y el token hace el papel de la localización imprecisa que Cohen e Ivry encontraron para las letras fuera de la atención.

Dentro del modelo, la atención se comporta como la mitad paralela de la búsqueda guiada. A un objetivo que se distingue por un rasgo le da 44 veces la atención de un distractor, y a uno que necesita dos, solo 2,5 veces.

Y cuando la etapa en serie se añade desde fuera, con una mirada por elemento, la búsqueda por conjunción llega hasta donde permite la medida, a costa de una pasada por elemento.

Los datos en contra marcan los límites de la analogía. Con los objetos separados, al modelo le sobra capacidad. Si se le pregunta por el color de una figura entre seis, acierta el 92% de las veces o más, con un 7% de intercambios como mucho. El 27% de intercambios de las personas viene de una memoria que al modelo nunca le hace falta.

Cuenta casi sin error hasta seis puntos, mejor que las personas con cualquier exposición, y después calcula a ojo, con sus propios números favoritos. Lo que no logra en una sola pasada es encontrar un objeto por una combinación de rasgos, ni separar dos que comparten token.

Algunas habilidades de la familia no tienen equivalente humano. Qwen3-VL-8B encuentra de un vistazo el único 2 en una pantalla de 48 dígitos, una búsqueda que a las personas les cuesta entre 43 y 95 ms por elemento.

Los dos Qwen3.5 mayores retrasan la caída hasta pantallas más llenas, y el 9B conserva un d′ de 1,93 con 48 elementos, mientras que Qwen3-VL-8B está allí tan cerca del azar como el 2B. Ninguno busca como una persona con tiempo para mirar.

La IA de hoy tiene esta capacidad *en parte*. Los seis modelos Qwen de esta lección cuentan con la mitad paralela de la atención y unen los rasgos de un objeto que tiene un token para él solo. Les falta la mitad en serie, el foco que visita los objetos de uno en uno, a menos que un ingeniero se la construya con recortes y ampliaciones, con líneas que seguir o con ranuras (*slots*) que guardan un objeto cada una<sup class="cite">[<a href="#ref-21" id="cite-23" data-ref="21" aria-label="Referencia 21: Locatello, F., Weissenborn, D., Unterthiner, T., Mahendran, A., Heigold, G., Uszkoreit, J., Dosovitskiy, A., &amp; Kipf, T. (2020). Object-centric learning with slot attention. Advances in Neural Information Processing Systems, 33, 11525–11538.">21</a>]</sup>.

<div class="callout" markdown="1">
<p class="callout-label">Para filósofos</p>

Treisman y Schmidt pedían a los participantes que dijeran solo aquello de lo que estuvieran bastante seguros, y daban las conjunciones ilusorias con tanta seguridad como las respuestas correctas; «al menos algunos errores de conjunción se experimentan, de manera consciente y con seguridad, como objetos físicos percibidos». Por un momento, alguien vio una X morada que nunca estuvo en la pantalla.

El problema de la integración es también una vieja pregunta sobre la experiencia, la de por qué una escena nos llega como cuadrados rojos y círculos verdes y nunca como lo rojo y lo cuadrado, cada uno por su lado. En las personas, los rasgos que la atención no ha alcanzado se pueden unir mal y aun así vivirse como un objeto. El modelo también los une mal cuando dos letras comparten token, y lo cuenta con las mismas palabras llanas que usaría para una respuesta correcta. Si el modelo experimenta algo es asunto de la lección 20. Lo que la comparación ya deja claro es que hablar de un objeto con soltura no prueba, en ninguno de los dos sistemas, que sus rasgos se hayan unido bien.
</div>

La próxima lección sigue con la vista y pregunta qué esperan de los objetos los bebés y los modelos de video. Trata de la física intuitiva y del conocimiento nuclear, en las personas y en V-JEPA.

## Fuentes
{: id="references"}

1. {:#ref-1} Campbell, D., Rane, S., Giallanza, T., De Sabbata, C. N., Ghods, K., Joshi, A., Ku, A., Frankland, S. M., Griffiths, T. L., Cohen, J. D., & Webb, T. W. (2024). [Understanding the limits of vision language models through the lens of the binding problem](https://proceedings.neurips.cc/paper_files/paper/2024/hash/cdcc6d47c1627350014a3076112ab824-Abstract-Conference.html). *Advances in Neural Information Processing Systems*, 37, 113436–113460. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} James, W. (1890). [The Principles of Psychology](https://psychclassics.yorku.ca/James/Principles/prin11.htm), Vol. 1, capítulo XI, «Attention». Henry Holt. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Bahdanau, D., Cho, K., & Bengio, Y. (2015). [Neural machine translation by jointly learning to align and translate](https://arxiv.org/abs/1409.0473). *ICLR 2015*. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). *Advances in Neural Information Processing Systems*, 30. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Wolfe, J. M., Palmer, E. M., & Horowitz, T. S. (2010). [Reaction time distributions constrain models of visual search](https://doi.org/10.1016/j.visres.2009.11.002). *Vision Research*, 50(14), 1304–1311. Datos: [Wolfe lab data sets](https://search.bwh.harvard.edu/new/data_set_files.html). <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Wolfe, J. M. (1998). [What can 1 million trials tell us about visual search?](https://doi.org/10.1111/1467-9280.00006) *Psychological Science*, 9(1), 33–39. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Wolfe, J. M., Cave, K. R., & Franzel, S. L. (1989). [Guided search: an alternative to the feature integration model for visual search](https://doi.org/10.1037/0096-1523.15.3.419). *Journal of Experimental Psychology: Human Perception and Performance*, 15(3), 419–433. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Wolfe, J. M. (2021). [Guided Search 6.0: an updated model of visual search](https://doi.org/10.3758/s13423-020-01859-9). *Psychonomic Bulletin & Review*, 28(4), 1060–1092. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Bai, S., Cai, Y., Chen, R., et al. (2025). [Qwen3-VL technical report](https://arxiv.org/abs/2511.21631). arXiv:2511.21631. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Darcet, T., Oquab, M., Mairal, J., & Bojanowski, P. (2024). [Vision transformers need registers](https://arxiv.org/abs/2309.16588). *ICLR 2024*. <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Jevons, W. S. (1871). [The power of numerical discrimination](https://doi.org/10.1038/003281a0). *Nature*, 3(67), 281–282. <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Kaufman, E. L., Lord, M. W., Reese, T. W., & Volkmann, J. (1949). [The discrimination of visual number](https://doi.org/10.2307/1418556). *American Journal of Psychology*, 62(4), 498–525. <a class="ref-back" href="#cite-13" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Cheyette, S. J., & Piantadosi, S. T. (2020). [A unified account of numerosity perception](https://doi.org/10.1038/s41562-020-00946-0). *Nature Human Behaviour*, 4(12), 1265–1272. Datos: [OSF](https://osf.io/svcy5/). <a class="ref-back" href="#cite-14" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Gunschera, L. J., Verschuere, B., Murphy, R. A., Temple-McCune, A., Dutton, K., & Fox, E. (2023). [No impaired integration in psychopathy: evidence from an illusory conjunction paradigm](https://doi.org/10.1037/per0000619). *Personality Disorders: Theory, Research, and Treatment*, 14(5), 479–489. Datos: [OSF](https://osf.io/fydg3/), CC BY 4.0. <a class="ref-back" href="#cite-15" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Cohen, A., & Ivry, R. (1989). [Illusory conjunctions inside and outside the focus of attention](https://doi.org/10.1037/0096-1523.15.4.650). *Journal of Experimental Psychology: Human Perception and Performance*, 15(4), 650–663. <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Luck, S. J., & Vogel, E. K. (1997). [The capacity of visual working memory for features and conjunctions](https://doi.org/10.1038/36846). *Nature*, 390(6657), 279–281. <a class="ref-back" href="#cite-17" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Bays, P. M., Catalao, R. F. G., & Husain, M. (2009). [The precision of visual working memory is set by allocation of a shared resource](https://doi.org/10.1167/9.10.7). *Journal of Vision*, 9(10):7, 1–11. Datos: [OSF](https://osf.io/c2yx5/). <a class="ref-back" href="#cite-18" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Izadi, A., Banayeeanzade, M. A., Askari, F., Rahimiakbar, A., Vahedi, M. M., Hasani, H., & Soleymani Baghshah, M. (2025). [Visual structures helps visual reasoning: addressing the binding problem in VLMs](https://arxiv.org/abs/2506.22146). *Advances in Neural Information Processing Systems*, 38. <a class="ref-back" href="#cite-19" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} OpenAI (2025). [Thinking with images](https://openai.com/index/thinking-with-images/). Entrada de blog, 16 de abril de 2025. <a class="ref-back" href="#cite-20" aria-label="Volver al texto">&#8617;</a>
20. {:#ref-20} Qwen Team (2026). [Qwen3.5: towards native multimodal agents](https://qwen.ai/blog?id=qwen3.5). Entrada de blog, febrero de 2026. <a class="ref-back" href="#cite-21" aria-label="Volver al texto">&#8617;</a>
21. {:#ref-21} Locatello, F., Weissenborn, D., Unterthiner, T., Mahendran, A., Heigold, G., Uszkoreit, J., Dosovitskiy, A., & Kipf, T. (2020). [Object-centric learning with slot attention](https://arxiv.org/abs/2006.15055). *Advances in Neural Information Processing Systems*, 33, 11525–11538. <a class="ref-back" href="#cite-23" aria-label="Volver al texto">&#8617;</a>
22. {:#ref-22} Treisman, A., & Schmidt, H. (1982). [Illusory conjunctions in the perception of objects](https://doi.org/10.1016/0010-0285(82)90006-8). *Cognitive Psychology*, 14(1), 107–141.
23. {:#ref-23} Treisman, A. (1996). [The binding problem](https://doi.org/10.1016/S0959-4388(96)80070-5). *Current Opinion in Neurobiology*, 6(2), 171–178.
24. {:#ref-24} von der Malsburg, C. (1999). [The what and why of binding: the modeler's perspective](https://doi.org/10.1016/S0896-6273(00)80825-9). *Neuron*, 24(1), 95–104.
25. {:#ref-25} Treisman, A. M., & Gelade, G. (1980). [A feature-integration theory of attention](https://doi.org/10.1016/0010-0285(80)90005-5). *Cognitive Psychology*, 12(1), 97–136.
26. {:#ref-26} Fisher, N. I. (1993). [Statistical Analysis of Circular Data](https://doi.org/10.1017/CBO9780511564345). Cambridge University Press.
{: .tfs-refs}

{% endraw %}
