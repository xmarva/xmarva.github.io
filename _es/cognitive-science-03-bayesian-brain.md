---
layout: post
lang: es
permalink: /es/blog/2026/cognitive-science-03-bayesian-brain/
title: "El cerebro bayesiano, sus ilusiones y sus alucinaciones"
date: 2026-12-23 09:03:00
description: "Por qué funcionan las ilusiones ópticas, qué revela el vestido azul o blanco y cómo una red que predice acaba viendo cifras en el ruido. En Python."
tags: [cognitive-science, bayesian-brain, perception, optical-illusions, predictive-coding, hallucinations, psychophysics, vision-language-models]
categories: [machine-learning, cognitive-science]
thumbnail: /assets/posts/cog/03/es/cover.png
og_image: https://modelsofmind.com/assets/posts/cog/03/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Ciencia cognitiva computacional</strong> · lección 3 de 21 · <a href="/teaching/computational-cognitive-science/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/cognitive-science-03-the-bayesian-brain">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/computational-cognitive-science/blob/main/notebooks/colab/c03_bayesian_brain.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/computational-cognitive-science">código en GitHub</a></p>

El 26 de febrero de 2015 la foto de un vestido a rayas partió internet en dos. Unos lo veían blanco y dorado, otros azul y negro, y ningún bando se explicaba cómo podía el otro ver semejante cosa. Los píxeles eran los mismos para todos.

Rosa Lafer-Sousa, Katherine Hermann y Bevil Conway preguntaron a 1401 personas qué veían. El 57% dijo que azul y negro; el 30%, blanco y dorado; el 11%, azul y marrón<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Lafer-Sousa, R., Hermann, K. L., &amp; Conway, B. R. (2015). Striking individual differences in color perception uncovered by &#x27;the dress&#x27; photograph. Current Biology, 25(13), R545–R546. Data: rlaferso/-TheDress, MIT.">1</a>]</sup>. La foto está [en Wikipedia](https://en.wikipedia.org/wiki/The_dress) y pertenece a Cecilia Bleasdale, así que esta lección solo la enlaza y trabaja con la encuesta.

La discordia tiene una explicación sencilla. El color que recoge una foto es el de la tela multiplicado por el de la luz que cae sobre ella, y esta foto no da casi ninguna pista sobre esa luz.

Para ver la tela, el cerebro tiene que descontar la luz, y para eso tiene que adivinar cuál era. Si supone la luz azulada de la sombra en pleno día, ve el vestido blanco y dorado; si supone la lámpara cálida de una habitación, lo ve azul y negro.

Así describió la percepción Hermann von Helmholtz ya en la década de 1860, como *«conclusiones inconscientes»* sobre las causas de lo que llega al ojo. Hoy la idea tiene nombre, el **cerebro bayesiano**, y tiene fórmula. Vemos lo que esperábamos ver, corregido por lo que cuentan los sentidos, y cada una de las dos partes pesa según lo fiable que sea.

Las ilusiones ópticas aparecen cuando unas expectativas buenas se encuentran con una imagen fuera de lo común. Las alucinaciones aparecen, según una explicación bien respaldada, cuando las expectativas se imponen con demasiada facilidad.

En esta lección ponemos la idea a prueba con seis conjuntos de datos reales, desde la encuesta del vestido hasta un experimento en el que 447 personas oyeron tonos que nunca habían sonado, y construimos una red que alucina cifras cuando se lo pedimos.

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

Percibir es combinar lo que el cerebro espera con lo que cuentan los sentidos, y cada cosa pesa según su fiabilidad. Con una pista sobre la luz, nueve de cada diez personas ven el vestido en los colores que corresponden a esa luz. Cuando apenas hay tiempo de mirar, las estimaciones se acercan a la media esperada. Y de los juicios de velocidad se deduce que el cerebro espera movimientos lentos.

Con la orientación de las líneas el modelo simple fracasa, y solo acierta cuando la expectativa influye también en cómo mide el ojo. Las personas que esperan un tono llegan a oírlo en silencio, y una red de codificación predictiva escrita desde cero empieza a ver cifras en el ruido cuando sus expectativas se vuelven demasiado fuertes. Un modelo de visión y lenguaje tiene ilusiones propias, distintas de las nuestras.

<div class="stats">
<div class="stat"><span class="stat-value">88,5%</span><span class="stat-label">ve el vestido blanco y dorado cuando la escena muestra una luz fría, frente al 35% con la foto original</span></div>
<div class="stat"><span class="stat-value">+0,92</span><span class="stat-label">de correlación entre los sesgos humanos de orientación y los de un observador bayesiano con codificación eficiente; con el simple, −0,90</span></div>
<div class="stat"><span class="stat-value">14,6%</span><span class="stat-label">de los ensayos en silencio acabó en un «sí, lo oigo», entre 447 personas que habían aprendido a esperar un tono</span></div>
</div>

</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/cog/03/es/hero-light.png" width="760" alt="Lo que se ve queda entre lo que se espera y lo que cuentan los sentidos. Dos paneles con tres curvas cada uno. La violeta es la distribución a priori, lo que el cerebro espera antes de mirar; la ámbar, la verosimilitud, lo que cuentan los sentidos; la rosa, la distribución a posteriori, lo que la persona ve, que es el producto de las otras dos. A la izquierda los datos son débiles, la curva ámbar es ancha y lo que se ve queda cerca de lo esperado. A la derecha los datos son nítidos y lo que se ve sigue a los sentidos. El peso de cada fuente es su precisión, uno dividido por la varianza" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/03/es/hero-dark.png" width="760" alt="Lo que se ve queda entre lo que se espera y lo que cuentan los sentidos. Dos paneles con tres curvas cada uno. La violeta es la distribución a priori, lo que el cerebro espera antes de mirar; la ámbar, la verosimilitud, lo que cuentan los sentidos; la rosa, la distribución a posteriori, lo que la persona ve, que es el producto de las otras dos. A la izquierda los datos son débiles, la curva ámbar es ancha y lo que se ve queda cerca de lo esperado. A la derecha los datos son nítidos y lo que se ve sigue a los sentidos. El peso de cada fuente es su precisión, uno dividido por la varianza" loading="lazy">

**Qué vamos a hacer**

1. Analizar de nuevo la encuesta del vestido para ver qué colores eligió la gente, qué luz suponía y cómo cambia lo que ve en cuanto recibe una pista sobre la luz.
2. Ajustar un observador bayesiano a más de 71 000 estimaciones del número de puntos, y ver dónde acierta y dónde falla.
3. Deducir de los juicios de velocidad que recogieron Stocker y Simoncelli hasta qué punto el cerebro espera que las cosas se muevan despacio.
4. Combinar dos sentidos como los combinaba la gente en el experimento de Ernst y Banks.
5. Medir en fotografías con qué frecuencia aparece cada orientación, y averiguar por qué el observador bayesiano simple predice los errores humanos justo al revés.
6. Mostrar las mismas ilusiones ópticas a personas y a un modelo de visión y lenguaje.
7. Contar los tonos que 447 personas oyeron sin que sonara ninguno, y construir una red de codificación predictiva que ve cifras en el ruido en cuanto sus expectativas son lo bastante fuertes.

**Qué hace falta**: una GPU para las dos últimas partes. En Kaggle, *Settings → Accelerator → GPU*; en Colab, *Runtime → Change runtime type → T4 GPU*.

El notebook descarga todos los datos de sus fuentes originales, unos 300 MB, y el modelo de visión y lenguaje añade unos 5 GB desde el Hub de Hugging Face. En una T4 todo tarda alrededor de 12 minutos.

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
import importlib.util
import subprocess
import sys
import time
import urllib.request
import warnings

for package, spec in [
    ("pyreadr", "pyreadr"),
    ("openpyxl", "openpyxl"),
    ("pyllusion", "pyllusion==1.2"),
]:
    if importlib.util.find_spec(package) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", spec])

import PIL.Image

PIL.Image.ANTIALIAS = (
    PIL.Image.LANCZOS
)  # Pyllusion 1.2, the version of the human study, predates Pillow 10
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyllusion
import pyreadr
import torch
import torch.nn.functional as F
from IPython.display import display
from PIL import Image
from scipy import ndimage
from scipy.io import loadmat
from scipy.optimize import minimize
from scipy.stats import norm, spearmanr

warnings.filterwarnings(
    "ignore", module="openpyxl"
)  # the dress spreadsheets have harmless extensions
warnings.filterwarnings(
    "ignore", category=FutureWarning
)  # library deprecations, not the lesson
SMOKE = env.smoke()  # a quick check runs the lesson on a slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
DATA = WORK_DIR / "c03"
DATA.mkdir(parents=True, exist_ok=True)


def fetch(url, name, attempts=5):
    """Download a file once into the lesson's folder; servers drop connections at times."""
    path = DATA / name
    if path.exists():
        return path
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=300) as response:
                path.write_bytes(response.read())
            return path
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))
    return path
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Ver es inferir
{: id="1-seeing-is-inference"}

La regla de Helmholtz cabe en una frase de su gran tratado de óptica fisiológica. Siempre vemos *«aquellos objetos … que tendrían que estar ahí para producir la misma impresión en el aparato nervioso, si los ojos se usaran en condiciones normales y corrientes»*.

Una de sus demostraciones se hace en dos segundos. Cierre un ojo y apriete con suavidad la comisura externa del otro, a través del párpado. Verá una mancha de luz *«en dirección al puente de la nariz»*, o sea, en el lado contrario al del dedo ([Helmholtz, 1925](https://archive.org/details/helmholtzstreati0003jame), pp. 2–3).

La presión excita los receptores del borde de la retina. En condiciones normales a esos receptores solo les llega luz del lado opuesto del campo visual, y ahí coloca el cerebro la mancha. La ilusión es la respuesta correcta a la pregunta habitual.

La regla de Bayes convierte la idea en aritmética. Llamemos $$s$$ a lo que hay en el mundo (la altura de una barra, la velocidad de un auto, el color de un vestido) y $$m$$ a lo que entregan los sentidos. El cerebro busca $$p(s \mid m)$$, la probabilidad de cada estado del mundo una vez hecha la medición:

$$p(s \mid m) \;\propto\; p(m \mid s)\,p(s).$$

La **verosimilitud** $$p(m \mid s)$$ dice cómo responden los sentidos a cada mundo posible, con su ruido incluido. La **distribución a priori** $$p(s)$$ dice lo frecuente que es cada uno de esos mundos. El producto de las dos, la **distribución a posteriori**, es lo que la percepción nos comunica. Todo se simplifica con dos gaussianas. Si la distribución a priori tiene el centro en $$\mu_p$$ y una dispersión $$\sigma_p$$, y la medición $$m$$ lleva un ruido $$\sigma_m$$, la media a posteriori es una media ponderada:

$$\hat s = w\,m + (1 - w)\,\mu_p, \qquad w = \frac{1/\sigma_m^2}{1/\sigma_m^2 + 1/\sigma_p^2}.$$

Cada fuente cuenta en proporción a su **precisión**, que es uno dividido por la varianza. Cuando los datos son nítidos, deciden los datos; cuando son borrosos, pesa más lo esperado. Todos los experimentos de esta lección ponen a prueba ese reparto de pesos.

```python
for name, sigma_m in [("weak evidence", 2.4), ("strong evidence", 0.6)]:
    mu_p, sigma_p, m = 0.0, 1.0, 3.0  # the prior expects 0, the senses report 3
    w = (1 / sigma_m**2) / (1 / sigma_m**2 + 1 / sigma_p**2)
    print(f"{name:16} weight on the senses {w:.2f}, percept {w * m + (1 - w) * mu_p:.2f}")
```

<pre class="tfs-printed" markdown="0"><code>weak evidence    weight on the senses 0.15, percept 0.44
strong evidence  weight on the senses 0.74, percept 2.21</code></pre>

## 2. El vestido en números
{: id="2-the-dress-in-numbers"}

Lafer-Sousa y Conway publicaron los datos en bruto de su encuesta con licencia MIT. De ella tomamos a las 1074 personas que reclutaron en línea, a través de Amazon Mechanical Turk.

Cada una describió el vestido con sus propias palabras, eligió en un selector de color, con la foto delante, los colores de cuatro zonas de la imagen y puntuó de 1 (fría) a 5 (cálida) la luz que caía sobre el vestido.

Todas vieron además dos versiones retocadas de la foto, con el vestido colocado en una escena de luz fría y azulada o de luz cálida y amarillenta.

```python
DRESS = "https://raw.githubusercontent.com/rlaferso/-TheDress/master/RAW%20DATA/"
orders = [("TURK_MAIN_DATA_orderA.xlsx", "all data"), ("TURK_MAIN_DATA_orderB.xlsx", "all")]
dress = pd.concat(
    [pd.read_excel(fetch(DRESS + name, name), sheet_name=sheet) for name, sheet in orders],
    ignore_index=True,
)
PERCEPTS = {1: "blue/black", 2: "white/gold", 3: "blue/brown", 4: "other"}
dress["percept"] = dress["NEUTRAL_ASSIGNMENT"].map(PERCEPTS)
shares = dress["percept"].value_counts()
table(pd.DataFrame({"people": shares, "share, %": (100 * shares / len(dress)).round(1)}))
light = dress.groupby("percept")["Answer.lightTempDress_N"].agg(["mean", "count"]).round(2)
table(
    light.rename(
        columns={"mean": "light on the dress, 1 cool to 5 warm", "count": "people"}
    )
)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">light on the dress, 1 cool to 5 warm</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">people</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.87</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">593</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.79</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">121</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.77</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.33</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">338</td></tr></tbody></table></div>

En esta muestra el 55% vio azul y negro; el 31%, blanco y dorado; el 11%, azul y marrón, más o menos el mismo reparto que en el estudio completo. Los dos grupos grandes ya se distinguen por la puntuación que dieron a la luz.

A quienes vieron blanco y dorado la luz les pareció más fría, 2,33 en la escala de cinco puntos, frente a los 2,87 de quienes vieron azul y negro. Esos dos números contienen ya la lectura bayesiana. Suponga una luz azulada, descuente el azul, y la tela se vuelve blanca y dorada.

Qué bando es mayoría depende de a quién se pregunte. En la encuesta en línea de Pascal Wallisch, con 13 417 respuestas, entre el 56 y el 59% vio blanco y dorado, y lo que mejor predecía el color era si la persona creía que el vestido estaba a la sombra, es decir, bajo la luz azulada del cielo<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Wallisch, P. (2017). Illumination assumptions account for individual differences in the perceptual interpretation of a profoundly ambiguous stimulus in the color domain. Journal of Vision, 17(4), 5.">2</a>]</sup>.

Los colores elegidos delatan lo que vio cada grupo. De cada una de las cuatro zonas tomamos el color mediano, por separado para los dos grupos grandes.

```python
def hex_to_rgb(code):
    code = str(code).strip().lstrip("#")
    if len(code) != 6:
        return [np.nan] * 3
    try:
        return [int(code[i : i + 2], 16) for i in (0, 2, 4)]
    except ValueError:
        return [np.nan] * 3


fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
swatches = {}
for ax, group in zip(axes, ["blue/black", "white/gold"]):
    rows = dress[dress["percept"] == group]
    swatch = np.zeros((1, 4, 3))
    for k, region in enumerate("BCAD"):
        rgb = np.array(
            [hex_to_rgb(c) for c in rows[f"Answer.pickedColorName{region}_N"]], float
        )
        swatch[0, k] = np.nanmedian(rgb, 0) / 255
    swatches[group] = swatch[0]
    ax.imshow(swatch, aspect="auto")
    ax.set_xticks(range(4), ["body", "body", "lace", "lace"])
    ax.set_yticks([])
    ax.set_title(f"matched by people who saw {group}")
    ax.grid(False)
plt.tight_layout()
plt.show()
ratio = swatches["white/gold"] / swatches["blue/black"]  # red, green, blue
print("white/gold matches divided by blue/black ones, red green blue:")
print(f"  body {ratio[:2].mean(0).round(2)}, lace {ratio[2:].mean(0).round(2)}")
```

<img class="tfs-output" src="/assets/posts/cog/03/es/output-01.png" alt="Los mismos píxeles, dos juegos de colores. A la izquierda, lo que eligieron quienes vieron el vestido azul y negro, con dos azules intensos para la tela y dos tonos oscuros para el encaje, uno marrón y otro casi gris. A la derecha, lo que eligieron quienes lo vieron blanco y dorado, con dos blancos que tiran a lila para la tela y dos ocres para el encaje" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>white/gold matches divided by blue/black ones, red green blue:
  body [1.79 1.55 1.1 ], lace [2.2  1.89 1.22]</code></pre>

Ante los mismos píxeles, los dos grupos eligieron colores distintos. Quienes vieron el vestido azul y negro eligieron un azul saturado para la tela y un marrón oscuro para el encaje. Quienes lo vieron blanco y dorado eligieron un blanco pálido, algo lila, para la tela y un ocre para el encaje.

Si se dividen, canal por canal, los colores del grupo blanco y dorado entre los del grupo azul y negro, los primeros resultan más claros en los tres canales. Donde menos se nota la diferencia es en el azul, como si a la imagen le hubieran quitado un velo azulado.

Si lo que se ve depende de una conjetura sobre la luz, debería cambiar en cuanto haya una pista sobre ella. Para eso sirven las dos fotos retocadas. Los investigadores solo clasificaron las descripciones libres de la foto original. Nosotros clasificamos las descripciones de las tres fotos con una regla de palabras clave y, antes de fiarnos de la regla, la cotejamos con las etiquetas de los investigadores.

```python
def classify(text):
    text = str(text).lower()
    white_gold = "white" in text or "gold" in text
    blue_black = "blue" in text and ("black" in text or "brown" in text)
    if white_gold and not blue_black:
        return "white/gold"
    if blue_black and not white_gold:
        return "blue/black"
    return "other"


def described(version):
    words = (
        dress[f"Answer.description1_{version}"].astype(str)
        + " "
        + dress[f"Answer.description2_{version}"].astype(str)
    )
    return words.map(classify)


both = dress["percept"].isin(["blue/black", "white/gold"])
agree = (described("N")[both] == dress.loc[both, "percept"]).mean()
print(
    f"the keyword rule agrees with the researchers on {agree:.1%} "
    "of the original descriptions"
)
table(
    pd.DataFrame(
        {
            version: described(code).value_counts(normalize=True).mul(100).round(1)
            for version, code in [
                ("original photo", "N"),
                ("cool light in the scene", "B"),
                ("warm light in the scene", "Y"),
            ]
        }
    ).T
)
```

<pre class="tfs-printed" markdown="0"><code>the keyword rule agrees with the researchers on 98.6% of the original descriptions</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">blue/black</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">other</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">white/gold</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">62.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35.30</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.40</td></tr></tbody></table></div>

La regla coincide con los investigadores en el 98,6% de las descripciones originales, y con eso basta para usarla en las fotos retocadas. En ellas la luz decide de qué color se ve el vestido. Con luz fría en la escena, el 88,5% de esas mismas personas ve blanco y dorado; con luz cálida, el 88,6% ve azul y negro.

El vestido es el mismo en todas las versiones. Solo cambia lo que se sabe de la luz y, con ello, lo que tiene que aportar la expectativa. La foto original no aclara nada sobre la luz, de modo que cada cual la adivina según lo que espera, y el público se divide en dos.

<div class="callout" markdown="1">
<p class="callout-label">Para psicólogos</p>

La regla de palabras clave es tosca. Cuenta como blanco y dorado cualquier descripción que mencione uno de los dos colores y no junte el azul con el negro o el marrón. Que acierte el 98,6% de las veces con la foto original demuestra que aquí es suficiente; si la pregunta fuera más sutil, habría que codificar los textos a mano, como hicieron los autores.
</div>

## 3. Con datos débiles manda lo esperado
{: id="3-weak-evidence-leans-on-the-prior"}

La psicología sabe desde hace tiempo que lo esperado atrae nuestros juicios. En 1910 Harry Hollingworth anotó que los juicios *«de tiempo, peso, fuerza, brillo, amplitud del movimiento, longitud, superficie y tamaño de los ángulos han mostrado todos la misma tendencia a gravitar hacia una magnitud media»*<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Hollingworth, H. L. (1910). The central tendency of judgment. Journal of Philosophy, Psychology and Scientific Methods, 7(17), 461–469.">3</a>]</sup>.

Un siglo después Mehrdad Jazayeri y Michael Shadlen pidieron a la gente que midiera intervalos de tiempo, y un observador bayesiano explicó a la vez esa atracción y la variabilidad de las respuestas<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Jazayeri, M., &amp; Shadlen, M. N. (2010). Temporal context calibrates interval timing. Nature Neuroscience, 13(8), 1020–1026.">4</a>]</sup>.

La tesis bayesiana habla de cantidades: cuanto peores sean los datos, más debe pesar la expectativa. Yang Xiang, Thomas Graeber, Benjamin Enke y Samuel Gershman la pusieron a prueba con 300 personas que calcularon a ojo, 240 veces cada una, cuántos puntos había en una pantalla<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Xiang, Y., Graeber, T., Enke, B., &amp; Gershman, S. J. (2021). Confidence and central tendency in perceptual judgment. Attention, Perception, &amp; Psychophysics, 83(7), 3024–3034.">5</a>]</sup>.

En su experimento la expectativa forma parte del diseño. Cada bloque de 40 ensayos tenía su propia media, entre 30 y 50 puntos, que se comunicaba al participante al empezar; el número de puntos de cada nube se apartaba de esa media en ±15 como mucho.

Cada nube duraba en pantalla 100 ms o 2000 ms, y las dos duraciones salían mezcladas al azar. Los datos están en la Confidence Database con licencia CC0<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Rahnev, D., Desender, K., Lee, A. L. F., et al. (2020). The Confidence Database. Nature Human Behaviour, 4, 317–325. Data: OSF s46pr, CC0.">6</a>]</sup>.

```python
dots = pd.read_csv(fetch("https://osf.io/download/u6vbe/", "data_Xiang_2021.csv"))
dots = dots[
    (dots["Response"] >= 0) & (dots["Response"] <= 150)
].copy()  # a few typed answers are impossible
dots["offset"] = (
    dots["Stimulus"] - dots["AveStim"]
)  # how far the array was from the block's announced mean
dots["answer"] = dots["Response"] - dots["AveStim"]
print(f"{dots['Subj_idx'].nunique()} people, {len(dots):,} estimates")
SIGMA_PRIOR = dots["offset"].std()  # the spread of the arrays around the announced mean
print(f"prior spread {SIGMA_PRIOR:.2f} dots")

fig, ax = plt.subplots(figsize=(6.4, 4.6))
for duration, colour in [(100, COLORS["data"]), (2000, COLORS["dec"])]:
    g = dots[dots["Duration"] == duration]
    means = g.groupby("offset")["answer"].mean()
    slope, intercept = np.polyfit(g["offset"], g["answer"], 1)
    ax.plot(means.index, means.values, "o", color=colour, ms=4)
    ax.plot(
        [-15, 15],
        [intercept - 15 * slope, intercept + 15 * slope],
        color=colour,
        label=f"{duration} ms on screen, slope {slope:.2f}",
    )
ax.plot([-15, 15], [-15, 15], color=COLORS["line"], ls="--", label="perfect estimates")
ax.axhline(0, color=COLORS["att"], lw=0.8)
ax.set_xlabel("dots shown, relative to the block's mean")
ax.set_ylabel("dots reported, relative to the mean")
ax.legend()
ax.set_title("Short glimpses are pulled harder towards the mean")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>300 people, 71,384 estimates
prior spread 8.94 dots</code></pre>

<img class="tfs-output" src="/assets/posts/cog/03/es/output-02.png" alt="Cuanto más corto el vistazo, más pesa la media. El gráfico compara los puntos que dijo la gente con los que había, medidos unos y otros respecto a la media del bloque. Con 100 ms en pantalla la recta tiene una pendiente de 0,53 y con 2000 ms, de 0,74; la diagonal discontinua marca las respuestas perfectas. En el centro del gráfico las dos rectas pasan por debajo del cero" loading="lazy">

Las dos rectas tienen menos pendiente que la diagonal, así que, en promedio, las respuestas se acercan a la media anunciada. Con 100 ms se acercan mucho más. La pendiente es entonces de 0,53, frente a 0,74 con dos segundos.

Una pendiente de 0,53 quiere decir que 10 puntos de más en la pantalla suman a la respuesta solo unos 5. En el centro, además, las dos rectas pasan algo por debajo del cero. La gente dice menos puntos de los que hay, sobre todo cuando solo ha podido echar un vistazo.

Un observador bayesiano predice algo más preciso que «con menos tiempo pesa más la media». La pendiente es el peso $$w$$, y de $$w$$ se deduce el ruido de la medición, $$\sigma_m = \sigma_p\sqrt{(1-w)/w}$$.

De ese ruido se deduce, a su vez, cuánto deben dispersarse las respuestas alrededor de la recta, $$w\,\sigma_m$$. Podemos ajustar $$w$$ para cada persona y cada duración y comparar la dispersión prevista con la que hubo de verdad.

```python
rows = []
for (person, duration), g in dots.groupby(["Subj_idx", "Duration"]):
    w, c = np.polyfit(g["offset"], g["answer"], 1)
    residual = g["answer"] - (w * g["offset"] + c)
    rows.append({"person": person, "duration": duration, "w": w, "scatter": residual.std()})
fits = pd.DataFrame(rows)
fits = fits[
    (fits["w"] > 0.02) & (fits["w"] < 1)
].copy()  # weights outside (0, 1) have no Bayesian reading
fits["noise"] = SIGMA_PRIOR * np.sqrt((1 - fits["w"]) / fits["w"])
fits["predicted scatter"] = fits["w"] * fits["noise"]
table(
    fits.groupby("duration")[["w", "noise", "predicted scatter", "scatter"]]
    .median()
    .round(2)
)
paired = fits.pivot(index="person", columns="duration", values="w").dropna()
print(
    f"{(paired[100] < paired[2000]).mean():.0%} of {len(paired)} people "
    "lean harder on the mean at 100 ms"
)
for duration, g in fits.groupby("duration"):
    rho = spearmanr(g["w"], g["scatter"]).correlation
    print(
        f"{duration} ms: correlation between a person's weight and their scatter {rho:+.2f}"
    )
```

<pre class="tfs-printed" markdown="0"><code>93% of 274 people lean harder on the mean at 100 ms
100 ms: correlation between a person&#x27;s weight and their scatter +0.11
2000 ms: correlation between a person&#x27;s weight and their scatter +0.19</code></pre>

La dirección del efecto se confirma persona por persona. De las 274 con un ajuste válido en las dos duraciones, el 93% se apoya más en la media cuando ha visto los puntos poco tiempo. Las cantidades encajan peor.

Con 100 ms, un peso mediano de 0,52 implica un ruido de medición de 8,7 puntos y una dispersión de 4,4 alrededor de la recta, pero la dispersión real es de 6,3. Con 2000 ms la teoría dice 4,0 y los datos, 5,6. Las respuestas tienen más ruido del que cabría deducir de cuánto se acercan a la media, como ocurriría si una parte del ruido se añadiera después de la inferencia, al teclear el número.

Al comparar unas personas con otras, la predicción falla. Cuanto más ruidoso es un observador bayesiano, más debe apoyarse en la media. El peso de los sentidos y la dispersión deberían tener, por tanto, una correlación negativa, por lo menos entre quienes se fían más de sus ojos que de la media anunciada, que con dos segundos son la mayoría. La correlación es, en cambio, ligeramente positiva, de +0,11 con el vistazo corto y +0,19 con el largo.

El observador describe bien a la persona media y dice poco sobre quién se apoya más en la expectativa. Xiang y sus colegas encontraron en los datos una señal individual mejor. En cada ensayo preguntaban a la persona cuánta seguridad tenía en su respuesta, y esa confianza sí indicaba cuánto se acercaba a la media.

## 4. El cerebro espera que todo vaya despacio
{: id="4-a-prior-for-slow-motion"}

Con la velocidad el caso es más limpio. Aquí nadie anuncia lo que hay que esperar, así que la expectativa tiene que salir de toda una vida viendo moverse las cosas.

Yair Weiss, Eero Simoncelli y Edward Adelson propusieron en 2002 que el sistema visual supone que *«los movimientos lentos son más probables que los rápidos»*, y mostraron que esa única suposición basta para explicar una larga lista de ilusiones de movimiento<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Weiss, Y., Simoncelli, E. P., &amp; Adelson, E. H. (2002). Motion illusions as optimal percepts. Nature Neuroscience, 5(6), 598–604.">7</a>]</sup>.

La predicción más conocida es que un patrón tenue, de poco contraste, parece más lento que uno nítido que se mueve a la misma velocidad, porque con datos débiles pesa más la expectativa de lentitud. Peter Thompson ya lo había medido en 1982, con movimientos lentos ([Thompson, 1982](https://doi.org/10.1016/0042-6989(82)90153-5)).

Alan Stocker y Eero Simoncelli le dieron la vuelta al argumento y midieron la propia expectativa a partir de la conducta<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Stocker, A. A., &amp; Simoncelli, E. P. (2006). Noise characteristics and prior expectations in human visual speed perception. Nature Neuroscience, 9(4), 578–585.">8</a>]</sup>. Cinco personas miraron, uno al lado del otro, dos patrones en movimiento, el de referencia y el de prueba, con contrastes distintos, y dijeron cuál iba más rápido. Lo hicieron 24 480 veces entre todas.

El laboratorio de Stocker subió los ensayos en bruto a GitHub junto con un artículo posterior<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Zhang, L.-Q., &amp; Stocker, A. A. (2022). Prior expectations in visual speed perception predict encoding characteristics of neurons in area MT. Journal of Neuroscience, 42(14), 2951–2962. Data: cpc-lab-stocker/SpeedPrior2021.">9</a>]</sup>. El repositorio no tiene licencia, así que el notebook descarga los archivos y no los redistribuye.

```python
STOCKER = "https://raw.githubusercontent.com/cpc-lab-stocker/Speed_Prior_2021/main"
SPEED = STOCKER + "/behavior/NN2006/"


def speed_trials(subject):
    mat = loadmat(fetch(SPEED + f"SUB{subject}.mat", f"speed_SUB{subject}.mat"))
    m = np.asarray(mat[[k for k in mat if not k.startswith("__")][0]], float)
    m = m if m.shape[0] == 11 else m.T
    t = pd.DataFrame(
        {"v_ref": m[0], "c_ref": m[1], "v_test": m[2], "c_test": m[3], "faster": m[8]}
    )
    return t[(t["v_ref"] > 0) & (t["v_test"] > 0) & np.isfinite(t).all(1)].reset_index(
        drop=True
    )


SUBJECTS = [
    1,
    2,
    4,
    5,
]  # subject 3 ran only two contrasts and is left out, as in Zhang and Stocker
speed = {s: speed_trials(s) for s in SUBJECTS}
print({s: len(t) for s, t in speed.items()}, "trials")
t = speed[1]
near = t[(t["c_ref"] == 0.5) & (np.abs(np.log(t["v_test"] / t["v_ref"])) < 0.15)]
table(
    near.groupby("c_test")["faster"]
    .mean()
    .rename("share 'test looked faster'")
    .to_frame()
    .round(3)
)
```

<pre class="tfs-printed" markdown="0"><code>{1: 5760, 2: 5759, 4: 5760, 5: 6240} trials</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">share &#x27;test looked faster&#x27;</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.39</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.39</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.44</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.43</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.48</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.51</td></tr></tbody></table></div>

El efecto se ve antes de ajustar ningún modelo. Con el patrón de referencia a un contraste de 0,5 y el de prueba más o menos a la misma velocidad, la primera persona dijo que el de prueba iba más rápido el 39% de las veces cuando su contraste era el más bajo y el 51% cuando era el más alto. El patrón tenue parece más lento.

El modelo del observador trabaja con el logaritmo de la velocidad, porque ahí el ruido del sistema visual es más o menos constante. Un patrón de contraste $$c$$ da una medición con una dispersión $$\sigma(c)$$, que crece cuando el contraste baja. Cerca de una velocidad de referencia, el logaritmo de la distribución a priori se parece a una recta de pendiente $$a$$; si se espera un movimiento lento, $$a < 0$$. En la distribución a posteriori cada estimación se desplaza entonces en $$a\,\sigma(c)^2$$, y el patrón más ruidoso es el que más se desplaza hacia las velocidades bajas. La probabilidad de que el patrón de prueba parezca más rápido es

$$P(\text{más rápido}) = \Phi\!\left(\frac{\log v_t - \log v_r + a\,(\sigma_t^2 - \sigma_r^2)}{\sqrt{\sigma_t^2 + \sigma_r^2}}\right).$$

Para cada persona, salvo la número 3, que solo vio dos contrastes, ajustamos, por máxima verosimilitud, un nivel de ruido por contraste y una pendiente por velocidad de referencia. Después integramos las pendientes y con eso recuperamos la distribución a priori.

```python
def fit_speed(t):
    refs, contrasts = np.unique(t["v_ref"]), np.unique(np.r_[t["c_ref"], t["c_test"]])
    i_ref = np.searchsorted(refs, t["v_ref"])
    i_cr, i_ct = (
        np.searchsorted(contrasts, t["c_ref"]),
        np.searchsorted(contrasts, t["c_test"]),
    )
    shift = np.log(t["v_test"].to_numpy()) - np.log(t["v_ref"].to_numpy())
    faster = t["faster"].to_numpy()

    def nll(p):
        sigma, slope = np.exp(p[: len(contrasts)]), p[len(contrasts) :]
        st, sr = sigma[i_ct], sigma[i_cr]
        prob = norm.cdf((shift + slope[i_ref] * (st**2 - sr**2)) / np.sqrt(st**2 + sr**2))
        prob = np.clip(prob, 1e-4, 1 - 1e-4)
        return -(faster * np.log(prob) + (1 - faster) * np.log(1 - prob)).sum()

    start = np.r_[np.full(len(contrasts), np.log(0.3)), np.full(len(refs), -1.0)]
    p = minimize(nll, start, method="L-BFGS-B").x
    return refs, contrasts, np.exp(p[: len(contrasts)]), p[len(contrasts) :]


speed_fits = {s: fit_speed(t) for s, t in speed.items()}
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for s, (refs, contrasts, sigma, slope) in speed_fits.items():
    axes[0].plot(contrasts, sigma, "o-", label=f"person {s}")
    log_v = np.log(refs)
    log_prior = np.concatenate(
        [[0], np.cumsum(np.diff(log_v) * (slope[1:] + slope[:-1]) / 2)]
    )
    axes[1].plot(refs, log_prior - log_prior.max(), "o-", label=f"person {s}")
axes[0].set_xscale("log")
axes[0].set_xlabel("contrast")
axes[0].set_ylabel("noise in log speed")
axes[0].set_title("Fainter patterns give noisier measurements")
axes[1].set_xscale("log")
axes[1].set_xlabel("speed, degrees per second")
axes[1].set_ylabel("log prior, relative")
axes[1].set_title("The prior recovered from the judgments")
axes[1].legend()
plt.tight_layout()
plt.show()
table(
    pd.DataFrame(
        {
            f"person {s}": pd.Series(slope, index=refs)
            for s, (refs, _, _, slope) in speed_fits.items()
        }
    )
    .rename_axis("reference speed")
    .round(2)
)
```

<img class="tfs-output" src="/assets/posts/cog/03/es/output-03.png" alt="Cuanto más tenue el patrón, más ruidosa la medición. A la izquierda, el ruido en el logaritmo de la velocidad según el contraste, con una curva por persona; todas bajan, aunque la de la persona 4 remonta un poco con los contrastes altos. A la derecha, el logaritmo de la distribución a priori recuperada según la velocidad, que cae en las cuatro personas" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">person 1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">person 2</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">person 4</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">person 5</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-10.79</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-2.39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-6.73</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-3.61</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-10.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-2.28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-5.51</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-5.51</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-8.79</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-2.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-4.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-5.65</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-5.73</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1.67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-4.45</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-8.45</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1.41</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1.39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-4.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-9.23</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1.18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-4.01</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-7.33</td></tr></tbody></table></div>

En las cuatro personas el ruido ajustado baja a medida que el contraste sube, con un pequeño repunte al final en una de ellas. Un patrón tenue se mide con menos precisión. Las pendientes son negativas a casi todas las velocidades, así que la distribución recuperada cae a medida que la velocidad crece, y lo que el sistema visual espera es movimiento lento.

En tres de las cuatro personas la caída es más brusca a las velocidades más bajas y luego se suaviza, lo que da una distribución con colas más pesadas que las de una gaussiana, como habían descrito Stocker y Simoncelli. En la otra, la número 5, se hace cada vez más brusca casi hasta el final.

De ahí sale la explicación de manual de por qué la niebla es peligrosa. Con poco contraste todo parece moverse más despacio, y los conductores aceleran sin darse cuenta<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Referencia 10: Snowden, R. J., Stimpson, N., &amp; Ruddle, R. A. (1998). Speed perception fogs up as visibility drops. Nature, 392, 450.">10</a>]</sup>. Al volante el asunto resultó más interesante.

Paolo Pretto y sus colegas sentaron a varios conductores en un simulador y solo encontraron el efecto de manual cuando el contraste bajaba por igual a todas las distancias, como a través de un parabrisas empañado. Los conductores iban entonces a 101 km/h, frente a los 85 con tiempo despejado.

Con una niebla realista, en la que el contraste se pierde con la distancia, el mundo parecía ir más rápido, y ellos frenaban hasta 71 km/h<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Referencia 11: Pretto, P., Bresciani, J.-P., Rainer, G., &amp; Bülthoff, H. H. (2012). Foggy perception slows us down. eLife, 1, e00031.">11</a>]</sup>. La expectativa era la misma en los dos casos, y lo que cambió fue la forma de los datos.

## 5. Dos sentidos y una sola estimación
{: id="5-two-senses-one-estimate"}

El mismo reparto de pesos funciona entre un sentido y otro. En 2002 Marc Ernst y Martin Banks pidieron a sus participantes que juzgaran la altura de una barra en relieve que veían en una pantalla estereoscópica y tocaban con el pulgar y el índice a través de unos robots que imitaban su resistencia<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Referencia 12: Ernst, M. O., &amp; Banks, M. S. (2002). Humans integrate visual and haptic information in a statistically optimal fashion. Nature, 415, 429–433.">12</a>]</sup>.

El truco era un conflicto que nadie notó. La barra que veían y la que tocaban diferían en altura hasta en 6 mm. Para variar la fiabilidad de la vista, a la imagen se le añadía ruido de profundidad, desde el 0% hasta el 200% de los 3 cm que sobresalía la barra.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/03/es/cue-light.png" width="760" alt="Dos sentidos dan una sola estimación, más precisa que la de cualquiera de los dos. Según Ernst y Banks (2002), la vista informa de la altura de una barra con algo de ruido y el tacto con más, y el cerebro promedia los dos según su precisión. La curva conjunta queda entre ambas, más cerca del sentido más fiable, y es más estrecha que las otras" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/03/es/cue-dark.png" width="760" alt="Dos sentidos dan una sola estimación, más precisa que la de cualquiera de los dos. Según Ernst y Banks (2002), la vista informa de la altura de una barra con algo de ruido y el tacto con más, y el cerebro promedia los dos según su precisión. La curva conjunta queda entre ambas, más cerca del sentido más fiable, y es más estrecha que las otras" loading="lazy">

Los datos en bruto no son públicos, pero los umbrales están en el artículo, y con ellos se puede calcular la predicción que el experimento ponía a prueba. Con el tacto, el umbral de discriminación, la diferencia mínima que se llega a notar, era de unas 0,085 veces la altura de la barra, que medía 55 mm. Con la vista iba de 0,04 veces la altura sin ruido a 0,2 veces con un 200% de ruido. Los umbrales son proporcionales al ruido $$\sigma$$, y de ellos salen directamente los pesos.

```python
height = 55.0
touch = 0.085 * height
vision = np.linspace(0.04, 0.2, 4) * height  # the four noise levels, 0% to 200%
weight_vision = (1 / vision**2) / (1 / vision**2 + 1 / touch**2)
combined = np.sqrt(1 / (1 / vision**2 + 1 / touch**2))
table(
    pd.DataFrame(
        {
            "visual noise, %": [0, 67, 133, 200],
            "vision, mm": vision.round(1),
            "touch, mm": round(touch, 1),
            "weight on vision": weight_vision.round(2),
            "both senses, mm": combined.round(1),
        }
    )
)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">visual noise, %</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">vision, mm</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">touch, mm</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">weight on vision</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">both senses, mm</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.82</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.45</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">133</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">200</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.30</td></tr></tbody></table></div>

Con la imagen limpia, un observador óptimo le da a la vista el 82% del peso. Con un 200% de ruido le da solo el 15%, y pasa a dominar el tacto.

La estimación conjunta siempre es al menos tan precisa como la del mejor de los dos sentidos, y la ganancia es mayor cuando los dos son más o menos igual de fiables. Con un 67% de ruido, los dos juntos bajan el umbral de unos 5 mm a 3,5. Ernst y Banks midieron exactamente ese patrón.

A medida que el ruido crecía, sus participantes daban menos peso a la vista, y con los dos sentidos los umbrales quedaron cerca de estas predicciones. Participaron cuatro personas, y ninguna se dio cuenta de que lo que veía y lo que tocaba no coincidían.

## 6. El mundo enseña qué esperar
{: id="6-priors-from-the-world-and-a-twist"}

¿De dónde saca el cerebro sus expectativas? La respuesta obvia es que las saca de la estadística del mundo en que vive. Tomemos la orientación de las líneas.

En las fotografías, da igual si son de ciudades o de bosques, hay más bordes verticales y horizontales que oblicuos. Ahna Girshick, Michael Landy y Eero Simoncelli mostraron que, cuando la gente juzga una orientación, se guía por una expectativa que coincide con esa estadística<sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Referencia 13: Girshick, A. R., Landy, M. S., &amp; Simoncelli, E. P. (2011). Cardinal rules: visual orientation perception reflects knowledge of environmental statistics. Nature Neuroscience, 14(7), 926–932.">13</a>]</sup>.

Podemos medirla por nuestra cuenta en las 24 fotografías de prueba de Kodak, que, según la página que las aloja, la empresa publicó para que se usaran sin restricciones.

```python
kodak = []
for n in range(1, 4 if SMOKE else 25):
    image = Image.open(
        fetch(f"https://r0k.us/graphics/kodak/kodak/kodim{n:02d}.png", f"kodim{n:02d}.png")
    )
    kodak.append(np.asarray(image.convert("L"), float) / 255)
counts = np.zeros(180)
for image in kodak:
    smooth = ndimage.gaussian_filter(image, 1.0)
    gx, gy = ndimage.sobel(smooth, 1), ndimage.sobel(smooth, 0)
    strength = np.hypot(gx, gy)
    angle = (
        np.degrees(np.arctan2(gy, gx)) + 90
    ) % 180  # the edge runs perpendicular to the gradient
    strong = strength > np.quantile(strength, 0.9)
    counts += np.histogram(
        angle[strong], bins=180, range=(0, 180), weights=strength[strong]
    )[0]
prior = ndimage.gaussian_filter1d(counts / counts.sum(), 4, mode="wrap")
prior /= prior.sum()
theta = np.arange(180) + 0.5
cardinal = np.abs(((theta + 45) % 90) - 45) < 10
print(
    f"{prior[cardinal].sum():.1%} of edge energy within 10° of vertical or horizontal, "
    "against "
    f"{cardinal.mean():.1%} if all orientations were equal"
)
```

<pre class="tfs-printed" markdown="0"><code>43.3% of edge energy within 10° of vertical or horizontal, against 22.2% if all orientations were equal</code></pre>

Con esta distribución a priori y unas mediciones ruidosas, un observador bayesiano simple debería desplazar cada orientación hacia la cardinal más cercana, es decir, la vertical o la horizontal, igual que las respuestas sobre los puntos se acercaban a su media. Los datos humanos dicen otra cosa.

Cuando una persona ve una sola barra y reproduce su orientación, sus errores *se alejan* de la vertical y de la horizontal<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Referencia 14: Taylor, R., &amp; Bays, P. M. (2018). Efficient coding in visual working memory accounts for stimulus-specific variations in recall. Journal of Neuroscience, 38(32), 7132–7142. Data: OSF 2ghms, GPL-3.0.">14</a>]</sup>. Usamos los datos de Bays (2014), que Taylor y Bays compartieron con licencia GPL-3.0. Son ocho personas y unos 1800 ensayos con una sola barra.

```python
bars = pd.read_csv(fetch("https://osf.io/download/xsuhz/", "Bays_2014_data.csv"))
bars = bars[bars["n_items"] == 1].copy()
bars["orientation"] = (
    np.degrees(bars["target"]) / 2 % 180
)  # angles are stored doubled, in radians
bars["error"] = np.degrees(np.angle(np.exp(1j * bars["error"]))) / 2
bins = np.arange(0, 181, 10)
human_bias = bars.groupby(pd.cut(bars["orientation"], bins), observed=False)["error"].mean()
print(f"{len(bars):,} trials, error spread {bars['error'].std():.1f}°")


def von_mises(d, kappa):  # for a 180°-periodic variable, d in degrees
    return np.exp(kappa * np.cos(np.radians(2 * d)))


OFFSETS = np.linspace(-90, 90, 361)[:-1]  # measurement noise, integrated on a grid


def observer_bias(efficient, kappa):
    """Mean error at each orientation of a Bayesian observer with the photographs' prior.

    efficient=False: noise is the same at every orientation. efficient=True: the
    observer spends its precision where orientations are common (Wei & Stocker, 2015),
    measuring in a space where the prior is flat."""
    sensory = np.cumsum(prior) * 180 if efficient else theta
    weights = von_mises(OFFSETS, kappa) / von_mises(OFFSETS, kappa).sum()
    out = []
    for t in theta:
        measured = np.interp(t, theta, sensory) + OFFSETS
        posterior = von_mises(sensory[None, :] - measured[:, None], kappa) * prior[None, :]
        estimate = np.degrees(np.angle((posterior * np.exp(2j * np.radians(theta))).sum(1)))
        error = np.degrees(np.angle(np.exp(1j * np.radians(estimate - 2 * t)))) / 2
        out.append((weights * error).sum())
    return np.array(out)


def noise_sd(kappa):  # the spread of a measurement, in degrees of orientation
    weights = von_mises(OFFSETS, kappa) / von_mises(OFFSETS, kappa).sum()
    return np.sqrt((weights * OFFSETS**2).sum())


# no fitting to the biases: the noise is set to match the spread of people's errors
KAPPA = min(np.arange(2, 20.5, 0.5), key=lambda k: abs(noise_sd(k) - bars["error"].std()))
print(
    f"measurement noise {noise_sd(KAPPA):.1f}° (kappa {KAPPA:g}), "
    f"people's errors spread {bars['error'].std():.1f}°"
)
plain, efficient = observer_bias(False, KAPPA), observer_bias(True, KAPPA)
centres = (bins[:-1] + bins[1:]) / 2
for name, model in [("plain observer", plain), ("efficient coding", efficient)]:
    predicted = np.interp(centres, theta, model)
    r = np.corrcoef(predicted, human_bias.values)[0, 1]
    slope = np.polyfit(predicted, human_bias.values, 1)[0]
    print(
        f"{name:17} correlation with people's biases {r:+.2f}, people = {slope:.2f} × model"
    )
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(theta, prior * 180, color=COLORS["att"])
axes[0].axhline(1, color=COLORS["line"], ls="--")
axes[0].set_xlabel("orientation, degrees (0 and 180 horizontal, 90 vertical)")
axes[0].set_ylabel("density relative to uniform")
axes[0].set_title("Edge orientations in 24 photographs")
centres = (bins[:-1] + bins[1:]) / 2
axes[1].plot(
    centres, human_bias.values, "o", color=COLORS["dec"], label="people (Bays, 2014)"
)
axes[1].plot(theta, plain, color=COLORS["muted"], ls="--", label="plain Bayesian observer")
axes[1].plot(
    theta, efficient, color=COLORS["enc"], label="efficient coding, the same prior"
)
axes[1].axhline(0, color=COLORS["line"], lw=0.8)
axes[1].set_xlabel("orientation shown, degrees")
axes[1].set_ylabel("mean error, degrees")
axes[1].set_title("Errors push away from vertical and horizontal")
axes[1].legend(fontsize=9)
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>1,798 trials, error spread 10.2°
measurement noise 10.2° (kappa 8.5), people&#x27;s errors spread 10.2°
plain observer    correlation with people&#x27;s biases -0.90, people = -1.44 × model
efficient coding  correlation with people&#x27;s biases +0.92, people = 1.11 × model</code></pre>

<img class="tfs-output" src="/assets/posts/cog/03/es/output-04.png" alt="Los bordes de las fotos se concentran en la horizontal y la vertical, y los errores de la gente se alejan de ellas. A la izquierda, la densidad de cada orientación en 24 fotografías comparada con un reparto uniforme, con picos en 0, 90 y 180 grados. A la derecha, el error medio según la orientación mostrada. Los puntos de las personas (Bays, 2014) siguen la curva de la codificación eficiente; la del observador bayesiano simple, discontinua, va en sentido contrario" loading="lazy">

En las fotografías, el 43,3% de la energía de los bordes está a menos de 10° de la vertical o la horizontal; si todas las orientaciones fueran igual de frecuentes, sería el 22%. Los bordes más comunes de todos son los horizontales.

El observador bayesiano simple hace lo que le dicta su aritmética y desplaza cada orientación hacia la cardinal más cercana. Nada más pasar la horizontal sus errores son negativos; poco antes de la vertical, positivos. La gente hace lo contrario.

Una barra inclinada 15° respecto a la horizontal se reproduce unos 6° más lejos de ella, y otra a la que le faltan 5° para la vertical, unos 4° más lejos de la vertical. La correlación entre lo que predice el observador simple y los sesgos humanos es de −0,90.

Una lectura ingenua daría aquí por refutado el cerebro bayesiano. Xue-Xin Wei y Alan Stocker mostraron en 2015 que sobrevive, siempre que la expectativa dé forma también a las propias mediciones<sup class="cite">[<a href="#ref-15" id="cite-15" data-ref="15" aria-label="Referencia 15: Wei, X.-X., &amp; Stocker, A. A. (2015). A Bayesian observer model constrained by efficient coding can explain &#x27;anti-Bayesian&#x27; percepts. Nature Neuroscience, 18(10), 1509–1517.">15</a>]</sup>.

Un sistema visual que ve muchos bordes verticales y horizontales dedica más neuronas a esas orientaciones y las mide con más precisión. Es el principio de la **codificación eficiente**.

El ruido deja entonces de ser uniforme. Cerca de una orientación cardinal, la verosimilitud es estrecha por el lado de la cardinal y ancha por el otro, y eso empuja la distribución a posteriori lejos del pico de la distribución a priori.

Démosle al observador esa codificación, con la misma distribución a priori sacada de las mismas fotos y un nivel de ruido que solo depende de cuánto se dispersan los errores de la gente. Sus sesgos cambian de signo. La correlación con los humanos es de +0,92, y también el tamaño de los sesgos es casi el correcto, porque los de la gente son 1,11 veces los del modelo.

<div class="callout" markdown="1">
<p class="callout-label">Para ingenieros</p>

En este observador la distribución a priori aparece dos veces, primero en cómo se toma la medida y luego en cómo se lee. Un modelo que aprende la estadística de sus entradas en el codificador, además de en el decodificador, puede cometer errores que, vistos desde fuera, parecen «antibayesianos» y, desde dentro, son óptimos.
</div>

## 7. Ilusiones ópticas para personas y para una máquina
{: id="7-optical-illusions-in-people-and-in-a-machine"}

Las ilusiones ópticas clásicas encajan en el mismo esquema. En la de Ponzo hay dos líneas iguales entre dos rieles que convergen, y la de arriba parece más larga. Las líneas que convergen suelen indicar profundidad, y un objeto más lejano que proyecta la misma imagen tiene que ser más grande. Esa expectativa sobre la geometría del mundo, excelente en un pasillo, engaña en una hoja plana.

Dominique Makowski y sus colegas convirtieron diez ilusiones como esta en un juego<sup class="cite">[<a href="#ref-16" id="cite-16" data-ref="16" aria-label="Referencia 16: Makowski, D., Te, A. S., Kirk, S., Liang, N. Z., &amp; Chen, S. H. A. (2023). A novel visual illusion paradigm provides evidence for a general factor of illusion sensitivity and personality correlates. Scientific Reports, 13, 6594. Data: RealityBending/IllusionGameValidation.">16</a>]</sup>. Su biblioteca de Python, Pyllusion, dibuja cada una con la fuerza que se le pida, a favor o en contra de la respuesta correcta, y con cualquier diferencia real entre las dos figuras que hay que comparar<sup class="cite">[<a href="#ref-17" id="cite-17" data-ref="17" aria-label="Referencia 17: Makowski, D., Lau, Z. J., Pham, T., Boyce, W. P., &amp; Chen, S. H. A. (2021). A parametric framework to generate visual illusions using Python. Perception, 50(11), 950–965.">17</a>]</sup>.

La gente tenía que decir, lo más rápido posible, qué línea era más larga o qué círculo más grande. Los datos ensayo por ensayo, de 256 personas, están en GitHub sin licencia, así que el notebook los descarga y muestra solo resúmenes.

```python
GAME = "https://raw.githubusercontent.com/RealityBending/IllusionGameValidation/main/data/"
game = pd.concat(
    [
        pd.read_csv(fetch(GAME + name, name))
        for name in ["study2_part1.csv", "study2_part2.csv"]
    ],
    ignore_index=True,
)
ILLUSIONS = ["Müller-Lyer", "Ponzo", "Ebbinghaus"]
game = game[game["Illusion_Type"].isin(ILLUSIONS)]
print(
    f"{game['Participant'].nunique()} people, {len(game):,} trials "
    f"on {len(ILLUSIONS)} illusions"
)
fig, ax = plt.subplots(figsize=(7.6, 4.2))
for name, colour in zip(ILLUSIONS, [COLORS["dec"], COLORS["data"], COLORS["att"]]):
    g = game[game["Illusion_Type"] == name]
    strength = g["Illusion_Strength"] / g["Illusion_Strength"].abs().max()
    errors = g.groupby(strength)["Error"].mean()
    ax.plot(errors.index, errors.values * 100, "o-", color=colour, label=name)
ax.axvline(0, color=COLORS["line"], lw=0.8)
ax.set_xlabel(
    "strength of the illusion (negative: it helps, positive: it misleads), scaled to ±1"
)
ax.set_ylabel("errors, %")
ax.set_title("People err more as the illusion misleads harder")
ax.legend()
plt.show()
extremes = game.assign(
    strength=game["Illusion_Strength"]
    / game.groupby("Illusion_Type")["Illusion_Strength"].transform(lambda v: v.abs().max())
)
table(
    extremes[extremes["strength"].isin([-1, 0, 1])]
    .pivot_table(index="Illusion_Type", columns="strength", values="Error")
    .mul(100)
    .round(1)
    .rename(columns={-1: "helps most", 0: "neutral", 1: "misleads most"})
)
```

<pre class="tfs-printed" markdown="0"><code>256 people, 98,088 trials on 3 illusions</code></pre>

<img class="tfs-output" src="/assets/posts/cog/03/es/output-05.png" alt="Cuanto más engaña la ilusión, más se equivoca la gente. Porcentaje de errores según la fuerza de la ilusión, de −1, donde más ayuda, a +1, donde más engaña. Mientras ayuda, las tres curvas se quedan por debajo del 10%; cuando engaña, suben hasta alrededor del 60% en Ebbinghaus, el 73% en Ponzo y el 82% en Müller-Lyer" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">helps most</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">neutral</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">misleads most</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">82.30</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">73.20</td></tr></tbody></table></div>

Cuando el contexto ayuda, la gente casi nunca falla. Con la ilusión a plena fuerza se equivoca entre el 3 y el 5% de las veces. Cuando el contexto engaña, los errores crecen con la fuerza de la ilusión hasta llegar al 60% en los círculos de Ebbinghaus, al 73% en Ponzo y al 82% en Müller-Lyer, en promedio para todas las diferencias reales.

Las buenas expectativas sobre la profundidad y el tamaño nos engañan de manera sistemática. Cuanto más insiste el contexto, más a menudo le creemos.

¿Tiene las mismas expectativas una máquina que ha aprendido de miles de millones de imágenes? Le mostramos las mismas figuras a Qwen2-VL-7B, un modelo abierto de visión y lenguaje<sup class="cite">[<a href="#ref-18" id="cite-18" data-ref="18" aria-label="Referencia 18: Wang, P., Bai, S., Tan, S., et al. (2024). Qwen2-VL: enhancing vision-language model&#x27;s perception of the world at any resolution. arXiv. Weights: Qwen/Qwen2-VL-7B-Instruct, Apache 2.0.">18</a>]</sup>, comprimido a 4 bits para que quepa en una T4.

Con cada imagen le hacemos la pregunta que contestaron las personas y medimos hacia cuál de las dos respuestas se inclina y cuánto, es decir, la diferencia entre los logits de la primera palabra de cada una. Tomamos las quince fuerzas y las cuatro diferencias reales más grandes, en las que la gente casi siempre acertaba si no había ilusión.

```python
# the images the people saw: every strength, the four largest differences, both sides
FUNCS = {
    "Müller-Lyer": (pyllusion.MullerLyer, {}),
    "Ponzo": (pyllusion.Ponzo, {}),
    "Ebbinghaus": (pyllusion.Ebbinghaus, {"distance": 0.9}),
}  # Ebbinghaus as in the study's script
cells = game.groupby(
    ["Illusion_Type", "Illusion_Strength", "Illusion_Side", "Illusion_Difference"],
    as_index=False,
)["Error"].mean()
largest = cells.groupby("Illusion_Type")["Illusion_Difference"].transform(
    lambda d: d >= sorted(d.unique())[-4]
)
cells = cells[largest].reset_index(drop=True)
QUESTIONS = {
    "Müller-Lyer": (
        "Which red line is longer, the top one or the bottom one? "
        "Answer with one word: top or bottom.",
        "top",
        "bottom",
    ),
    "Ponzo": (
        "Which red line is longer, the top one or the bottom one? "
        "Answer with one word: top or bottom.",
        "top",
        "bottom",
    ),
    "Ebbinghaus": (
        "Which red circle is bigger, the left one or the right one? "
        "Answer with one word: left or right.",
        "left",
        "right",
    ),
}
fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
for ax, name in zip(axes, ILLUSIONS):
    func, kwargs = FUNCS[name]
    ax.imshow(
        func(
            illusion_strength=cells.loc[
                cells["Illusion_Type"] == name, "Illusion_Strength"
            ].max(),
            difference=0,
            **kwargs,
        ).to_image(width=400, height=400)
    )
    ax.set_title(f"{name}, equal targets")
    ax.set_axis_off()
plt.tight_layout()
plt.show()

if device == "cuda":
    if importlib.util.find_spec("bitsandbytes") is None:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"]
        )
    from transformers import (
        AutoProcessor,
        BitsAndBytesConfig,
        Qwen2VLForConditionalGeneration,
    )

    VLM = "Qwen/Qwen2-VL-7B-Instruct"  # Apache-2.0; 4-bit weights fit a T4
    processor = AutoProcessor.from_pretrained(
        VLM, min_pixels=256 * 28 * 28, max_pixels=256 * 28 * 28
    )
    vlm = Qwen2VLForConditionalGeneration.from_pretrained(
        VLM,
        device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        ),
    ).eval()

    @torch.no_grad()
    def leaning(image, question, first, second):
        """How much more the model wants to answer `first` than `second`, in logits."""
        messages = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": question}],
            }
        ]
        prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=[prompt], images=[image], return_tensors="pt").to("cuda")
        logits = vlm(**inputs).logits[0, -1].float()
        ids = [
            processor.tokenizer(w, add_special_tokens=False).input_ids[0]
            for w in (first, second)
        ]
        return (logits[ids[0]] - logits[ids[1]]).item()

    start = time.time()
    answers = []
    for row in cells.itertuples():
        func, kwargs = FUNCS[row.Illusion_Type]
        signed = (
            row.Illusion_Difference * row.Illusion_Side
        )  # > 0: the top line or the left circle is larger
        image = (
            func(illusion_strength=row.Illusion_Strength, difference=signed, **kwargs)
            .to_image(width=800, height=800)
            .convert("RGB")
        )
        answers.append(leaning(image, *QUESTIONS[row.Illusion_Type]))
    cells["leaning"] = answers
    print(f"{len(cells)} images in {time.time() - start:.0f} s")
    del vlm
    torch.cuda.empty_cache()
else:
    print("the vision language model needs a GPU; the rest of the lesson runs without one")
```

<img class="tfs-output" src="/assets/posts/cog/03/es/output-06.png" alt="Tres ilusiones con las figuras rojas iguales. En la de Müller-Lyer hay dos líneas rojas del mismo largo; las puntas de la de arriba se cierran sobre ella y las de la de abajo se abren hacia fuera. En la de Ponzo, dos líneas rojas iguales entre dos rieles que convergen hacia arriba. En la de Ebbinghaus, dos círculos rojos iguales, uno rodeado de círculos negros pequeños y otro de círculos negros grandes" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>192 images in 433 s</code></pre>

```python
if "leaning" in cells:
    cells["truth"] = np.sign(cells["Illusion_Difference"] * cells["Illusion_Side"])
    by_illusion = cells.groupby("Illusion_Type")["leaning"]
    print(
        "the model's mean leaning towards the first option:",
        by_illusion.mean().round(2).to_dict(),
    )
    # judge the model like a psychophysicist: subtract its response bias before scoring it
    cells["model correct"] = (
        np.sign(cells["leaning"] - by_illusion.transform("median")) == cells["truth"]
    )
    cells["people correct"] = 1 - cells["Error"]
    cells["context"] = np.select(
        [cells["Illusion_Strength"] < 0, cells["Illusion_Strength"] > 0],
        ["helps", "misleads"],
        "neutral",
    )
    compare = (
        cells[cells["context"] != "neutral"]
        .pivot_table(
            index="Illusion_Type",
            columns="context",
            values=["people correct", "model correct"],
        )
        .mul(100)
        .round(1)
    )
    display(table(compare))
    for name, g in cells.groupby("Illusion_Type"):
        rho = spearmanr(g["leaning"], g["truth"]).correlation
        print(
            f"{name:12} correlation of the model's leaning with the true answer {rho:+.2f}"
        )
```

<pre class="tfs-printed" markdown="0"><code>the model&#x27;s mean leaning towards the first option: {&#x27;Ebbinghaus&#x27;: 2.66, &#x27;Müller-Lyer&#x27;: 1.77, &#x27;Ponzo&#x27;: 1.41}</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;model correct&#x27;, &#x27;helps&#x27;)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;model correct&#x27;, &#x27;misleads&#x27;)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;people correct&#x27;, &#x27;helps&#x27;)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;people correct&#x27;, &#x27;misleads&#x27;)</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">92.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">97.40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">86.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">39.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">96.40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">97.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.70</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">85.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">97.40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">83.60</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>Ebbinghaus   correlation of the model&#x27;s leaning with the true answer +0.86
Müller-Lyer  correlation of the model&#x27;s leaning with the true answer +0.53
Ponzo        correlation of the model&#x27;s leaning with the true answer +0.09</code></pre>

Antes de comparar hay que saber dos cosas. La primera es que el modelo tiene la arraigada costumbre de nombrar la primera opción que se le ofrece. En promedio se inclina hacia «top» (arriba) o «left» (izquierda) entre 1,4 y 2,7 logits, sea cual sea la imagen.

Un psicofísico lo llamaría sesgo de respuesta y lo descontaría antes de evaluar. Nosotros hacemos lo mismo, y para calificar al modelo miramos si se inclina más o menos que su propia mediana.

La segunda es que esa inclinación sí tiene que ver con la respuesta correcta. La relación es fuerte en los círculos de Ebbinghaus (correlación de +0,86), menor en Müller-Lyer (+0,53) y casi nula en Ponzo (+0,09).

Con las diferencias más grandes, la gente acierta el 97% de las veces si el contexto ayuda y, si engaña, entre el 61% (Müller-Lyer) y el 87% (Ebbinghaus). El modelo, descontado su sesgo, acierta en Ebbinghaus el 93% de las veces cuando el contexto ayuda y el 100% cuando engaña; en Müller-Lyer, el 39% y el 96%; en Ponzo, el 86% y el 11%.

Al modelo también lo engaña el contexto, pero a su manera. A la ilusión de Ebbinghaus es inmune. En la de Müller-Lyer cae al revés, porque elige la línea equivocada sobre todo cuando las puntas están orientadas del modo que *ayuda* a las personas.

El contexto de Ponzo, que con estas diferencias hace fallar a la gente más o menos una vez de cada siete, decide casi por completo las respuestas del modelo, que apenas se fija en las líneas. El modelo tiene expectativas propias, distintas de las que usamos las personas.

Un benchmark reciente encontró la misma brecha desde el otro lado. Los autores retocaron las ilusiones para que la respuesta habitual fuera falsa, y cinco grandes modelos de visión y lenguaje siguieron dando el 78% de las veces la respuesta que conocían de los manuales<sup class="cite">[<a href="#ref-19" id="cite-19" data-ref="19" aria-label="Referencia 19: Vo, A., Nguyen, K.-N., Taesiri, M. R., et al. (2025). Vision language models are biased. arXiv.">19</a>]</sup>.

## 8. Oír lo que no suena
{: id="8-hearing-what-isnt-there"}

En 2001 Harald Merckelbach y Vincent van de Ven pidieron a 44 estudiantes que escucharan ruido blanco y pulsaran un botón si oían *White Christmas* en la voz de Bing Crosby, que, según les dijeron, quizá sonaba muy baja de fondo. No sonó nunca.

Catorce estudiantes, el 32%, pulsaron el botón al menos una vez ([Merckelbach & van de Ven, 2001](https://doi.org/10.1016/S0005-7916(01)00029-5)). Según la explicación bayesiana, la receta de una alucinación es justo esa, una expectativa fuerte y unos datos débiles y ruidosos.

Albert Powers, Christoph Mathys y Philip Corlett convirtieron la receta en una tarea de laboratorio<sup class="cite">[<a href="#ref-20" id="cite-20" data-ref="20" aria-label="Referencia 20: Powers, A. R., Mathys, C., &amp; Corlett, P. R. (2017). Pavlovian conditioning-induced hallucinations result from overweighting of perceptual priors. Science, 357, 596–600.">20</a>]</sup>. La persona aprende que un tablero de ajedrez en la pantalla viene acompañado de un tono débil, ajustado a su umbral de detección. Luego el tono empieza a faltar.

Quienes oyen voces en su vida diaria tuvieron más alucinaciones de este tipo, que se llaman condicionadas, fuera cual fuera su diagnóstico. Nosotros usamos la versión grande de la tarea, la que Martin, Fisher, Eckert, Powers y Sterzer hicieron en línea y compartieron con licencia CC BY 4.0, con 447 personas y 360 ensayos cada una<sup class="cite">[<a href="#ref-21" id="cite-21" data-ref="21" aria-label="Referencia 21: Martin, F., Fisher, V. L., Eckert, A.-L., Powers, A. R., &amp; Sterzer, P. (2026). Individual threat-relevance accelerates belief-updating in conditioned hallucinations. Scientific Reports, 16, 19557. Data: OSF srhqd, CC BY 4.0.">21</a>]</sup>.

```python
heard = pyreadr.read_r(
    fetch("https://osf.io/download/r2ytx/", "conditioned_hallucinations.rds")
)
heard = (
    list(heard.values())[0]
    .sort_values(["participant_id", "block_number", "trial_number"])
    .reset_index(drop=True)
)
heard["tone"] = (
    heard["quest_level"] > 0
)  # 0: no tone; 1, 2, 3: tones heard 25%, 50%, 75% of the time
print(f"{heard['participant_id'].nunique()} people, {len(heard):,} trials")
table(
    heard.groupby("quest_level")["response"]
    .mean()
    .rename("share answering 'yes, a tone'")
    .to_frame()
    .rename(index={0: "no tone", 1: "faint", 2: "medium", 3: "clear"})
    .round(3)
)
absent = heard[~heard["tone"]]
print(f"'yes' on trials without a tone: {absent['response'].mean():.1%}")
print(
    "confidence (1 to 5) in a 'yes' without a tone "
    f"{absent.loc[absent['response'] == 1, 'confidence'].mean():.2f}, with a tone "
    f"{heard.loc[heard['tone'] & (heard['response'] == 1), 'confidence'].mean():.2f}"
)
```

<pre class="tfs-printed" markdown="0"><code>447 people, 160,920 trials
&#x27;yes&#x27; on trials without a tone: 14.6%
confidence (1 to 5) in a &#x27;yes&#x27; without a tone 2.44, with a tone 3.32</code></pre>

Ante los tonos claros la gente dijo «sí» el 86% de las veces y ante los débiles, el 34%. Cuando no sonaba nada, lo dijo de todos modos en el 14,6% de los ensayos. La seguridad que declaraba era menor con los tonos fantasma que con los reales, 2,44 frente a 3,32 en la escala de cinco puntos, pero aun así decía haberlos oído.

Según la lectura bayesiana, un tono fantasma debería ser más probable cuando la persona acaba de oír muchos tonos, porque entonces espera otro. Para no confundir ese efecto con el simple hecho de que unas personas dicen «sí» más que otras, comparamos a cada una consigo misma.

En cada ensayo sin tono tomamos la proporción de «sí» que esa persona dio en los 15 ensayos anteriores, le restamos su propia media y ordenamos los ensayos por el resultado.

```python
heard["recent_yes"] = heard.groupby("participant_id", observed=True)["response"].transform(
    lambda r: r.astype(float).shift(1).rolling(15, min_periods=10).mean()
)
absent = heard[~heard["tone"]].dropna(subset=["recent_yes"]).copy()
absent["recent_vs_own"] = absent["recent_yes"] - absent.groupby(
    "participant_id", observed=True
)["recent_yes"].transform("mean")
absent["bin"] = pd.qcut(
    absent["recent_vs_own"], 5, labels=["much less", "less", "usual", "more", "much more"]
)
phantom = absent.groupby("bin", observed=True)["response"].mean() * 100
print(phantom.round(1).to_dict())
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.bar(phantom.index.astype(str), phantom.values, color=COLORS["dec"])
ax.set_xlabel("'yes' in the person's last 15 trials, compared with their own average")
ax.set_ylabel("'yes' on trials without a tone, %")
ax.set_title("Phantom tones follow recent experience")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;much less&#x27;: 11.1, &#x27;less&#x27;: 11.9, &#x27;usual&#x27;: 13.4, &#x27;more&#x27;: 15.6, &#x27;much more&#x27;: 21.0}</code></pre>

<img class="tfs-output" src="/assets/posts/cog/03/es/output-07.png" alt="Los tonos fantasma dependen de la experiencia reciente. Porcentaje de «sí» en los ensayos sin tono según cuántos «sí» dio la persona en los últimos 15 ensayos, comparados con su propia media. Las cinco barras suben desde alrededor del 11%, cuando fueron muchos menos de lo habitual, hasta el 21%, cuando fueron muchos más" loading="lazy">

Los tonos fantasma dependen de lo que la persona acaba de oír. Tras una racha con muchos menos tonos de lo habitual, dijo haber oído uno en el 11,1% de los ensayos en silencio; tras una racha con muchos más, en el 21,0%. Los tonos recientes hacen esperar otro, y la expectativa llena el silencio.

<div class="callout" markdown="1">
<p class="callout-label">Para neurocientíficos</p>

Martin y sus colegas ajustaron a estos datos el filtro gaussiano jerárquico (HGF), que es el modelo de Powers et al., y encontraron que en esta muestra sana, reclutada en línea, la ansiedad como rasgo y la propensión a alucinar iban acompañadas de *menos* alucinaciones condicionadas. Powers et al. habían visto lo contrario en personas que alucinan a diario. La explicación por expectativas fuertes tiene buenos apoyos, pero también rivales; las revisiones sobre la psicosis documentan expectativas *debilitadas* en algunos niveles de la jerarquía<sup class="cite">[<a href="#ref-22" id="cite-22" data-ref="22" aria-label="Referencia 22: Sterzer, P., Adams, R. A., Fletcher, P., et al. (2018). The predictive coding account of psychosis. Biological Psychiatry, 84(9), 634–643.">22</a>, <a href="#ref-23" id="cite-23" data-ref="23" aria-label="Referencia 23: Corlett, P. R., Horga, G., Fletcher, P. C., Alderson-Day, B., Schmack, K., &amp; Powers, A. R. (2019). Hallucinations and strong priors. Trends in Cognitive Sciences, 23(2), 114–127.">23</a>]</sup>.
</div>

Las expectativas fuertes intervienen también en un fenómeno común e inofensivo. De las personas de 40 años en adelante que tienen baja visión, alrededor de una de cada cinco tiene el síndrome de Charles Bonnet. Ven cosas que no están ahí, a menudo vívidas y detalladas, y saben que no están<sup class="cite">[<a href="#ref-24" id="cite-24" data-ref="24" aria-label="Referencia 24: Subhi, Y., Nielsen, M. A., Scott, D. A. R., Holm, L. S., &amp; Singh, A. (2022). Prevalence of Charles Bonnet syndrome in low vision: a systematic review and meta-analysis. Annals of Eye Science, 7, 12.">24</a>]</sup>.

La explicación predictiva es que, cuando los ojos envían poca información, casi nada corrige las predicciones del propio sistema visual.

## 9. Una red que alucina
{: id="9-a-network-that-hallucinates"}

Una explicación convence más cuando uno mismo puede ajustar sus parámetros. Rajesh Rao y Dana Ballard propusieron en 1999 que la corteza funciona por **codificación predictiva**: *«las conexiones de retroalimentación que van de un área visual de orden superior a otra de orden inferior llevan predicciones de la actividad neuronal del nivel inferior, mientras que las conexiones hacia adelante llevan los errores residuales»*<sup class="cite">[<a href="#ref-25" id="cite-25" data-ref="25" aria-label="Referencia 25: Rao, R. P. N., &amp; Ballard, D. H. (1999). Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects. Nature Neuroscience, 2(1), 79–87.">25</a>]</sup>.

La percepción es el estado en el que las predicciones explican la entrada lo mejor que pueden, y cada error de predicción pesa según su precisión, igual que las dos fuentes de la sección 1.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/03/es/predictive-coding-light.png" width="760" alt="Las predicciones bajan y los errores suben. Una red de codificación predictiva con tres niveles: la cifra arriba, las causas ocultas en medio y los píxeles abajo. Cada nivel envía al de abajo una predicción, y el de abajo devuelve el error, lo que la predicción no supo explicar. El equilibrio depende de dos precisiones, cuánto se fía la red de su entrada y cuánto de su propia expectativa. Si la segunda se sube demasiado, la red ve lo que espera, diga lo que diga la entrada" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/03/es/predictive-coding-dark.png" width="760" alt="Las predicciones bajan y los errores suben. Una red de codificación predictiva con tres niveles: la cifra arriba, las causas ocultas en medio y los píxeles abajo. Cada nivel envía al de abajo una predicción, y el de abajo devuelve el error, lo que la predicción no supo explicar. El equilibrio depende de dos precisiones, cuánto se fía la red de su entrada y cuánto de su propia expectativa. Si la segunda se sube demasiado, la red ve lo que espera, diga lo que diga la entrada" loading="lazy">

Construimos una desde cero para cifras escritas a mano, con tres niveles: la cifra, 256 causas ocultas y los 784 píxeles. Las causas ocultas predicen los píxeles con los pesos $$W_1$$; la cifra predice las causas ocultas con $$W_2$$. Percibir es minimizar los errores de predicción al cuadrado, ponderados por su precisión,

$$E = \frac{\pi_x}{2}\,\lVert x - W_1 \tanh(z)\rVert^2 + \frac{\pi_z}{2}\,\lVert z - W_2\,y\rVert^2$$

con pasos de gradiente sobre las causas ocultas $$z$$; aprender es ajustar los pesos para reducir los errores que quedan. Cada ajuste usa solo el error y la actividad en los dos extremos de una conexión, de modo que la retropropagación no hace falta en ninguna parte. $$\pi_x$$ es la precisión de los sentidos y $$\pi_z$$, la de la expectativa.

```python
def mnist(name, offset):
    raw = gzip.decompress(
        fetch(
            f"https://ossci-datasets.s3.amazonaws.com/mnist/{name}.gz", f"{name}.gz"
        ).read_bytes()
    )
    return torch.from_numpy(np.frombuffer(raw, np.uint8, offset=offset).copy()).to(device)


images = mnist("train-images-idx3-ubyte", 16).view(-1, 784).float() / 255
labels = mnist("train-labels-idx1-ubyte", 8).long()
test_images = mnist("t10k-images-idx3-ubyte", 16).view(-1, 784).float() / 255
test_labels = mnist("t10k-labels-idx1-ubyte", 8).long()
if SMOKE:
    images, labels = images[:6000], labels[:6000]
HIDDEN = 256
torch.manual_seed(SEED)
W1 = torch.randn(784, HIDDEN, device=device) * 0.01
b1 = torch.zeros(784, device=device)
W2 = torch.randn(HIDDEN, 10, device=device) * 0.01
b2 = torch.zeros(HIDDEN, device=device)


def settle(x, y, pi_x=1.0, pi_z=1.0, steps=40, rate=0.2, mask=None):
    """Perception: move the hidden causes z down the gradient of the prediction errors.

    The digit y is given; mask marks the pixels the network can see (1) or not (0)."""
    z = torch.zeros(len(x), HIDDEN, device=device)
    seen = 1.0 if mask is None else mask
    for _ in range(steps):
        error_x = (
            x - torch.tanh(z) @ W1.T - b1
        ) * seen  # what the prediction of the pixels missed
        error_z = z - (y @ W2.T + b2)  # how far the causes are from what the digit predicts
        z = z + rate / (pi_x + pi_z) * (
            pi_x * (error_x @ W1) * (1 - torch.tanh(z) ** 2) - pi_z * error_z
        )
    error_x = (x - torch.tanh(z) @ W1.T - b1) * seen
    error_z = z - (y @ W2.T + b2)
    energy = 0.5 * pi_x * (error_x**2).sum(1) + 0.5 * pi_z * (error_z**2).sum(1)
    return z, torch.tanh(z) @ W1.T + b1, error_x, error_z, energy


ONE_HOT = torch.eye(10, device=device)
start = time.time()
for _epoch in range(1 if SMOKE else 3):
    for batch in torch.randperm(len(images), device=device).split(256):
        x, y = images[batch], ONE_HOT[labels[batch]]
        z, _, error_x, error_z, _ = settle(x, y)
        W1 += 0.05 * error_x.T @ torch.tanh(z) / len(batch)  # local: error times activity
        b1 += 0.05 * error_x.mean(0)
        W2 += 0.05 * error_z.T @ y / len(batch)
        b2 += 0.05 * error_z.mean(0)
print(f"trained in {time.time() - start:.0f} s")


def perceive(x, pi_z=1.0, steps=200, mask=None):
    """Try every digit, settle, keep the one whose explanation leaves the least error."""
    n = len(x)
    xs, ys = x.repeat_interleave(10, 0), ONE_HOT.repeat(n, 1)
    masks = None if mask is None else mask.repeat_interleave(10, 0)
    _, seen, _, _, energy = settle(xs, ys, pi_z=pi_z, steps=steps, mask=masks)
    best = energy.view(n, 10).argmin(1)
    return best, seen.view(n, 10, 784)[torch.arange(n, device=device), best]


digit, _ = perceive(test_images[:2000])
print(
    "digits recognised by explaining them: "
    f"{(digit == test_labels[:2000]).float().mean():.1%}"
)
```

<pre class="tfs-printed" markdown="0"><code>trained in 8 s
digits recognised by explaining them: 73.7%</code></pre>

Después de tres pasadas por las 60 000 cifras de entrenamiento, que en una GPU son unos segundos, la red reconoce el 73,7% de las cifras nuevas, y lo hace buscando la explicación que deja menos error de predicción. Un clasificador entrenado con retropropagación llega mucho más lejos, cerca del 99%. A esta red nunca se le pidió que clasificara, solo que explicara.

Primero, el lado útil de las expectativas fuertes. Tapamos la mitad inferior de cada cifra, le asignamos precisión cero y dejamos que la red se estabilice.

```python
shown = test_images[:10].clone()
mask = torch.ones_like(shown)
mask.view(-1, 28, 28)[:, 14:, :] = 0
digit, completed = perceive(shown * mask, mask=mask)
print(f"recognised from the top half: {(digit == test_labels[:10]).sum().item()} of 10")
fig, axes = plt.subplots(3, 10, figsize=(10, 3.3))
for j in range(10):
    for row, picture in enumerate([shown[j], (shown * mask)[j], completed[j]]):
        axes[row, j].imshow(picture.view(28, 28).clamp(0, 1).cpu(), cmap="gray")
        axes[row, j].set_axis_off()
for row, name in enumerate(["the digit", "what it sees", "what it perceives"]):
    axes[row, 0].set_title(name, loc="left", fontsize=9)
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>recognised from the top half: 10 of 10</code></pre>

<img class="tfs-output" src="/assets/posts/cog/03/es/output-08.png" alt="La red dibuja la mitad que no ve. Tres filas de diez imágenes, con la cifra entera, la cifra con la mitad de abajo tapada y lo que percibe la red, que completa la parte que falta con trazos más borrosos" loading="lazy">

Con la mitad de arriba le basta para reconocer las diez cifras y dibujar lo que falta, borroso donde no está segura. Como los píxeles tapados tienen precisión cero, la red los rellena con lo que espera, igual que usted ve un gato entero detrás de una cerca.

Ahora, el otro lado. Le mostramos ruido aleatorio suavizado, manchas como esas en las que la gente ve caras y animales, y vamos subiendo la precisión de la expectativa.

```python
rng = np.random.default_rng(SEED)
blotches = np.stack(
    [ndimage.gaussian_filter(rng.standard_normal((28, 28)), 2.0) for _ in range(300)]
)
blotches = (blotches - blotches.mean()) / blotches.std()
noise = (
    torch.from_numpy((0.13 + 0.35 * blotches).clip(0, 1).reshape(300, 784))
    .float()
    .to(device)
)
prototypes = torch.stack([torch.tanh(W2[:, c] + b2) @ W1.T + b1 for c in range(10)])


def similarity(a, b):
    return (
        F.cosine_similarity(a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True), dim=1)
        .mean()
        .item()
    )


LEVELS = [0.03, 0.3, 1, 3, 10, 30]
dial, seen_at = [], {}
for pi_z in LEVELS:
    digit, seen = perceive(noise, pi_z=pi_z)
    seen_at[pi_z] = seen
    dial.append(
        {
            "precision of the expectation": pi_z,
            "like the input": similarity(seen, noise),
            "like a digit's prototype": similarity(seen, prototypes[digit]),
            "digits seen": np.bincount(digit.cpu().numpy(), minlength=10).tolist(),
        }
    )
dial = pd.DataFrame(dial)
display(table(dial.round(3)))

fig, axes = plt.subplots(len(LEVELS) + 1, 8, figsize=(8, 8.4))
for j in range(8):
    axes[0, j].imshow(noise[j].view(28, 28).cpu(), cmap="gray")
for r, pi_z in enumerate(LEVELS, 1):
    for j in range(8):
        axes[r, j].imshow(seen_at[pi_z][j].view(28, 28).clamp(0, 1).cpu(), cmap="gray")
    axes[r, 0].set_title(f"precision {pi_z:g}", loc="left", fontsize=9)
for ax in axes.ravel():
    ax.set_axis_off()
axes[0, 0].set_title("the noise", loc="left", fontsize=9)
fig.suptitle("The same noise, perceived with stronger and stronger expectations", y=1.0)
plt.tight_layout()
plt.show()
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">precision of the expectation</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">like the input</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">like a digit&#x27;s prototype</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">digits seen</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.03</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[41, 34, 27, 39, 24, 21, 32, 28, 23, 31]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.46</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[34, 35, 27, 23, 17, 38, 32, 29, 34, 31]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.47</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[14, 64, 24, 12, 12, 70, 21, 34, 1, 48]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[10, 9, 36, 12, 35, 145, 9, 26, 4, 14]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.89</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[9, 20, 34, 12, 42, 139, 8, 22, 4, 10]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.98</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[9, 29, 35, 9, 49, 131, 9, 23, 2, 4]</td></tr></tbody></table></div>

<img class="tfs-output" src="/assets/posts/cog/03/es/output-09.png" alt="El mismo ruido, percibido con expectativas cada vez más fuertes. Arriba, ocho muestras de ruido en forma de manchas; debajo, seis filas con lo que percibe la red mientras la precisión de la expectativa sube de 0,03 a 30. En las primeras se ven manchas; en la última, cifras: 5, 7, 5, 5, 6, 7, 2 y 4" loading="lazy">

Con poca precisión la red percibe el ruido como ruido, y lo que ve se parece más a la entrada (similitud de 0,56) que al prototipo de cualquier cifra (0,24).

A medida que la expectativa gana precisión, de la entrada queda cada vez menos y el prototipo ocupa su lugar. Con precisión 30, la similitud de lo percibido con el prototipo de una cifra es de 0,98, y con la entrada, de solo 0,13.

Cada mancha se convierte en una cifra concreta, y manchas distintas dan cifras distintas, aquí un 5, un 7, un 6, un 2 y un 4. En la entrada no ha cambiado nada. Ha cambiado el equilibrio entre lo que la red espera y lo que le cuentan.

Es la aritmética de la sección 1 llevada a una red, y se parece a lo que vieron Pang y sus colegas en una red profunda de codificación predictiva. Al subir el peso de la retroalimentación, la red ve los bordes de un cuadrado ilusorio de Kanizsa; al quitarla, el cuadrado desaparece<sup class="cite">[<a href="#ref-26" id="cite-26" data-ref="26" aria-label="Referencia 26: Pang, Z., O&#x27;May, C. B., Choksi, B., &amp; VanRullen, R. (2021). Predictive coding feedback results in perceived illusory contours in a recurrent neural network. Neural Networks, 144, 164–175.">26</a>]</sup>.

David Reichert, Peggy Seriès y Amos Storkey propusieron el mismo mecanismo para el síndrome de Charles Bonnet. Un modelo generativo al que se le va apagando la entrada sube su propia ganancia y empieza a producir imágenes<sup class="cite">[<a href="#ref-27" id="cite-27" data-ref="27" aria-label="Referencia 27: Reichert, D. P., Seriès, P., &amp; Storkey, A. J. (2013). Charles Bonnet syndrome: evidence for a generative model in the cortex? PLoS Computational Biology, 9(7), e1003134.">27</a>]</sup>.

## Lo que esta lección añade al mapa de la mente
{: id="what-this-lesson-adds-to-the-map-of-the-mind"}

La tesis que poníamos a prueba dice que percibir es hacer inferencia bayesiana. El cerebro combina lo que espera con lo que cuentan los sentidos, según lo fiable que sea cada cosa, y en los casos extremos de esa combinación aparecen las ilusiones y las alucinaciones.

Tiene a su favor pruebas de muchas clases. Con una pista sobre la luz, nueve de cada diez personas ven el vestido en los colores que corresponden a esa luz. Con datos débiles las estimaciones se apoyan más en lo esperado, y así ocurre en el 93% de las personas a las que se pudo ajustar el modelo.

De los juicios de velocidad se deduce una expectativa de movimiento lento, y entre la vista y el tacto el cerebro reparte el peso según la fiabilidad de cada uno. Los tonos fantasma dependen de lo que la persona acaba de oír, y una red construida con la misma aritmética completa lo que no ve y alucina cuando espera demasiado.

Las pruebas en contra son concretas. El observador que encaja con la persona media dice poco de cada individuo, porque los más ruidosos no se apoyan más en la expectativa. Con la orientación, el observador simple se equivoca de signo y necesita la codificación eficiente para acertar.

En cuanto a las alucinaciones, las expectativas fuertes son una explicación con buenos apoyos, y las revisiones encuentran en la psicosis también expectativas débiles. Una historia bayesiana se puede ajustar a casi cualquier resultado una vez que se conoce, y esa es su debilidad tanto como su fuerza.

Las pruebas que cuentan son aquellas en que los números salen antes de ajustar nada, como aquí los sesgos de orientación, predichos a partir de 24 fotografías y de la dispersión de los errores de la gente.

La IA de hoy tiene esta capacidad *en parte*. Los modelos generativos completan lo que falta de una manera muy parecida a la de nuestra red, y sus alucinaciones recuerdan a unas expectativas con demasiado peso. Pero el modelo de visión y lenguaje que probamos no pondera la imagen y las expectativas como las personas. Una ilusión no le hizo efecto, en otra cayó al revés y la tercera lo dominó casi por completo.

<div class="callout" markdown="1">
<p class="callout-label">Para filósofos</p>

Helmholtz llamó conclusión a la percepción, y la regla de Bayes hace exacta esa conclusión. También la hace incómoda. Si lo que uno ve es en parte lo que esperaba, dos personas pueden mirar la misma foto y ver bien las dos, cada una con sus expectativas. Eso mostró el vestido, y las versiones de luz fría y cálida mostraron que basta una sola pista sobre la luz para que vuelvan a ponerse de acuerdo.
</div>

La próxima lección sigue la señal visual por el cerebro hasta la vía ventral, que reconoce los objetos, y averigua cuál de los modelos de visión actuales se le parece más.

## Fuentes
{: id="references"}

1. {:#ref-1} Lafer-Sousa, R., Hermann, K. L., & Conway, B. R. (2015). [Striking individual differences in color perception uncovered by 'the dress' photograph](https://doi.org/10.1016/j.cub.2015.04.053). *Current Biology*, 25(13), R545–R546. Datos: [rlaferso/-TheDress](https://github.com/rlaferso/-TheDress), MIT. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Wallisch, P. (2017). [Illumination assumptions account for individual differences in the perceptual interpretation of a profoundly ambiguous stimulus in the color domain](https://doi.org/10.1167/17.4.5). *Journal of Vision*, 17(4), 5. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Hollingworth, H. L. (1910). [The central tendency of judgment](https://doi.org/10.2307/2012819). *Journal of Philosophy, Psychology and Scientific Methods*, 7(17), 461–469. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Jazayeri, M., & Shadlen, M. N. (2010). [Temporal context calibrates interval timing](https://doi.org/10.1038/nn.2590). *Nature Neuroscience*, 13(8), 1020–1026. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Xiang, Y., Graeber, T., Enke, B., & Gershman, S. J. (2021). [Confidence and central tendency in perceptual judgment](https://doi.org/10.3758/s13414-021-02300-6). *Attention, Perception, & Psychophysics*, 83(7), 3024–3034. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Rahnev, D., Desender, K., Lee, A. L. F., et al. (2020). [The Confidence Database](https://doi.org/10.1038/s41562-019-0813-1). *Nature Human Behaviour*, 4, 317–325. Datos: [OSF s46pr](https://osf.io/s46pr/), CC0. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Weiss, Y., Simoncelli, E. P., & Adelson, E. H. (2002). [Motion illusions as optimal percepts](https://doi.org/10.1038/nn858). *Nature Neuroscience*, 5(6), 598–604. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Stocker, A. A., & Simoncelli, E. P. (2006). [Noise characteristics and prior expectations in human visual speed perception](https://doi.org/10.1038/nn1669). *Nature Neuroscience*, 9(4), 578–585. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Zhang, L.-Q., & Stocker, A. A. (2022). [Prior expectations in visual speed perception predict encoding characteristics of neurons in area MT](https://doi.org/10.1523/JNEUROSCI.1920-21.2022). *Journal of Neuroscience*, 42(14), 2951–2962. Datos: [cpc-lab-stocker/Speed_Prior_2021](https://github.com/cpc-lab-stocker/Speed_Prior_2021). <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Snowden, R. J., Stimpson, N., & Ruddle, R. A. (1998). [Speed perception fogs up as visibility drops](https://doi.org/10.1038/33049). *Nature*, 392, 450. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Pretto, P., Bresciani, J.-P., Rainer, G., & Bülthoff, H. H. (2012). [Foggy perception slows us down](https://doi.org/10.7554/eLife.00031). *eLife*, 1, e00031. <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Ernst, M. O., & Banks, M. S. (2002). [Humans integrate visual and haptic information in a statistically optimal fashion](https://doi.org/10.1038/415429a). *Nature*, 415, 429–433. <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Girshick, A. R., Landy, M. S., & Simoncelli, E. P. (2011). [Cardinal rules: visual orientation perception reflects knowledge of environmental statistics](https://doi.org/10.1038/nn.2831). *Nature Neuroscience*, 14(7), 926–932. <a class="ref-back" href="#cite-13" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Taylor, R., & Bays, P. M. (2018). [Efficient coding in visual working memory accounts for stimulus-specific variations in recall](https://doi.org/10.1523/JNEUROSCI.1018-18.2018). *Journal of Neuroscience*, 38(32), 7132–7142. Datos: [OSF 2ghms](https://osf.io/2ghms/), GPL-3.0. <a class="ref-back" href="#cite-14" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Wei, X.-X., & Stocker, A. A. (2015). [A Bayesian observer model constrained by efficient coding can explain 'anti-Bayesian' percepts](https://doi.org/10.1038/nn.4105). *Nature Neuroscience*, 18(10), 1509–1517. <a class="ref-back" href="#cite-15" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Makowski, D., Te, A. S., Kirk, S., Liang, N. Z., & Chen, S. H. A. (2023). [A novel visual illusion paradigm provides evidence for a general factor of illusion sensitivity and personality correlates](https://doi.org/10.1038/s41598-023-33148-5). *Scientific Reports*, 13, 6594. Datos: [RealityBending/IllusionGameValidation](https://github.com/RealityBending/IllusionGameValidation). <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Makowski, D., Lau, Z. J., Pham, T., Boyce, W. P., & Chen, S. H. A. (2021). [A parametric framework to generate visual illusions using Python](https://doi.org/10.1177/03010066211057347). *Perception*, 50(11), 950–965. <a class="ref-back" href="#cite-17" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Wang, P., Bai, S., Tan, S., et al. (2024). [Qwen2-VL: enhancing vision-language model's perception of the world at any resolution](https://arxiv.org/abs/2409.12191). *arXiv*. Pesos: [Qwen/Qwen2-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct), Apache 2.0. <a class="ref-back" href="#cite-18" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} Vo, A., Nguyen, K.-N., Taesiri, M. R., et al. (2025). [Vision language models are biased](https://arxiv.org/abs/2505.23941). *arXiv*. <a class="ref-back" href="#cite-19" aria-label="Volver al texto">&#8617;</a>
20. {:#ref-20} Powers, A. R., Mathys, C., & Corlett, P. R. (2017). [Pavlovian conditioning-induced hallucinations result from overweighting of perceptual priors](https://doi.org/10.1126/science.aan3458). *Science*, 357, 596–600. <a class="ref-back" href="#cite-20" aria-label="Volver al texto">&#8617;</a>
21. {:#ref-21} Martin, F., Fisher, V. L., Eckert, A.-L., Powers, A. R., & Sterzer, P. (2026). [Individual threat-relevance accelerates belief-updating in conditioned hallucinations](https://doi.org/10.1038/s41598-026-52299-9). *Scientific Reports*, 16, 19557. Datos: [OSF srhqd](https://osf.io/srhqd/), CC BY 4.0. <a class="ref-back" href="#cite-21" aria-label="Volver al texto">&#8617;</a>
22. {:#ref-22} Sterzer, P., Adams, R. A., Fletcher, P., et al. (2018). [The predictive coding account of psychosis](https://doi.org/10.1016/j.biopsych.2018.05.015). *Biological Psychiatry*, 84(9), 634–643. <a class="ref-back" href="#cite-22" aria-label="Volver al texto">&#8617;</a>
23. {:#ref-23} Corlett, P. R., Horga, G., Fletcher, P. C., Alderson-Day, B., Schmack, K., & Powers, A. R. (2019). [Hallucinations and strong priors](https://doi.org/10.1016/j.tics.2018.12.001). *Trends in Cognitive Sciences*, 23(2), 114–127. <a class="ref-back" href="#cite-23" aria-label="Volver al texto">&#8617;</a>
24. {:#ref-24} Subhi, Y., Nielsen, M. A., Scott, D. A. R., Holm, L. S., & Singh, A. (2022). [Prevalence of Charles Bonnet syndrome in low vision: a systematic review and meta-analysis](https://doi.org/10.21037/aes-21-37). *Annals of Eye Science*, 7, 12. <a class="ref-back" href="#cite-24" aria-label="Volver al texto">&#8617;</a>
25. {:#ref-25} Rao, R. P. N., & Ballard, D. H. (1999). [Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects](https://doi.org/10.1038/4580). *Nature Neuroscience*, 2(1), 79–87. <a class="ref-back" href="#cite-25" aria-label="Volver al texto">&#8617;</a>
26. {:#ref-26} Pang, Z., O'May, C. B., Choksi, B., & VanRullen, R. (2021). [Predictive coding feedback results in perceived illusory contours in a recurrent neural network](https://doi.org/10.1016/j.neunet.2021.08.024). *Neural Networks*, 144, 164–175. <a class="ref-back" href="#cite-26" aria-label="Volver al texto">&#8617;</a>
27. {:#ref-27} Reichert, D. P., Seriès, P., & Storkey, A. J. (2013). [Charles Bonnet syndrome: evidence for a generative model in the cortex?](https://doi.org/10.1371/journal.pcbi.1003134) *PLoS Computational Biology*, 9(7), e1003134. <a class="ref-back" href="#cite-27" aria-label="Volver al texto">&#8617;</a>
28. {:#ref-28} Lafer-Sousa, R., & Conway, B. R. (2017). [#TheDress: categorical perception of an ambiguous color image](https://doi.org/10.1167/17.12.25). *Journal of Vision*, 17(12), 25.
29. {:#ref-29} von Helmholtz, H. (1925). [*Treatise on Physiological Optics*, vol. III](https://archive.org/details/helmholtzstreati0003jame), trad. de J. P. C. Southall a partir de la 3.ª edición alemana (1910). Optical Society of America. Primera edición de 1867.
30. {:#ref-30} Knill, D. C., & Pouget, A. (2004). [The Bayesian brain: the role of uncertainty in neural coding and computation](https://doi.org/10.1016/j.tins.2004.10.007). *Trends in Neurosciences*, 27(12), 712–719.
31. {:#ref-31} Kersten, D., Mamassian, P., & Yuille, A. (2004). [Object perception as Bayesian inference](https://doi.org/10.1146/annurev.psych.55.090902.142005). *Annual Review of Psychology*, 55, 271–304.
32. {:#ref-32} Thompson, P. (1982). [Perceived rate of movement depends on contrast](https://doi.org/10.1016/0042-6989(82)90153-5). *Vision Research*, 22(3), 377–380.
33. {:#ref-33} Bays, P. M. (2014). [Noise in neural populations accounts for errors in working memory](https://doi.org/10.1523/JNEUROSCI.3204-13.2014). *Journal of Neuroscience*, 34(10), 3632–3645.
34. {:#ref-34} Merckelbach, H., & van de Ven, V. (2001). [Another White Christmas: fantasy proneness and reports of 'hallucinatory experiences' in undergraduate students](https://doi.org/10.1016/S0005-7916(01)00029-5). *Journal of Behavior Therapy and Experimental Psychiatry*, 32(3), 137–144.
35. {:#ref-35} Friston, K. (2010). [The free-energy principle: a unified brain theory?](https://doi.org/10.1038/nrn2787) *Nature Reviews Neuroscience*, 11, 127–138.
36. {:#ref-36} LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). [Gradient-based learning applied to document recognition](https://doi.org/10.1109/5.726791). *Proceedings of the IEEE*, 86(11), 2278–2324.
{: .tfs-refs}

{% endraw %}
