---
layout: post
lang: es
permalink: /es/blog/2026/cognitive-science-04-ventral-stream/
title: "¿Ven las redes neuronales el mundo como nosotros?"
date: 2026-12-24 09:04:00
description: "Curvas de sintonía, células de caras, lesiones y neuronas de mono en Python, y veinte modelos, de AlexNet a ViT-H, comparados con la vía ventral."
tags: [cognitive-science, ventral-stream, inferior-temporal-cortex, vision-models, brain-score, representational-similarity-analysis, shape-bias, convolutional-networks, vision-transformers]
categories: [machine-learning, cognitive-science]
thumbnail: /assets/posts/cog/04/es/cover.png
og_image: https://modelsofmind.com/assets/posts/cog/04/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Ciencia cognitiva computacional</strong> · lección 4 de 21 · <a href="/teaching/computational-cognitive-science/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/cognitive-science-04-the-ventral-stream">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/computational-cognitive-science/blob/main/notebooks/colab/c04_ventral_stream.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/computational-cognitive-science">código en GitHub</a></p>

David Hubel y Torsten Wiesel dedicaron los últimos años de la década de 1950 a mostrar puntos de luz a las células de la corteza visual de los gatos, y las células casi siempre los ignoraban.

Un día, tras varias horas con una célula que no respondía a nada, estaban metiendo en el oftalmoscopio un cristal con un punto negro *«cuando de pronto, por el altavoz, la célula empezó a disparar como una ametralladora»*. El punto no tenía nada que ver.

El borde del cristal proyectaba *«una sombra tenue pero nítida, una línea recta y oscura sobre un fondo claro. Eso era lo que la célula quería, y además lo quería solo en un margen estrecho de orientaciones»*<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Hubel, D. H. (1981). Evolution of ideas on the primary visual cortex, 1955–1978: a biased historical account. Nobel Lecture, 8 December 1981.">1</a>]</sup>.

Con esa célula y los miles que vinieron después, la neurociencia construyó su imagen de la visión como una jerarquía, y Hubel y Wiesel ganaron un premio Nobel.

En 1980 Kunihiko Fukushima convirtió esa imagen en una red, el neocognitrón, con capas de «células S» y «células C» calcadas de las células simples y complejas de Hubel y Wiesel<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Fukushima, K. (1980). Neocognitron: a self-organizing neural network model for a mechanism of pattern recognition unaffected by shift in position. Biological Cybernetics, 36(4), 193–202.">2</a>]</sup>. Sus descendientes, las redes convolucionales, ganaron el concurso de ImageNet en 2012, y dos años después le devolvieron el favor a la neurociencia.

Dan Yamins, Jim DiCarlo y sus colegas entrenaron redes para reconocer objetos, sin mostrarles jamás la actividad de una neurona, y la capa superior de la mejor predijo el 48,5% de la varianza explicable de las neuronas de la corteza inferotemporal (IT) del mono, casi el doble que los modelos que los neurocientíficos habían construido expresamente para predecirlas<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Yamins, D. L. K., Hong, H., Cadieu, C. F., Solomon, E. A., Seibert, D., &amp; DiCarlo, J. J. (2014). Performance-optimized hierarchical models predict neural responses in higher visual cortex. PNAS, 111(23), 8619–8624.">3</a>]</sup>.

Y cuanto mejor reconocía los objetos una red, mejor predecía las neuronas, con una correlación de 0,87 entre los modelos.

Aquello parecía una ley, y sobre ella se construyó toda una tabla de clasificación, Brain-Score. Luego las redes siguieron mejorando y la ley dejó de cumplirse. En el primer artículo de Brain-Score, la correlación entre la exactitud en ImageNet y el parecido con el cerebro era de 0,92 en los modelos que no llegaban al 70% de exactitud top-1, la que solo cuenta la primera respuesta de la red. En los modelos más exactos dejaba de ser significativa<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Schrimpf, M., Kubilius, J., Hong, H., et al. (2018). Brain-Score: which artificial neural network for object recognition is most brain-like? bioRxiv, 407007.">4</a>]</sup>.

Cinco años más tarde Drew Linsley, Thomas Serre y sus colegas ajustaron 135 redes a registros de la IT del mono y pusieron la conclusión en el título del artículo: *«Las redes neuronales profundas optimizadas para el rendimiento se están convirtiendo en peores modelos de la corteza visual inferotemporal»*<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Linsley, D., Rodriguez Rodriguez, I. F., Fel, T., Arcaro, M., Sharma, S., Livingstone, M., &amp; Serre, T. (2023). Performance-optimized deep neural networks are evolving into worse models of inferotemporal visual cortex. Advances in Neural Information Processing Systems, 36, 28873–28891.">5</a>]</sup>.

Entretanto, Robert Geirhos y sus colegas le habían mostrado a una ResNet-50 la silueta de un gato rellena con piel de elefante<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Geirhos, R., Rubisch, P., Michaelis, C., Bethge, M., Wichmann, F. A., &amp; Brendel, W. (2019). ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness. ICLR 2019. Data: rgeirhos/texture-vs-shape, CC BY 4.0; bethgelab/model-vs-human.">6</a>]</sup>. La gente dice que es un gato. La red dice que es un elefante.

En esta lección reconstruimos estos hallazgos con los datos originales. Tenemos los registros de monos del laboratorio de DiCarlo, la IT de personas y monos ante las 92 imágenes de Kriegeskorte, los gatos con piel de elefante de Geirhos y veinte modelos de visión, desde AlexNet hasta un Transformer de visión con 632 millones de parámetros.

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

Una red entrenada para reconocer objetos desarrolla por su cuenta las piezas de la vía ventral. Aparecen en ella unidades que responden a una orientación y prefieren, como el cerebro, la horizontal y la vertical; una jerarquía en la que las capas intermedias predicen V4 y las más profundas, IT; unidades especializadas en una categoría, cuya lesión afecta a esa categoría y a poco más, y unidades de caras, que le permiten encontrar caras sin distinguir una de otra.

El parecido con el cerebro dejó de crecer con la exactitud. De AlexNet a ViT-H, la exactitud en ImageNet subió 29 puntos, mientras que la parte de la actividad de IT que predicen los modelos varió solo en unos pocos.

Las personas deciden por la forma y las redes, sobre todo por la textura. Las redes que aprendieron a fijarse en la forma no son, sin embargo, mejores modelos de IT.

<div class="stats">
<div class="stat"><span class="stat-value">0,53–0,59</span><span class="stat-label">es la parte de la varianza explicable de IT que predicen dieciséis redes de ImageNet, desde AlexNet, con un 56,5% top-1, hasta ViT-H, con un 85,7%</span></div>
<div class="stat"><span class="stat-value">21%</span><span class="stat-label">de las respuestas de ResNet-50 ante imágenes con pistas contradictorias siguen la forma, frente al 96% de las de la gente</span></div>
<div class="stat"><span class="stat-value">81%</span><span class="stat-label">de sesgo de forma tiene una ResNet-50 entrenada con Stylized-ImageNet, que no por eso predice IT mejor que la original, 0,570 frente a 0,575</span></div>
</div>

</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/cog/04/es/hero-light.png" width="760" alt="De los bordes a los objetos, en la corteza y en una red. Arriba, cuatro áreas de la vía ventral del macaco, V1, V2, V4 y la corteza inferotemporal, IT. Las células de V1 responden a bordes orientados; las de V2, a texturas naturales; las de V4, a curvas y partes de formas, y las de IT, a objetos enteros, como caras y manos. El campo receptivo, el trozo de imagen que mira una célula, crece en cada paso. Abajo, las cinco etapas de una ResNet-50 entrenada con ImageNet, de conv1 a layer4, cuyas unidades también miran trozos cada vez mayores. Unas líneas discontinuas unen V4 con layer2 e IT con layer3, las etapas que mejor predicen cada área en esta lección" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/04/es/hero-dark.png" width="760" alt="De los bordes a los objetos, en la corteza y en una red. Arriba, cuatro áreas de la vía ventral del macaco, V1, V2, V4 y la corteza inferotemporal, IT. Las células de V1 responden a bordes orientados; las de V2, a texturas naturales; las de V4, a curvas y partes de formas, y las de IT, a objetos enteros, como caras y manos. El campo receptivo, el trozo de imagen que mira una célula, crece en cada paso. Abajo, las cinco etapas de una ResNet-50 entrenada con ImageNet, de conv1 a layer4, cuyas unidades también miran trozos cada vez mayores. Unas líneas discontinuas unen V4 con layer2 e IT con layer3, las etapas que mejor predicen cada área en esta lección" loading="lazy">

**Qué vamos a hacer**

1. Medir qué trozo de la imagen mira cada etapa de una ResNet-50, el equivalente de la vía ventral en una red.
2. Repetir con sus unidades, a las que mostraremos rejillas, el experimento de Hubel y Wiesel, y encontrar en una red la preferencia de la corteza por los bordes horizontales y verticales.
3. Abrir los registros de 168 sitios de IT y 88 de V4 en dos monos, y predecirlos a partir de la red con una regresión ridge escrita desde cero.
4. Encontrar unidades de caras en una red a la que nadie enseñó qué es una cara, y lesionarlas.
5. Comparar cómo organizan 92 objetos la red y la IT de personas y monos.
6. Enfrentar la forma con la textura en las imágenes de Geirhos, que dan pistas contradictorias, primero en personas y luego en la red.
7. Someter veinte modelos a las mismas pruebas y ver qué se gana con la exactitud.

**Qué hace falta**: una GPU. En Kaggle, *Settings → Accelerator → GPU*; en Colab, *Runtime → Change runtime type → T4 GPU*.

El notebook descarga de sus fuentes originales los registros, las imágenes y las respuestas humanas, unos 450 MB, y además los pesos de veinte modelos, unos 7 GB en total, que va borrando a medida que los usa. En una T4 todo tarda alrededor de 20 minutos.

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
import re
import tarfile
import time
import urllib.request
import warnings
import zipfile

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from IPython.display import display
from PIL import Image
from scipy.io import loadmat
from scipy.stats import spearmanr
from torchvision.models import convnext, efficientnet, mobilenetv3, regnet, resnet
from torchvision.models import vision_transformer

warnings.filterwarnings(
    "ignore", category=FutureWarning
)  # library deprecations, not the lesson
SMOKE = env.smoke()  # a quick check runs the lesson on a slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
DATA = WORK_DIR / "c04"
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

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. La vía ventral
{: id="1-the-ventral-stream"}

La señal que sale del ojo pasa por el tálamo hasta la corteza visual primaria, V1, en la parte de atrás de la cabeza, y desde allí sigue por dos caminos.

Leslie Ungerleider y Mortimer Mishkin los describieron en 1982 como dos sistemas visuales de la corteza. La vía dorsal sube al lóbulo parietal y averigua dónde están las cosas; la ventral baja al lóbulo temporal y averigua qué son<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Ungerleider, L. G., &amp; Mishkin, M. (1982). Two cortical visual systems. In D. J. Ingle, M. A. Goodale, &amp; R. J. W. Mansfield (Eds.), Analysis of Visual Behavior (pp. 549–586). MIT Press. Summary: NIH Intramural Research Program.">7</a>]</sup>.

Diez años después Melvyn Goodale y David Milner propusieron otra función para la vía dorsal, la visión para la acción ([Goodale & Milner, 1992](https://doi.org/10.1016/0166-2236(92)90344-8)). La ventral conservó la suya, que es reconocer objetos.

La vía ventral va de V1 a V2, de ahí a V4 y termina en la corteza inferotemporal, IT. En cada paso las células miran un trozo mayor del campo visual y responden a cosas más complejas. Las de V1 responden a bordes orientados.

La mayoría de las células de V2 responde más a las texturas naturales que a un ruido con la misma mezcla de bordes, dos cosas que las de V1 no distinguen<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Freeman, J., Ziemba, C. M., Heeger, D. J., Simoncelli, E. P., &amp; Movshon, J. A. (2013). A functional and perceptual signature of the second visual area in primates. Nature Neuroscience, 16(7), 974–981.">8</a>]</sup>. Las de V4 son sensibles a la curvatura del contorno de una figura en un lugar determinado<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Pasupathy, A., &amp; Connor, C. E. (2001). Shape representation in area V4: position-specific tuning for boundary conformation. Journal of Neurophysiology, 86(5), 2505–2519.">9</a>]</sup>.

En IT, Charles Gross y sus colegas encontraron células con campos receptivos grandes que preferían la silueta de una mano<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Referencia 10: Gross, C. G., Rocha-Miranda, C. E., &amp; Bender, D. B. (1972). Visual properties of neurons in inferotemporal cortex of the Macaque. Journal of Neurophysiology, 35(1), 96–111.">10</a>]</sup>, y Robert Desimone y los suyos, células de caras<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Referencia 11: Desimone, R., Albright, T. D., Gross, C. G., &amp; Bruce, C. (1984). Stimulus-selective properties of inferior temporal neurons in the macaque. Journal of Neuroscience, 4(8), 2051–2062.">11</a>]</sup>. Doris Tsao y sus colegas localizaron con fMRI una zona de la IT del macaco en la que el 97% de las células con respuesta visual eran selectivas a las caras<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Referencia 12: Tsao, D. Y., Freiwald, W. A., Tootell, R. B. H., &amp; Livingstone, M. S. (2006). A cortical region consisting entirely of face-selective cells. Science, 311(5761), 670–674.">12</a>]</sup>. Las personas también tenemos una zona así, el área fusiforme de las caras<sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Referencia 13: Kanwisher, N., McDermott, J., &amp; Chun, M. M. (1997). The fusiform face area: a module in human extrastriate cortex specialized for face perception. Journal of Neuroscience, 17(11), 4302–4311.">13</a>]</sup>.

Todo el recorrido es rápido. A la gente le basta con ver una fotografía durante 20 ms para decir si hay en ella un animal, y el cerebro toma la decisión en unos 150 ms<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Referencia 14: Thorpe, S., Fize, D., &amp; Marlot, C. (1996). Speed of processing in the human visual system. Nature, 381, 520–522.">14</a>]</sup>.

En el mono, la identidad de un objeto se puede leer en IT alrededor de 100 ms después de que aparezca la imagen<sup class="cite">[<a href="#ref-15" id="cite-15" data-ref="15" aria-label="Referencia 15: DiCarlo, J. J., Zoccolan, D., &amp; Rust, N. C. (2012). How does the brain solve visual object recognition? Neuron, 73(3), 415–434.">15</a>]</sup>.

DiCarlo lo llama *reconocimiento básico de objetos* (core object recognition). En 100 ms apenas hay tiempo para que la señal recorra una vez la jerarquía de abajo arriba, y por eso las redes que calculan en una sola pasada, capa tras capa, parecieron desde el principio un modelo aceptable.

Una red convolucional sigue el mismo plan. Cada capa mira una ventana pequeña de la capa anterior, y de vez en cuando el paso de la ventana (stride) o el pooling reducen el mapa a la mitad, así que una unidad, o sea, una neurona de la red, ve un trozo mayor de la imagen cuanto más profunda está. En toda la lección usaremos una ResNet-50 entrenada con ImageNet, la red más habitual en este campo. Empezamos por medir sus campos receptivos, es decir, la ventana de la imagen que puede influir en una unidad al final de cada etapa. Una convolución de $$k \times k$$ añade a la ventana $$(k - 1)\,j$$ píxeles, donde $$j$$ es el paso acumulado hasta ese punto.

```python
def weights_of(chosen):
    path = fetch(chosen.url, chosen.url.split("/")[-1])
    return torch.load(path, map_location="cpu", weights_only=True)


def resnet50(weights="IMAGENET1K_V1"):
    model = torchvision.models.resnet50()
    if weights:
        model.load_state_dict(weights_of(torchvision.models.ResNet50_Weights[weights]))
    return model.eval().to(device)


net = resnet50()
field, jump, fields = 1, 1, {}
for name, module in net.named_modules():
    if isinstance(module, (nn.Conv2d, nn.MaxPool2d)) and "downsample" not in name:
        kernel = module.kernel_size
        stride = module.stride
        if isinstance(kernel, tuple):
            kernel, stride = kernel[0], stride[0]
        field = field + (kernel - 1) * jump
        jump = jump * stride
        fields[name.split(".")[0]] = field  # the stage this layer belongs to

shapes = {}
hooks = []
for stage in ["conv1", "layer1", "layer2", "layer3", "layer4"]:

    def remember(module, inputs, output, stage=stage):
        shapes[stage] = tuple(output.shape[1:])

    hooks.append(dict(net.named_modules())[stage].register_forward_hook(remember))
with torch.no_grad():
    net(torch.zeros(1, 3, 224, 224, device=device))
for hook in hooks:
    hook.remove()

rows = []
for stage, shape in shapes.items():
    rows.append(
        {
            "stage": stage,
            "output, channels × height × width": " × ".join(str(s) for s in shape),
            "receptive field, pixels": fields[stage],
            "degrees, if 224 pixels are 8°": round(fields[stage] * 8 / 224, 1),
        }
    )
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">stage</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">output, channels × height × width</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">receptive field, pixels</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">degrees, if 224 pixels are 8°</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">conv1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">64 × 112 × 112</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">256 × 56 × 56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">512 × 28 × 28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">91</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1024 × 14 × 14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">267</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2048 × 7 × 7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">427</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15.20</td></tr></tbody></table></div>

Etapa tras etapa el mapa se encoge de 112 × 112 posiciones a 7 × 7, y el número de rasgos crece de 64 a 2048. La red cambia el *dónde* por el *qué*.

La ventana pasa de 7 píxeles a 427, más ancha que la propia imagen. Esa es la ventana teórica. Los píxeles del borde de la ventana llegan a la unidad por pocos caminos y apenas cuentan, de modo que el campo efectivo es menor.

La última columna convierte los píxeles en grados del campo visual, tal como los veían los monos cuyos datos usaremos, para quienes cada imagen ocupaba 8°.

## 2. El experimento de Hubel y Wiesel, con una red
{: id="2-hubel-and-wiesels-experiment-on-a-network"}

La primera capa de la ResNet son 64 filtros de 7 × 7 píxeles en tres colores, aprendidos de las fotografías de ImageNet. Cada uno es una plantilla que la capa va deslizando por la imagen.

```python
filters = net.conv1.weight.detach().cpu()
low = filters.amin(dim=(1, 2, 3), keepdim=True)
high = filters.amax(dim=(1, 2, 3), keepdim=True)
filters = (filters - low) / (high - low)
fig, axes = plt.subplots(4, 16, figsize=(9, 2.5))
for ax, one in zip(axes.flat, filters):
    ax.imshow(one.permute(1, 2, 0).numpy())
    ax.set_axis_off()
fig.suptitle("The 64 filters of ResNet-50's first layer", x=0.02, ha="left")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/es/output-01.png" alt="Los 64 filtros que aprendió la primera capa de ResNet-50. Cuatro filas de dieciséis cuadraditos de 7 × 7 píxeles; la mayoría son rayas claras y oscuras en distintas orientaciones, y el resto, manchas de color" loading="lazy">

La mayoría son rayas con una sola orientación, una clara junto a una oscura, unas finas y otras gruesas. Los demás son manchas de color.

Nadie le había pedido rayas a la red. Los filtros que aprendió son los mismos campos receptivos que Hubel y Wiesel trazaron a mano, y los autores de AlexNet los vieron también en su primera capa, *«una variedad de filtros selectivos a la frecuencia y a la orientación, además de varias manchas de colores»*<sup class="cite">[<a href="#ref-16" id="cite-16" data-ref="16" aria-label="Referencia 16: Krizhevsky, A., Sutskever, I., &amp; Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. Advances in Neural Information Processing Systems, 25.">16</a>]</sup>.

Para obtener la curva de sintonía de una célula, el fisiólogo le muestra rejillas, es decir, rayas en una orientación tras otra, y anota cuánto dispara. Haremos lo mismo con las unidades de la red.

Una rejilla tiene una orientación (0° si las rayas son horizontales, 90° si son verticales), un ancho de raya, que aquí se da como el número de ciclos que caben en la imagen, y una fase, que es donde empiezan las rayas.

```python
ORIENTATIONS = np.arange(0, 180, 7.5)
CYCLES = [4, 8, 16, 32, 64]  # light-dark cycles across the 224 pixels
PHASES = np.arange(4) * np.pi / 2


def grating(orientation, cycles, phase, size=224):
    y, x = np.mgrid[-1 : 1 : size * 1j, -1 : 1 : size * 1j]
    angle = np.radians(orientation)
    across = -x * np.sin(angle) + y * np.cos(angle)  # distance across the stripes
    wave = np.cos(np.pi * cycles * across + phase)
    return np.uint8(np.round(127.5 + 127.5 * wave))


stack = []
for orientation in ORIENTATIONS:
    for cycles in CYCLES:
        for phase in PHASES:
            stack.append(grating(orientation, cycles, phase))
gratings = torch.from_numpy(np.stack(stack))[:, None].expand(-1, 3, -1, -1).contiguous()
print("gratings:", tuple(gratings.shape))

fig, axes = plt.subplots(1, 5, figsize=(8, 1.9))
examples = [(0, 8), (45, 8), (90, 8), (90, 32), (135, 64)]
for ax, (orientation, cycles) in zip(axes, examples):
    ax.imshow(grating(orientation, cycles, 0), cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"{orientation}°, {cycles} cycles", fontsize=9)
    ax.set_axis_off()
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>gratings: (480, 3, 224, 224)</code></pre>

<img class="tfs-output" src="/assets/posts/cog/04/es/output-02.png" alt="Cinco de las rejillas que verá la red. Rayas en blanco y negro a 0°, 45° y 90° con 8 ciclos por imagen, a 90° con 32 y a 135° con 64, tan finas que casi se funden en gris" loading="lazy">

La red espera que cada color de la entrada venga estandarizado con la media y la dispersión que tiene en ImageNet. Además, calcula más deprisa por lotes.

De esos preparativos se encargan, en toda la lección, dos funciones pequeñas. `normalise` convierte las imágenes guardadas en 8 bits en la entrada de la red. `centre_units` anota lo que hacen las unidades del centro del mapa de una capa, un valor por canal, igual que un electrodo registra la célula que tiene en la punta.

```python
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


def normalise(pictures):
    return (pictures.to(device).float() / 255 - MEAN) / STD


@torch.no_grad()
def centre_units(model, pictures, layers, batch=64):
    modules = dict(model.named_modules())
    found = {name: [] for name in layers}
    hooks = []
    for name in layers:

        def record(module, inputs, output, name=name):
            middle = output[:, :, output.shape[2] // 2, output.shape[3] // 2]
            found[name].append(middle.float().cpu())

        hooks.append(modules[name].register_forward_hook(record))
    for start in range(0, len(pictures), batch):
        model(normalise(pictures[start : start + batch]))
    for hook in hooks:
        hook.remove()
    return {name: torch.cat(found[name]) for name in layers}


TUNED = [
    "relu",
    "layer1.0",
    "layer2.3",
    "layer3.5",
]  # the stem's output, then one block per stage
responses = centre_units(net, gratings, TUNED)
print({name: tuple(r.shape) for name, r in responses.items()})
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;relu&#x27;: (480, 64), &#x27;layer1.0&#x27;: (480, 256), &#x27;layer2.3&#x27;: (480, 512), &#x27;layer3.5&#x27;: (480, 1024)}</code></pre>

Cada unidad tiene ya su respuesta a 480 rejillas. Para convertirla en una curva de sintonía promediamos las cuatro fases, nos quedamos con el ancho de raya al que la unidad responde con más fuerza y leemos su respuesta en cada orientación. Después resumimos la curva en dos números.

Las orientaciones se repiten cada 180°, así que duplicamos los ángulos para completar el círculo y sumamos las respuestas como flechas, cada una en la dirección de su ángulo duplicado,

$$z = \sum_\theta r(\theta)\, e^{\,2i\theta}, \qquad \text{orientación preferida} = \tfrac{1}{2}\arg z, \qquad
\text{selectividad} = \frac{|z|}{\sum_\theta r(\theta)}.$$

Una unidad que responde a una sola orientación tiene selectividad 1; una que responde a todas por igual, 0. Los fisiólogos usan la misma medida y la llaman uno menos la varianza circular<sup class="cite">[<a href="#ref-17" id="cite-17" data-ref="17" aria-label="Referencia 17: Ringach, D. L., Shapley, R. M., &amp; Hawken, M. J. (2002). Orientation selectivity in macaque V1: diversity and laminar dependence. Journal of Neuroscience, 22(13), 5639–5651.">17</a>]</sup>.

```python
def tuning(r):
    r = r.clamp(min=0).view(len(ORIENTATIONS), len(CYCLES), len(PHASES), -1).mean(2)
    best = r.mean(0).argmax(0)  # each unit's favourite stripe width
    curves = r[:, best, torch.arange(r.shape[2])]  # orientations × units
    doubled = torch.from_numpy(np.radians(2 * ORIENTATIONS)).float()
    x = (curves * torch.cos(doubled)[:, None]).sum(0)
    y = (curves * torch.sin(doubled)[:, None]).sum(0)
    total = curves.sum(0)
    selectivity = torch.hypot(x, y) / total.clamp(min=1e-9)
    preferred = torch.rad2deg(torch.atan2(y, x)) / 2 % 180
    return curves.numpy(), preferred.numpy(), selectivity.numpy(), total.numpy() > 0


sharp = torch.zeros(len(ORIENTATIONS) * len(CYCLES) * len(PHASES), 2)
sharp.view(len(ORIENTATIONS), len(CYCLES), len(PHASES), 2)[6, :, :, 0] = 1  # only 45°
sharp[:, 1] = 1  # everything equally
_, check_preferred, check_selectivity, _ = tuning(sharp)
print("a unit for 45° only:", check_preferred[0].round(1), check_selectivity[0].round(2))
print("a unit for everything:", check_selectivity[1].round(2))
```

<pre class="tfs-printed" markdown="0"><code>a unit for 45° only: 45.0 1.0
a unit for everything: 0.0</code></pre>

```python
curves, preferred, selectivity, alive = tuning(responses["layer1.0"])
typical = np.where(alive & (selectivity > 0.3) & (selectivity < 0.8))[0]
by_orientation = typical[
    np.argsort(preferred[typical])
]  # six typical units, spread over angles
picked = by_orientation[np.linspace(0, len(by_orientation) - 1, 6).round().astype(int)]
fig, axes = plt.subplots(1, 6, figsize=(9.5, 2.0), sharey=True)
for ax, unit in zip(axes, picked):
    ax.plot(ORIENTATIONS, curves[:, unit] / curves[:, unit].max(), color=COLORS["enc"])
    ax.set_title(f"unit {unit}, {preferred[unit]:.0f}°", fontsize=9)
    ax.set_xticks([0, 90, 180])
axes[0].set_ylabel("response")
fig.supxlabel("orientation of the grating, °", fontsize=10)
fig.suptitle("Tuning curves of six units in layer1", x=0.02, ha="left")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/es/output-03.png" alt="Curvas de sintonía de seis unidades de layer1. Respuesta según la orientación de la rejilla, de 0° a 180°; casi todas tienen un solo pico y caen a cero en las orientaciones alejadas de él, y la unidad 211 tiene dos picos" loading="lazy">

La mayoría tiene un solo pico y cae a cero en la orientación perpendicular, como en los registros de Hubel y Wiesel; unas pocas, como la unidad 211, responden a dos orientaciones. Ahora, la población entera.

Si las unidades prefirieran todas las orientaciones por igual, una cuarta parte caería a menos de 11,25° de la horizontal o la vertical, y otra cuarta parte, a menos de 11,25° de las dos diagonales.

Contamos las unidades selectivas a la orientación, las que tienen una selectividad mayor que 0,2, en cada capa de la red entrenada y de la misma red antes de entrenarla, con pesos aleatorios.

```python
torch.manual_seed(SEED)
blank = resnet50(weights=None)
blank_responses = centre_units(blank, gratings, TUNED)


def preference_counts(r):
    _, preferred, selectivity, alive = tuning(r)
    chosen = preferred[alive & (selectivity > 0.2)]
    distance = np.minimum(
        chosen % 90, 90 - chosen % 90
    )  # degrees from the nearest cardinal
    return {
        "units": len(preferred),
        "mean selectivity": round(float(selectivity[alive].mean()), 2),
        "orientation-selective": len(chosen),
        "near horizontal or vertical, %": round(100 * np.mean(distance < 11.25), 1),
        "near a diagonal, %": round(100 * np.mean(np.abs(distance - 45) < 11.25), 1),
    }


rows = []
for name in TUNED:
    rows.append(
        {"layer": name, "network": "trained", **preference_counts(responses[name])}
    )
    rows.append(
        {
            "layer": name,
            "network": "untrained",
            **preference_counts(blank_responses[name]),
        }
    )
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">layer</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">network</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">units</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">mean selectivity</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">orientation-selective</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">near horizontal or vertical, %</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">near a diagonal, %</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">relu</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">trained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">relu</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer1.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">trained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">135</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">28.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer1.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.37</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">138</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">21.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer2.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">trained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">334</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer2.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">149</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer3.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">trained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">730</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer3.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">175</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">21.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24.00</td></tr></tbody></table></div>

```python
fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.8), sharey=True)
bins = np.arange(0, 181, 15) - 7.5
for ax, (name, source) in zip(
    axes, [("trained", responses), ("untrained", blank_responses)]
):
    _, preferred, selectivity, alive = tuning(source["layer3.5"])
    chosen = preferred[alive & (selectivity > 0.2)]
    chosen = np.where(chosen >= 172.5, chosen - 180, chosen)
    ax.hist(
        chosen, bins=bins, color=COLORS["enc"] if name == "trained" else COLORS["muted"]
    )
    ax.set_title(f"{name}, layer3")
    ax.set_xticks([0, 45, 90, 135])
    ax.set_xlabel("preferred orientation, °")
axes[0].set_ylabel("units")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/es/output-04.png" alt="La red entrenada prefiere la horizontal y la vertical. Orientación preferida de las unidades de layer3. En la red entrenada, a la izquierda, hay un pico alto en 0° y otro en 90°; en la red sin entrenar hay muchas menos unidades selectivas, y no se amontonan en esas dos orientaciones" loading="lazy">

El entrenamiento creó en la red una preferencia por la horizontal y la vertical. En todas las capas de la ResNet entrenada, las unidades selectivas están más a menudo cerca de esas dos orientaciones que en la misma arquitectura con pesos aleatorios, y en layer3 la preferencia es fuerte. Allí el 48,8% de las selectivas queda a menos de 11,25° de la horizontal o la vertical, cuando un reparto uniforme daría el 25%, y solo el 13,4% queda cerca de una diagonal.

La red sin entrenar, con los mismos píxeles, las mismas rejillas y la misma aritmética, muestra en todas las capas la tendencia contraria, así que la preferencia es aprendida. El entrenamiento también afina las unidades. En layer3 la selectividad media es de 0,52, frente a 0,17 con pesos aleatorios.

Las células de V1 dan valores parecidos. En el macaco tienen en promedio una varianza circular de 0,60, es decir, una selectividad de 0,40 en nuestra escala<sup class="cite">[<a href="#ref-17" id="cite-18" data-ref="17" aria-label="Referencia 17: Ringach, D. L., Shapley, R. M., &amp; Hawken, M. J. (2002). Orientation selectivity in macaque V1: diversity and laminar dependence. Journal of Neuroscience, 22(13), 5639–5651.">17</a>]</sup>, entre el 0,38 de layer1 y el 0,42 de layer2.

La corteza tiene la misma preferencia. En la V1 del macaco, Russell De Valois y sus colegas encontraron que las células que prefieren la horizontal o la vertical abundan más que las que prefieren orientaciones oblicuas, tanto en la fóvea como entre las células sintonizadas con el detalle fino ([De Valois et al., 1982](https://doi.org/10.1016/0042-6989(82)90112-2)). Y la gente ve con más nitidez las líneas horizontales y verticales que las diagonales, lo que se conoce como *efecto oblicuo*<sup class="cite">[<a href="#ref-18" id="cite-19" data-ref="18" aria-label="Referencia 18: Appelle, S. (1972). Perception and discrimination as a function of stimulus orientation: the &quot;oblique effect&quot; in man and animals. Psychological Bulletin, 78(4), 266–278.">18</a>]</sup>.

En la lección anterior vimos que en las propias fotografías hay más bordes horizontales y verticales que diagonales. Una red que aprende de fotografías hereda sus estadísticas. Margaret Henderson y John Serences entrenaron VGG-16 con las imágenes de ImageNet giradas 22,5° y 45°, y las orientaciones preferidas de la red giraron lo mismo<sup class="cite">[<a href="#ref-19" id="cite-20" data-ref="19" aria-label="Referencia 19: Henderson, M., &amp; Serences, J. T. (2021). Biased orientation representations can be explained by experience with nonuniform training set statistics. Journal of Vision, 21(8), 10.">19</a>]</sup>.

<div class="callout" markdown="1">
<p class="callout-label">Para neurocientíficos</p>

Estas son las unidades del centro de cada mapa, una por canal, examinadas con rejillas que llenan la imagen y cubren todo su campo receptivo. La «célula» de un modelo es un canal en una posición; la de un fisiólogo tiene un campo receptivo que la rejilla quizá cubra solo en parte, de modo que el ancho de estas curvas no se puede comparar sin más con el de V1. El exceso de horizontales y verticales sí es comparable, porque viene del entrenamiento; la misma arquitectura con pesos aleatorios no lo tiene.
</div>

## 3. Dentro de la IT del mono
{: id="3-inside-the-monkeys-it"}

Cada curva de sintonía describe una sola unidad. Para comparar una red con un cerebro en el terreno del cerebro hacen falta muchas neuronas que respondan a muchas imágenes, y el conjunto de datos de ese tipo que más se usa viene del laboratorio de DiCarlo.

Najib Majaj, Ha Hong y sus colegas registraron la actividad de dos macacos con matrices de electrodos en V4 e IT. El mono fijaba la vista en un punto, y en el centro de su mirada iban apareciendo imágenes de 8° de ancho, 100 ms cada una<sup class="cite">[<a href="#ref-20" id="cite-21" data-ref="20" aria-label="Referencia 20: Majaj, N. J., Hong, H., Solomon, E. A., &amp; DiCarlo, J. J. (2015). Simple learned weighted sums of inferior temporal neuronal firing rates accurately predict human core object recognition performance. Journal of Neuroscience, 35(39), 13402–13418. Data: the public half, through Brain-Score.">20</a>]</sup>.

Cada electrodo registra un *sitio*, es decir, la suma de los impulsos de las pocas neuronas que tiene cerca de la punta, contados entre 70 y 170 ms después de que aparezca la imagen y normalizados por la dispersión de ese sitio.

En las imágenes hay 64 objetos de 8 categorías, generados por computadora y pegados sobre fondos naturales que no tienen nada que ver con ellos, casi siempre con una posición, un tamaño y una postura elegidos al azar. Así, lo único que delata la categoría es el propio objeto.

Brain-Score hizo pública más o menos la mitad de las imágenes, con las respuestas de los 168 sitios de IT y de 88 de los 128 de V4, y esa mitad es la que descargamos.

```python
BRAINSCORE = "https://brainscore-storage.s3.amazonaws.com/brainio-brainscore/"
recording = fetch(BRAINSCORE + "assy_dicarlo_MajajHong2015_public.nc", "majajhong2015.nc")
stimuli = pd.read_csv(fetch(BRAINSCORE + "stimulus_hvm-public.csv", "hvm.csv"))
if SMOKE:  # a quick check: three images of each object at each variation level
    stimuli = stimuli.groupby(["object_name", "variation"]).head(3).reset_index(drop=True)
with h5py.File(recording) as f:
    spikes = f["dicarlo.MajajHong2015.public"][:, :, 0].T  # presentations × sites
    shown = f["image_id"][:].astype(str)
    repetition = f["repetition"][:]
    region = f["region"][:].astype(str)
    animal = f["animal"][:].astype(str)
print("presentations × sites:", spikes.shape)
print("sites:", pd.crosstab(region, animal).to_dict())
print("images:", len(stimuli), "objects:", stimuli["object_name"].nunique())
print("variation levels:", stimuli["variation"].value_counts().to_dict())
```

<pre class="tfs-printed" markdown="0"><code>presentations × sites: (148480, 256)
sites: {&#x27;Chabo&#x27;: {&#x27;IT&#x27;: 58, &#x27;V4&#x27;: 70}, &#x27;Tito&#x27;: {&#x27;IT&#x27;: 110, &#x27;V4&#x27;: 18}}
images: 3200 objects: 64
variation levels: {3: 2560, 0: 640}</code></pre>

Se publicaron dos niveles de variación. En 640 imágenes el objeto tiene la posición, el tamaño y la postura normales, y en 2560 varían de manera moderada. Aquí hay cuatro imágenes de cada categoría, dos de cada nivel.

```python
with zipfile.ZipFile(fetch(BRAINSCORE + "stimulus_hvm-public.zip", "hvm.zip")) as z:
    hvm_images = [
        Image.open(io.BytesIO(z.read(n))).convert("RGB") for n in stimuli["filename"]
    ]
CATEGORIES = sorted(stimuli["category_name"].unique())
category = stimuli["category_name"].values
obj = stimuli["object_name"].values

fig, axes = plt.subplots(4, 8, figsize=(9, 4.8))
rng = np.random.default_rng(SEED)
for column, name in enumerate(CATEGORIES):
    for row, level in enumerate([0, 0, 3, 3]):
        options = np.where((category == name) & (stimuli["variation"].values == level))[0]
        axes[row, column].imshow(hvm_images[rng.choice(options)])
        axes[row, column].set_axis_off()
    axes[0, column].set_title(name, fontsize=9)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/es/output-05.png" alt="Treinta y dos de las imágenes que vieron los monos. Ocho columnas, una por categoría: animales, barcos, autos, sillas, caras, frutas, aviones y mesas. En las dos filas de arriba el objeto está en su postura normal; en las dos de abajo, girado, desplazado o con otro tamaño. Todas son en blanco y negro, con paisajes de fondo que nada tienen que ver con el objeto" loading="lazy">

Cada imagen se mostró entre 28 y 51 veces. Promediamos las repeticiones para tener una respuesta por imagen y sitio y, aparte, las dividimos en dos mitades, pares e impares, para medir lo fiable que es el sitio. Si las dos mitades coinciden, lo que el sitio responde a la imagen es señal; si no, es ruido.

La fórmula de Spearman-Brown convierte la coincidencia $$r$$ de las dos mitades en la fiabilidad de la media completa, $$2r / (1 + r)$$. Ese número es el techo de cualquier modelo, porque ningún modelo puede predecir el ruido.

```python
image_of = pd.Index(stimuli["image_id"]).get_indexer(shown)
known = image_of >= 0  # every presentation, unless a quick check dropped its image


def mean_response(keep):
    keep = keep & known
    total = np.zeros((len(stimuli), spikes.shape[1]))
    count = np.zeros(len(stimuli))
    np.add.at(total, image_of[keep], spikes[keep])
    np.add.at(count, image_of[keep], 1)
    return total / count[:, None]


def correlation(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a**2).sum(0) * (b**2).sum(0))


rates = mean_response(repetition >= 0)

# four fifths of every object's images train the models, one fifth tests them
test = np.zeros(len(stimuli), bool)
for rows_of_object in stimuli.groupby("object_name").indices.values():
    held_out = rng.choice(rows_of_object, size=len(rows_of_object) // 5, replace=False)
    test[held_out] = True
train = ~test

halves = correlation(
    mean_response(repetition % 2 == 0)[test], mean_response(repetition % 2 == 1)[test]
)
reliability = 2 * halves / (1 + halves)
reliable = reliability > 0.5
for area in ["V4", "IT"]:
    sites = region == area
    print(
        f"{area}: {sites.sum()} sites, "
        f"median reliability {np.median(reliability[sites]):.2f}, "
        f"{(reliable & sites).sum()} above 0.5"
    )
print("training images:", train.sum(), "test images:", test.sum())
```

<pre class="tfs-printed" markdown="0"><code>V4: 88 sites, median reliability 0.89, 80 above 0.5
IT: 168 sites, median reliability 0.82, 148 above 0.5
training images: 2560 test images: 640</code></pre>

Los sitios son fiables. Tras la corrección de Spearman-Brown, las dos mitades de los ensayos coinciden con una mediana de 0,89 en V4 y de 0,82 en IT. Nos quedamos con los 80 sitios de V4 y los 148 de IT que pasan de 0,5, y apartamos para la prueba una quinta parte de las imágenes de cada objeto.

¿A qué responden los sitios de IT? Si promediamos las respuestas de cada uno a las 50 imágenes de cada objeto y ordenamos los sitios por su categoría favorita, toda la IT cabe en una matriz.

```python
it_sites = np.where((region == "IT") & reliable)[0]
objects = sorted(
    stimuli["object_name"].unique(), key=lambda o: (category[obj == o][0], o)
)
by_object = np.stack(
    [rates[obj == o][:, it_sites].mean(0) for o in objects]
)  # objects × sites
favourite = np.array(
    [CATEGORIES.index(category[obj == objects[i]][0]) for i in by_object.argmax(0)]
)
order = np.lexsort((-by_object.max(0), favourite))
liked = pd.Series(np.array(CATEGORIES)[favourite]).value_counts()
print("IT sites by favourite category:", liked.to_dict())
fig, ax = plt.subplots(figsize=(9, 3.6))
image = ax.imshow(by_object[:, order], aspect="auto", cmap="magma")
ax.set_yticks(np.arange(4, 64, 8), CATEGORIES, fontsize=8)
for edge in np.arange(8, 64, 8):
    ax.axhline(edge - 0.5, color="white", lw=0.6)
ax.set_xlabel("IT sites, sorted by their favourite category")
ax.set_ylabel("")
ax.grid(False)
plt.colorbar(image, label="normalised response")
ax.set_title("Mean response of every IT site to every object")
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>IT sites by favourite category: {&#x27;Chairs&#x27;: 36, &#x27;Fruits&#x27;: 29, &#x27;Faces&#x27;: 22, &#x27;Animals&#x27;: 17, &#x27;Tables&#x27;: 17, &#x27;Cars&#x27;: 12, &#x27;Boats&#x27;: 11, &#x27;Planes&#x27;: 4}</code></pre>

<img class="tfs-output" src="/assets/posts/cog/04/es/output-06.png" alt="Respuesta media de cada sitio de IT a cada objeto. Las filas son los 64 objetos, agrupados por categoría; las columnas, los 148 sitios, ordenados por su categoría favorita; cuanto más clara la celda, más fuerte la respuesta. En medio destaca un bloque claro, el de los sitios que responden a las ocho caras" loading="lazy">

Los sitios se reparten según su categoría favorita. Hay 36 que prefieren una silla, 29 una fruta, 22 una cara, 17 un animal, 17 una mesa, 12 un auto, 11 un barco y 4 un avión.

Los sitios de caras son un caso aparte. Responden a las ocho caras, en cualquier postura y posición, y a poco más. Son el bloque claro del centro de la matriz.

Los demás son menos exclusivos. La mayoría tiene una categoría favorita, con celdas claras en varios de sus objetos, y muchos responden a la vez a objetos de dos o tres categorías.

Lo que distingue un objeto de otro es el patrón de la población entera, y Majaj y sus colegas mostraron que una suma ponderada de ese patrón predice lo bien que la gente reconoce cada objeto en las mismas imágenes.

## 4. Predecir neuronas con una red
{: id="4-predicting-neurons-from-a-network"}

Yamins quería saber si los rasgos de una red pueden predecir la respuesta de cada sitio a imágenes que el ajuste no ha visto nunca. Se averigua con un *modelo de codificación*, que para cada sitio busca una combinación lineal de los rasgos de la red, ajustada con las imágenes de entrenamiento y puesta a prueba con la quinta parte que apartamos.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/04/es/compare-light.png" width="760" alt="Dos maneras de comparar una red con el cerebro. A la izquierda, un modelo de codificación: los rasgos que la red saca de 3200 imágenes entran en una regresión ridge, con un vector de pesos para cada sitio registrado, que se entrena con cuatro quintas partes de las imágenes; lo que predice para la quinta restante se correlaciona con la actividad registrada, y el cuadrado de la correlación se divide por la fiabilidad del sitio, la parte de su varianza que se repite de una mitad de los ensayos a la otra. A la derecha, el análisis de similitud representacional: con 92 imágenes, la red y el cerebro dan cada uno una matriz de 92 por 92 que dice lo distintas que les parecen las dos imágenes de cada par, y las dos matrices se comparan con una correlación de rangos sobre los 4186 pares, sin ajustar nada" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/04/es/compare-dark.png" width="760" alt="Dos maneras de comparar una red con el cerebro. A la izquierda, un modelo de codificación: los rasgos que la red saca de 3200 imágenes entran en una regresión ridge, con un vector de pesos para cada sitio registrado, que se entrena con cuatro quintas partes de las imágenes; lo que predice para la quinta restante se correlaciona con la actividad registrada, y el cuadrado de la correlación se divide por la fiabilidad del sitio, la parte de su varianza que se repite de una mitad de los ensayos a la otra. A la derecha, el análisis de similitud representacional: con 92 imágenes, la red y el cerebro dan cada uno una matriz de 92 por 92 que dice lo distintas que les parecen las dos imágenes de cada par, y las dos matrices se comparan con una correlación de rangos sobre los 4186 pares, sin ajustar nada" loading="lazy">

Primero, los rasgos. La salida de una capa es una pila de mapas; al final de la primera etapa son 256 canales de 56 × 56 posiciones.

Promediamos cada mapa en una cuadrícula de 7 × 7 celdas. Así se conserva, a grandes trazos, en qué lugar de la imagen se activó cada rasgo, y toda capa queda en un vector manejable, de 2048 × 49 = 100 352 números por imagen como mucho.

En un Transformer de visión la cuadrícula sale de los tokens de los parches. La función `features` pasa las imágenes por una red y devuelve estos vectores para las capas que le indiquemos, además de la salida de la red.

```python
def pool(output, grid):
    if (
        output.dim() == 3
    ):  # a transformer's tokens: drop the class token, lay the rest out
        tokens = output[:, 1:]
        side = math.isqrt(tokens.shape[1])
        output = tokens.transpose(1, 2).reshape(len(output), -1, side, side)
    if output.dim() == 4 and output.shape[-1] > grid:
        output = F.adaptive_avg_pool2d(output.float(), grid)
    return output.flatten(1).half()


@torch.no_grad()
def features(model, pictures, layers, grid=7, batch=64):
    modules = dict(model.named_modules())
    found = {name: [] for name in layers}
    hooks = []
    for name in layers:

        def keep(module, inputs, output, name=name):
            found[name].append(pool(output, grid))

        hooks.append(modules[name].register_forward_hook(keep))
    outputs = []
    for start in range(0, len(pictures), batch):
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            outputs.append(
                model(normalise(pictures[start : start + batch])).float().cpu()
            )
    for hook in hooks:
        hook.remove()
    return {name: torch.cat(found[name]) for name in layers}, torch.cat(outputs)


def as_pictures(images):
    arrays = [np.asarray(im.resize((224, 224), Image.BICUBIC)) for im in images]
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous()


hvm = as_pictures(hvm_images)
BLOCKS = [name for name, m in net.named_modules() if isinstance(m, resnet.Bottleneck)]
found, _ = features(net, hvm[:8], ["layer1.0", "layer4.2"])
print("images:", tuple(hvm.shape))
print("8 images, layer1.0 →", tuple(found["layer1.0"].shape))
print("8 images, layer4.2 →", tuple(found["layer4.2"].shape))
print(len(BLOCKS), "blocks:", ", ".join(BLOCKS[:3]), "...", BLOCKS[-1])
```

<pre class="tfs-printed" markdown="0"><code>images: (3200, 3, 224, 224)
8 images, layer1.0 → (8, 12544)
8 images, layer4.2 → (8, 100352)
16 blocks: layer1.0, layer1.1, layer1.2 ... layer4.2</code></pre>

Ahora, la regresión. Para un sitio con respuestas $$y$$ a $$n$$ imágenes de entrenamiento, y con los rasgos de esas imágenes en las filas de $$X$$ ($$n \times d$$), la regresión ridge busca los pesos

$$\hat w = \arg\min_w \|y - Xw\|^2 + \lambda \|w\|^2 = (X^\top X + \lambda I)^{-1} X^\top y = X^\top (XX^\top +
\lambda I)^{-1} y .$$

La penalización $$\lambda$$ mantiene pequeños los pesos, algo importante cuando hay 100 352 rasgos y 2560 imágenes. Usamos la última de las tres formas, porque solo necesita $$K = XX^\top$$, la matriz $$n \times n$$ de productos escalares entre imágenes. Para imágenes nuevas con rasgos $$X_*$$ las predicciones son $$X_*\hat w = K_*(K + \lambda I)^{-1}y$$, donde $$K_* = X_*X^\top$$.

Por muchos rasgos que tenga la capa, el ajuste trabaja con 2560 × 2560 números. Antes restamos a los rasgos y a las respuestas sus medias de entrenamiento, y con eso el ajuste ya incluye el término independiente.

Una sola descomposición en autovalores, $$K = U \Sigma U^\top$$, sirve para todos los sitios y para todos los $$\lambda$$, porque $$(K + \lambda I)^{-1} = U(\Sigma + \lambda I)^{-1}U^\top$$. También da, sin costo adicional, el error de validación dejando uno fuera (leave-one-out).

El error en la imagen $$i$$ de un ajuste hecho sin la imagen $$i$$ es $$e_i / (1 - h_i)$$, donde $$e_i$$ es el residuo del ajuste completo y $$h_i$$ está en la diagonal de la matriz que convierte $$y$$ en su ajuste, $$h_i = 1/n + \sum_k U_{ik}^2\, \sigma_k / (\sigma_k + \lambda)$$. El $$1/n$$ viene del término independiente.

Con ese error elegimos $$\lambda$$ para cada sitio entre 13 valores repartidos en seis órdenes de magnitud, sin tocar las imágenes de prueba.

```python
LAMBDAS = 10.0 ** np.arange(-3, 3.5, 0.5)  # times the mean eigenvalue of K


def gram(x, rows, precision=torch.float32):
    x = x.to(device, precision)
    x = x - x[torch.as_tensor(np.where(rows)[0], device=x.device)].mean(0)
    return (x @ x.T).double()


def ridge(K, Y, train, test):
    fit_on = torch.as_tensor(np.where(train)[0], device=K.device)
    new = torch.as_tensor(np.where(test)[0], device=K.device)
    s, U = torch.linalg.eigh(K[fit_on][:, fit_on])
    s = s.clamp(min=0)
    Y_train = torch.from_numpy(Y[train]).to(K)
    mean = Y_train.mean(0)
    UtY = U.T @ (Y_train - mean)
    best_error = torch.full((Y.shape[1],), float("inf"), dtype=K.dtype, device=K.device)
    weights = torch.zeros_like(UtY)
    for lam in LAMBDAS * s.mean().item():
        shrink = s / (s + lam)
        leverage = 1 / len(fit_on) + (U**2) @ shrink
        fitted = U @ (shrink[:, None] * UtY)
        error = (((Y_train - mean - fitted) / (1 - leverage)[:, None]) ** 2).mean(0)
        better = error < best_error
        best_error[better] = error[better]
        weights[:, better] = (UtY / (s + lam)[:, None])[:, better]
    prediction = K[new][:, fit_on] @ (U @ weights) + mean
    return prediction.cpu().numpy(), (best_error / Y_train.var(0)).cpu().numpy()
```

Antes de aplicar el método a las neuronas, lo comprobamos con un problema tan pequeño que se puede resolver por el camino lento. Son 60 puntos con 300 rasgos aleatorios, 50 para ajustar y 10 para probar. `Ridge`, de scikit-learn, vuelve a ajustar el modelo 50 veces por cada $$\lambda$$ para calcular sin atajos el error de dejar uno fuera, y luego predice los puntos de prueba con el mejor $$\lambda$$. Nuestro atajo debería llegar al mismo $$\lambda$$ y a las mismas predicciones.

```python
from sklearn.linear_model import Ridge

small = np.random.default_rng(0)
X_small = small.standard_normal((60, 300))
y_small = X_small[:, :5].sum(1, keepdims=True) + small.standard_normal((60, 1))
fit_rows, test_rows = np.arange(60) < 50, np.arange(60) >= 50
K_small = gram(torch.from_numpy(X_small), fit_rows, precision=torch.float64)
ours, _ = ridge(K_small, y_small, fit_rows, test_rows)

X_fit, y_fit = X_small[fit_rows], y_small[fit_rows, 0]
centred = X_fit - X_fit.mean(0)
mean_eigenvalue = np.linalg.eigvalsh(centred @ centred.T).clip(min=0).mean()
slow_errors = []
for lam in LAMBDAS * mean_eigenvalue:
    squared = []
    for i in range(50):
        others = np.arange(50) != i
        one = Ridge(alpha=lam).fit(X_fit[others], y_fit[others])
        squared.append((one.predict(X_fit[i : i + 1])[0] - y_fit[i]) ** 2)
    slow_errors.append(np.mean(squared))
best_lam = LAMBDAS[np.argmin(slow_errors)] * mean_eigenvalue
theirs = Ridge(alpha=best_lam).fit(X_fit, y_fit).predict(X_small[test_rows])
print("largest difference from scikit-learn:", float(np.abs(ours[:, 0] - theirs).max()))
```

<pre class="tfs-printed" markdown="0"><code>largest difference from scikit-learn: 4.884981308350689e-15</code></pre>

Calculados en 64 bits, los dos coinciden hasta las últimas cifras que da esa precisión, de modo que el atajo es el mismo modelo calculado más deprisa.

Con los datos reales construimos $$K$$ en aritmética de 32 bits, que en una T4 es cuatro veces más rápida. Para las penalizaciones que admitimos es suficiente, porque la menor es una milésima del autovalor medio.

Ahora, la puntuación. En cada sitio correlacionamos las predicciones con las respuestas registradas a las 640 imágenes de prueba, elevamos la correlación al cuadrado y la dividimos por la fiabilidad del sitio.

El resultado es la parte de la varianza *explicable* que predice el modelo, y un 1 significa que predice todo lo que se repite de un ensayo a otro. El 48,5% de Yamins es esta misma medida, la mediana de los sitios de IT.

```python
def brain_scores(K):
    prediction, error = ridge(K, rates, train, test)
    r = correlation(prediction, rates[test])
    explained = r**2 / reliability
    scores = {}
    for area in ["V4", "IT"]:
        sites = (region == area) & reliable
        scores[area] = float(np.median(explained[sites]))
        scores[area + " error"] = float(
            error[sites].mean()
        )  # leave-one-out, training images
    return scores, explained


layers = BLOCKS + ["avgpool"]
profile = []
for source, model, grid in [
    ("7 × 7", net, 7),
    ("1 × 1", net, 1),
    ("untrained", blank, 7),
]:
    found, _ = features(model, hvm, layers, grid=grid)
    for depth, name in enumerate(layers):
        scores, _ = brain_scores(gram(found[name], train))
        profile.append({"features": source, "layer": name, "depth": depth, **scores})
    del found
profile = pd.DataFrame(profile)
trained = profile[profile["features"] == "7 × 7"].set_index("layer")
best_rows = []
for source in ["7 × 7", "1 × 1", "untrained"]:
    rows = profile[profile["features"] == source].set_index("layer")
    for area in ["V4", "IT"]:
        best_rows.append(
            {
                "features": source,
                "area": area,
                "best layer": rows[area].idxmax(),
                "explainable variance predicted, %": round(100 * rows[area].max(), 1),
            }
        )
table(pd.DataFrame(best_rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">features</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">area</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">best layer</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">explainable variance predicted, %</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">7 × 7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">V4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer2.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">57.60</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">7 × 7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">IT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer3.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">57.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1 × 1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">V4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer4.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1 × 1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">IT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer4.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">V4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer1.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.60</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">IT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer1.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32.80</td></tr></tbody></table></div>

```python
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
styles = {
    "7 × 7": dict(color=COLORS["enc"], ls="-"),
    "1 × 1": dict(color=COLORS["enc"], ls="--"),
    "untrained": dict(color=COLORS["muted"], ls="-"),
}
for ax, area in zip(axes, ["V4", "IT"]):
    for source, style in styles.items():
        rows = profile[profile["features"] == source]
        ax.plot(rows["depth"], rows[area], marker="o", ms=3, label=source, **style)
    ax.set_title(f"{area}, {((region == area) & reliable).sum()} sites")
    ticks = [
        layers.index(n)
        for n in ["layer1.0", "layer2.0", "layer3.0", "layer4.0", "avgpool"]
    ]
    ax.set_xticks(ticks, ["layer1", "layer2", "layer3", "layer4", "pool"], fontsize=8)
axes[0].set_ylabel("explainable variance predicted")
axes[0].legend(title="features", fontsize=8, title_fontsize=8)
fig.suptitle("Which layer of ResNet-50 predicts which area", x=0.02, ha="left")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/es/output-07.png" alt="Qué capa de ResNet-50 predice qué área. Varianza explicable predicha desde cada capa, a la izquierda en V4 y a la derecha en IT. Con rasgos en cuadrícula de 7 × 7 (línea continua verde), V4 tiene el máximo en layer2 e IT, al final de layer3. Con un solo número por canal (1 × 1, discontinua) la predicción empeora, sobre todo en V4. La red sin entrenar (gris) predice V4 bastante bien en las primeras capas e IT mucho peor" loading="lazy">

Hay cuatro cosas en que fijarse. La primera es que la jerarquía está ahí. V4 se predice mejor desde un bloque de layer2 e IT, desde el último de layer3, igual que en la red de Yamins, donde V4 tenía el máximo en la tercera de cuatro capas e IT, en la última.

La segunda es que el nivel es alto, un 57,6% de la varianza explicable de V4 y un 57,5% de la de IT. El 48,5% de Yamins es de hace una década, y desde entonces han aparecido muchas redes mejores. La tercera es que la posición importa, sobre todo en V4. Si cada canal se reduce a su media, la mejor capa predice el 24,9% de V4 y el 48,9% de IT.

La cuarta es que la red sin entrenar predice el 42,6% de V4, tres cuartas partes de lo que predice la entrenada, pero solo el 32,8% de IT. En IT, además, su curva baja con la profundidad, mientras que la de la red entrenada sube. Unos filtros aleatorios y el pooling ya dan rasgos que sirven para predecir V4; para IT hace falta aprender.

El efecto de la posición tiene un equivalente en el cerebro. A partir de los mismos registros, Ha Hong y sus colegas decodificaron la posición, el tamaño y la postura de los objetos, y las tres cosas se leían mejor en IT que en V4<sup class="cite">[<a href="#ref-21" id="cite-22" data-ref="21" aria-label="Referencia 21: Hong, H., Yamins, D. L. K., Majaj, N. J., &amp; DiCarlo, J. J. (2016). Explicit information for category-orthogonal object properties increases along the ventral stream. Nature Neuroscience, 19(4), 613–622.">21</a>]</sup>. La vía que dice *qué* lleva también la cuenta de *dónde*, y un modelo que descarta las posiciones pierde una parte de IT.

Este es el sitio de IT que mejor se predice, imagen por imagen.

```python
found, _ = features(net, hvm, [trained["IT"].idxmax()])
prediction, _ = ridge(gram(found[trained["IT"].idxmax()], train), rates, train, test)
del found
r_site = correlation(prediction, rates[test])
site = it_sites[np.argmax(r_site[it_sites])]
fig, ax = plt.subplots(figsize=(4.6, 3.8))
palette = plt.get_cmap("tab10")
for k, name in enumerate(CATEGORIES):
    shown_here = category[test] == name
    x, y = prediction[shown_here, site], rates[test][shown_here, site]
    ax.scatter(x, y, s=10, color=palette(k), label=name)
ax.set_xlabel("predicted by ResNet-50")
ax.set_ylabel("recorded")
ax.set_title(f"IT site {site}, test images, r = {r_site[site]:.2f}")
ax.legend(fontsize=7, ncol=2, markerscale=1.5)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/es/output-08.png" alt="Un sitio de IT predicho imagen por imagen. En horizontal, lo que predice ResNet-50 para el sitio 10 con cada imagen de prueba; en vertical, lo que se registró, con un color por categoría y r = 0,85. Los puntos se alargan en diagonal, y arriba a la derecha hay sobre todo caras y frutas" loading="lazy">

Este sitio responde sobre todo a las caras y a las frutas, y la regresión, ajustada con otras imágenes, también coloca en lo más alto las caras y las frutas que no había visto. En las 640 imágenes de prueba la correlación entre lo predicho y lo registrado es de 0,85.

<div class="callout" markdown="1">
<p class="callout-label">Para ingenieros</p>

Todos los números de esta sección dependen de decisiones que parecen simples detalles técnicos: cómo se agrupan los rasgos, cómo se elige la capa, cuánta libertad se le da a la regresión. Reducir cada canal a un solo número bajó la parte de V4 del 57,6% al 24,9%. Una regresión lo bastante flexible puede ajustarse a casi cualquier cosa, y Conwell y sus colegas avisan de que los métodos habituales para enlazar modelos y cerebros «quizá sean demasiado flexibles» para distinguir un modelo de otro<sup class="cite">[<a href="#ref-22" id="cite-23" data-ref="22" aria-label="Referencia 22: Conwell, C., Prince, J. S., Kay, K. N., Alvarez, G. A., &amp; Konkle, T. (2024). A large-scale examination of inductive biases shaping high-level visual representation in brains and machines. Nature Communications, 15, 9383.">22</a>]</sup>. Aquí la penalización se elige siempre con las imágenes de entrenamiento, y en la sección 8 también la capa; el gráfico de arriba muestra la puntuación de cada capa en la prueba, así que su mejor punto es un poco optimista.
</div>

## 5. Unidades de caras en una red a la que nadie enseñó qué es una cara
{: id="5-face-units-in-a-network-that-never-learned-faces"}

Entre las mil clases de ImageNet hay novios, buceadores y jugadores de béisbol, pero ninguna es de caras. Aun así, en muchas de sus fotografías aparecen caras, y puede que la red haya aprendido algo de ellas de todos modos.

Un neurocientífico que busca células de caras usa un *localizador*, es decir, muestra caras y otras cosas y se queda con las células que responden más a las caras. Nosotros hacemos lo mismo con las imágenes que vieron los monos, en las que hay ocho caras en 3D junto a las otras siete categorías.

Tomamos el primer bloque de la última etapa y promediamos cada canal en su mapa de 7 × 7. Para cada uno calculamos $$d'$$, la diferencia entre su respuesta media a una categoría y a todas las demás, medida en unidades de su dispersión conjunta. El localizador solo sabe de categorías, así que puede usar las 3200 imágenes.

```python
LESION_LAYER = "layer4.0"
found, _ = features(net, hvm, [LESION_LAYER, "avgpool"], grid=1)
channels = found[LESION_LAYER].float().cpu().numpy()  # images × 2,048 channels
intact = found["avgpool"]  # what the network's classifier reads: 2,048 numbers per image

selectivity = {}
for name in CATEGORIES:
    inside = channels[category == name]
    outside = channels[category != name]
    spread = np.sqrt((inside.var(0) + outside.var(0)) / 2) + 1e-9
    selectivity[name] = (inside.mean(0) - outside.mean(0)) / spread
summary = []
for name in CATEGORIES:
    summary.append(
        {
            "category": name,
            "channels with d′ above 1": int((selectivity[name] > 1).sum()),
            "highest d′": round(float(selectivity[name].max()), 2),
        }
    )
table(pd.DataFrame(summary))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">category</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">channels with d′ above 1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">highest d′</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Animals</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.38</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Boats</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.75</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Cars</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.13</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Chairs</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.66</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Faces</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">72</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.86</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Fruits</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.01</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Planes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.41</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tables</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.57</td></tr></tbody></table></div>

```python
fig, axes = plt.subplots(2, 8, figsize=(9, 2.7))
for row, name in enumerate(["Faces", "Cars"]):
    unit = int(np.argmax(selectivity[name]))
    favourites = np.argsort(channels[:, unit])[::-1][:8]
    for ax, i in zip(axes[row], favourites):
        ax.imshow(hvm_images[i])
        ax.set_axis_off()
    axes[row, 0].set_title(
        f"channel {unit}, the most {name[:-1].lower()}-selective", loc="left", fontsize=9
    )
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/es/output-09.png" alt="Un canal de caras en una red a la que nadie enseñó qué es una cara. Arriba, las ocho imágenes favoritas del canal 1848, el más selectivo a las caras, y las ocho son caras; abajo, las del canal 670, el más selectivo a los autos, y las ocho son autos" loading="lazy">

Las caras son la categoría con más canales selectivos, 72 con $$d'$$ mayor que 1, y también la del $$d'$$ más alto, 2,86. Las imágenes favoritas del mejor canal de caras son caras giradas, encogidas y pegadas sobre colinas y habitaciones, y las del canal de autos son autos en todas las posturas.

Un $$d'$$ cercano a 3 indica selectividad, aunque queda muy lejos de la zona de caras que estudió Tsao, donde el 97% de las células con respuesta visual respondía a las caras al menos con el doble de fuerza que a otros objetos.

Una lesión enseña más que un localizador, porque pregunta *para qué* sirven las unidades. Tras un daño en el giro fusiforme, los pacientes con prosopagnosia no pueden reconocer las caras. Al paciente CK, estudiado por Morris Moscovitch y sus colegas, le pasaba lo contrario. No podía reconocer los objetos ni leer, pero reconocía las caras con normalidad<sup class="cite">[<a href="#ref-23" id="cite-24" data-ref="23" aria-label="Referencia 23: Moscovitch, M., Winocur, G., &amp; Behrmann, M. (1997). What is special about face recognition? Nineteen experiments on a person with visual object agnosia and dyslexia but normal face recognition. Journal of Cognitive Neuroscience, 9(5), 555–604.">23</a>]</sup>.

En la red podemos hacer lesiones muy precisas. Primero, un decodificador aprende a nombrar los 64 objetos a partir de la última capa de la red intacta, los 2048 números que lee su clasificador. Es la misma regresión ridge de antes, que ahora predice qué objeto hay en la imagen; se entrena con cuatro quintas partes de las imágenes y se prueba con la otra, cinco veces, una por cada quinta parte.

Después silenciamos el 2% de canales más selectivos a una categoría, 41 de 2048, es decir, los ponemos a cero en todas las imágenes, y le pedimos al mismo decodificador que nombre los objetos. No lo volvemos a entrenar, igual que a un paciente no se le reorganiza el cerebro a la mañana siguiente. Cada categoría tiene su propia lesión, y como control hacemos otras cinco, de 41 canales elegidos al azar.

```python
OBJECTS = sorted(set(obj))
which = np.array([OBJECTS.index(o) for o in obj])
one_hot = np.eye(len(OBJECTS))[which]  # the decoder predicts these, one column per object
fold = np.zeros(len(stimuli), int)
for rows_of_object in stimuli.groupby("object_name").indices.values():
    fold[rng.permutation(rows_of_object)] = np.arange(len(rows_of_object)) % 5


def identity_accuracy(readout):
    correct = np.zeros(len(stimuli), bool)
    for k in range(5):
        held = fold == k
        # fit on the intact network's four fifths, read the held-out fifth from `readout`
        mixed = torch.where(
            torch.as_tensor(held, device=device)[:, None], readout, intact
        )
        scores, _ = ridge(gram(mixed, ~held), one_hot, ~held, held)
        correct[held] = scores.argmax(1) == which[held]
    return pd.Series(correct).groupby(category).mean()


def lesioned(units):
    units = torch.as_tensor(np.asarray(units), device=device)

    def silence(module, inputs, output):
        output[:, units] = 0
        return output

    hook = dict(net.named_modules())[LESION_LAYER].register_forward_hook(silence)
    found, _ = features(net, hvm, ["avgpool"], grid=1)
    hook.remove()
    return found["avgpool"]


COUNT = round(0.02 * channels.shape[1])
accuracy = {"intact": identity_accuracy(intact)}
for name in CATEGORIES:
    most_selective = np.argsort(selectivity[name])[-COUNT:]
    accuracy[name] = identity_accuracy(lesioned(most_selective))
random_lesions = []
for _draw in range(5):
    units = rng.choice(channels.shape[1], COUNT, replace=False)
    random_lesions.append(identity_accuracy(lesioned(units)))
accuracy["random"] = pd.concat(random_lesions, axis=1).mean(axis=1)
accuracy = pd.DataFrame(accuracy).T  # rows: what was silenced; columns: objects named
print(f"chance: {1 / 8:.1%} within a category")
shown_accuracy = (100 * accuracy).round(1)
display(table(shown_accuracy.rename_axis("silenced").reset_index()))
```

<pre class="tfs-printed" markdown="0"><code>chance: 12.5% within a category</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">silenced</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Animals</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Boats</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Cars</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Chairs</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Faces</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Fruits</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Planes</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Tables</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">intact</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">81.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">59.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">54.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">78.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Animals</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">84.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">83.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">57.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">94.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">54.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">77.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Boats</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">73.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">55.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">53.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">78.80</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Cars</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">81.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">90.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">94.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">77.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Chairs</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">82.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">80.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">78.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Faces</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">81.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">96.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">55.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">77.80</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Fruits</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">80.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">57.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">84.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">54.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">79.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Planes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">79.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">57.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">37.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">76.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tables</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">80.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">51.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">87.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">81.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">54.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">77.60</td></tr></tbody></table></div>

```python
change = 100 * (accuracy.drop(index="intact") - accuracy.loc["intact"])
fig, ax = plt.subplots(figsize=(6.2, 4.4))
limit = np.abs(change.values).max()
image = ax.imshow(change.values, cmap="RdBu", vmin=-limit, vmax=limit)
ax.set_xticks(range(8), CATEGORIES, rotation=40, ha="right", fontsize=8)
row_names = [f"{n.lower()} channels" for n in change.index]
ax.set_yticks(range(len(change)), row_names, fontsize=8)
ax.set_xlabel("objects the decoder names")
ax.set_ylabel("channels silenced")
ax.grid(False)
for i in range(len(change)):
    for j in range(8):
        value = change.values[i, j]
        ink = "white" if abs(value) > 0.6 * limit else "black"
        ax.text(j, i, f"{value:+.0f}", ha="center", va="center", fontsize=7, color=ink)
plt.colorbar(image, label="change in accuracy, points")
ax.set_title("A lesion of 41 channels and what it costs")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/es/output-10.png" alt="Una lesión de 41 canales y lo que cuesta. Cambio en la exactitud del decodificador, en puntos, según los canales silenciados (filas) y los objetos que nombra (columnas). Las pérdidas se concentran en la diagonal, desde −4 en los animales hasta −18 en los aviones; fuera de ella casi todo está cerca de cero, y en la fila de los canales aleatorios también" loading="lazy">

El resultado está en la diagonal. Cuando se silencian los 41 canales de una categoría, la exactitud cae en esa categoría. Los aviones bajan 17,6 puntos, los autos 15,2, las mesas 14,0, las frutas 11,0, las sillas 9,5, los barcos 8,0 y los animales 3,7. Las demás categorías pierden 3,6 puntos en el peor de los casos y, por lo general, menos de uno; las lesiones aleatorias del mismo tamaño cuestan como mucho 2,4. Es una doble disociación, el patrón que los neuropsicólogos solo encuentran en unos pocos pacientes y que en una red se consigue en unos minutos.

La excepción son las caras, y es el caso más revelador. La red tiene más canales selectivos a las caras que a ninguna otra categoría y, sin embargo, cuando tiene que decir cuál de las ocho caras está viendo, solo acierta el 15,8% de las veces; si respondiera al azar, acertaría el 12,5%.

Encuentra las caras, pero apenas distingue una de otra, así que la lesión tiene poco que quitarle. Si la exactitud cae al 5,5%, por debajo del azar, es porque el decodificador interpreta mal unos rasgos con los que nunca se entrenó.

Katharina Dobs, Nancy Kanwisher y sus colegas tuvieron que entrenar una red con identidades de caras, además de objetos, para encontrar en ella filtros de caras cuya lesión daña el reconocimiento de caras y deja intacto el de objetos<sup class="cite">[<a href="#ref-24" id="cite-25" data-ref="24" aria-label="Referencia 24: Dobs, K., Martinez, J., Kell, A. J. E., &amp; Kanwisher, N. (2022). Brain-like functional specialization emerges spontaneously in deep neural networks. Science Advances, 8(11), eabl8913.">24</a>]</sup>.

Hasta en redes con pesos aleatorios aparecen unidades selectivas a las caras<sup class="cite">[<a href="#ref-25" id="cite-26" data-ref="25" aria-label="Referencia 25: Baek, S., Song, M., Jang, J., Kim, G., &amp; Paik, S.-B. (2021). Face detection in untrained deep neural networks. Nature Communications, 12, 7328.">25</a>]</sup>, y en los monos las células de caras responden también a otros objetos, a unos más y a otros menos, tal como predicen las redes entrenadas con objetos<sup class="cite">[<a href="#ref-26" id="cite-27" data-ref="26" aria-label="Referencia 26: Vinken, K., Prince, J. S., Konkle, T., &amp; Livingstone, M. S. (2023). The neural code for &quot;face cells&quot; is not face-specific. Science Advances, 9(35), eadg1736.">26</a>]</sup>. Al menos en las redes, la selectividad a las caras aparece con facilidad; para distinguir una cara de otra hace falta entrenarse con caras.

## 6. Cómo organizan los objetos la red y la corteza
{: id="6-how-the-network-and-the-cortex-arrange-objects"}

Un modelo de codificación ajusta pesos, y con un ajuste lo bastante flexible muchos modelos acaban pareciendo iguales. El análisis de similitud representacional, el método que introdujo Nikolaus Kriegeskorte, prescinde del ajuste.

El método describe un área del cerebro, o una capa, por lo distintas que le parecen las dos imágenes de cada par. Esa distancia es $$1 - $$ la correlación de los dos patrones de actividad, y con las distancias de todos los pares se forma una matriz. Después se comparan directamente las matrices<sup class="cite">[<a href="#ref-27" id="cite-28" data-ref="27" aria-label="Referencia 27: Kriegeskorte, N., Mur, M., Ruff, D. A., Kiani, R., Bodurka, J., Esteky, H., Tanaka, K., &amp; Bandettini, P. A. (2008). Matching categorical object representations in inferior temporal cortex of man and monkey. Neuron, 60(6), 1126–1141. Data: rsagroup/rsatoolbox, MIT.">27</a>]</sup>.

Los datos clásicos de este análisis son 92 fotografías de caras, cuerpos, animales, objetos y lugares. Las vieron cuatro personas en un escáner de fMRI, dos sesiones cada una, y dos monos en los que se registraron, entre ambos, 674 neuronas de IT<sup class="cite">[<a href="#ref-28" id="cite-29" data-ref="28" aria-label="Referencia 28: Kiani, R., Esteky, H., Mirpour, K., &amp; Tanaka, K. (2007). Object category structure in response patterns of neuronal population in monkey inferior temporal cortex. Journal of Neurophysiology, 97(6), 4296–4309.">28</a>]</sup>. Las matrices y las imágenes vienen con la biblioteca RSA toolbox.

```python
TOOLBOX = "https://raw.githubusercontent.com/rsagroup/rsatoolbox/main/demos/92imageData/"
supplement = loadmat(
    fetch(TOOLBOX + "Kriegeskorte_Neuron2008_supplementalData.mat", "k2008.mat")
)
brain_rdms = loadmat(fetch(TOOLBOX + "92_brainRDMs.mat", "brain_rdms.mat"))["RDMs"]
model_rdms = loadmat(fetch(TOOLBOX + "92_modelRDMs.mat", "model_rdms.mat"))["Models"][0]
images92 = [Image.fromarray(s["image"]) for s in supplement["stimuli_92objs"][0]]
kinds92 = [str(s["category"][0]) for s in supplement["stimuli_92objs"][0]]
print(pd.Series(kinds92).value_counts().to_dict())

fig, axes = plt.subplots(4, 23, figsize=(10, 2.0))
for ax, picture in zip(axes.flat, images92):
    ax.imshow(picture)
    ax.set_axis_off()
plt.subplots_adjust(wspace=0.05, hspace=0.05)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;natural inanimate&#x27;: 23, &#x27;artificial inanimate&#x27;: 21, &#x27;human face&#x27;: 12, &#x27;human bodypart&#x27;: 12, &#x27;nonhuman face&#x27;: 12, &#x27;nonhuman bodypart&#x27;: 12}</code></pre>

<img class="tfs-output" src="/assets/posts/cog/04/output-11.png" alt="Las 92 imágenes de Kriegeskorte. Cuatro filas de fotos pequeñas sobre fondo gris, con manos, orejas y otras partes del cuerpo, caras de personas, animales, frutas y verduras, edificios, paisajes y objetos fabricados" loading="lazy">

Comparamos las matrices con la $$\tau_A$$ de Kendall, que toma los pares de imágenes de dos en dos, cuenta las veces que las dos matrices los ponen en el mismo orden, resta las veces que los ponen en orden contrario y da el resultado como proporción del total. Hamed Nili y sus colegas la prefieren a la correlación de Spearman porque no favorece a los modelos categóricos sencillos, que predicen muchos empates<sup class="cite">[<a href="#ref-29" id="cite-30" data-ref="29" aria-label="Referencia 29: Nili, H., Wingfield, C., Walther, A., Su, L., Marslen-Wilson, W., &amp; Kriegeskorte, N. (2014). A toolbox for representational similarity analysis. PLoS Computational Biology, 10(4), e1003553.">29</a>]</sup>.

El *techo de ruido* depende de cuánto coinciden las personas entre sí. Comparar a cada una con la media de las cuatro da una cota superior de lo que podría alcanzar un modelo verdadero; compararla con la media de las otras tres da una cota inferior.

```python
pairs = np.triu_indices(92, 1)
people_rdms = np.zeros((4, 92, 92))
for person in range(4):
    for session in range(2):
        people_rdms[person] += brain_rdms[0, person, session]["RDM"] / 2
human_it = people_rdms.mean(0)[pairs]
named = {str(m["name"][0]): m["RDM"][pairs] for m in model_rdms}
monkey_it = named["monkeyIT"]


def tau_a(a, b):
    a = torch.as_tensor(a, dtype=torch.float32, device=device)
    b = torch.as_tensor(b, dtype=torch.float32, device=device)
    agree = 0.0
    for rows in torch.arange(len(a), device=device).split(1024):
        agree += (
            (torch.sign(a[rows, None] - a) * torch.sign(b[rows, None] - b)).sum().item()
        )
    return agree / (len(a) * (len(a) - 1))


upper = np.mean([tau_a(people_rdms[p][pairs], human_it) for p in range(4)])
lower = np.mean(
    [
        tau_a(people_rdms[p][pairs], np.delete(people_rdms, p, 0).mean(0)[pairs])
        for p in range(4)
    ]
)
print(f"noise ceiling of human IT: {lower:.3f} to {upper:.3f}")
for name in ["monkeyIT", "animacy", "V1", "HMAX"]:
    print(f"{name} against human IT: τA = {tau_a(named[name], human_it):.3f}")
```

<pre class="tfs-printed" markdown="0"><code>noise ceiling of human IT: 0.258 to 0.476
monkeyIT against human IT: τA = 0.304
animacy against human IT: τA = 0.340
V1 against human IT: τA = 0.026
HMAX against human IT: τA = 0.149</code></pre>

Las cuatro personas coinciden entre sí con una $$\tau_A$$ de entre 0,258 y 0,476, y en esa franja debería caer un modelo verdadero de la IT humana. La IT del mono, registrada con electrodos y en otra especie, obtiene 0,304, dentro de la franja. Ese fue el gran hallazgo de Kriegeskorte, que el ser humano y el mono comparten la misma estructura de categorías.

Un modelo que solo sabe si cada objeto es un ser vivo obtiene 0,340, también dentro. Un modelo de V1 obtiene 0,026, y HMAX, un modelo jerárquico de la vía ventral construido a mano<sup class="cite">[<a href="#ref-30" id="cite-31" data-ref="30" aria-label="Referencia 30: Riesenhuber, M., &amp; Poggio, T. (1999). Hierarchical models of object recognition in cortex. Nature Neuroscience, 2(11), 1019–1025.">30</a>]</sup>, 0,149. Ahora, la red, capa por capa.

```python
def rdm(x):
    x = x.float()
    x = x - x.mean(1, keepdim=True)
    x = F.normalize(x, dim=1)
    return (1 - x @ x.T).cpu().numpy()


pictures92 = as_pictures(images92)
found, _ = features(net, pictures92, layers)
rsa = []
for depth, name in enumerate(layers):
    layer_rdm = rdm(found[name])[pairs]
    rsa.append(
        {
            "layer": name,
            "depth": depth,
            "human IT": tau_a(layer_rdm, human_it),
            "monkey IT": tau_a(layer_rdm, monkey_it),
        }
    )
rsa = pd.DataFrame(rsa)
for area in ["human IT", "monkey IT"]:
    best = rsa.loc[rsa[area].idxmax()]
    print(f"best layer against {area}: {best['layer']}, τA = {best[area]:.3f}")

fig, ax = plt.subplots(figsize=(9, 3.4))
ax.axhspan(
    lower, upper, color=COLORS["data"], alpha=0.15, lw=0, label="noise ceiling, human IT"
)
ax.plot(
    rsa["depth"],
    rsa["human IT"],
    marker="o",
    ms=3,
    color=COLORS["enc"],
    label="against human IT",
)
ax.plot(
    rsa["depth"],
    rsa["monkey IT"],
    marker="o",
    ms=3,
    color=COLORS["att"],
    label="against monkey IT",
)
ax.axhline(
    tau_a(named["animacy"], human_it),
    color=COLORS["dec"],
    ls="--",
    lw=1.2,
    label="animate or not, against human IT",
)
ticks = [
    layers.index(n) for n in ["layer1.0", "layer2.0", "layer3.0", "layer4.0", "avgpool"]
]
ax.set_xticks(ticks, ["layer1", "layer2", "layer3", "layer4", "pool"])
ax.set_ylabel("Kendall's τA")
ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
ax.set_title("ResNet-50 against the cortex, 92 images")
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>best layer against human IT: layer4.2, τA = 0.198
best layer against monkey IT: layer4.2, τA = 0.217</code></pre>

<img class="tfs-output" src="/assets/posts/cog/04/es/output-12.png" alt="ResNet-50 frente a la corteza, con 92 imágenes. La τA de Kendall de cada capa con la IT humana y con la del mono se queda entre 0,13 y 0,22 y sube solo al final de layer4. La franja del techo de ruido empieza cerca de 0,26, y la línea discontinua del modelo que solo distingue seres vivos pasa por 0,34" loading="lazy">

```python
best_layer = rsa.loc[rsa["human IT"].idxmax(), "layer"]
shown_rdms = [
    ("human IT", human_it),
    ("monkey IT", monkey_it),
    (f"ResNet-50, {best_layer}", rdm(found[best_layer])[pairs]),
    ("animate or not", named["animacy"]),
]
del found
fig, axes = plt.subplots(1, 4, figsize=(10, 2.9))
for ax, (title, vector) in zip(axes, shown_rdms):
    full = np.zeros((92, 92))
    full[pairs] = (
        pd.Series(vector).rank(pct=True).values
    )  # ranks, which is what RSA compares
    ax.imshow(full + full.T, cmap="viridis")
    ax.set_title(title, fontsize=9)
    ax.set_axis_off()
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/es/output-13.png" alt="Lo distintas que les parecen 92 imágenes a las personas, a los monos y a una red. Cuatro matrices: la IT humana, la IT del mono, la capa layer4.2 de ResNet-50 y un modelo que solo distingue lo vivo de lo inerte. Cuanto más oscura la celda, más parecidas las dos imágenes" loading="lazy">

ResNet-50 se queda por debajo de la franja a cualquier profundidad y sube solo al final de layer4, donde llega a 0,198 con la IT humana y a 0,217 con la del mono, menos que el modelo que solo sabe qué está vivo. En las matrices se ve por qué.

En la IT de personas y monos las caras forman un solo grupo, sean humanas o de animales. Son los dos cuadrados oscuros de la diagonal y los otros dos, simétricos, que quedan fuera de ella. La red agrupa mucho las caras humanas, pero deja las de los animales con los demás animales y apenas marca la frontera entre lo vivo y lo inerte.

Seyed-Mahdi Khaligh-Razavi y Kriegeskorte encontraron lo mismo con AlexNet. Ninguna de sus capas alcanzaba el techo de ruido, hasta que remezclaron la última con tres clasificadores lineales, de vivo o inerte, de cara o no cara y de cuerpo o no cuerpo, y entonces lo alcanzó<sup class="cite">[<a href="#ref-31" id="cite-32" data-ref="31" aria-label="Referencia 31: Khaligh-Razavi, S.-M., &amp; Kriegeskorte, N. (2014). Deep supervised, but not unsupervised, models may explain IT cortical representation. PLoS Computational Biology, 10(11), e1003915.">31</a>]</sup>. La red tiene la información, pero la pondera de otra manera que la corteza.

## 7. Forma o textura
{: id="7-shape-or-texture"}

La gente clasifica los objetos por la forma. Lo que tiene forma de gato es un gato, esté hecho de lo que esté. Geirhos y sus colegas se preguntaron si a las redes les pasa lo mismo.

Tomaron imágenes de 16 clases de objetos y, por transferencia de estilo, repintaron cada una con la textura de otra; de ahí salió el gato con piel de elefante. Mostraron las imágenes, 1280 en total, a diez personas y a varias redes, y les preguntaron qué veían<sup class="cite">[<a href="#ref-6" id="cite-33" data-ref="6" aria-label="Referencia 6: Geirhos, R., Rubisch, P., Michaelis, C., Bethge, M., Wichmann, F. A., &amp; Brendel, W. (2019). ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness. ICLR 2019. Data: rgeirhos/texture-vs-shape, CC BY 4.0; bethgelab/model-vs-human.">6</a>]</sup>.

El *sesgo de forma* es la proporción de respuestas que nombraron la forma, contando solo las que nombraron la forma o la textura.

```python
MVH = "https://github.com/bethgelab/model-vs-human/"
RAW = "https://raw.githubusercontent.com/bethgelab/model-vs-human/master/"
archive = fetch(MVH + "releases/download/v0.1/cue-conflict.tar.gz", "cue-conflict.tar.gz")
cue_names, cue_images = [], []
with tarfile.open(archive) as tar:
    for member in sorted(tar.getmembers(), key=lambda m: m.name):
        if member.name.endswith(".png"):
            cue_names.append(member.name.split("/")[-1])
            cue_images.append(
                Image.open(io.BytesIO(tar.extractfile(member).read())).convert("RGB")
            )
cue = pd.DataFrame(
    {
        "shape": [re.sub(r"\d+", "", n.split("-")[0]) for n in cue_names],
        "texture": [
            re.sub(r"\d+", "", n.split("-")[1].removesuffix(".png")) for n in cue_names
        ],
    },
    index=cue_names,
)
print(len(cue), "images,", (cue["shape"] != cue["texture"]).sum(), "with a conflict")

people = []
for person in range(1, 11):
    name = f"cue-conflict_subject-{person:02d}_session_1.csv"
    people.append(pd.read_csv(fetch(RAW + "raw-data/cue-conflict/" + name, name)))
people = pd.concat(people, ignore_index=True)
people["image"] = people["imagename"].str.split("_").str[-1]
print(len(people), "answers from", people["subj"].nunique(), "people")


def shape_bias(images, answers):
    shape = cue.loc[images, "shape"].values
    texture = cue.loc[images, "texture"].values
    conflict = shape != texture
    said_shape = ((np.asarray(answers) == shape) & conflict).sum()
    said_texture = ((np.asarray(answers) == texture) & conflict).sum()
    return said_shape / (said_shape + said_texture)


per_person = {}
for person, answers in people.groupby("subj"):
    per_person[person] = shape_bias(answers["image"], answers["object_response"])
per_person = pd.Series(per_person)
print(
    f"people's shape bias: {per_person.mean():.1%}, "
    f"from {per_person.min():.1%} to {per_person.max():.1%}"
)
```

<pre class="tfs-printed" markdown="0"><code>1280 images, 1200 with a conflict
12800 answers from 10 people
people&#x27;s shape bias: 95.8%, from 91.9% to 98.7%</code></pre>

Una red entrenada con ImageNet contesta con una de mil clases. Las herramientas de Geirhos reparten esas clases entre las 16 categorías, todas las razas de perro en la de los perros, los atigrados y los siameses en la de los gatos, y promedian las probabilidades dentro de cada categoría. Ese reparto lo tomamos de su código.

```python
source = fetch(
    RAW + "modelvshuman/helper/human_categories.py", "human_categories.py"
).read_text()
SIXTEEN = {}
for name, listed in re.findall(r"(\w+)_indices = (\[[^\]]*\])", source):
    SIXTEEN[name] = [int(i) for i in re.findall(r"\d+", listed)]
print({name: len(indices) for name, indices in SIXTEEN.items()})


def decide(logits):
    probabilities = logits.softmax(1).numpy()
    names = sorted(SIXTEEN)
    scores = np.stack([probabilities[:, SIXTEEN[n]].mean(1) for n in names], axis=1)
    return np.array(names)[scores.argmax(1)]


cue_pictures = as_pictures(cue_images)
if SMOKE:
    cue_names, cue_images, cue_pictures = (
        cue_names[::8],
        cue_images[::8],
        cue_pictures[::8],
    )
_, logits = features(net, cue_pictures, [])
resnet_answers = decide(logits)
print(f"ResNet-50's shape bias: {shape_bias(cue_names, resnet_answers):.1%}")
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;airplane&#x27;: 1, &#x27;bear&#x27;: 4, &#x27;bicycle&#x27;: 2, &#x27;bird&#x27;: 49, &#x27;boat&#x27;: 5, &#x27;bottle&#x27;: 7, &#x27;car&#x27;: 3, &#x27;cat&#x27;: 6, &#x27;chair&#x27;: 4, &#x27;clock&#x27;: 3, &#x27;dog&#x27;: 109, &#x27;elephant&#x27;: 2, &#x27;keyboard&#x27;: 2, &#x27;knife&#x27;: 1, &#x27;oven&#x27;: 1, &#x27;truck&#x27;: 8}
ResNet-50&#x27;s shape bias: 21.5%</code></pre>

```python
votes = people.groupby("image")["object_response"].agg(
    lambda a: a.value_counts().index[0]
)
agree = people.groupby("image")["object_response"].agg(lambda a: a.value_counts().iloc[0])
said = pd.Series(resnet_answers, index=cue_names)
examples = []
for n in cue_names:
    conflict = cue.loc[n, "shape"] != cue.loc[n, "texture"]
    people_saw_shape = votes[n] == cue.loc[n, "shape"]
    if conflict and people_saw_shape and said[n] == cue.loc[n, "texture"]:
        examples.append(n)
picked = rng.choice(examples, size=6, replace=False)
fig, axes = plt.subplots(1, 6, figsize=(10, 2.4))
for ax, n in zip(axes, picked):
    ax.imshow(cue_images[cue_names.index(n)])
    ax.set_title(f"people: {votes[n]} ({agree[n]}/10)\nResNet-50: {said[n]}", fontsize=8)
    ax.set_axis_off()
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/es/output-14.png" alt="Seis imágenes en las que la gente vio la forma y ResNet-50, la textura. Por orden, lo que dijo la gente y lo que dijo la red: pájaro y botella; pájaro y bicicleta; bicicleta y camión; cuchillo y pájaro; barco y reloj; silla y botella" loading="lazy">

Las diez personas eligieron la forma el 95,8% de las veces, entre el 91,9% y el 98,7% según la persona, muy cerca del 95,9% del artículo. ResNet-50 la eligió el 21,5% de las veces, en línea con el 22,1% que publicaron Geirhos y sus colegas.

Para ResNet-50, un pájaro con textura de botellas es una botella; una bicicleta con textura de camión, un camión, y un cuchillo con textura de pájaro, un pájaro.

Los modelos más grandes han cerrado una parte de la brecha. Un Transformer de visión con 22 mil millones de parámetros, ajustado con ImageNet, llegó a un sesgo de forma del 87%<sup class="cite">[<a href="#ref-32" id="cite-34" data-ref="32" aria-label="Referencia 32: Dehghani, M., Djolonga, J., Mustafa, B., et al. (2023). Scaling vision transformers to 22 billion parameters. Proceedings of the 40th International Conference on Machine Learning, PMLR 202, 7480–7512.">32</a>]</sup>. Y con 17 tipos de imágenes distorsionadas los mejores modelos aciertan ya tanto como las personas, aunque siguen cometiendo errores distintos<sup class="cite">[<a href="#ref-33" id="cite-35" data-ref="33" aria-label="Referencia 33: Geirhos, R., Narayanappa, K., Mitzkus, B., Thieringer, T., Bethge, M., Wichmann, F. A., &amp; Brendel, W. (2021). Partial success in closing the gap between human and machine vision. Advances in Neural Information Processing Systems, 34, 23885–23899.">33</a>]</sup>.

<div class="callout" markdown="1">
<p class="callout-label">Para psicólogos</p>

El nombre viene de la psicología del desarrollo. Barbara Landau, Linda Smith y Susan Jones les mostraron a niños de 2 y 3 años un objeto nuevo con un nombre nuevo y les preguntaron qué otros objetos se llamaban igual. Niños y adultos *«dan más peso a la forma que al tamaño o a la textura»*, y el sesgo crece con la edad ([Landau et al., 1988](https://doi.org/10.1016/0885-2014(88)90014-7)). En las personas, el sesgo de forma está ligado al aprendizaje de los nombres de las cosas; en el entrenamiento con ImageNet nada se lo exige a la red.
</div>

## 8. Veinte redes frente al cerebro
{: id="8-twenty-networks-against-the-brain"}

Hasta aquí hemos trabajado con una sola red. Volvamos a la pregunta del principio. ¿Se parece más a la vía ventral una red que reconoce mejor los objetos?

Pasamos las mismas tres pruebas a veinte redes. En la primera predecimos IT y V4 desde la capa que da el menor error de dejar uno fuera en las imágenes de entrenamiento. En la segunda comparamos cómo organiza los 92 objetos esa misma capa y cómo los organiza la IT de personas y monos. La tercera es el sesgo de forma de las respuestas de la red.

Dieciséis redes vienen de torchvision, con la exactitud en ImageNet que se publicó con ellas, desde la AlexNet de 2012 hasta ConvNeXt y los Transformers de visión.

Algunas permiten aislar un solo cambio. Hay una ResNet-50 con su entrenamiento original y otra con una receta más nueva, que le suma casi 5 puntos de exactitud a la misma arquitectura. Hay Transformers entrenados solo con ImageNet, y una RegNet y dos Transformers con los pesos SWAG, que se preentrenaron con 3600 millones de imágenes de Instagram y a los que después se añadió una capa lineal para clasificar<sup class="cite">[<a href="#ref-34" id="cite-36" data-ref="34" aria-label="Referencia 34: Singh, M., Gustafson, L., Adcock, A., et al. (2022). Revisiting weakly supervised pre-training of visual perception models. CVPR 2022. (The SWAG weights.)">34</a>]</sup>.

Otras tres son ResNet-50 entrenadas con otra dieta de imágenes. La primera aprendió con Stylized-ImageNet, donde cada foto está repintada al estilo de un cuadro elegido al azar y la textura no dice nada<sup class="cite">[<a href="#ref-6" id="cite-37" data-ref="6" aria-label="Referencia 6: Geirhos, R., Rubisch, P., Michaelis, C., Bethge, M., Wichmann, F. A., &amp; Brendel, W. (2019). ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness. ICLR 2019. Data: rgeirhos/texture-vs-shape, CC BY 4.0; bethgelab/model-vs-human.">6</a>]</sup>; la segunda, con Stylized-ImageNet e ImageNet juntos; la tercera, con ImageNet y entrenamiento adversario, que enseña a la red a pasar por alto las perturbaciones pequeñas<sup class="cite">[<a href="#ref-35" id="cite-38" data-ref="35" aria-label="Referencia 35: Salman, H., Ilyas, A., Engstrom, L., Kapoor, A., &amp; Madry, A. (2020). Do adversarially robust ImageNet models transfer better? Advances in Neural Information Processing Systems, 33, 3533–3545. Weights: madrylab/robust-imagenet-models, MIT.">35</a>]</sup>. La ResNet-50 sin entrenar completa el grupo.

```python
ZOO = [
    ("AlexNet", "alexnet", "IMAGENET1K_V1"),
    ("VGG-16", "vgg16", "IMAGENET1K_V1"),
    ("ResNet-18", "resnet18", "IMAGENET1K_V1"),
    ("ResNet-50", "resnet50", "IMAGENET1K_V1"),
    ("ResNet-50, new recipe", "resnet50", "IMAGENET1K_V2"),
    ("ResNet-152, new recipe", "resnet152", "IMAGENET1K_V2"),
    ("MobileNetV3-L", "mobilenet_v3_large", "IMAGENET1K_V2"),
    ("EfficientNet-B0", "efficientnet_b0", "IMAGENET1K_V1"),
    ("EfficientNet-B4", "efficientnet_b4", "IMAGENET1K_V1"),
    ("ConvNeXt-T", "convnext_tiny", "IMAGENET1K_V1"),
    ("ConvNeXt-L", "convnext_large", "IMAGENET1K_V1"),
    ("RegNetY-16GF, SWAG", "regnet_y_16gf", "IMAGENET1K_SWAG_LINEAR_V1"),
    ("ViT-B/32", "vit_b_32", "IMAGENET1K_V1"),
    ("ViT-B/16", "vit_b_16", "IMAGENET1K_V1"),
    ("ViT-L/16, SWAG", "vit_l_16", "IMAGENET1K_SWAG_LINEAR_V1"),
    ("ViT-H/14, SWAG", "vit_h_14", "IMAGENET1K_SWAG_LINEAR_V1"),
]
GEIRHOS = "https://bitbucket.org/robert_geirhos/texture-vs-shape-pretrained-models/raw/"
MADRY = "https://huggingface.co/madrylab/robust-imagenet-models/resolve/main/"
DIETS = [  # ResNet-50 on other diets, with the ImageNet accuracy their authors report
    (
        "ResNet-50, Stylized-ImageNet",
        GEIRHOS
        + "6f41d2e86fc60566f78de64ecff35cc61eb6436f/"
        + "resnet50_train_60_epochs-c8e5653e.pth.tar",
        60.18,
    ),
    (
        "ResNet-50, Stylized + ImageNet",
        GEIRHOS + "60b770e128fffcbd8562a3ab3546c1a735432d03/"
        "resnet50_train_45_epochs_combined_IN_SF-2a0d100e.pth.tar",
        74.59,
    ),
    ("ResNet-50, adversarial training", MADRY + "resnet50_l2_eps3.ckpt", 62.83),
]
BLOCK_TYPES = (
    resnet.BasicBlock,
    resnet.Bottleneck,
    vision_transformer.EncoderBlock,
    convnext.CNBlock,
    efficientnet.MBConv,
    efficientnet.FusedMBConv,
    regnet.ResBottleneckBlock,
    mobilenetv3.InvertedResidual,
)


def candidate_layers(model, most=10):
    names = [n for n, m in model.named_modules() if isinstance(m, BLOCK_TYPES)]
    if not names:  # AlexNet and VGG: the output of every convolution
        names = [
            f"features.{i}"
            for i, m in enumerate(model.features)
            if isinstance(m, nn.ReLU)
        ]
    spaced = np.linspace(0, len(names) - 1, min(most, len(names))).round().astype(int)
    return [names[i] for i in sorted(set(spaced))]


def load_torchvision(arch, weights):
    chosen = torchvision.models.get_model_weights(arch)[weights]
    model = torchvision.models.get_model(arch)
    model.load_state_dict(weights_of(chosen))
    (DATA / chosen.url.split("/")[-1]).unlink()  # a few of them weigh gigabytes
    return model.eval().to(device), chosen.meta["_metrics"]["ImageNet-1K"]["acc@1"]


def load_resnet50_checkpoint(url):
    path = fetch(url, url.split("/")[-1])
    checkpoint = torch.load(
        path, map_location="cpu", weights_only=False
    )  # the authors' files
    path.unlink()
    state = (
        checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint["model"]
    )
    clean = {}
    for key, value in state.items():
        key = key.removeprefix("module.")
        if key.startswith(
            ("attacker.", "normalizer.")
        ):  # the adversarial training machinery
            continue
        clean[key.removeprefix("model.")] = value
    model = torchvision.models.resnet50()
    model.load_state_dict(clean)
    return model.eval().to(device)


def evaluate(model):
    layers = candidate_layers(model)
    found, _ = features(model, hvm, layers)
    scores = {}
    for name in layers:
        scores[name], _ = brain_scores(gram(found[name], train))
    del found
    chosen = {}
    for area in ["V4", "IT"]:
        chosen[area] = layers[0]
        for name in layers:
            if scores[name][area + " error"] < scores[chosen[area]][area + " error"]:
                chosen[area] = name
    found, _ = features(model, pictures92, [chosen["IT"]])
    layer_rdm = rdm(found[chosen["IT"]])[pairs]
    _, logits = features(model, cue_pictures, [])
    return {
        "V4": scores[chosen["V4"]]["V4"],
        "IT": scores[chosen["IT"]]["IT"],
        "human IT, τA": tau_a(layer_rdm, human_it),
        "monkey IT, τA": tau_a(layer_rdm, monkey_it),
        "shape bias": shape_bias(cue_names, decide(logits)),
        "IT layer": f"{layers.index(chosen['IT']) + 1} of {len(layers)}",
    }
```

En una T4 cada red tarda entre unos diez segundos y unos minutos, y casi todo ese tiempo se va en pasarle las 3200 imágenes.

```python
if SMOKE:
    ZOO, DIETS = ZOO[2:3], DIETS[:1]
results = []
for label, arch, weights in ZOO:
    start = time.time()
    model, top1 = load_torchvision(arch, weights)
    family = "transformer" if arch.startswith("vit") else "CNN"
    scores = evaluate(model)
    results.append({"network": label, "kind": family, "ImageNet top-1": top1, **scores})
    del model
    torch.cuda.empty_cache()
    seconds = time.time() - start
    print(
        f"{label}: IT {scores['IT']:.3f}, "
        f"shape bias {scores['shape bias']:.2f}, {seconds:.0f} s"
    )
for label, url, top1 in DIETS:
    scores = evaluate(load_resnet50_checkpoint(url))
    results.append(
        {"network": label, "kind": "other diet", "ImageNet top-1": top1, **scores}
    )
    torch.cuda.empty_cache()
    print(f"{label}: IT {scores['IT']:.3f}, shape bias {scores['shape bias']:.2f}")
results.append(
    {
        "network": "ResNet-50, untrained",
        "kind": "untrained",
        "ImageNet top-1": 0.1,
        **evaluate(blank),
    }
)
results = pd.DataFrame(results)
shown_results = results.sort_values("ImageNet top-1").round(3)
table(shown_results.rename(columns={"ImageNet top-1": "ImageNet top-1, %"}))
```

<pre class="tfs-printed" markdown="0"><code>AlexNet: IT 0.535, shape bias 0.24, 8 s
VGG-16: IT 0.561, shape bias 0.08, 29 s
ResNet-18: IT 0.569, shape bias 0.21, 10 s
ResNet-50: IT 0.575, shape bias 0.21, 20 s
ResNet-50, new recipe: IT 0.567, shape bias 0.17, 20 s
ResNet-152, new recipe: IT 0.571, shape bias 0.24, 29 s
MobileNetV3-L: IT 0.574, shape bias 0.20, 14 s
EfficientNet-B0: IT 0.570, shape bias 0.24, 13 s
EfficientNet-B4: IT 0.572, shape bias 0.38, 20 s
ConvNeXt-T: IT 0.578, shape bias 0.22, 20 s
ConvNeXt-L: IT 0.579, shape bias 0.28, 51 s
RegNetY-16GF, SWAG: IT 0.585, shape bias 0.32, 47 s
ViT-B/32: IT 0.527, shape bias 0.61, 19 s
ViT-B/16: IT 0.564, shape bias 0.38, 29 s
ViT-L/16, SWAG: IT 0.549, shape bias 0.50, 94 s
ViT-H/14, SWAG: IT 0.542, shape bias 0.50, 200 s
ResNet-50, Stylized-ImageNet: IT 0.570, shape bias 0.81
ResNet-50, Stylized + ImageNet: IT 0.583, shape bias 0.35
ResNet-50, adversarial training: IT 0.574, shape bias 0.65</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">network</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">kind</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ImageNet top-1, %</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">V4</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">IT</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">human IT, τA</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">monkey IT, τA</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">shape bias</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">IT layer</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-50, untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.33</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.07</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">AlexNet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56.52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3 of 5</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-50, Stylized-ImageNet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">other diet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.22</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.81</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">9 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-50, adversarial training</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">other diet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">62.83</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.22</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.65</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">9 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">69.76</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.21</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">6 of 8</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">VGG-16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">71.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.08</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-50, Stylized + ImageNet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">other diet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">74.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.35</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">9 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MobileNetV3-L</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">75.27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">9 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ViT-B/32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">transformer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">75.91</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">7 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">76.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.21</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">EfficientNet-B0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">77.69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-50, new recipe</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">80.86</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ViT-B/16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">transformer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">81.07</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">6 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-152, new recipe</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">82.28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">9 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ConvNeXt-T</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">82.52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.22</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">9 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">EfficientNet-B4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">83.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">RegNetY-16GF, SWAG</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">83.98</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">7 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ConvNeXt-L</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">84.41</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">4 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ViT-L/16, SWAG</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">transformer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">85.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">4 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ViT-H/14, SWAG</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">transformer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">85.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.21</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5 of 10</td></tr></tbody></table></div>

```python
imagenet = results[results["kind"].isin(["CNN", "transformer"])]
marks = {
    "CNN": dict(marker="o", color=COLORS["enc"]),
    "transformer": dict(marker="s", color=COLORS["att"]),
    "other diet": dict(marker="D", color=COLORS["data"]),
}
untrained = results[results["kind"] == "untrained"].iloc[0]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, column in zip(axes, ["IT", "V4", "human IT, τA"]):
    for kind, mark in marks.items():
        rows = results[results["kind"] == kind]
        ax.scatter(rows["ImageNet top-1"], rows[column], s=26, label=kind, **mark)
    ax.axhline(untrained[column], color=COLORS["muted"], ls="--", lw=1, label="untrained")
    rho = spearmanr(imagenet["ImageNet top-1"], imagenet[column])[0]
    ax.set_title(f"{column}, Spearman ρ = {rho:+.2f}", fontsize=10)
    ax.set_xlabel("ImageNet top-1 accuracy, %")
    for name in ["AlexNet", "ViT-H/14, SWAG"]:
        row = results[results["network"] == name]
        if len(row):
            x, y = row["ImageNet top-1"].iloc[0], row[column].iloc[0]
            ax.annotate(
                name, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7
            )
axes[0].set_ylabel("explainable variance predicted")
axes[2].set_ylabel("τA")
axes[0].legend(fontsize=7, loc="lower right")
plt.tight_layout()
plt.show()

for column in ["IT", "V4", "human IT, τA", "monkey IT, τA", "shape bias"]:
    rho, p = spearmanr(imagenet["ImageNet top-1"], imagenet[column])
    print(
        f"accuracy against {column}: ρ = {rho:+.2f}, p = {p:.3f}, {len(imagenet)} networks"
    )
```

<img class="tfs-output" src="/assets/posts/cog/04/es/output-15.png" alt="Más exactitud en ImageNet no trae más parecido con el cerebro. Tres gráficos con la exactitud top-1 en horizontal y, en vertical, la varianza explicable predicha en IT, la predicha en V4 y la τA con la IT humana. Las correlaciones de Spearman son +0,27, −0,29 y −0,16. Los círculos verdes son redes convolucionales; los cuadrados violeta, Transformers; los rombos, ResNet-50 con otra dieta; la línea discontinua, la red sin entrenar" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>accuracy against IT: ρ = +0.27, p = 0.305, 16 networks
accuracy against V4: ρ = -0.29, p = 0.284, 16 networks
accuracy against human IT, τA: ρ = -0.16, p = 0.542, 16 networks
accuracy against monkey IT, τA: ρ = -0.33, p = 0.208, 16 networks
accuracy against shape bias: ρ = +0.58, p = 0.019, 16 networks</code></pre>

Este es el resultado principal de la lección. Desde AlexNet, con un 56,5% top-1, hasta ViT-H/14, con un 85,7%, la parte de la varianza explicable de IT que predicen las redes se queda siempre entre 0,53 y 0,59. En las dieciséis redes de ImageNet, la correlación de rangos entre esa parte y la exactitud es de +0,27, y con solo dieciséis redes eso no indica relación alguna (p = 0,31). Linsley y sus colegas vieron que sus 135 redes empeoraban como modelos de IT a medida que ganaban exactitud. En las nuestras no hay tal caída, la línea se queda plana.

En V4 la relación va ligeramente en sentido contrario (ρ = −0,29), y lo mismo ocurre cuando comparamos la organización de los objetos con la de la IT de las personas y la de los monos (ρ = −0,16 y −0,33).

Ninguna red llega a la cota inferior del techo de ruido humano, 0,258; las mejores se quedan en 0,24. Nuestra muestra empieza más o menos donde terminaba la correlación de Brain-Score, porque de las dieciséis solo AlexNet está muy por debajo del 70%.

Las comparaciones entre pares de redes dicen lo mismo con más detalle. La receta de entrenamiento más nueva le suma a ResNet-50 4,7 puntos de exactitud y le baja la puntuación en IT de 0,575 a 0,567.

Preentrenar un Transformer de visión con 3600 millones de imágenes de Instagram lo convierte en la red más exacta de todas y lo deja entre los modelos más flojos de IT, con 0,542 el ViT-H/14 y 0,549 el ViT-L/16, por debajo de todas las redes convolucionales salvo AlexNet.

Las tres dietas que cambian lo que ve ResNet-50 mueven su puntuación en IT menos de un punto. Que la red esté entrenada importa muchísimo, porque sin entrenar obtiene 0,33 y las entrenadas, entre 0,53 y 0,59. Qué entrenamiento sea, cuánto dure y con qué exactitud termine no importa casi nada.

La última prueba es la conducta. Si una red más exacta no se parece más al cerebro, ¿se parecerá más una red con un sesgo de forma como el humano?

```python
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
for kind, mark in marks.items():
    rows = results[results["kind"] == kind]
    axes[0].scatter(rows["ImageNet top-1"], rows["shape bias"], s=26, label=kind, **mark)
    axes[1].scatter(rows["shape bias"], rows["IT"], s=26, label=kind, **mark)
DIET_LABELS = {
    "ResNet-50, Stylized-ImageNet": "Stylized-ImageNet",
    "ResNet-50, Stylized + ImageNet": "Stylized + ImageNet",
    "ResNet-50, adversarial training": "adversarial",
}
for name, short in DIET_LABELS.items():
    row = results[results["network"] == name].iloc[0]
    for ax, (x, y) in zip(
        axes, [(row["ImageNet top-1"], row["shape bias"]), (row["shape bias"], row["IT"])]
    ):
        ax.annotate(short, (x, y), xytext=(5, -3), textcoords="offset points", fontsize=7)
axes[0].axhline(per_person.mean(), color=COLORS["dec"], lw=1.4, label="people")
axes[0].set_ylim(0, 1)
axes[0].set_xlabel("ImageNet top-1 accuracy, %")
axes[0].set_ylabel("shape bias")
axes[0].legend(fontsize=7, loc="center left")
axes[1].set_xlabel("shape bias")
axes[1].set_ylabel("IT, explainable variance predicted")
trained_only = results[results["kind"] != "untrained"]
rho = spearmanr(trained_only["shape bias"], trained_only["IT"])[0]
axes[1].set_title(f"Shape bias against IT, ρ = {rho:+.2f}", fontsize=10)
axes[0].set_title("Shape bias of networks and people", fontsize=10)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/es/output-16.png" alt="Sesgo de forma de las redes y de la gente. A la izquierda, según la exactitud top-1 en ImageNet. La línea de la gente está casi arriba del todo; las redes convolucionales se quedan por debajo de 0,4, los Transformers llegan a 0,6 y la ResNet-50 entrenada con Stylized-ImageNet, a 0,8. A la derecha, la varianza explicable predicha en IT según el sesgo de forma, con ρ = −0,14 y sin una tendencia clara" loading="lazy">

Con la exactitud sí crece el sesgo de forma, con ρ = +0,58 (p = 0,019), sobre todo gracias a los Transformers, que están entre 0,38 y 0,61, mientras que las redes convolucionales se quedan entre 0,08 y 0,39.

Las dietas influyen todavía más. Stylized-ImageNet sube el sesgo de ResNet-50 hasta 0,81, el mismo número que dio Geirhos, y el entrenamiento adversario, hasta 0,65. Ninguna red se acerca al 0,96 de la gente. Y un mayor sesgo de forma no convierte a una red en mejor modelo de IT.

En las redes entrenadas, la correlación entre el sesgo de forma y la puntuación en IT es de −0,14, y la ResNet-50 que aprendió a ver la forma predice IT tan bien como la que se guía por la textura, 0,570 frente a 0,575. La conducta y las neuronas son pruebas distintas, y una red puede cambiar en una sin cambiar en la otra.

Linsley y sus colegas encontraron la manera de mejorar en las dos. Entrenaron las redes para que se fijaran en las partes de la imagen en que se fija la gente, y salieron mejores modelos de IT, aunque ni así explicaban más que *«el 50-60% de la varianza de la actividad neuronal»*<sup class="cite">[<a href="#ref-5" id="cite-39" data-ref="5" aria-label="Referencia 5: Linsley, D., Rodriguez Rodriguez, I. F., Fel, T., Arcaro, M., Sharma, S., Livingstone, M., &amp; Serre, T. (2023). Performance-optimized deep neural networks are evolving into worse models of inferotemporal visual cortex. Advances in Neural Information Processing Systems, 36, 28873–28891.">5</a>]</sup>.

## Lo que esta lección añade al mapa de la mente
{: id="what-this-lesson-adds-to-the-map-of-the-mind"}

La tesis que poníamos a prueba dice que la vía ventral es una red profunda entrenada para reconocer objetos, y que una red entrenada para ese mismo trabajo se convierte en un modelo de ella<sup class="cite">[<a href="#ref-36" id="cite-40" data-ref="36" aria-label="Referencia 36: Yamins, D. L. K., &amp; DiCarlo, J. J. (2016). Using goal-driven deep learning models to understand sensory cortex. Nature Neuroscience, 19(3), 356–365.">36</a>]</sup>.

A favor hay mucho. Una red entrenada solo para ponerles nombre a las fotografías desarrolla por su cuenta las piezas de la vía ventral. Tiene unidades sintonizadas con la orientación, con una preferencia aprendida por la horizontal y la vertical. Tiene una jerarquía en la que una etapa intermedia predice V4 y otra posterior, IT, hasta el 57,5% de su varianza explicable. Y tiene unidades selectivas a una categoría, cuya lesión daña esa categoría y respeta las demás.

El entrenamiento sube la puntuación en IT de 0,33 a 0,57, y los modelos como estos son lo bastante buenos para controlar neuronas reales. Con uno de ellos, Pouya Bashivan, Kohitij Kar y DiCarlo sintetizaron imágenes que llevaron al 68% de los sitios de V4 que probaron más allá de su máximo natural<sup class="cite">[<a href="#ref-37" id="cite-41" data-ref="37" aria-label="Referencia 37: Bashivan, P., Kar, K., &amp; DiCarlo, J. J. (2019). Neural population control via deep image synthesis. Science, 364(6439), eaav9436.">37</a>]</sup>.

Lo que hay en contra es igual de claro. Después de AlexNet, reconocer mejor los objetos dejó de traducirse en un modelo mejor. Diecinueve redes entrenadas, con 29 puntos de exactitud en ImageNet entre la peor y la mejor, dos arquitecturas, un preentrenamiento a escala de Instagram y tres dietas, se reparten en IT dentro de un margen de seis puntos. Y ninguna se acerca tanto a la organización de los objetos en la IT humana como un modelo que solo sabe qué está vivo.

La red ve las caras y apenas distingue una de otra. La gente decide por la forma y las redes, por la textura, y corregir esa conducta de las redes no mejora su ajuste a las neuronas.

Todas las redes de esta lección dejan sin explicar unas cuatro décimas partes de la varianza explicable de IT, y puede que para una parte de ellas haga falta algo que no tienen las redes feed-forward, en las que la señal solo va hacia adelante. Ante las imágenes que a las redes les resultan difíciles, la respuesta de IT llega unos 30 ms más tarde, que es la huella del procesamiento recurrente<sup class="cite">[<a href="#ref-38" id="cite-42" data-ref="38" aria-label="Referencia 38: Kar, K., Kubilius, J., Schmidt, K., Issa, E. B., &amp; DiCarlo, J. J. (2019). Evidence that recurrent circuits are critical to the ventral stream&#x27;s execution of core object recognition behavior. Nature Neuroscience, 22(6), 974–983.">38</a>]</sup>.

La IA de hoy tiene esta capacidad *en parte*. Los modelos de visión son los mejores modelos de la vía ventral que existen, y el progreso que los hizo mejores en ImageNet dejó de hacerlos mejores modelos de ella.

Lo que cierre la brecha que queda habrá que buscarlo fuera de la exactitud, en otros datos, en otros objetivos, en la recurrencia o en restricciones tomadas del propio cerebro.

El grupo de Jean-Rémi King comparó los modelos DINOv3, que aprenden de imágenes sin etiquetas, con registros de fMRI y MEG de personas. Encontró que importan el tamaño, la cantidad de entrenamiento y el tipo de imágenes, y que los más cercanos al cerebro eran los modelos más grandes entrenados con las imágenes más *«centradas en lo humano»*<sup class="cite">[<a href="#ref-39" id="cite-43" data-ref="39" aria-label="Referencia 39: Raugel, J., Szafraniec, M., Vo, H. V., Couprie, C., Labatut, P., Bojanowski, P., Wyart, V., &amp; King, J.-R. (2025). Disentangling the factors of convergence between brains and computer vision models. arXiv.">39</a>]</sup>.

<div class="callout" markdown="1">
<p class="callout-label">Para filósofos</p>

Una red cuyos rasgos no diseñó nadie predice IT mejor que cualquier modelo hecho a mano, y nadie sabe decir con palabras qué representan los 2048 rasgos de su última etapa. Si un modelo predice las neuronas y es tan opaco como ellas, ¿qué ha explicado? Yamins y DiCarlo llevan la explicación a un nivel superior, el de la meta, la arquitectura y la regla de aprendizaje que produjeron esos rasgos<sup class="cite">[<a href="#ref-36" id="cite-44" data-ref="36" aria-label="Referencia 36: Yamins, D. L. K., &amp; DiCarlo, J. J. (2016). Using goal-driven deep learning models to understand sensory cortex. Nature Neuroscience, 19(3), 356–365.">36</a>]</sup>. Esta lección pone en duda esa respuesta. Diecinueve redes con metas, arquitecturas y dietas distintas dieron casi el mismo ajuste, de modo que el ajuste por sí solo no puede decirnos cuáles de ellas usa el cerebro.
</div>

La próxima lección pasa de reconocer un objeto a mirar muchos, y trata de la atención, la memoria de trabajo y el problema de la integración en las personas y en los modelos de visión y lenguaje.

## Fuentes
{: id="references"}

1. {:#ref-1} Hubel, D. H. (1981). [Evolution of ideas on the primary visual cortex, 1955–1978: a biased historical account](https://www.nobelprize.org/uploads/2018/06/hubel-lecture.pdf). Conferencia Nobel, 8 de diciembre de 1981. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Fukushima, K. (1980). [Neocognitron: a self-organizing neural network model for a mechanism of pattern recognition unaffected by shift in position](https://doi.org/10.1007/BF00344251). *Biological Cybernetics*, 36(4), 193–202. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Yamins, D. L. K., Hong, H., Cadieu, C. F., Solomon, E. A., Seibert, D., & DiCarlo, J. J. (2014). [Performance-optimized hierarchical models predict neural responses in higher visual cortex](https://doi.org/10.1073/pnas.1403112111). *PNAS*, 111(23), 8619–8624. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Schrimpf, M., Kubilius, J., Hong, H., et al. (2018). [Brain-Score: which artificial neural network for object recognition is most brain-like?](https://doi.org/10.1101/407007) *bioRxiv*, 407007. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Linsley, D., Rodriguez Rodriguez, I. F., Fel, T., Arcaro, M., Sharma, S., Livingstone, M., & Serre, T. (2023). [Performance-optimized deep neural networks are evolving into worse models of inferotemporal visual cortex](https://arxiv.org/abs/2306.03779). *Advances in Neural Information Processing Systems*, 36, 28873–28891. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Geirhos, R., Rubisch, P., Michaelis, C., Bethge, M., Wichmann, F. A., & Brendel, W. (2019). [ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness](https://arxiv.org/abs/1811.12231). *ICLR 2019*. Datos: [rgeirhos/texture-vs-shape](https://github.com/rgeirhos/texture-vs-shape), CC BY 4.0; [bethgelab/model-vs-human](https://github.com/bethgelab/model-vs-human). <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Ungerleider, L. G., & Mishkin, M. (1982). Two cortical visual systems. In D. J. Ingle, M. A. Goodale, & R. J. W. Mansfield (Eds.), *Analysis of Visual Behavior* (pp. 549–586). MIT Press. Resumen: [NIH Intramural Research Program](https://irp.nih.gov/accomplishments/anatomy-of-perception-identifying-two-visual-streams-in-the-brain). <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Freeman, J., Ziemba, C. M., Heeger, D. J., Simoncelli, E. P., & Movshon, J. A. (2013). [A functional and perceptual signature of the second visual area in primates](https://doi.org/10.1038/nn.3402). *Nature Neuroscience*, 16(7), 974–981. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Pasupathy, A., & Connor, C. E. (2001). [Shape representation in area V4: position-specific tuning for boundary conformation](https://doi.org/10.1152/jn.2001.86.5.2505). *Journal of Neurophysiology*, 86(5), 2505–2519. <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Gross, C. G., Rocha-Miranda, C. E., & Bender, D. B. (1972). [Visual properties of neurons in inferotemporal cortex of the Macaque](https://doi.org/10.1152/jn.1972.35.1.96). *Journal of Neurophysiology*, 35(1), 96–111. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Desimone, R., Albright, T. D., Gross, C. G., & Bruce, C. (1984). [Stimulus-selective properties of inferior temporal neurons in the macaque](https://doi.org/10.1523/JNEUROSCI.04-08-02051.1984). *Journal of Neuroscience*, 4(8), 2051–2062. <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Tsao, D. Y., Freiwald, W. A., Tootell, R. B. H., & Livingstone, M. S. (2006). [A cortical region consisting entirely of face-selective cells](https://doi.org/10.1126/science.1119983). *Science*, 311(5761), 670–674. <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Kanwisher, N., McDermott, J., & Chun, M. M. (1997). [The fusiform face area: a module in human extrastriate cortex specialized for face perception](https://doi.org/10.1523/JNEUROSCI.17-11-04302.1997). *Journal of Neuroscience*, 17(11), 4302–4311. <a class="ref-back" href="#cite-13" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Thorpe, S., Fize, D., & Marlot, C. (1996). [Speed of processing in the human visual system](https://doi.org/10.1038/381520a0). *Nature*, 381, 520–522. <a class="ref-back" href="#cite-14" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} DiCarlo, J. J., Zoccolan, D., & Rust, N. C. (2012). [How does the brain solve visual object recognition?](https://doi.org/10.1016/j.neuron.2012.01.010) *Neuron*, 73(3), 415–434. <a class="ref-back" href="#cite-15" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). [ImageNet classification with deep convolutional neural networks](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html). *Advances in Neural Information Processing Systems*, 25. <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Ringach, D. L., Shapley, R. M., & Hawken, M. J. (2002). [Orientation selectivity in macaque V1: diversity and laminar dependence](https://doi.org/10.1523/JNEUROSCI.22-13-05639.2002). *Journal of Neuroscience*, 22(13), 5639–5651. <a class="ref-back" href="#cite-17" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Appelle, S. (1972). [Perception and discrimination as a function of stimulus orientation: the "oblique effect" in man and animals](https://doi.org/10.1037/h0033117). *Psychological Bulletin*, 78(4), 266–278. <a class="ref-back" href="#cite-19" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} Henderson, M., & Serences, J. T. (2021). [Biased orientation representations can be explained by experience with nonuniform training set statistics](https://doi.org/10.1167/jov.21.8.10). *Journal of Vision*, 21(8), 10. <a class="ref-back" href="#cite-20" aria-label="Volver al texto">&#8617;</a>
20. {:#ref-20} Majaj, N. J., Hong, H., Solomon, E. A., & DiCarlo, J. J. (2015). [Simple learned weighted sums of inferior temporal neuronal firing rates accurately predict human core object recognition performance](https://doi.org/10.1523/JNEUROSCI.5181-14.2015). *Journal of Neuroscience*, 35(39), 13402–13418. Datos: la mitad pública, a través de [Brain-Score](https://github.com/brain-score/vision). <a class="ref-back" href="#cite-21" aria-label="Volver al texto">&#8617;</a>
21. {:#ref-21} Hong, H., Yamins, D. L. K., Majaj, N. J., & DiCarlo, J. J. (2016). [Explicit information for category-orthogonal object properties increases along the ventral stream](https://doi.org/10.1038/nn.4247). *Nature Neuroscience*, 19(4), 613–622. <a class="ref-back" href="#cite-22" aria-label="Volver al texto">&#8617;</a>
22. {:#ref-22} Conwell, C., Prince, J. S., Kay, K. N., Alvarez, G. A., & Konkle, T. (2024). [A large-scale examination of inductive biases shaping high-level visual representation in brains and machines](https://doi.org/10.1038/s41467-024-53147-y). *Nature Communications*, 15, 9383. <a class="ref-back" href="#cite-23" aria-label="Volver al texto">&#8617;</a>
23. {:#ref-23} Moscovitch, M., Winocur, G., & Behrmann, M. (1997). [What is special about face recognition? Nineteen experiments on a person with visual object agnosia and dyslexia but normal face recognition](https://doi.org/10.1162/jocn.1997.9.5.555). *Journal of Cognitive Neuroscience*, 9(5), 555–604. <a class="ref-back" href="#cite-24" aria-label="Volver al texto">&#8617;</a>
24. {:#ref-24} Dobs, K., Martinez, J., Kell, A. J. E., & Kanwisher, N. (2022). [Brain-like functional specialization emerges spontaneously in deep neural networks](https://doi.org/10.1126/sciadv.abl8913). *Science Advances*, 8(11), eabl8913. <a class="ref-back" href="#cite-25" aria-label="Volver al texto">&#8617;</a>
25. {:#ref-25} Baek, S., Song, M., Jang, J., Kim, G., & Paik, S.-B. (2021). [Face detection in untrained deep neural networks](https://doi.org/10.1038/s41467-021-27606-9). *Nature Communications*, 12, 7328. <a class="ref-back" href="#cite-26" aria-label="Volver al texto">&#8617;</a>
26. {:#ref-26} Vinken, K., Prince, J. S., Konkle, T., & Livingstone, M. S. (2023). [The neural code for "face cells" is not face-specific](https://doi.org/10.1126/sciadv.adg1736). *Science Advances*, 9(35), eadg1736. <a class="ref-back" href="#cite-27" aria-label="Volver al texto">&#8617;</a>
27. {:#ref-27} Kriegeskorte, N., Mur, M., Ruff, D. A., Kiani, R., Bodurka, J., Esteky, H., Tanaka, K., & Bandettini, P. A. (2008). [Matching categorical object representations in inferior temporal cortex of man and monkey](https://doi.org/10.1016/j.neuron.2008.10.043). *Neuron*, 60(6), 1126–1141. Datos: [rsagroup/rsatoolbox](https://github.com/rsagroup/rsatoolbox), MIT. <a class="ref-back" href="#cite-28" aria-label="Volver al texto">&#8617;</a>
28. {:#ref-28} Kiani, R., Esteky, H., Mirpour, K., & Tanaka, K. (2007). [Object category structure in response patterns of neuronal population in monkey inferior temporal cortex](https://doi.org/10.1152/jn.00024.2007). *Journal of Neurophysiology*, 97(6), 4296–4309. <a class="ref-back" href="#cite-29" aria-label="Volver al texto">&#8617;</a>
29. {:#ref-29} Nili, H., Wingfield, C., Walther, A., Su, L., Marslen-Wilson, W., & Kriegeskorte, N. (2014). [A toolbox for representational similarity analysis](https://doi.org/10.1371/journal.pcbi.1003553). *PLoS Computational Biology*, 10(4), e1003553. <a class="ref-back" href="#cite-30" aria-label="Volver al texto">&#8617;</a>
30. {:#ref-30} Riesenhuber, M., & Poggio, T. (1999). [Hierarchical models of object recognition in cortex](https://doi.org/10.1038/14819). *Nature Neuroscience*, 2(11), 1019–1025. <a class="ref-back" href="#cite-31" aria-label="Volver al texto">&#8617;</a>
31. {:#ref-31} Khaligh-Razavi, S.-M., & Kriegeskorte, N. (2014). [Deep supervised, but not unsupervised, models may explain IT cortical representation](https://doi.org/10.1371/journal.pcbi.1003915). *PLoS Computational Biology*, 10(11), e1003915. <a class="ref-back" href="#cite-32" aria-label="Volver al texto">&#8617;</a>
32. {:#ref-32} Dehghani, M., Djolonga, J., Mustafa, B., et al. (2023). [Scaling vision transformers to 22 billion parameters](https://proceedings.mlr.press/v202/dehghani23a.html). *Proceedings of the 40th International Conference on Machine Learning*, PMLR 202, 7480–7512. <a class="ref-back" href="#cite-34" aria-label="Volver al texto">&#8617;</a>
33. {:#ref-33} Geirhos, R., Narayanappa, K., Mitzkus, B., Thieringer, T., Bethge, M., Wichmann, F. A., & Brendel, W. (2021). [Partial success in closing the gap between human and machine vision](https://arxiv.org/abs/2106.07411). *Advances in Neural Information Processing Systems*, 34, 23885–23899. <a class="ref-back" href="#cite-35" aria-label="Volver al texto">&#8617;</a>
34. {:#ref-34} Singh, M., Gustafson, L., Adcock, A., et al. (2022). [Revisiting weakly supervised pre-training of visual perception models](https://arxiv.org/abs/2201.08371). *CVPR 2022*. (Los pesos SWAG.) <a class="ref-back" href="#cite-36" aria-label="Volver al texto">&#8617;</a>
35. {:#ref-35} Salman, H., Ilyas, A., Engstrom, L., Kapoor, A., & Madry, A. (2020). [Do adversarially robust ImageNet models transfer better?](https://arxiv.org/abs/2007.08489) *Advances in Neural Information Processing Systems*, 33, 3533–3545. Pesos: [madrylab/robust-imagenet-models](https://huggingface.co/madrylab/robust-imagenet-models), MIT. <a class="ref-back" href="#cite-38" aria-label="Volver al texto">&#8617;</a>
36. {:#ref-36} Yamins, D. L. K., & DiCarlo, J. J. (2016). [Using goal-driven deep learning models to understand sensory cortex](https://doi.org/10.1038/nn.4244). *Nature Neuroscience*, 19(3), 356–365. <a class="ref-back" href="#cite-40" aria-label="Volver al texto">&#8617;</a>
37. {:#ref-37} Bashivan, P., Kar, K., & DiCarlo, J. J. (2019). [Neural population control via deep image synthesis](https://doi.org/10.1126/science.aav9436). *Science*, 364(6439), eaav9436. <a class="ref-back" href="#cite-41" aria-label="Volver al texto">&#8617;</a>
38. {:#ref-38} Kar, K., Kubilius, J., Schmidt, K., Issa, E. B., & DiCarlo, J. J. (2019). [Evidence that recurrent circuits are critical to the ventral stream's execution of core object recognition behavior](https://doi.org/10.1038/s41593-019-0392-5). *Nature Neuroscience*, 22(6), 974–983. <a class="ref-back" href="#cite-42" aria-label="Volver al texto">&#8617;</a>
39. {:#ref-39} Raugel, J., Szafraniec, M., Vo, H. V., Couprie, C., Labatut, P., Bojanowski, P., Wyart, V., & King, J.-R. (2025). [Disentangling the factors of convergence between brains and computer vision models](https://arxiv.org/abs/2508.18226). *arXiv*. <a class="ref-back" href="#cite-43" aria-label="Volver al texto">&#8617;</a>
40. {:#ref-40} Hubel, D. H., & Wiesel, T. N. (1959). [Receptive fields of single neurones in the cat's striate cortex](https://doi.org/10.1113/jphysiol.1959.sp006308). *Journal of Physiology*, 148(3), 574–591.
41. {:#ref-41} Hubel, D. H., & Wiesel, T. N. (1962). [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex](https://doi.org/10.1113/jphysiol.1962.sp006837). *Journal of Physiology*, 160(1), 106–154.
42. {:#ref-42} Goodale, M. A., & Milner, A. D. (1992). [Separate visual pathways for perception and action](https://doi.org/10.1016/0166-2236(92)90344-8). *Trends in Neurosciences*, 15(1), 20–25.
43. {:#ref-43} Landau, B., Smith, L. B., & Jones, S. S. (1988). [The importance of shape in early lexical learning](https://doi.org/10.1016/0885-2014(88)90014-7). *Cognitive Development*, 3(3), 299–321.
44. {:#ref-44} De Valois, R. L., Yund, E. W., & Hepler, N. (1982). [The orientation and direction selectivity of cells in macaque visual cortex](https://doi.org/10.1016/0042-6989(82)90112-2). *Vision Research*, 22(5), 531–544.
{: .tfs-refs}

{% endraw %}
