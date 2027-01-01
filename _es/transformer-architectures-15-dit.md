---
layout: post
lang: es
permalink: /es/blog/2027/transformer-architectures-15-dit/
title: "Transformers de difusión, de DiT a Stable Diffusion 3"
date: 2027-01-01 09:15:00
description: "Un Transformer de difusión escrito desde cero, con flow matching y adaLN-Zero, aprende a dibujar mariposas. Después comprobamos si las copia."
tags: [transformer-architectures, diffusion-transformer, dit, stable-diffusion-3, flow-matching, mmdit, image-generation, flux]
categories: machine-learning
thumbnail: /assets/posts/arch/15/es/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/15/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Arquitecturas Transformer, de BERT a la difusión</strong> · lección 15 de 15 · <a href="/teaching/transformer-architectures/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-15-dit-and-sd3">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a15_dit.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">código en GitHub</a></p>

El Smithsonian ha fotografiado sus mariposas y ha regalado las fotos. Tomamos mil, con las alas abiertas, vistas desde arriba y sin fondo. En media hora, un Transformer pequeño aprenderá a dibujar la número mil uno.

Y entonces habrá que hacerle una pregunta incómoda. ¿Esa mariposa la dibujó o la recordó?

Mil imágenes son muy pocas para una red de 32 millones de parámetros. Puede aprendérselas de memoria, y sus dibujos serán preciosos hasta que alguien encuentre el original. Por eso al final buscaremos los originales.

Hasta ahora, los Transformers de este curso leían algo o escribían algo, token a token. Este no hace ninguna de las dos cosas. Recibe una imagen cubierta de ruido y dice qué parte de ella es ruido.

En eso consiste todo su trabajo. Se le pregunta cincuenta veces, cada vez se quita un poco de ruido, y al final queda una mariposa.

Hasta 2022 de esto se ocupaba la U-Net, una red convolucional que primero comprime la imagen y luego la vuelve a ampliar. Entonces William Peebles y Saining Xie tomaron un Vision Transformer, el de la [lección 11](https://modelsofmind.com/blog/2026/transformer-architectures-11-vit/), encontraron la manera de decirle qué dibujar y superaron en ImageNet a todos los modelos de difusión que existían<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Peebles, W., &amp; Xie, S. (2022). Scalable diffusion models with Transformers. ICCV 2023. Code: facebookresearch/DiT; weights: facebook/DiT-XL-2-256, CC BY-NC 4.0.">1</a>]</sup>.

Lo llamaron DiT. De él vienen Stable Diffusion 3, FLUX, Qwen-Image y los modelos de video.

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

Un Transformer de difusión corta en parches una imagen comprimida y ruidosa, los lee como tokens y predice el ruido, o bien la velocidad, es decir, en qué dirección y cuánto hay que moverse para ir de la imagen al ruido.

Qué dibujar y cuánto ruido hay le llega a través de las normalizaciones de capa, con una técnica llamada adaLN-Zero. Stable Diffusion 3 tiene un juego de pesos para las palabras y otro para los parches, y reúne a unas y otros en una sola atención.

<div class="stats">
<div class="stat"><span class="stat-value">256</span><span class="stat-label">tokens le bastan a DiT para dibujar una imagen de 256×256</span></div>
<div class="stat"><span class="stat-value">⅓</span><span class="stat-label">de los pesos de DiT nunca ve la imagen, solo calcula escalas y desplazamientos</span></div>
<div class="stat"><span class="stat-value">1000</span><span class="stat-label">mariposas, tan pocas que el modelo puede aprendérselas de memoria</span></div>
</div>
</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/es/hero-light.png" width="760" alt="Un Transformer de difusión en una sola imagen. Un latente ruidoso de 32 por 32 se corta en 256 parches, que pasan por 28 bloques de Transformer. El tiempo y la clase entran en cada bloque desde arriba, a través de las normalizaciones de capa. Sale el ruido que la red ve en el latente, se quita una pequeña parte, y el latente, ya un poco más limpio, vuelve a entrar. Esto se repite cincuenta veces. Al final un decodificador convierte el latente limpio en una imagen" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/es/hero-dark.png" width="760" alt="Un Transformer de difusión en una sola imagen. Un latente ruidoso de 32 por 32 se corta en 256 parches, que pasan por 28 bloques de Transformer. El tiempo y la clase entran en cada bloque desde arriba, a través de las normalizaciones de capa. Sale el ruido que la red ve en el latente, se quita una pequeña parte, y el latente, ya un poco más limpio, vuelve a entrar. Esto se repite cincuenta veces. Al final un decodificador convierte el latente limpio en una imagen" loading="lazy">

**Qué vamos a hacer**

1. Comprimir una foto con el autocodificador de Stable Diffusion hasta dejarla 48 veces más pequeña y ver qué se pierde.
2. Convertir una nube de puntos aleatorios en una mariposa de dos dimensiones, con flow matching escrito desde cero.
3. Calcular qué dibujaría un modelo *perfecto* y llevarnos una decepción.
4. Escribir DiT con su bloque adaLN-Zero, cargar en él los pesos de DiT-XL/2 de Meta y pedirle una mariposa monarca.
5. Cambiar de idea a mitad de un dibujo y averiguar cuándo decide el modelo lo que está dibujando.
6. Entrenar un DiT propio con las mil mariposas y pedirle mariposas por color.
7. Buscar los originales y ver si ha copiado alguno.
8. Escribir el bloque de dos flujos de Stable Diffusion 3 y ejecutar FLUX.2 klein, un descendiente suyo con pesos abiertos, para ver qué parche atiende a qué palabra.

**Qué hace falta**: una GPU. En Kaggle, *Settings → Accelerator → GPU T4 x2*; en Colab, *Runtime → Change runtime type → T4 GPU*. El notebook tarda alrededor de una hora y descarga unos 20 GB, la mayor parte de FLUX.2 klein, que aparece en la sección 10.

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
import copy
import functools
import io
import math
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*local_dir_use_symlinks.*")
SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Mil mariposas, 48 veces más pequeñas
{: id="1-a-thousand-butterflies-48-times-smaller"}

Las fotos vienen de las colecciones abiertas del Smithsonian y son de dominio público (CC0). Alguien tuvo la amabilidad de quitarles el fondo y de dejar una sola foto por nombre<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Smithsonian Open Access, butterflies and moths, CC0: ceyda/smithsonianbutterflies and its subset with the background removed.">2</a>]</sup>. Según las etiquetas del propio museo, 76 de las mil son polillas.

Aquí las llamaremos mariposas a todas. Encajamos cada foto en un cuadrado blanco de 256×256 y respetamos sus proporciones. A nadie le gusta una mariposa aplastada.

```python
DATA = "huggan/smithsonian_butterflies_subset"
SIZE = 256
file = hf_hub_download(DATA, "data/train-00000-of-00001.parquet", repo_type="dataset")
frame = pd.read_parquet(file)
if SMOKE:
    frame = frame.head(40)


def square(raw):
    photo = Image.open(io.BytesIO(raw)).convert("RGB")
    photo.thumbnail((SIZE, SIZE), Image.LANCZOS)
    page = Image.new("RGB", (SIZE, SIZE), "white")
    page.paste(photo, ((SIZE - photo.width) // 2, (SIZE - photo.height) // 2))
    return np.asarray(page)


images = np.stack([square(row["bytes"]) for row in frame["image"]])
names = frame["name"].fillna("no name").tolist()
print("pictures:", images.shape, " numbers in one picture:", images[0].size)
```

<pre class="tfs-printed" markdown="0"><code>pictures: (1000, 256, 256, 3)  numbers in one picture: 196608</code></pre>

```python
def show(pictures, titles=None, columns=8, width=1.55):
    rows = math.ceil(len(pictures) / columns)
    size = (columns * width, rows * (width + 0.24 * bool(titles)))
    fig, axes = plt.subplots(rows, columns, figsize=size, squeeze=False)
    for k, ax in enumerate(axes.flat):
        ax.axis("off")
        if k < len(pictures):
            ax.imshow(pictures[k])
            if titles:
                ax.set_title(titles[k], fontsize=8)
    plt.tight_layout(pad=0.3)
    plt.show()


some = np.random.default_rng(SEED).permutation(len(images))[:24]
short = [name if len(name) < 20 else name[:17] + "…" for name in names]
show(images[some], [short[i] for i in some])
```

<img class="tfs-output" src="/assets/posts/arch/15/output-01.png" alt="Veinticuatro de las mil mariposas. Fotos desde arriba, con las alas abiertas y sobre fondo blanco, cada una con su nombre encima." loading="lazy">

Una sola imagen son casi doscientos mil números, y la mayoría dice «blanco» o «el mismo marrón que el de al lado». La difusión funciona también sobre los píxeles, pero sale carísima.

En 2021, Robin Rombach y sus colegas pusieron antes de la difusión un compresor, un *autocodificador* que se entrena una sola vez con imágenes de todo tipo, y aplicaron la difusión a lo que salía de él<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Rombach, R., Blattmann, A., Lorenz, D., Esser, P., &amp; Ommer, B. (2021). High-resolution image synthesis with latent diffusion models. CVPR 2022. Autoencoder: stabilityai/sd-vae-ft-ema, MIT.">3</a>]</sup>. Así nació Stable Diffusion.

El codificador convierte cada cuadrado de 8×8 píxeles en 4 números, y la imagen queda reducida a una cuadrícula de 32×32 con 4 canales, el *latente*. El decodificador convierte la cuadrícula otra vez en imagen.

Tomamos los dos ya entrenados y no los tocamos; son los mismos que usa DiT. En el código se llaman VAE, autocodificador variacional. En lugar de cada número, el codificador da una media y una desviación estándar, y nosotros tomamos la media.

El factor 0,18215 es una convención de esta familia de modelos. Deja la desviación estándar de los latentes cerca de 1, la misma que tiene el ruido que vamos a añadir.

```python
import diffusers
from diffusers import AutoencoderKL

diffusers.utils.logging.set_verbosity_error()
diffusers.utils.logging.disable_progress_bar()
SCALE = 0.18215
vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema").to(device).eval()


@torch.no_grad()
def encode(pictures):  # (n, 256, 256, 3) bytes -> (n, 4, 32, 32)
    x = torch.tensor(pictures).permute(0, 3, 1, 2).float() / 127.5 - 1
    parts = [vae.encode(part.to(device)).latent_dist.mean.cpu() for part in x.split(16)]
    return torch.cat(parts) * SCALE


@torch.no_grad()
def decode(z):  # and back
    z = z.float().cpu() / SCALE
    x = torch.cat([vae.decode(part.to(device)).sample.cpu() for part in z.split(8)])
    return ((x.clamp(-1, 1) + 1) * 127.5).byte().permute(0, 2, 3, 1).numpy()


latents = encode(images)
print("one picture:", images[0].size, "numbers; one latent:", latents[0].numel())
print("times smaller:", images[0].size / latents[0].numel())
print(f"spread of the latents: {latents.std():.2f}")
```

<pre class="tfs-printed" markdown="0"><code>one picture: 196608 numbers; one latent: 4096
times smaller: 48.0
spread of the latents: 1.05</code></pre>

```python
k = int(some[19])
back = decode(latents[k : k + 1])[0]
fig, axes = plt.subplots(1, 6, figsize=(13, 2.5))
axes[0].imshow(images[k])
axes[0].set_title("the photo", fontsize=10)
ends = [COLORS["enc"], COLORS["card"], COLORS["dec"]]
signed = LinearSegmentedColormap.from_list("signed", ends)
for c in range(4):
    axes[c + 1].imshow(latents[k, c], cmap=signed, vmin=-2.5, vmax=2.5)
    axes[c + 1].set_title(f"channel {c + 1}, 32×32", fontsize=10)
axes[5].imshow(back)
axes[5].set_title("decoded again", fontsize=10)
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()
error = np.abs(images[k].astype(float) - back.astype(float)).mean()
print(f"average error per colour value: {error:.1f} of 255")
```

<img class="tfs-output" src="/assets/posts/arch/15/es/output-02.png" alt="Una foto, su latente y la foto decodificada. Cuatro canales de 32×32 en rojo y verde, donde todavía se distingue el contorno de las alas, y después la imagen decodificada, que se ve como la original." loading="lazy">

<pre class="tfs-printed" markdown="0"><code>average error per colour value: 5.1 of 255</code></pre>

En los cuatro canales la mariposa todavía se reconoce, aunque borrosa. La imagen decodificada ha perdido algunos de los pelillos más finos y ha ganado otros que no estaban en la foto.

El latente no guarda números para una textura tan fina. El decodificador se la inventa, y lo hace bien. De aquí en adelante el Transformer no verá ni un píxel. Trabajará solo con la cuadrícula de 32×32.

## 2. Cómo el ruido se vuelve imagen, en dos dimensiones
{: id="2-how-noise-becomes-a-picture-in-two-dimensions"}

Un latente tiene 4096 números, y nadie puede mirar 4096 dimensiones. Por eso lo haremos todo primero en el plano, donde sí se puede mirar.

Nuestras «imágenes» serán puntos, y el conjunto de todas las imágenes buenas será una curva que Temple Fay, de la Universidad del Sur de Misisipi, publicó en 1989 en una revista de matemáticas<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Fay, T. H. (1989). The butterfly curve. American Mathematical Monthly, 96(5), 442–443.">4</a>]</sup>. Usted la reconocerá.

```python
def butterfly(n):
    a = torch.rand(n) * 12 * math.pi
    r = torch.exp(torch.cos(a)) - 2 * torch.cos(4 * a) - torch.sin(a / 12) ** 5
    points = torch.stack([torch.sin(a) * r, torch.cos(a) * r], dim=1)
    return (points - torch.tensor([0.0, 0.6])) / 1.9


torch.manual_seed(SEED)
clean, noise = butterfly(6000), torch.randn(6000, 2)


def scatter(ax, points, title, color="data", size=1.2):
    ax.scatter(points[:, 0], points[:, 1], s=size, color=COLORS[color], linewidths=0)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-2.3, 2.3)
    ax.set_aspect("equal")
    ax.axis("off")


fig, axes = plt.subplots(1, 5, figsize=(13, 2.7))
for ax, t in zip(axes, [0, 0.15, 0.4, 0.7, 1]):
    scatter(ax, (1 - t) * clean + t * noise, f"t = {t}")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/15/es/output-03.png" alt="Los mismos puntos con cada vez más ruido. Cinco nubes en t = 0; 0,15; 0,4; 0,7 y 1. Una mariposa hecha de puntos se difumina poco a poco hasta quedar en una nube redonda." loading="lazy">

De izquierda a derecha, la mariposa se deshace. A cada uno de sus puntos le asignamos como pareja un punto de ruido elegido al azar, y el de la mariposa camina hacia su pareja en línea recta. En $$t = 0$$ está sobre la mariposa, en $$t = 1$$ ha llegado a su pareja, y de la mariposa no queda nada:

$$\mathbf{z}_t = (1 - t)\,\mathbf{x} + t\,\boldsymbol{\varepsilon}, \qquad \boldsymbol{\varepsilon} \sim
\mathcal{N}(0, \mathbf{I}).$$

Aquí $$\mathbf{x}$$ es una imagen limpia, $$\boldsymbol{\varepsilon}$$ es ruido puro y $$\mathbf{z}_t$$ es lo que hay en el camino. Nos interesa el sentido contrario, de derecha a izquierda, porque los puntos aleatorios son gratis y las mariposas no.

Un punto que camina en línea recta tiene una *velocidad* constante, el lugar al que va menos el lugar del que viene:

$$\mathbf{v} = \boldsymbol{\varepsilon} - \mathbf{x}.$$

Tomemos un solo número en lugar de una imagen entera. El valor limpio es 0,8, el ruido es −1,2 y se ha recorrido una cuarta parte del camino, $$t = 0{,}25$$. Entonces $$z = 0{,}75 \cdot 0{,}8 + 0{,}25 \cdot (-1{,}2) = 0{,}3$$ y la velocidad es $$-1{,}2 - 0{,}8 = -2$$.

Quien conoce la velocidad puede volver: $$0{,}3 - 0{,}25 \cdot (-2) = 0{,}8$$, y ahí está el valor limpio.

Durante el entrenamiento conocemos la velocidad, porque los dos extremos los elegimos nosotros. Al dibujar solo tenemos el punto y el tiempo. Por eso entrenamos una red $$\mathbf{v}_\theta$$, de pesos $$\theta$$, para que la adivine a partir de esos dos datos, con la pérdida más sencilla que hay:

$$\mathcal{L} = \mathbb{E}_{\mathbf{x},\, \boldsymbol{\varepsilon},\, t}\; \big\lVert
\mathbf{v}_\theta(\mathbf{z}_t, t) - (\boldsymbol{\varepsilon} - \mathbf{x}) \big\rVert^2 .$$

Esto es *flow matching*<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., &amp; Le, M. (2022). Flow matching for generative modeling. ICLR 2023.">5</a>]</sup>, y cuando los caminos son rectos se llama también *rectified flow*, «flujo rectificado»<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Liu, X., Gong, C., &amp; Liu, Q. (2022). Flow straight and fast: learning to generate and transfer data with rectified flow. ICLR 2023.">6</a>]</sup>. Tres grupos publicaron la idea con menos de un mes de diferencia ([el tercero](https://arxiv.org/abs/2209.15571) habló de interpolantes estocásticos), señal de que ya estaba madura.

```python
class Guess(nn.Module):  # a point and a time in, a velocity out
    def __init__(self, d=256):
        super().__init__()
        self.register_buffer("waves", 0.7 * 2.0 ** torch.arange(5))
        sizes = [33, d, d, d]
        layers = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [nn.Linear(a, b), nn.SiLU()]
        self.layers = nn.Sequential(*layers, nn.Linear(d, 2))

    def forward(self, z, t):
        x = torch.cat([z, t[:, None]], dim=1)  # (n, 3)
        angles = (x[:, :, None] * self.waves).flatten(1)  # finer and finer waves
        return self.layers(torch.cat([x, angles.sin(), angles.cos()], dim=1))


guess = Guess()
steps = 300 if SMOKE else 6000
optimizer = torch.optim.Adam(guess.parameters(), lr=2e-3)
schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
start = time.time()
for step in range(steps):
    x, eps, t = butterfly(1024), torch.randn(1024, 2), torch.rand(1024)
    z = (1 - t[:, None]) * x + t[:, None] * eps
    loss = ((guess(z, t) - (eps - x)) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    schedule.step()
    if step in [0, steps // 10, steps - 1]:
        print(f"step {step:5d}  loss {loss.item():.2f}")
print(f"{time.time() - start:.0f} s on a CPU")
```

<pre class="tfs-printed" markdown="0"><code>step     0  loss 1.46
step   600  loss 1.05
step  5999  loss 0.94
49 s on a CPU</code></pre>

La pérdida baja un poco y se queda ahí, cerca de 1. En cualquier otra lección yo estaría buscando el error en el código. Aquí es lo que tiene que pasar.

Por casi cualquier lugar del plano pasan muchos puntos, cada uno hacia su propia pareja, y ninguna red puede saber, con solo un lugar y un momento, cuál de ellos tiene delante.

La red responde entonces con la media de las velocidades de todos esos puntos. La pérdida que queda mide cuánto se apartan los puntos de esa media.

Y la media resulta ser justo lo que necesitamos. Yaron Lipman y sus colegas, autores de uno de aquellos tres artículos, demostraron que, si cada punto se mueve con la velocidad media, la nube tiene en cada momento la misma forma que si cada uno fuera hacia su pareja. Basta con partir de puntos aleatorios en $$t = 1$$, pedir la velocidad, dar un paso pequeño en sentido contrario y volver a preguntar:

$$\mathbf{z}_{t - \Delta} = \mathbf{z}_t - \Delta \cdot \mathbf{v}_\theta(\mathbf{z}_t, t).$$

```python
@torch.no_grad()
def walk_back(z, steps, velocity):
    path, times = [z], torch.linspace(1, 0, steps + 1)
    for now, after in zip(times[:-1], times[1:]):
        z = z - (now - after) * velocity(z, now.expand(len(z)))
        path.append(z)
    return path


torch.manual_seed(SEED)
static = torch.randn(6000, 2)
path = walk_back(static, 100, guess)
fig, axes = plt.subplots(1, 5, figsize=(13, 2.7))
for ax, k in zip(axes, [0, 50, 75, 90, 100]):
    scatter(ax, path[k], f"t = {1 - k / 100:.2f}", "att")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/15/es/output-04.png" alt="El camino de vuelta desde el ruido en cien pasos. Cinco nubes en t = 1; 0,5; 0,25; 0,1 y 0, desde una nube redonda hasta la mariposa hecha de puntos." loading="lazy">

Del ruido ha salido una mariposa. Ninguno de estos seis mil puntos estuvo nunca sobre la curva. Todos vienen de un generador de números aleatorios, y la red los fue llevando hasta ella.

Cien pasos son cien ejecuciones de la red, y con una red grande eso es casi todo el costo. ¿Cuántos pasos hacen falta de verdad?

```python
fig, axes = plt.subplots(1, 5, figsize=(13, 2.7))
for ax, n in zip(axes, [1, 2, 4, 8, 16]):
    scatter(ax, walk_back(static, n, guess)[-1], f"{n} step" + "s" * (n > 1), "att")
plt.tight_layout()
plt.show()
one = walk_back(static, 1, guess)[-1]
print("where one step lands, on average:", [round(v, 2) for v in one.mean(0).tolist()])
print("the middle of the butterfly:     ", [round(v, 2) for v in clean.mean(0).tolist()])
```

<img class="tfs-output" src="/assets/posts/arch/15/es/output-05.png" alt="El mismo camino en 1, 2, 4, 8 y 16 pasos. Después de un solo paso todos los puntos forman un montón en el centro; con más pasos aparece la mariposa." loading="lazy">

<pre class="tfs-printed" markdown="0"><code>where one step lands, on average: [0.0, -0.03]
the middle of the butterfly:      [-0.01, -0.01]</code></pre>

Con un solo paso sale un punto gordo. La red no tiene la culpa. En $$t = 1$$ solo hay ruido, nada en qué apoyarse, y la mejor respuesta sobre una imagen de la que no se sabe nada es la media de todas las imágenes.

Y todo va a parar al centro de la mariposa. Con dos pasos se insinúa una forma, con cuatro hay alas, y con ocho se reconoce de lejos.

Ese punto volverá a aparecer.

Durante el entrenamiento los puntos iban en línea recta. Su velocidad media no tiene por qué dar un camino recto, y un solo paso no alcanza:

```python
track = torch.stack(path)[:, :70]  # (101 moments, 70 points, 2)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for k in range(70):
    ends = torch.stack([clean[k], noise[k]])
    axes[0].plot(ends[:, 0], ends[:, 1], color=COLORS["data"], linewidth=0.7)
    axes[1].plot(track[:, k, 0], track[:, k, 1], color=COLORS["att"], linewidth=0.7)
axes[1].scatter(track[-1, :, 0], track[-1, :, 1], s=9, color=COLORS["dec"], zorder=3)
axes[0].set_title("training: 70 walkers, each to a random partner", fontsize=10)
axes[1].set_title("drawing: 70 points that follow the average", fontsize=10)
for ax in axes:
    ax.set_xlim(-2.9, 2.9)
    ax.set_ylim(-2.5, 2.5)
    ax.set_aspect("equal")
    ax.axis("off")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/15/es/output-06.png" alt="Caminos rectos al entrenar, curvos al dibujar. A la izquierda, 70 líneas rectas que se cruzan; a la derecha, 70 curvas que se apartan unas de otras y terminan en la mariposa." loading="lazy">

A la izquierda los puntos se cruzan sin estorbarse. A la derecha no pueden, porque en un mismo lugar y un mismo momento la red da una sola respuesta, y dos puntos que coincidieran ahí tendrían que seguir juntos.

(Donde dos líneas se cruzan en la imagen de la derecha, los puntos pasaron en momentos distintos.) Por eso los caminos que están a punto de encontrarse se desvían, y de ahí vienen las curvas. La mayoría aparece al final, ya cerca de la mariposa, cuando empieza a importar en qué ala se termina.

## 3. Qué dibujaría un modelo perfecto
{: id="3-what-a-perfect-model-would-draw"}

Si la colección de imágenes es finita, no hace falta ninguna red. La mejor respuesta posible para esa pérdida se puede escribir con una fórmula. De $$\mathbf{z}_t = (1-t)\mathbf{x} + t\boldsymbol{\varepsilon}$$ sale que la velocidad es $$(\mathbf{z}_t - \mathbf{x}) / t$$, y la velocidad media es

$$\mathbf{v}^*(\mathbf{z}, t) = \frac{\mathbf{z} - \hat{\mathbf{x}}(\mathbf{z}, t)}{t}, \qquad
\hat{\mathbf{x}}(\mathbf{z}, t) = \sum_i w_i\, \mathbf{x}_i, \qquad
w = \mathrm{softmax}_i \left( - \frac{\lVert \mathbf{z} - (1-t)\,\mathbf{x}_i \rVert^2}{2 t^2} \right).$$

Es decir, se mira cada imagen de la colección, se calcula qué probabilidad hay de que esta imagen ruidosa haya salido de ella y se promedian las imágenes con esos pesos. Si le suena de algo, es normal.

Una consulta, un conjunto de claves, un softmax sobre las distancias, una suma ponderada de valores. El modelo de difusión perfecto es una cabeza de atención sobre todo el conjunto de entrenamiento.

Le damos 150 puntos de la mariposa y lo ponemos a dibujar.

```python
def perfect(pictures):
    def velocity(z, t):
        t = t[:, None].clamp(min=1e-3)
        distance = ((z[:, None] - (1 - t[:, None]) * pictures[None]) ** 2).sum(-1)
        weights = (-distance / (2 * t**2)).softmax(dim=-1)  # (drawn points, pictures)
        return (z - weights @ pictures) / t

    return velocity


torch.manual_seed(SEED)
collection = butterfly(150)
drawn_perfect = walk_back(static[:1500], 100, perfect(collection))[-1]
drawn_network = path[-1][:1500]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
scatter(axes[0], collection, "the collection, 150 points", size=9)
scatter(axes[1], drawn_perfect, "1,500 drawings of the perfect model", "dec", size=9)
scatter(axes[2], drawn_network, "1,500 drawings of the network", "att", size=4)
plt.tight_layout()
plt.show()
gap = torch.cdist(drawn_perfect, collection).min(dim=1).values
print(f"from a perfect drawing to the nearest original: {gap.median():.4f} (median)")
```

<img class="tfs-output" src="/assets/posts/arch/15/es/output-07.png" alt="El modelo perfecto solo repite su colección. A la izquierda, 150 puntos; en el centro, 1500 dibujos del modelo perfecto, casi todos sobre esos mismos 150 puntos; a la derecha, 1500 dibujos de la red, que llenan la mariposa entre ellos." loading="lazy">

<pre class="tfs-printed" markdown="0"><code>from a perfect drawing to the nearest original: 0.0000 (median)</code></pre>

Mil quinientos dibujos, y casi todos caen exactamente encima de un original. El modelo con la mejor pérdida posible es una fotocopiadora.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

Y no es una rareza de este ejemplo de juguete. Dele a la misma fórmula las imágenes de ImageNet y le devolverá ImageNet. Cuando un modelo de difusión dibuja algo nuevo, es porque la red *no llegó* al mínimo de su propia pérdida.
</div>

Le faltaron pesos, o tiempo, o está construida de un modo que le facilita unos errores más que otros, o vio tantas imágenes que le salió más barato aprender qué son unas alas que aprenderse todas las imágenes una por una.

Xiangming Gu y sus colegas lo estudiaron con cuidado<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Gu, X., Du, C., Pang, T., Li, C., Lin, M., &amp; Wang, Y. (2023). On memorization in diffusion models. TMLR 2025.">7</a>]</sup>. Entrenaron una U-Net con imágenes pequeñas, de 32×32, diez veces más tiempo de lo habitual.

Con diez o veinte mil imágenes de entrenamiento, no copiaba casi nada. Con mil, copiaba más de nueve veces de cada diez.

Nosotros tenemos mil mariposas. En la sección 8 volveremos sobre ese número.

## 4. DDPM, el camino anterior
{: id="4-the-older-road-ddpm"}

DiT nació un poco antes de que llegaran las líneas rectas. Se apoya en la *denoising diffusion*, o DDPM, la receta de 2020 con la que la difusión empezó a funcionar de verdad<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Ho, J., Jain, A., &amp; Abbeel, P. (2020). Denoising diffusion probabilistic models. NeurIPS 2020.">8</a>]</sup>. Para entender los pesos de DiT basta saber dos cosas de ella.

La primera es que el camino de la imagen al ruido es allí un arco, dividido en mil pasos:

$$\mathbf{z}_t = \sqrt{\bar\alpha_t}\,\mathbf{x} + \sqrt{1 - \bar\alpha_t}\,\boldsymbol{\varepsilon}, \qquad
\bar\alpha_t = \prod_{s \le t} (1 - \beta_s),$$

donde $$\beta_s$$ es cuánto ruido añade el paso $$s$$, desde 0,0001 en el primero hasta 0,02 en el último, y $$\bar\alpha_t$$ es la parte de la varianza de la imagen que queda después de $$t$$ pasos. La segunda es que la red predice el ruido $$\boldsymbol{\varepsilon}$$ en lugar de la velocidad. Del ruido se obtiene la imagen, y de la imagen, la velocidad. Es la misma información escrita de otra manera.

```python
betas = torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64)
kept = torch.cumprod(1 - betas, dim=0).float()  # the share of the picture's variance left

k = int(some[10])
eps = torch.randn(1, 4, 32, 32, generator=torch.Generator().manual_seed(SEED))
moments = [0.1, 0.3, 0.5, 0.7, 0.9]
straight = [(1 - t) * latents[k : k + 1] + t * eps for t in moments]
arc = []
for t in moments:
    a = kept[int(1000 * t)]
    arc.append(a.sqrt() * latents[k : k + 1] + (1 - a).sqrt() * eps)
pictures = decode(torch.cat(straight + arc))
fig = plt.figure(figsize=(13, 4.3))
for i, picture in enumerate(pictures):
    ax = fig.add_axes([0.36 + 0.128 * (i % 5), 0.5 - 0.5 * (i // 5), 0.123, 0.44])
    ax.imshow(picture)
    ax.axis("off")
    road = "straight" if i < 5 else "DDPM"
    ax.set_title(f"{road}, t = {moments[i % 5]}", fontsize=9)
ax = fig.add_axes([0.04, 0.12, 0.27, 0.78])
t = np.linspace(0, 1, 1000)
ax.plot(t, 1 - t, color=COLORS["data"], label="picture, straight road")
ax.plot(t, t, color=COLORS["att"], label="noise, straight road")
ax.plot(t, kept.sqrt(), "--", color=COLORS["data"], label="picture, DDPM")
ax.plot(t, (1 - kept).sqrt(), "--", color=COLORS["att"], label="noise, DDPM")
ax.set_xlabel("t")
ax.set_title("how much of each is in the mixture", fontsize=10)
ax.set_ylim(0, 1.45)
ax.set_yticks([0, 0.5, 1])
ax.legend(frameon=False, fontsize=8, loc="upper center", ncols=2)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/15/es/output-08.png" alt="El camino recto y el de DDPM. A la izquierda, las partes de imagen y de ruido a lo largo del tiempo; a la derecha, una mariposa con ruido en cinco momentos de cada camino." loading="lazy">

Quizá esperaba un ruido gris. Las manchas de colores son obra del decodificador. El ruido se añadió al latente, y el decodificador convierte en imagen cualquier cosa que reciba.

DDPM borra la mariposa mucho antes. A mitad del camino recto todavía se adivina qué era; a mitad del de DDPM, ya no, y toda la segunda mitad de los mil pasos se gasta en imágenes donde ya casi no queda nada que ver.

Es un arco porque los cuadrados de las dos partes suman siempre 1, como las coordenadas de un punto en una circunferencia. Incluso un punto que conoce a su pareja tiene que ir girando todo el tiempo, y los giros hay que darlos en pasos pequeños.

En el camino recto no hay más curvas que las de la sección 2, y con eso contaba el equipo de Stable Diffusion 3 cuando lo adoptó.

## 5. DiT, un ViT al que le dicen cuánto ruido hay
{: id="5-dit-a-vit-that-is-told-how-noisy-the-picture-is"}

Usted ya conoce el cuerpo de DiT. Se corta el latente de 32×32 en parches de 2×2 y quedan 256 cuadrados de 16 números. Cada uno se proyecta a un vector, se le suma la posición y todo pasa por el codificador de la lección 11.

Al final, una capa lineal convierte cada vector otra vez en un parche de 2×2. No hay token de clase, y la red responde de una vez para la imagen entera.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/es/tokens-light.png" width="760" alt="De un latente a los tokens y de vuelta. Un latente de 4 canales de 32 por 32 números se corta en parches de 2 por 2; cada parche son 16 números que se proyectan a un vector; hay 256. Después de los bloques, una capa lineal convierte cada vector otra vez en 16 números, y los parches vuelven a su sitio" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/es/tokens-dark.png" width="760" alt="De un latente a los tokens y de vuelta. Un latente de 4 canales de 32 por 32 números se corta en parches de 2 por 2; cada parche son 16 números que se proyectan a un vector; hay 256. Después de los bloques, una capa lineal convierte cada vector otra vez en 16 números, y los parches vuelven a su sitio" loading="lazy">

Queda una pregunta que ViT nunca tuvo que hacerse. ¿Cómo se le dice a la red que este es el momento 700 de 1000 y que debajo del ruido tiene que haber una mariposa monarca?

El tiempo se convierte en vector con senos y cosenos, como las posiciones del primer Transformer, y cada clase tiene un vector propio, como una palabra. Pero ¿por dónde entran?

Se pueden poner el tiempo y la clase en la secuencia como dos tokens más. Se puede añadir a cada bloque una atención cruzada, como en el decodificador de la [lección 5](https://modelsofmind.com/blog/2026/transformer-architectures-05-t5/).

Peebles y Xie probaron las dos cosas y después una más extraña, y ganó la extraña. Los números de la figura son el FID, que mide a qué distancia están los dibujos de las fotos reales; cuanto más bajo, mejor.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/es/blocks-light.png" width="760" alt="Cuatro maneras de decirle a un bloque el tiempo y la clase, y la distancia de Fréchet de cada una tras 400 000 pasos; cuanto más baja, mejor. Con dos tokens más en la secuencia, 35,24. Con una atención cruzada adicional, 26,14. Con la escala y el desplazamiento de las normalizaciones calculados a partir del tiempo y la clase, adaLN, 25,21. Lo mismo con compuertas que empiezan en cero, adaLN-Zero, 19,47" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/es/blocks-dark.png" width="760" alt="Cuatro maneras de decirle a un bloque el tiempo y la clase, y la distancia de Fréchet de cada una tras 400 000 pasos; cuanto más baja, mejor. Con dos tokens más en la secuencia, 35,24. Con una atención cruzada adicional, 26,14. Con la escala y el desplazamiento de las normalizaciones calculados a partir del tiempo y la clase, adaLN, 25,21. Lo mismo con compuertas que empiezan en cero, adaLN-Zero, 19,47" loading="lazy">

La ganadora deja la secuencia como está y actúa sobre la normalización de capa. Esta lleva cada token a media 0 y desviación estándar 1, y después suele multiplicar por una escala aprendida y sumar un desplazamiento aprendido, los mismos para cualquier entrada.

En DiT esos números no se aprenden directamente. Los calcula una capa lineal a partir del tiempo y la clase, y los vuelve a calcular para cada imagen, cada momento y cada bloque. Es la normalización de capa adaptativa, adaLN por *adaptive layer norm*:

$$\mathbf{h} \leftarrow \mathbf{h} + \boldsymbol{\alpha} \odot \mathrm{Attention}\big((1 + \boldsymbol{\gamma}) \odot
\mathrm{LN}(\mathbf{h}) + \boldsymbol{\beta}\big), \qquad
(\boldsymbol{\beta}, \boldsymbol{\gamma}, \boldsymbol{\alpha}) = \mathbf{W}\,\mathrm{SiLU}(\mathbf{c}).$$

Aquí $$\mathbf{c}$$ es la suma de los vectores del tiempo y de la clase, $$\boldsymbol{\beta}$$ es el desplazamiento, $$\boldsymbol{\gamma}$$ la escala y $$\boldsymbol{\alpha}$$ la *compuerta*, que decide cuánto de lo que calculó la capa pasa al flujo residual. La MLP recibe otros tres vectores, seis por bloque en total, iguales para todos los tokens. En los artículos y en el código ajeno esto se llama *modulation*, por si quiere buscarlo. En el código de esta lección, y en lo que imprime, estas capas aparecen como `mixing desk`, «mesa de mezclas» (la consola de sonido), porque suben y bajan lo que calculan las demás. (Las letras son las del artículo. No tienen nada que ver con las $$\alpha$$ y $$\beta$$ de la sección 4.)

El *Zero* de adaLN-Zero se refiere al comienzo del entrenamiento. $$\mathbf{W}$$ empieza siendo una matriz de ceros, de modo que todas las compuertas están cerradas y cada bloque devuelve exactamente lo que recibió.

La red va abriendo cada compuerta a medida que le encuentra una utilidad. Con tantos ceros podría parecer que no arrancará nunca, pero arranca.

La última capa también empieza en cero, pero recibe gradiente desde el primer paso, y en cuanto se mueve lo reciben también las compuertas. En el artículo, adaLN superó a la atención cruzada por un punto, y con los ceros, por casi siete.

```python
def time_features(t, dim=256, less=0):  # `less` is for the check in section 6
    half = dim // 2
    powers = torch.arange(half, device=t.device) / (half - less)
    rates = torch.exp(-math.log(10000) * powers)
    angles = t[:, None].float() * rates
    return torch.cat([angles.cos(), angles.sin()], dim=-1)


def grid_positions(d, side):  # half of the vector for the column, half for the row
    def waves(place, d):
        rates = 1 / 10000 ** (torch.arange(d // 2).double() / (d / 2))
        angles = place.flatten().double()[:, None] * rates
        return torch.cat([angles.sin(), angles.cos()], dim=1)

    line = torch.arange(side)
    rows, columns = torch.meshgrid(line, line, indexing="ij")
    return torch.cat([waves(columns, d // 2), waves(rows, d // 2)], dim=1).float()


def modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x):
        b, n, d = x.shape
        qkv = self.qkv(x).view(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.out(x.transpose(1, 2).reshape(b, n, d))
```

Y ahora el bloque. Sus normalizaciones no tienen pesos propios (`elementwise_affine=False`), porque la escala y el desplazamiento llegan de fuera.

```python
class DiTBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(d, heads)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)
        self.to_six = nn.Linear(d, 6 * d)  # the mixing desk

    def forward(self, x, c):
        six = self.to_six(F.silu(c)).chunk(6, dim=-1)
        shift1, scale1, gate1, shift2, scale2, gate2 = six
        x = x + gate1[:, None] * self.attn(modulate(self.norm1(x), shift1, scale1))
        h = self.fc1(modulate(self.norm2(x), shift2, scale2))
        return x + gate2[:, None] * self.fc2(F.gelu(h, approximate="tanh"))


class DiT(nn.Module):
    def __init__(self, d, layers, heads, classes, out=4, side=32, patch=2):
        super().__init__()
        self.patch, self.out = patch, out
        self.patch_embed = nn.Conv2d(4, d, kernel_size=patch, stride=patch)
        positions = grid_positions(d, side // patch)[None]
        self.register_buffer("pos", positions, persistent=False)
        self.time1, self.time2 = nn.Linear(256, d), nn.Linear(d, d)
        self.label = nn.Embedding(classes + 1, d)  # the last one means "no class given"
        self.blocks = nn.ModuleList([DiTBlock(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.to_two = nn.Linear(d, 2 * d)
        self.head = nn.Linear(d, patch * patch * out)

    def condition(self, t, label):
        return self.time2(F.silu(self.time1(time_features(t)))) + self.label(label)

    def unpatchify(self, x):
        b, side, p = len(x), int(x.shape[1] ** 0.5), self.patch
        x = x.view(b, side, side, p, p, self.out).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(b, self.out, side * p, side * p)

    def forward(self, z, t, label):  # t from 0 to 1,000
        x = self.patch_embed(z).flatten(2).transpose(1, 2) + self.pos
        c = self.condition(t, label)
        for block in self.blocks:
            x = block(x, c)
        shift, scale = self.to_two(F.silu(c)).chunk(2, dim=-1)
        return self.unpatchify(self.head(modulate(self.norm(x), shift, scale)))
```

PyTorch llena las capas nuevas con números aleatorios pequeños, y los ceros hay que ponerlos a mano, en cada capa de modulación y en la última. Comprobemos que un DiT sin entrenar no hace nada.

```python
def start(model, zero=True):
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    nn.init.xavier_uniform_(model.patch_embed.weight.view(len(model.pos[0, 0]), -1))
    for layer in [model.label, model.time1, model.time2]:
        nn.init.normal_(layer.weight, std=0.02)
    if zero:
        for layer in [*(block.to_six for block in model.blocks), model.to_two, model.head]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
    return model


torch.manual_seed(SEED)
newborn = start(DiT(384, 12, 6, classes=8))
z, t, y = latents[:2], torch.tensor([100.0, 900.0]), torch.tensor([0, 5])
with torch.no_grad():
    x = newborn.patch_embed(z).flatten(2).transpose(1, 2) + newborn.pos
    through = newborn.blocks[0](x, newborn.condition(t, y))
    answer = newborn(z, t, y)
print("tokens:", tuple(x.shape), " answer:", tuple(answer.shape))
print("the first block changes nothing:", torch.equal(through, x))
print("the answer before training:", answer.abs().max().item())
```

<pre class="tfs-printed" markdown="0"><code>tokens: (2, 256, 384)  answer: (2, 4, 32, 32)
the first block changes nothing: True
the answer before training: 0.0</code></pre>

## 6. El DiT-XL/2 de Meta dibuja una mariposa monarca
{: id="6-metas-dit-xl2-draws-a-monarch"}

Ahora, el de verdad. Meta publicó DiT-XL/2, donde XL es el tamaño y 2 el lado del parche, entrenado con las mil clases de ImageNet durante siete millones de pasos.

La licencia es CC BY-NC. Juegue con él cuanto quiera, pero no monte un negocio con él. Lo elegimos porque seis de las mil clases son mariposas.

Cargamos los pesos en nuestra clase. Los nombres son otros, los números encajan.

Si abre el archivo, le extrañarán dos cosas. Contiene 28 copias idénticas de las capas pequeñas del tiempo y la clase, una por bloque. Nosotros tomamos una.

Además, el modelo de Meta da ocho canales donde esperábamos cuatro. Los otros cuatro dicen cuánta incertidumbre tiene en cada paso, y el método con el que vamos a dibujar no la necesita.

```python
REPO = "facebook/DiT-XL-2-256"


def rename(state):
    table = {"attn.out": "attn1.to_out.0", "fc1": "ff.net.0.proj", "fc2": "ff.net.2"}
    table["to_six"] = "norm1.linear"
    first = "transformer_blocks.0.norm1.emb."
    pairs = {"patch_embed": "pos_embed.proj", "to_two": "proj_out_1", "head": "proj_out_2"}
    pairs["time1"] = first + "timestep_embedder.linear_1"
    pairs["time2"] = first + "timestep_embedder.linear_2"
    ours = {"label.weight": state[first + "class_embedder.embedding_table.weight"]}
    for kind in ["weight", "bias"]:
        for name, theirs in pairs.items():
            ours[f"{name}.{kind}"] = state[f"{theirs}.{kind}"]
        for i in range(28):
            old, new = f"transformer_blocks.{i}.", f"blocks.{i}."
            qkv = [state[f"{old}attn1.to_{letter}.{kind}"] for letter in "qkv"]
            ours[f"{new}attn.qkv.{kind}"] = torch.cat(qkv)
            for name, theirs in table.items():
                ours[f"{new}{name}.{kind}"] = state[f"{old}{theirs}.{kind}"]
    return ours
```

```python
if SMOKE:  # a small model with random weights stands in for Meta's
    xl = start(DiT(96, 4, 4, classes=1000, out=8), zero=False)
else:
    with torch.device("meta"):
        xl = DiT(1152, 28, 16, classes=1000, out=8)
    file = hf_hub_download(REPO, "transformer/diffusion_pytorch_model.bin")
    state = torch.load(file, map_location="cpu", weights_only=True)
    print(xl.load_state_dict(rename(state), assign=True))
    del state
    xl.pos = grid_positions(1152, 16)[None]
xl = xl.to(device).eval().requires_grad_(False)
size = sum(p.numel() for p in xl.parameters())
desks = sum(p.numel() for block in xl.blocks for p in block.to_six.parameters())
print(f"{size / 1e6:.0f} million weights, of them {desks / size:.0%} in the mixing desks")
```

<pre class="tfs-printed" markdown="0"><code>&lt;All keys matched successfully&gt;
675 million weights, of them 33% in the mixing desks</code></pre>

Antes de creerle una sola imagen, una comprobación. La biblioteca `diffusers` tiene el mismo modelo. Los dos reciben el mismo ruido y deben dar la misma respuesta. Hay una trampa.

El código de Meta divide los exponentes de los senos entre 128, y la biblioteca, entre 127. Para la comprobación, y solo para ella, lo hacemos como la biblioteca.

```python
if not SMOKE:
    from diffusers import DiTTransformer2DModel

    theirs = DiTTransformer2DModel.from_pretrained(
        REPO, subfolder="transformer", use_safetensors=False)
    theirs = theirs.to(device).eval()
    z = torch.randn(2, 4, 32, 32, device=device)
    t, y = torch.tensor([500, 20], device=device), torch.tensor([323, 207], device=device)
    metas = time_features
    with torch.no_grad():
        answer = theirs(z, timestep=t, class_labels=y).sample
        print(f"a typical number in the answer: {answer.abs().mean():.1f}")
        for less, way in [(0, "as Meta counts"), (1, "as the library counts")]:
            time_features = functools.partial(metas, less=less)
            gap = (xl(z, t, y) - answer).abs().max()
            print(f"{way}, the two differ by up to {gap:.0e}")
    time_features = metas
    del theirs
```

<pre class="tfs-printed" markdown="0"><code>a typical number in the answer: 0.5
as Meta counts, the two differ by up to 6e-02
as the library counts, the two differ by up to 2e-06</code></pre>

Es el mismo modelo. Lo que parece una minucia en los senos puede cambiar la respuesta en una décima parte de su valor típico. Si alguna vez sus números se niegan a coincidir con los de una biblioteca, mire primero en la función más aburrida.

Y fíjese otra vez en las capas de modulación. Un tercio de los pesos está en ellas. Calculan escalas, desplazamientos y compuertas, y no ven ni un solo parche.

Quienes vinieron después se dieron cuenta. En FLUX.2, que ejecutaremos al final, los bloques de un mismo tipo comparten esas capas, y de aquel tercio no queda casi nada.

Para dibujar recorremos hacia atrás el camino de DDPM. En cada paso la red señala el ruido, lo restamos y tenemos una estimación de la imagen terminada. Luego volvemos a añadir ese mismo ruido, en la cantidad que corresponde al momento siguiente.

Este método se llama DDIM<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Song, J., Meng, C., &amp; Ermon, S. (2020). Denoising diffusion implicit models. ICLR 2021.">9</a>]</sup>. Admite saltos, y recorremos los mil momentos en cincuenta pasos.

Hay otra técnica sin la cual, durante años, no valía la pena mirar lo que salía de un generador de imágenes. Durante el entrenamiento la clase se ocultó una de cada diez veces, y la misma red aprendió a dibujar también *algo*, lo que sea.

Se le pregunta dos veces, con la clase y sin ella, y se toma la diferencia. Esa es la dirección en la que una imagen se parece más a una monarca. Después se avanza en esa dirección más de lo que la red proponía:

$$\tilde{\boldsymbol{\varepsilon}} = \boldsymbol{\varepsilon}_\theta(\mathbf{z}, \varnothing) + g \cdot \big(
\boldsymbol{\varepsilon}_\theta(\mathbf{z}, c) - \boldsymbol{\varepsilon}_\theta(\mathbf{z}, \varnothing) \big).$$

Es la *classifier-free guidance*, o guía sin clasificador<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Referencia 10: Ho, J., &amp; Salimans, T. (2022). Classifier-free diffusion guidance. arXiv.">10</a>]</sup>. Con $$g = 1$$ sale el modelo tal como es; con $$g > 1$$, una caricatura de la clase, y a la gente le gustan las caricaturas.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/es/guidance-light.png" width="760" alt="La guía sin clasificador, en flechas. Desde la imagen ruidosa, una flecha muestra la respuesta de la red sin clase y otra, su respuesta para una monarca. La diferencia entre las dos se multiplica por g y se suma a la primera, así que con g = 4 la dirección final apunta mucho más allá de la flecha de la monarca" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/es/guidance-dark.png" width="760" alt="La guía sin clasificador, en flechas. Desde la imagen ruidosa, una flecha muestra la respuesta de la red sin clase y otra, su respuesta para una monarca. La diferencia entre las dos se multiplica por g y se suma a la primera, así que con g = 4 la dirección final apunta mucho más allá de la flecha de la monarca" loading="lazy">

```python
NOTHING = 1000  # the class "no class given"
kept = kept.to(device)


@torch.no_grad()
def draw_xl(noise, label, guidance=4.0, steps=50, swap=None, watch=False):
    z, seen = noise.to(device), []
    label = torch.as_tensor(label, device=device).expand(len(z))
    times = torch.linspace(999, 0, steps).long().tolist() + [None]
    for i, (now, after) in enumerate(zip(times[:-1], times[1:])):
        if swap and i == swap[0]:  # change of plan: from this step on, another class
            label = torch.full_like(label, swap[1])
        both = torch.cat([label, torch.full_like(label, NOTHING)])
        t = torch.full((len(both),), now, device=device)
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            eps = xl(torch.cat([z, z]), t, both)[:, :4].float()
        given, free = eps.chunk(2)
        eps = free + guidance * (given - free)
        picture = (z - (1 - kept[now]).sqrt() * eps) / kept[now].sqrt()
        seen.append(torch.stack([z[0], picture[0]]).cpu())
        level = kept[after] if after is not None else torch.tensor(1.0)
        z = level.sqrt() * picture + (1 - level).sqrt() * eps
    return (z, seen) if watch else z
```

```python
kinds = {321: "admiral", 322: "ringlet", 323: "monarch"}
kinds |= {324: "cabbage butterfly", 325: "sulphur butterfly", 326: "lycaenid"}
torch.manual_seed(3)
static = torch.randn(6, 4, 32, 32)
steps = 4 if SMOKE else 50
strengths = [4.0] if SMOKE else [1.0, 1.5, 4.0, 8.0]
drawn = [decode(draw_xl(static, list(kinds), g, steps)) for g in strengths]
titles = [f"{kind}, g = {g}" for g in strengths for kind in kinds.values()]
show(np.concatenate(drawn), titles, columns=6, width=2.0)
```

<img class="tfs-output" src="/assets/posts/arch/15/es/output-09.png" alt="Seis mariposas de ImageNet con cuatro intensidades de guía. Con 1 son algo imprecisas, con 4 nítidas y grandes, con 8 los colores son demasiado fuertes." loading="lazy">

Cada columna parte del mismo ruido, y así se ve lo que la guía hace con una misma imagen. Con 1, las mariposas son verosímiles, aunque algo imprecisas.

Con 4, cada una es un ejemplar magnífico de su especie, y el fondo se ha desenfocado para no estorbar. Con 8, los colores son chillones.

En la tabla del artículo, el mejor resultado se obtiene con una guía modesta, $$g = 1{,}5$$. El FID es 2,27, frente a 9,62 sin guía.

El FID, la distancia de Fréchet, compara decenas de miles de dibujos con muchísimas fotos, y castiga tanto las imágenes malas como la falta de variedad. La guía mejora lo primero y empeora lo segundo. Para el FID, lo mejor es poner poca.

Las imágenes de 256×256 que los autores eligieron para mostrar se dibujaron con 4. Nadie mira decenas de miles de dibujos. Miramos uno solo y queremos que sea bueno.

Veamos un dibujo por dentro. La fila de arriba es lo que recibe la red; la de abajo, cómo cree que será la imagen terminada, en diez de los cincuenta pasos.

```python
final, seen = draw_xl(static[2:3], 323, steps=steps, watch=True)
picks = np.linspace(0, steps - 1, min(10, steps)).round().astype(int)
given = decode(torch.stack([seen[i][0] for i in picks]))
believed = decode(torch.stack([seen[i][1] for i in picks]))
titles = [f"step {i + 1}" for i in picks] + [""] * len(picks)
show(np.concatenate([given, believed]), titles, columns=len(picks), width=1.3)
```

<img class="tfs-output" src="/assets/posts/arch/15/es/output-10.png" alt="Una monarca en diez de los cincuenta pasos. Arriba, lo que recibe la red, del ruido a la imagen; abajo, lo que cree que será la imagen terminada, de una mancha marrón sobre verde a una monarca." loading="lazy">

La primera imagen de la fila de abajo es un desastre. Para obtener la estimación se divide entre la parte de imagen que hay en la mezcla, y en ese momento es casi nada.

Después hay una mancha marrón en medio de otra verde, algo así como la media de todas las monarcas en todos los prados. Luego asoma un ala, luego las venas y los puntos del borde, y al final las antenas y los últimos colores.

El modelo va de lo grande a lo pequeño sin que nadie se lo haya pedido. El ruido tapa primero el detalle fino y al final las formas grandes. En el camino de vuelta, entonces, las grandes aparecen primero.

En algún paso el modelo decide qué va a dibujar, y podemos averiguar en cuál. Empezamos una monarca y, unos pasos después, pedimos en su lugar una mariposa de la col, que es blanca.

```python
moments = [0, 1, 2, 3] if SMOKE else [0, 6, 9, 12, 15, 20, 25, 30, 40, 50]
swapped = [draw_xl(static[2:3], 323, steps=steps, swap=(m, 324)) for m in moments]
titles = [f"monarch for {m} steps" for m in moments]
show(decode(torch.cat(swapped)), titles, columns=5, width=2.0)
```

<img class="tfs-output" src="/assets/posts/arch/15/es/output-11.png" alt="Una monarca que pasa a ser mariposa de la col después de 0 a 50 pasos. Si el cambio llega pronto, sale una mariposa blanca; después, una blanca sobre una flor naranja; más tarde, el ala grande de la monarca repintada de verde pálido; si llega tarde, una monarca." loading="lazy">

Es mi imagen favorita de la lección. Si cambia de idea a los seis pasos, obtiene una mariposa de la col como si nada hubiera pasado. A los cuarenta ya es tarde, esto es una monarca y lo seguirá siendo.

En medio, entre el paso nueve y el quince, la red tiene algo naranja en el centro de la imagen y el encargo de dibujar una mariposa blanca. Y encuentra una salida.

Lo naranja se convierte en flor, y la mariposa de la col se posa en ella. Un poco más tarde el ala grande ya está ahí y no hay manera de quitarla. El ala se queda y la red la repinta; si el cambio llega a los treinta pasos, la pintura vieja se transparenta.

El modelo decide pronto el tema y dedica el resto del tiempo a los detalles. Los programas que retocan una foto con difusión le añaden ruido y hacen el camino de vuelta desde ahí. El control llamado «strength», la fuerza, fija cuánto retrocede la foto hacia el ruido.

Si es poco, solo pueden cambiar las venas. Si es mucho, su monarca puede volver convertida en flor.

Ahora miremos dentro de las capas de modulación.

```python
moments = torch.arange(0, 1000, 25, device=device)
with torch.no_grad():
    asked = F.silu(xl.condition(moments, torch.full_like(moments, 323)))
    silent = F.silu(xl.condition(moments, torch.full_like(moments, NOTHING)))
    desk = torch.stack([block.to_six(asked) for block in xl.blocks])  # (28, 40, 6 d)
    plain = torch.stack([block.to_six(silent) for block in xl.blocks])
parts = desk.unflatten(-1, (6, -1))
changes = (desk - plain).unflatten(-1, (6, -1))
charts = {
    "gate after attention": parts[:, :, 2].abs().mean(-1),
    "gate after the MLP": parts[:, :, 5].abs().mean(-1),
    "what the class changes in the scales": changes[:, :, [1, 4]].abs().mean((-1, -2)),
}
warm = LinearSegmentedColormap.from_list("warm", [COLORS["card"], COLORS["att"]])
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (title, values) in zip(axes, charts.items()):
    extent = [0, 1000, 0.5, len(values) + 0.5]
    image = ax.imshow(
        values.float().cpu(), aspect="auto", origin="lower", cmap=warm, extent=extent
    )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("t, from a clean picture to pure noise")
    ax.grid(False)
    plt.colorbar(image, ax=ax)
axes[0].set_ylabel("block")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/15/es/output-12.png" alt="Qué hacen las capas de modulación en cada bloque y en cada momento. Mapas de calor con los 28 bloques en filas y el tiempo en columnas. Las compuertas se abren más en los bloques 24 a 27, y la clase pesa más en los bloques 6 a 17." loading="lazy">

Aquí las filas son bloques y las columnas son momentos. El dibujo avanza de derecha a izquierda.

Las compuertas más abiertas son las de los últimos bloques, salvo el último de todos, y se abren todavía más a medida que la imagen se limpia. Sospecho que ahí se dibujan las venas.

Donde más influye la clase es entre el bloque sexto y el decimoséptimo, y siempre con la misma intensidad. En el paso cuarenta sigue pidiendo una mariposa de la col tanto como en el primero. Pero para entonces hay ya demasiada monarca en la imagen.

## 7. Un DiT propio con mil mariposas
{: id="7-your-own-dit-on-a-thousand-butterflies"}

DiT-XL vio más de un millón de fotos y necesitó un pod de TPU, decenas de chips de Google conectados entre sí. Nosotros tenemos mil fotos y una tarjeta gráfica de 2018, prestada. Tomamos entonces el DiT más pequeño del artículo, S/2, con 12 bloques y vectores de 384, y el camino recto en lugar del de DDPM.

Necesita clases, o no habrá nada que pedirle. Los nombres no sirven, porque casi todas las mariposas tienen uno distinto. Los colores, sí.

Calculamos el color medio de las alas y dejamos que *k-means* reparta las mil en ocho grupos, en el espacio de color CIELAB, donde distancias iguales se ven más o menos iguales.

```python
from skimage.color import lab2rgb, rgb2lab
from sklearn.cluster import KMeans

COLOURS = 4 if SMOKE else 8
colours = rgb2lab(images / 255.0)
wings = images.min(axis=-1) < 235  # everything that isn't the white page
average = np.stack([c[w].mean(axis=0) for c, w in zip(colours, wings)])
heaps = KMeans(COLOURS, n_init=10, random_state=SEED).fit(average)
label = torch.tensor(heaps.labels_).long()
paint = lab2rgb(heaps.cluster_centers_[None])[0]

fig, axes = plt.subplots(COLOURS, 13, figsize=(13, COLOURS * 1.0))
for c in range(COLOURS):
    members = np.flatnonzero(heaps.labels_ == c)
    axes[c, 0].imshow(paint[c][None, None])
    axes[c, 0].set_title(f"{c}: {len(members)} pictures", fontsize=8)
    for ax, i in zip(axes[c, 1:], members):
        ax.imshow(images[i])
    for ax in axes[c]:
        ax.axis("off")
plt.tight_layout(pad=0.2)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/15/es/output-13.png" alt="Las mariposas repartidas en ocho grupos por color. Cada fila muestra el color medio del grupo, cuántas imágenes tiene y doce de sus mariposas. En una foto de la última fila hay una regla." loading="lazy">

No hay grupo azul. Las mariposas azules son raras en esta colección, y la más brillante ha ido a parar con las de un marrón grisáceo, porque su borde negro arrastra la media.

Nos sirve. Queremos encargos que el modelo pueda distinguir, y estos se distinguen bien.

Apartamos una décima parte de las mariposas y no se la enseñamos nunca al modelo. Más adelante nos harán falta para comparar. Las demás entran dos veces, tal cual y reflejadas.

El paso de entrenamiento es el del ejemplo de la sección 2. Aparte de los detalles prácticos, cambian tres cosas. Una etiqueta de cada diez se sustituye por «nada», para que después funcione la guía.

Los momentos no tienen todos la misma probabilidad. Siguen la receta de Stable Diffusion 3, un número aleatorio con distribución normal que pasa por una sigmoide, y eso favorece los momentos intermedios. En los extremos hay poco que aprender, porque la imagen está casi lista o todavía no hay nada de ella.

Y junto al modelo va una copia cuyos pesos son la media móvil de los pesos del modelo (EMA en los artículos, `shadow` en nuestro código). Salta menos de un paso a otro, y será ella la que dibuje. El modelo recibe el tiempo en una escala de 0 a 1000, como el de Meta, y de ahí viene `1000 * t`.

```python
order = np.random.default_rng(SEED).permutation(len(images))
held, shown = order[: len(order) // 10], order[len(order) // 10 :]
mirrored = encode(images[:, :, ::-1].copy())
train_z = torch.cat([latents[shown], mirrored[shown]]).to(device)
train_y = torch.cat([label[shown], label[shown]]).to(device)
seen = shown[: len(held)]  # as many of the others, to compare
print("to learn from:", len(shown), "and their reflections; set aside:", len(held))


def flow_loss(model, z, y, t, eps):
    road = t[:, None, None, None]
    guess = model((1 - road) * z + road * eps, 1000 * t, y)
    return ((guess - (eps - z)) ** 2).mean(dim=(1, 2, 3))


@torch.no_grad()
def exam(model, rows):  # the same noise and the same moments every time
    z, y, scores = latents[rows].to(device), label[rows].to(device), []
    rng = torch.Generator(device).manual_seed(0)
    eps = torch.randn(z.shape, generator=rng, device=device)
    for t in [0.1, 0.3, 0.5, 0.7, 0.9]:
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            t = torch.full((len(z),), t, device=device)
            scores.append(flow_loss(model, z, y, t, eps).mean().item())
    return np.mean(scores)
```

<pre class="tfs-printed" markdown="0"><code>to learn from: 900 and their reflections; set aside: 100</code></pre>

```python
def step_rate(step, peak=3e-4, warmup=200):
    return peak * min(1, step / warmup)


def train(model, steps, album=None, marks=(), look=None, quiet=False, batch=64):
    all_z, all_y = album or (train_z, train_y)
    shadow = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    diary, losses, begun = [], [], time.time()
    for step in range(1, steps + 1):
        pick = torch.randint(len(all_z), (batch,), device=device)
        z, y = all_z[pick], all_y[pick].clone()
        y[torch.rand(batch, device=device) < 0.1] = COLOURS  # one in ten has no class
        t = torch.randn(batch, device=device).sigmoid()
        optimizer.param_groups[0]["lr"] = step_rate(step)
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            loss = flow_loss(model, z, y, t, torch.randn_like(z)).mean()
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        keep = min(0.9995, (1 + step) / (10 + step))  # a short memory at first
        with torch.no_grad():
            for slow, fast in zip(shadow.parameters(), model.parameters()):
                slow.lerp_(fast, 1 - keep)
        losses.append(loss.item())
        if step in marks:
            scores = [exam(shadow, seen), exam(shadow, held)]
            diary.append([step, np.mean(losses[-250:]), *scores])
            if look:
                look(shadow, step)
            minutes = (time.time() - begun) / 60
            if not quiet:
                print(f"step {step:6,}  loss {diary[-1][1]:.3f}  {minutes:4.1f} min")
    return shadow, pd.DataFrame(diary, columns=["step", "loss", "shown", "set aside"])
```

El camino de vuelta, del ruido a la mariposa, es el `walk_back` de la sección 2 con la guía añadida.

```python
@torch.no_grad()
def draw(model, noise, y, steps=50, guidance=2.0):
    z, times = noise.to(device), torch.linspace(1, 0, steps + 1).tolist()
    y = torch.as_tensor(y, device=device).expand(len(z))
    for now, after in zip(times[:-1], times[1:]):
        t = torch.full((len(z),), 1000 * now, device=device)
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            free = model(z, t, torch.full_like(y, COLOURS))
            v = free + guidance * (model(z, t, y) - free)
        z = z - (now - after) * v.float()
    return z
```

Primero, una pequeña discusión con el artículo. ¿Importan de verdad los ceros de adaLN-Zero? Entrenamos dos modelos recién creados, iguales en todo salvo en los valores iniciales de las capas de modulación y de la última capa, quinientos pasos cada uno.

```python
shape = (96, 2, 4) if SMOKE else (384, 12, 6)
trial = 20 if SMOKE else 500
every = range(trial // 10, trial + 1, trial // 10)
fig, ax = plt.subplots(figsize=(7, 3.4))
starts = [(True, "att", "gates start at zero"), (False, "data", "random start")]
for zero, color, name in starts:
    torch.manual_seed(SEED)
    model = start(DiT(*shape, classes=COLOURS), zero).to(device)
    _, diary = train(model, trial, marks=every, quiet=True)
    ax.plot(diary["step"], diary["set aside"], "o-", color=COLORS[color], label=name)
    final = diary["set aside"].iloc[-1]
    print(f"{name:20s} loss on the butterflies set aside: {final:.3f}")
ax.set_xlabel("step")
ax.set_ylabel("loss, butterflies set aside")
ax.legend(frameon=False)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>gates start at zero  loss on the butterflies set aside: 0.514
random start         loss on the butterflies set aside: 0.551</code></pre>

<img class="tfs-output" src="/assets/posts/arch/15/es/output-14.png" alt="Ceros y números aleatorios al empezar. Dos curvas de pérdida a lo largo de 500 pasos. Los ceros arrancan más despacio, alcanzan a los otros hacia el paso 200 y se quedan un poco por debajo." loading="lazy">

El modelo de los ceros sale perdiendo, porque al principio la mayor parte de la red está cerrada. Doscientos pasos después ya ha alcanzado al otro, y desde ahí va por delante.

Es una sola ejecución de cada uno, y no me fiaría de los últimos decimales. Pero los autores vieron algo parecido, a una escala mucho mayor, y allí la diferencia fue de casi seis puntos de FID.

Ahora, el entrenamiento largo, alrededor de media hora. Por el camino paramos unas cuantas veces y pedimos a la copia promediada ocho mariposas, una de cada color, siempre a partir del mismo ruido.

```python
rng = torch.Generator("cpu").manual_seed(1)
same_noise = torch.randn(8, 4, 32, 32, generator=rng)
same_colours = torch.arange(8) % COLOURS
diary_pictures = {}


def look(shadow, step):
    diary_pictures[step] = decode(draw(shadow, same_noise, same_colours, steps=25))


torch.manual_seed(SEED)
mine = start(DiT(*shape, classes=COLOURS)).to(device)
size = sum(p.numel() for p in mine.parameters())
print(f"{size / 1e6:.1f} million weights")
total = 40 if SMOKE else 5000
marks = [10, 40] if SMOKE else [250, 500, 1000, 2000, 3000, 4000, 5000]
mine, diary = train(mine, total, marks=marks, look=look)
```

<pre class="tfs-printed" markdown="0"><code>32.5 million weights
step    250  loss 1.139   1.4 min
step    500  loss 0.550   2.9 min
step  1,000  loss 0.478   5.7 min
step  2,000  loss 0.434  11.3 min
step  3,000  loss 0.409  16.8 min
step  4,000  loss 0.391  22.4 min
step  5,000  loss 0.373  28.0 min</code></pre>

```python
pages = list(diary_pictures)
titles = [f"step {s:,}" if k == 0 else "" for s in pages for k in range(8)]
show(np.concatenate(list(diary_pictures.values())), titles, columns=8, width=1.55)
```

<img class="tfs-output" src="/assets/posts/arch/15/es/output-15.png" alt="Ocho mariposas dibujadas en siete momentos del entrenamiento. De mosaicos tras 250 pasos a mariposas con venas y antenas tras 5000. Sobre la segunda, una mariposa pálida, cuelga una tira con marcas como las de una regla." loading="lazy">

A los 250 pasos parecen mariposas con las que ha jugado un gato. La red sabe que hay dos lados y que se parecen, y lo demás es un mosaico. Se ven los parches.

A los mil, el contorno está decidido. Después llegan los bordes de las alas, las venas, las antenas. Y como el ruido de cada columna es siempre el mismo, se puede seguir a una misma mariposa mientras mejora.

La segunda no ha tenido suerte. Sobre su cabeza cuelga una tira pálida con marcas, y la culpa no es de la red. En algunas fotos del museo hay una regla o una etiqueta. Busque la regla en la última fila de los ocho grupos por color. ¿Cómo va a saber la red que no son parte de la mariposa?

```python
fig, ax = plt.subplots(figsize=(7.5, 3.6))
for column, color in [("shown", "att"), ("set aside", "dec")]:
    ax.plot(diary["step"], diary[column], "o-", color=COLORS[color], label=column)
ax.set_xlabel("step")
ax.set_ylabel("loss, same noise, same moments")
ax.legend(frameon=False)
plt.show()
print(diary.round(3).to_string(index=False))
```

<img class="tfs-output" src="/assets/posts/arch/15/es/output-16.png" alt="La pérdida con las mariposas mostradas y con las apartadas. Al principio las dos curvas bajan juntas. Después la de las mostradas sigue bajando y la otra se aplana." loading="lazy">

<pre class="tfs-printed" markdown="0"><code> step  loss  shown  set aside
  250 1.139  0.634      0.609
  500 0.550  0.532      0.514
 1000 0.478  0.488      0.474
 2000 0.434  0.452      0.446
 3000 0.409  0.432      0.435
 4000 0.391  0.415      0.430
 5000 0.373  0.399      0.430</code></pre>

Durante los primeros tres mil pasos, lo que la red aprende de una mariposa sirve para todas. Después las curvas se separan.

La pérdida con las mariposas que ha visto sigue bajando, y con las otras casi se ha detenido. A partir de ahí la red aprende *estas* mariposas, y en la sección 3 ya vimos adónde lleva eso.

Con las apartadas la pérdida todavía no sube, así que cinco mil pasos están bien. Yo no iría mucho más lejos. (Las apartadas resultaron ser un poco más fáciles; fíjese en las pendientes más que en cuál de las curvas va por debajo.)

Los dibujos no avisan de ese cambio. Lo único que se ve es que son cada vez más bonitos.

```python
rng = torch.Generator("cpu").manual_seed(7)
fresh = torch.randn(8, 4, 32, 32, generator=rng)
rows, titles = [], []
for g in [2.0] if SMOKE else [1.0, 2.0, 4.0]:
    rows.append(decode(draw(mine, fresh, torch.arange(8) % COLOURS, guidance=g)))
    titles += [f"colour {c % COLOURS}, g = {g:.0f}" for c in range(8)]
show(np.concatenate(rows), titles, columns=8, width=1.55)
```

<img class="tfs-output" src="/assets/posts/arch/15/es/output-17.png" alt="Ocho colores con tres intensidades de guía. El mismo ruido en cada columna; con más guía, los colores se vuelven más fuertes." loading="lazy">

Se pide un color y se recibe. Sin guía ($$g = 1$$) es más o menos el pedido, y de vez en cuando una mariposa se deshace, como la última.

Con 2 las mariposas ya mantienen la forma. Con 4 los colores están demasiado saturados. Yo me quedaría con 2.

```python
counts = [1, 2] if SMOKE else [1, 2, 4, 8, 16, 50]
strip = [decode(draw(mine, fresh[:6], torch.arange(6) % COLOURS, steps=n)) for n in counts]
titles = [f"{n} step" + "s" * (n > 1) if k == 0 else "" for n in counts for k in range(6)]
show(np.concatenate(strip), titles, columns=12, width=1.1)
```

<img class="tfs-output" src="/assets/posts/arch/15/es/output-18.png" alt="Seis mariposas dibujadas en 1 a 50 pasos. Después de un paso están borrosas; con 16 apenas se distinguen de las de 50." loading="lazy">

Un solo paso, y ahí está otra vez el punto. Ahora tiene alas. Los fotógrafos del Smithsonian pusieron cada mariposa en el centro y con la cabeza hacia arriba, así que la media de todas las mariposas de un color es una mariposa desenfocada (con colores más fuertes de la cuenta, y eso es por la guía).

Con ocho pasos hay que mirar dos veces para ver qué falta, y con dieciséis ya casi no lo encuentro.

## 8. En busca de los originales
{: id="8-open-the-drawer"}

Entonces, ¿las dibujó o las recordó? Para cada dibujo buscamos la imagen más cercana de las que se usaron para entrenar.

Comparamos los latentes e incluimos las imágenes reflejadas. También buscamos la segunda más cercana, porque «cerca» por sí solo no dice nada. Dos mariposas blancas y lisas siempre están cerca una de otra.

Gu y sus colegas consideran copia un dibujo si su original más cercano está al menos tres veces más cerca que el segundo. Usaremos ese criterio.

```python
many = 16 if SMOKE else 200
rng = torch.Generator("cpu").manual_seed(11)
wishes = torch.randn(many, 4, 32, 32, generator=rng)
asked = torch.arange(many) % COLOURS
made = torch.cat([draw(mine, a, b) for a, b in zip(wishes.split(50), asked.split(50))])


def originals(z, book, rows):  # the two nearest; a mirror image is the same butterfly
    gaps = torch.cdist(z.flatten(1).float(), book.flatten(1).float())
    gaps = torch.stack(gaps.chunk(2, dim=1)).min(dim=0).values  # (drawings, butterflies)
    near = gaps.topk(2, largest=False)
    return near.values.cpu(), rows[near.indices[:, 0].cpu().numpy()]


gaps, source = originals(made, train_z, shown)
ratio = gaps[:, 0] / gaps[:, 1]
copies = (ratio < 1 / 3).float().mean()
print(f"copies by the one-third rule: {copies:.0%} of {many} drawings")
real_gaps, _ = originals(latents[held].to(device), train_z, shown)
real_ratio = real_gaps[:, 0] / real_gaps[:, 1]
copies = (real_ratio < 1 / 3).float().mean()
print(f"the same for real butterflies it never saw: {copies:.0%}")
print(f"nearest original, median distance: drawings {gaps[:, 0].median():.1f}", end=", ")
print(f"real butterflies {real_gaps[:, 0].median():.1f}")
```

<pre class="tfs-printed" markdown="0"><code>copies by the one-third rule: 0% of 200 drawings
the same for real butterflies it never saw: 0%
nearest original, median distance: drawings 36.6, real butterflies 37.2</code></pre>

```python
closest = ratio.argsort()
picks = closest[torch.linspace(0, many - 1, 8).long()]
top, bottom = decode(made[picks.to(device)]), images[source[picks.numpy()]]
titles = [f"drawn, ratio {ratio[i]:.2f}" for i in picks] + ["nearest original"] * 8
show(np.concatenate([top, bottom]), titles, columns=8, width=1.6)
```

<img class="tfs-output" src="/assets/posts/arch/15/es/output-19.png" alt="Ocho dibujos y el original más cercano a cada uno. La mayoría de las parejas comparte el tipo de ala y los colores, pero son mariposas distintas." loading="lazy">

Ni una copia. El original más cercano está tan lejos de un dibujo como de una mariposa real que la red nunca ha visto, y el segundo está apenas un poco más lejos (es el cociente que aparece sobre cada imagen, cercano a 1).

La primera pareja tiene el cociente más bajo de los doscientos dibujos que revisamos; si hubiera una copia, sería esta. Mírela, y mire las demás. En general se reconoce el parentesco, por el tipo de ala y a menudo también por la paleta, pero la mariposa es otra.

¿Y la red de Gu, que copiaba nueve veces de cada diez? Recorrió sus mil imágenes cuarenta mil veces.

La nuestra ha visto unas 350 veces cada una de sus novecientas mariposas, la mitad de las veces reflejada. Paramos mucho antes, nada más.

Ahora bien, una prueba que siempre responde «no hay copias» vale poco. Podría no verlas. Entrenemos entonces a propósito una red tramposa, `cheat` en el código. Todo lo demás es igual, pero solo tiene dieciséis mariposas para aprender.

```python
few = shown[:16]
book = torch.cat([latents[few], mirrored[few]]).to(device)
tags = torch.cat([label[few], label[few]]).to(device)
whose, growing = tags[torch.arange(len(wishes[:48])) % len(few)], {}


def catch(shadow, step):
    global source
    forged = draw(shadow, wishes[:48], whose, steps=25)
    gaps, source = originals(forged, book, few)
    copies = (gaps[:, 0] / gaps[:, 1] < 1 / 3).float().mean()
    print(f"step {step:5,}: copies {copies:4.0%} of {len(forged)} drawings")
    growing[step] = decode(forged[:8])


torch.manual_seed(SEED)
cheat = start(DiT(*shape, classes=COLOURS)).to(device)
marks = [10, 20] if SMOKE else [300, 600, 900, 1200, 1500]
_ = train(cheat, marks[-1], album=(book, tags), marks=marks, look=catch, quiet=True)
```

<pre class="tfs-printed" markdown="0"><code>step   300: copies   0% of 48 drawings
step   600: copies   6% of 48 drawings
step   900: copies  60% of 48 drawings
step 1,200: copies  81% of 48 drawings
step 1,500: copies 100% of 48 drawings</code></pre>

```python
stops = [marks[0], marks[1], marks[-1]]
rows = [growing[m] for m in stops] + [images[source[:8]]]
heads = [f"after {m} steps" for m in stops] + ["the original"]
titles = [head if k == 0 else "" for head in heads for k in range(8)]
show(np.concatenate(rows), titles, columns=8, width=1.55)
```

<img class="tfs-output" src="/assets/posts/arch/15/es/output-20.png" alt="La misma red con solo dieciséis mariposas para aprender. Tres filas de dibujos tras 300, 600 y 1500 pasos, y debajo, los originales más cercanos. Los últimos dibujos se ven iguales que los originales, hasta en el trozo de una etiqueta." loading="lazy">

A los 300 pasos todavía dibuja mariposas propias, toscas. A los 1500 no dibuja más que sus dieciséis originales, con cada mancha en su sitio y cada borde roto, hasta el trozo de etiqueta que hay sobre la última. Lo único que cambió es el tamaño de la colección, y la red vio cada mariposa unas seis mil veces.

El criterio de Gu es benévolo. A los 600 pasos encuentra unas pocas copias, y a simple vista yo encuentro bastantes más.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

Los dibujos de la tramposa son *mejores* que los de la honrada. Más nítidos, con venas más finas. Quien juzgue un modelo por sus imágenes más bonitas elegirá a la tramposa.
</div>

A los modelos grandes también les pasa. En 2023, Nicholas Carlini y sus colegas tomaron las 350 000 imágenes más repetidas en los datos de entrenamiento de Stable Diffusion, generaron 175 millones de imágenes a partir de sus descripciones y encontraron 109 que eran copias<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Referencia 11: Carlini, N., Hayes, J., Nasr, M., et al. (2023). Extracting training data from diffusion models. USENIX Security 2023.">11</a>]</sup>. Son muy pocas, y cada una de ellas era obra de alguien.

Si entrena con imágenes propias, que el modelo dibuje o recuerde depende de cuántas son, de cuántas veces las ve, de cuántas están repetidas y de lo grande que es el modelo.

Primero quite los duplicados. Después aparte una décima parte y vigile dónde se separan las dos curvas. Y antes de enseñar los resultados a nadie, busque los originales.

La mayoría no entrena desde cero. Lo normal es ajustar un modelo abierto con veinte imágenes propias, con LoRA o sin él. Entonces solo hay veinte originales que revisar, y eso lleva un minuto.

## 9. En Stable Diffusion 3 las palabras tienen pesos propios
{: id="9-stable-diffusion-3-gives-the-words-their-own-weights"}

Nuestro modelo conoce ocho colores y ni una palabra. Una clase es un número, y un número es fácil de entregar a una normalización de capa. «Una mariposa azul sobre una flor roja junto a una tetera de cristal» ya es otra cosa.

Si se comprime la frase en un solo vector, tarde o temprano saldrá una tetera azul, porque el vector guarda que había algo azul y algo rojo, y le cuesta guardar qué era qué.

El equipo de Stable Diffusion 3 usa la frase dos veces<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Referencia 12: Esser, P., Kulal, S., Blattmann, A., et al. (2024). Scaling rectified flow Transformers for high-resolution image synthesis. ICML 2024.">12</a>]</sup>. Un resumen corto va a las normalizaciones de capa junto con el tiempo, como la clase en DiT. La frase entera, token a token, va a la atención.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/es/text-light.png" width="760" alt="Lo que lee Stable Diffusion 3. Dos codificadores de texto CLIP y T5 leen el prompt. Los vectores resumen de los dos CLIP, de 768 y 1280 números, forman un vector de 2048 que se une al tiempo en la modulación. Los 77 vectores de tokens de los CLIP, rellenados con ceros hasta 4096 números, y los 77 vectores de T5, de 4096, forman una secuencia de 154 tokens que va a la atención" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/es/text-dark.png" width="760" alt="Lo que lee Stable Diffusion 3. Dos codificadores de texto CLIP y T5 leen el prompt. Los vectores resumen de los dos CLIP, de 768 y 1280 números, forman un vector de 2048 que se une al tiempo en la modulación. Los 77 vectores de tokens de los CLIP, rellenados con ceros hasta 4096 números, y los 77 vectores de T5, de 4096, forman una secuencia de 154 tokens que va a la atención" loading="lazy">

Tres codificadores leen el prompt, dos CLIP y un T5, y el T5, el mayor de todos, es prescindible. El modelo se entrenó con cada codificador apagado casi la mitad de las veces y sabe trabajar sin él.

A la gente las imágenes le parecieron igual de bonitas con T5 y sin él, pero sin él los textos escritos en ellas salían bastante peor. T5 sabe ortografía.

Ahora hay dos tipos de tokens en un mismo Transformer, palabras y parches, que se parecen tanto como una receta y un pastel. Por eso cada tipo tiene su propio juego de pesos, con sus normalizaciones, sus proyecciones, su MLP y su capa de modulación.

Solo se encuentran en un lugar. En la atención, las dos secuencias se ponen una a continuación de la otra, y cada parche puede mirar cada palabra, y cada palabra, cada parche.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/es/mmdit-light.png" width="760" alt="El bloque de Stable Diffusion 3. El texto y la imagen tienen cada uno sus normalizaciones de capa, sus proyecciones, su MLP y su modulación. Solo en la atención se unen las dos secuencias, y cada parche puede mirar cada palabra, y cada palabra, cada parche. Después se vuelven a separar" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/es/mmdit-dark.png" width="760" alt="El bloque de Stable Diffusion 3. El texto y la imagen tienen cada uno sus normalizaciones de capa, sus proyecciones, su MLP y su modulación. Solo en la atención se unen las dos secuencias, y cada parche puede mirar cada palabra, y cada palabra, cada parche. Después se vuelven a separar" loading="lazy">

Los autores lo llamaron MM-DiT, por multimodal. En código es nuestro bloque de DiT dos veces, una para el texto y otra para la imagen, con una sola atención compartida y con la normalización de consultas y claves de la [lección 6](https://modelsofmind.com/blog/2026/transformer-architectures-06-modern/).

Cuando los autores pasaron a imágenes grandes en media precisión, los productos escalares crecieron hasta que la pérdida se disparó. Esta normalización los mantiene a raya.

```python
class Stream(nn.Module):  # everything that belongs to one kind of token
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.norm_q = nn.RMSNorm(d // heads, eps=1e-6)
        self.norm_k = nn.RMSNorm(d // heads, eps=1e-6)
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.to_six = nn.Linear(d, 6 * d)

    def before(self, x, six):
        b, n, d = x.shape
        qkv = self.qkv(modulate(self.norm1(x), six[0], six[1]))
        q, k, v = qkv.view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        return self.norm_q(q), self.norm_k(k), v

    def after(self, x, six, mixed):
        x = x + six[2][:, None] * self.out(mixed.transpose(1, 2).flatten(2))
        h = self.fc1(modulate(self.norm2(x), six[3], six[4]))
        return x + six[5][:, None] * self.fc2(F.gelu(h, approximate="tanh"))


class MMDiTBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.patches, self.words = Stream(d, heads), Stream(d, heads)

    def forward(self, patches, words, c):
        six = [s.to_six(F.silu(c)).chunk(6, dim=-1) for s in (self.patches, self.words)]
        left = self.patches.before(patches, six[0])
        right = self.words.before(words, six[1])
        q, k, v = [torch.cat(pair, dim=2) for pair in zip(left, right)]  # the meeting
        mixed = F.scaled_dot_product_attention(q, k, v)
        n = patches.shape[1]
        patches = self.patches.after(patches, six[0], mixed[:, :, :n])
        return patches, self.words.after(words, six[1], mixed[:, :, n:])
```

Para descargar los pesos de Stable Diffusion 3 hay que rellenar un formulario. Comprobaremos el bloque de otra manera. Tomamos el de la biblioteca `diffusers` con pesos aleatorios, los copiamos en el nuestro y damos a los dos la misma entrada.

```python
from diffusers.models.attention import JointTransformerBlock

theirs = JointTransformerBlock(128, 4, 32, qk_norm="rms_norm").eval()
block = MMDiTBlock(128, 4).eval()
source, ours = theirs.state_dict(), {}
spelling = {
    "patches": ["norm1.linear", "attn.to_{}", "attn.to_out.0", "attn.norm_{}", "ff"],
    "words": ["norm1_context.linear", "attn.add_{}_proj", "attn.to_add_out"]
    + ["attn.norm_added_{}", "ff_context"],
}
for stream, (six, letter, out, norm, mlp) in spelling.items():
    for kind in ["weight", "bias"]:
        ours[f"{stream}.to_six.{kind}"] = source[f"{six}.{kind}"]
        qkv = [source[f"{letter.format(x)}.{kind}"] for x in "qkv"]
        ours[f"{stream}.qkv.{kind}"] = torch.cat(qkv)
        ours[f"{stream}.out.{kind}"] = source[f"{out}.{kind}"]
        ours[f"{stream}.fc1.{kind}"] = source[f"{mlp}.net.0.proj.{kind}"]
        ours[f"{stream}.fc2.{kind}"] = source[f"{mlp}.net.2.{kind}"]
    for x in "qk":
        ours[f"{stream}.norm_{x}.weight"] = source[f"{norm.format(x)}.weight"]
print(block.load_state_dict(ours))

torch.manual_seed(SEED)
patches, words, c = torch.randn(2, 64, 128), torch.randn(2, 20, 128), torch.randn(2, 128)
with torch.no_grad():
    a, b = block(patches, words, c)
    their_words, their_patches = theirs(patches, words, c)
print(f"patches differ by {(a - their_patches).abs().max():.0e}")
print(f"words differ by   {(b - their_words).abs().max():.0e}")
```

<pre class="tfs-printed" markdown="0"><code>&lt;All keys matched successfully&gt;
patches differ by 0e+00
words differ by   0e+00</code></pre>

Los tamaños siguen una sola regla. Un modelo de profundidad $$N$$ tiene $$N$$ bloques, $$N$$ cabezas y vectores de $$64N$$. Podemos contar los pesos del que se publicó en junio de 2024 y los del más grande que describe el artículo sin descargar ni un byte:

```python
for depth, name in [(24, "Stable Diffusion 3 Medium"), (38, "the largest in the paper")]:
    with torch.device("meta"):
        block = MMDiTBlock(64 * depth, depth)
    weights = depth * sum(p.numel() for p in block.parameters())
    print(f"{name}: width {64 * depth:,}, blocks weigh {weights / 1e9:.1f} billion")
```

<pre class="tfs-printed" markdown="0"><code>Stable Diffusion 3 Medium: width 1,536, blocks weigh 2.0 billion
the largest in the paper: width 2,432, blocks weigh 8.1 billion</code></pre>

Dos mil millones y ocho mil millones, como estaba anunciado. (El *billion* inglés son mil millones.)

El resto del artículo es un torneo enorme. Los autores entrenaron modelos con sesenta y una maneras de añadir ruido y elegir los momentos. A la antigua solo la superaron las líneas rectas con momentos elegidos de forma desigual, y ganó la variante que los toma sobre todo del centro.

Para imágenes grandes los momentos se desplazan hacia el ruido; para 1024×1024, con $$t' = 3t / (1 + 2t)$$. Los píxeles vecinos de una imagen grande dicen casi lo mismo, y hace falta más ruido para taparla.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/es/times-light.png" width="760" alt="Con qué momentos practica un modelo. El muestreo uniforme los toma todos por igual. Stable Diffusion 3 toma un número de una distribución normal y lo pasa por una sigmoide, así que los momentos intermedios son los más frecuentes. Con shift = 3, el valor que se usa a 1024 píxeles, la curva se acerca al ruido" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/es/times-dark.png" width="760" alt="Con qué momentos practica un modelo. El muestreo uniforme los toma todos por igual. Stable Diffusion 3 toma un número de una distribución normal y lo pasa por una sigmoide, así que los momentos intermedios son los más frecuentes. Con shift = 3, el valor que se usa a 1024 píxeles, la curva se acerca al ruido" loading="lazy">

## 10. FLUX.2 klein y quién atiende a qué palabra
{: id="10-flux2-klein-and-who-listens-to-which-word"}

Parte de los autores de Stable Diffusion 3 dejó Stability AI, fundó Black Forest Labs y siguió con la misma idea. Su modelo de imágenes más pequeño, FLUX.2 klein 4B, salió en enero de 2026 con licencia Apache 2.0, sin formularios, y cabe en nuestra T4.

Empieza con cinco bloques MM-DiT de pesos separados. Después, palabras y parches se juntan en una sola secuencia y pasan por otros veinte bloques con pesos comunes. Para entonces ya llevan bastante tiempo conviviendo.

Las palabras las lee Qwen3, un modelo de lenguaje como el que construimos en la [lección 6](https://modelsofmind.com/blog/2026/transformer-architectures-06-modern/). Este lector pesa tanto como el Transformer que dibuja, y los dos juntos no caben. Primero lo dejamos leer y guardamos sus vectores; después lo borramos de la memoria y cargamos el Transformer que dibuja.

El prompt se presenta como un mensaje de chat, porque así está acostumbrado Qwen3 a que le hablen, y se rellena hasta 64 tokens. Por cada uno de ellos, el Transformer que dibuja recibe 7680 números, las salidas de tres capas de Qwen3 puestas una junto a otra.

```python
del xl
torch.cuda.empty_cache()
KLEIN = "black-forest-labs/FLUX.2-klein-4B"
PROMPTS = {
    "teapot": "a blue butterfly on a red flower next to a glass teapot, morning light",
    "swapped": "a red butterfly on a blue flower next to a glass teapot, morning light",
    "paper": "a butterfly made of folded newspaper on a grey background, studio photo",
    "drawer": "a museum drawer of pinned butterflies, the label says LESSON 15",
    "count": "three yellow butterflies and one black butterfly on a white wall",
}
if not SMOKE:
    from diffusers import Flux2KleinPipeline

    half = torch.bfloat16
    reader = Flux2KleinPipeline.from_pretrained(
        KLEIN, transformer=None, vae=None, torch_dtype=half
    ).to(device)
    understood, tokens = {}, {}
    for name, prompt in PROMPTS.items():
        with torch.no_grad():
            understood[name] = reader.encode_prompt(prompt, max_sequence_length=64)[0]
        chat = reader.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = reader.tokenizer(chat, padding="max_length", max_length=64)["input_ids"]
        tokens[name] = [reader.tokenizer.decode([i]) for i in ids]
    print("what the painter gets:", tuple(understood["teapot"].shape))
    del reader
    torch.cuda.empty_cache()
    painter = Flux2KleinPipeline.from_pretrained(
        KLEIN, text_encoder=None, tokenizer=None, torch_dtype=half
    ).to(device)
    painter.set_progress_bar_config(disable=True)
    sizes = {name: p.numel() for name, p in painter.transformer.named_parameters()}
    desks = sum(n for name, n in sizes.items() if "modulation" in name)
    print(f"{sum(sizes.values()) / 1e9:.1f} billion weights", end=", ")
    print(f"{desks / sum(sizes.values()):.0%} in the mixing desks")
```

<pre class="tfs-printed" markdown="0"><code>what the painter gets: (1, 64, 7680)
3.9 billion weights, 4% in the mixing desks</code></pre>

```python
def paint(name, steps=4, seed=0):
    rng = torch.Generator("cpu").manual_seed(seed)
    embedded = understood[name].to(device)
    settings = {"height": 512, "width": 512, "guidance_scale": 1.0}
    settings["num_inference_steps"] = steps
    return painter(prompt_embeds=embedded, generator=rng, **settings).images[0]


if not SMOKE:
    begun = time.time()
    drawn = {name: paint(name) for name in PROMPTS if name != "count"}
    print(f"{(time.time() - begun) / len(drawn):.0f} s per picture")
    show(list(drawn.values()), list(drawn), columns=4, width=3.3)
```

<pre class="tfs-printed" markdown="0"><code>15 s per picture</code></pre>

<img class="tfs-output" src="/assets/posts/arch/15/es/output-21.png" alt="Cuatro imágenes de FLUX.2 klein. Una mariposa azul sobre una flor roja junto a una tetera de cristal, la misma escena con los dos colores intercambiados, una mariposa de papel de periódico y un cajón de museo con mariposas y una etiqueta que dice Lesson 15, tapada en parte por el tirador." loading="lazy">

Mariposa azul, flor roja. Se intercambian las dos palabras, y los colores cambian de sitio, mientras el jardín, la luz y la tetera siguen donde estaban, porque el ruido es el mismo.

Si se le pide, hace una mariposa doblando papel de periódico. También sabe escribir, y pasaremos por alto el tirador que ha atornillado justo encima de la etiqueta.

A este modelo le bastan cuatro pasos, porque lo entrenaron para eso. Tampoco necesita guía, que la biblioteca ignora en los modelos de este tipo, así que hay una sola ejecución de la red por paso. Esto es lo que hace con menos pasos y con más:

```python
if not SMOKE:
    counts = [1, 2, 3, 4, 8]
    strip = [paint("teapot", steps=n) for n in counts]
    show(strip, [f"{n} step" + "s" * (n > 1) for n in counts], columns=5, width=2.6)
```

<img class="tfs-output" src="/assets/posts/arch/15/es/output-22.png" alt="La imagen de la tetera con distinto número de pasos. Después de un paso está borrosa; después de cuatro está terminada." loading="lazy">

Con un solo paso la imagen está borrosa por la misma razón que el punto de la sección 2, solo que este punto ha estudiado mucho más. Sabe que aquí hay algo rojo y allá algo de cristal.

Ahora veamos el encuentro de palabras y parches. Cambiamos la función de atención de PyTorch por otra que hace lo mismo y anota quién miró a quién. Una imagen de 512×512 es aquí una cuadrícula de 32×32 parches, y de cada uno de esos 1024 obtenemos su atención a cada token del prompt.

```python
real_attention, notes = F.scaled_dot_product_attention, []


def noting(query, key, value, **rest):
    if query.shape[2] > 1024 and query.shape[1] == 24:  # words and patches together
        scores = query.float() @ key.float().transpose(-1, -2)
        weights = (scores / query.shape[-1] ** 0.5).softmax(-1).mean(1)[0]
        words = len(weights) - 1024  # the words come first
        notes.append(weights[words:, :words].cpu())
    return real_attention(query, key, value, **rest)


def word_maps(name):
    notes.clear()
    F.scaled_dot_product_attention = noting
    picture = paint(name)
    F.scaled_dot_product_attention = real_attention
    return picture, torch.stack(notes).mean(0)  # over blocks and steps
```

```python
if not SMOKE:
    heard = [" blue", " butterfly", " red", " flower", " glass", " light"]
    sky = LinearSegmentedColormap.from_list("sky", [COLORS["card"], COLORS["att"]])
    fig, axes = plt.subplots(2, 7, figsize=(13, 4.4))
    for row, name in zip(axes, ["teapot", "swapped"]):
        picture, maps = word_maps(name)
        row[0].imshow(picture)
        for ax, word in zip(row[1:], heard):
            ax.imshow(maps[:, tokens[name].index(word)].reshape(32, 32), cmap=sky)
            ax.set_title(word.strip(), fontsize=10)
    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout(pad=0.4)
    plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/15/es/output-23.png" alt="Qué parches atienden a qué palabra. Dos filas, una por prompt, con la imagen y un mapa para cada una de varias palabras. En la primera fila, blue corresponde a la mariposa; en la segunda, a la flor." loading="lazy">

Fíjese en la palabra `blue`, «azul». En la fila de arriba la atienden los parches de la mariposa; en la de abajo, los de la flor.

Es la misma palabra, y la frase ha decidido a quién pertenece. Un solo vector para todo el prompt no podía hacer eso. Como tokens separados, las palabras sí pueden.

O fíjese en `light`, «luz». No nombra ningún objeto, y aun así la atienden los parches del jardín del fondo y los del rincón soleado de abajo.

Un mapa de atención es solo una pista. Para saber si la imagen depende de una palabra, hay que cambiar la palabra. Para eso están las dos filas.

Ahora pidámosle tres mariposas amarillas y una negra, y contemos:

```python
if not SMOKE:
    strip = [paint("count", seed=s) for s in range(4)]
    show(strip, columns=4, width=3.3)
```

<img class="tfs-output" src="/assets/posts/arch/15/output-24.png" alt="Tres mariposas amarillas y una negra, pedidas cuatro veces. Solo la primera imagen tiene tres amarillas; las demás tienen dos." loading="lazy">

La primera está bien. En las otras tres hay dos amarillas y una negra, con una luz preciosa. El modelo ha oído cada palabra, pero no sabe contar.

## 11. Los Transformers de difusión en 2026
{: id="11-where-diffusion-transformers-are-in-2026"}

**Casi han ganado.** La mayoría de los mejores modelos abiertos de imágenes son Transformers entrenados con flow matching. Qwen-Image tiene 60 bloques de dos flujos y unos 20 mil millones de parámetros<sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Referencia 13: Wu, C., Li, J., Zhou, J., et al. (2025). Qwen-Image technical report. arXiv.">13</a>]</sup>; FLUX.2 dev tiene 32 mil millones<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Referencia 14: Black Forest Labs (2025–2026). FLUX.2, FLUX.2 klein and FLUX 3 Image Klein. Weights: FLUX.2-klein-4B, Apache 2.0.">14</a>]</sup>.

Ahora empiezan a encoger. FLUX 3 Image Klein, de octubre de 2026, se conforma con 5,6 mil millones y, según las pruebas de sus propios autores, supera al hermano mayor de nuestro klein, FLUX.2 klein 9B<sup class="cite">[<a href="#ref-14" id="cite-15" data-ref="14" aria-label="Referencia 14: Black Forest Labs (2025–2026). FLUX.2, FLUX.2 klein and FLUX 3 Image Klein. Weights: FLUX.2-klein-4B, Apache 2.0.">14</a>]</sup>. El video también se ha pasado a los Transformers.

Wan, por ejemplo, es un DiT con flow matching<sup class="cite">[<a href="#ref-15" id="cite-16" data-ref="15" aria-label="Referencia 15: Wan team (2025). Wan: open and advanced large-scale video generative models. arXiv.">15</a>]</sup>. Otros siguen un camino distinto. Emu3.5 dibuja como escribe un modelo de lenguaje, un token detrás de otro<sup class="cite">[<a href="#ref-16" id="cite-17" data-ref="16" aria-label="Referencia 16: Cui, Y., Chen, H., Deng, H., et al. (2025). Emu3.5: native multimodal models are world learners. arXiv.">16</a>]</sup>.

**Un flujo o dos.** Los pesos separados para las palabras salen caros, y no está claro que hagan falta en todos los bloques. FLUX prescinde de ellos después de unos pocos.

Z-Image, un modelo de Alibaba de 6 mil millones de parámetros, tiene al principio dos bloques pequeños solo para las palabras y otros dos solo para los parches, y luego todo pasa por treinta comunes, como en un modelo de lenguaje<sup class="cite">[<a href="#ref-17" id="cite-18" data-ref="17" aria-label="Referencia 17: Z-Image team (2025). Z-Image: an efficient image generation foundation model with single-stream diffusion Transformer. arXiv.">17</a>]</sup>. Su versión Turbo dibuja con 8 ejecuciones de la red.

**Menos pasos.** Cincuenta pasos son para quien tiene tiempo. Para los demás, un modelo grande enseña a una copia suya a dar pasos largos, lo que se llama destilación, y a FLUX.2 klein le bastan cuatro.

Ya ha visto qué pasa con uno solo si al modelo no lo han entrenado para ello.

**Empezar con ventaja.** La red dedica buena parte del entrenamiento a averiguar qué es una mariposa, y DINOv2, el de la lección 11, lo sabe desde hace años. REPA hace que los vectores internos de un DiT se parezcan a los de un modelo así, y entonces 400 mil pasos valen por siete millones<sup class="cite">[<a href="#ref-18" id="cite-19" data-ref="18" aria-label="Referencia 18: Yu, S., Kwak, S., Jang, H., et al. (2024). Representation alignment for generation: training diffusion Transformers is easier than you think. ICLR 2025.">18</a>]</sup>.

Los autocodificadores de representaciones van más lejos, prescinden del compresor de la sección 1 y aplican la difusión a los propios vectores de DINOv2. Sin ninguna guía, eso da un FID de 1,51 en ImageNet<sup class="cite">[<a href="#ref-19" id="cite-20" data-ref="19" aria-label="Referencia 19: Zheng, B., Ma, N., Tong, S., &amp; Xie, S. (2025). Diffusion Transformers with representation autoencoders. ICLR 2026.">19</a>]</sup>. DiT tenía 9,62.

**Licencias.** Los pesos de DiT y FLUX.2 dev son para uso no comercial. Stable Diffusion 3.5 es gratis si sus ingresos anuales no llegan a un millón de dólares; FLUX 3 Image Klein, si no llegan a cinco.

FLUX.2 klein 4B, Qwen-Image y Z-Image tienen licencia Apache 2.0. Si va a construir algo, empiece por ellos.

El pasaporte de DiT:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/es/passport-light.png" width="760" alt="Pasaporte de DiT-XL/2. Lo publicaron en diciembre de 2022 William Peebles, de la Universidad de California en Berkeley, y Saining Xie, de la Universidad de Nueva York, con pesos CC BY-NC 4.0. Un codificador Transformer de 28 bloques de ancho 1152 y 675 millones de parámetros. Entran un latente ruidoso de 4 por 32 por 32, un tiempo y una de las 1000 clases de ImageNet. Salen el ruido y la varianza del paso. Sirve para imágenes de una clase conocida; no sirve para prompts con palabras" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/es/passport-dark.png" width="760" alt="Pasaporte de DiT-XL/2. Lo publicaron en diciembre de 2022 William Peebles, de la Universidad de California en Berkeley, y Saining Xie, de la Universidad de Nueva York, con pesos CC BY-NC 4.0. Un codificador Transformer de 28 bloques de ancho 1152 y 675 millones de parámetros. Entran un latente ruidoso de 4 por 32 por 32, un tiempo y una de las 1000 clases de ImageNet. Salen el ruido y la varianza del paso. Sirve para imágenes de una clase conocida; no sirve para prompts con palabras" loading="lazy">

El curso está completo. En la lección 1, un Transformer adivinaba la palabra que había debajo de una máscara.

Catorce lecciones después recibe una imagen entera cubierta de ruido y adivina qué había debajo. Si lo piensa, es el mismo juego, con la máscara extendida en una capa fina sobre toda la imagen.

## Fuentes
{: id="references"}

1. {:#ref-1} Peebles, W., & Xie, S. (2022). [Scalable diffusion models with Transformers](https://arxiv.org/abs/2212.09748). *ICCV 2023*. Código: [facebookresearch/DiT](https://github.com/facebookresearch/DiT); pesos: [facebook/DiT-XL-2-256](https://huggingface.co/facebook/DiT-XL-2-256), CC BY-NC 4.0. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Smithsonian Open Access, mariposas y polillas, CC0: [ceyda/smithsonian_butterflies](https://huggingface.co/datasets/ceyda/smithsonian_butterflies) y su [subconjunto sin fondo](https://huggingface.co/datasets/huggan/smithsonian_butterflies_subset). <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2021). [High-resolution image synthesis with latent diffusion models](https://arxiv.org/abs/2112.10752). *CVPR 2022*. Autocodificador: [stabilityai/sd-vae-ft-ema](https://huggingface.co/stabilityai/sd-vae-ft-ema), MIT. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Fay, T. H. (1989). [The butterfly curve](https://doi.org/10.2307/2325155). *American Mathematical Monthly*, 96(5), 442–443. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2022). [Flow matching for generative modeling](https://arxiv.org/abs/2210.02747). *ICLR 2023*. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Liu, X., Gong, C., & Liu, Q. (2022). [Flow straight and fast: learning to generate and transfer data with rectified flow](https://arxiv.org/abs/2209.03003). *ICLR 2023*. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Gu, X., Du, C., Pang, T., Li, C., Lin, M., & Wang, Y. (2023). [On memorization in diffusion models](https://arxiv.org/abs/2310.02664). *TMLR 2025*. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Ho, J., Jain, A., & Abbeel, P. (2020). [Denoising diffusion probabilistic models](https://arxiv.org/abs/2006.11239). *NeurIPS 2020*. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Song, J., Meng, C., & Ermon, S. (2020). [Denoising diffusion implicit models](https://arxiv.org/abs/2010.02502). *ICLR 2021*. <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Ho, J., & Salimans, T. (2022). [Classifier-free diffusion guidance](https://arxiv.org/abs/2207.12598). *arXiv*. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Carlini, N., Hayes, J., Nasr, M., et al. (2023). [Extracting training data from diffusion models](https://arxiv.org/abs/2301.13188). *USENIX Security 2023*. <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Esser, P., Kulal, S., Blattmann, A., et al. (2024). [Scaling rectified flow Transformers for high-resolution image synthesis](https://arxiv.org/abs/2403.03206). *ICML 2024*. <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Wu, C., Li, J., Zhou, J., et al. (2025). [Qwen-Image technical report](https://arxiv.org/abs/2508.02324). *arXiv*. <a class="ref-back" href="#cite-13" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Black Forest Labs (2025–2026). [FLUX.2](https://bfl.ai/blog/flux-2), [FLUX.2 klein](https://bfl.ai/blog/flux2-klein-towards-interactive-visual-intelligence) y [FLUX 3 Image Klein](https://bfl.ai/blog/flux-3-image-klein). Pesos: [FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), Apache 2.0. <a class="ref-back" href="#cite-14" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Wan team (2025). [Wan: open and advanced large-scale video generative models](https://arxiv.org/abs/2503.20314). *arXiv*. <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Cui, Y., Chen, H., Deng, H., et al. (2025). [Emu3.5: native multimodal models are world learners](https://arxiv.org/abs/2510.26583). *arXiv*. <a class="ref-back" href="#cite-17" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Z-Image team (2025). [Z-Image: an efficient image generation foundation model with single-stream diffusion Transformer](https://arxiv.org/abs/2511.22699). *arXiv*. <a class="ref-back" href="#cite-18" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Yu, S., Kwak, S., Jang, H., et al. (2024). [Representation alignment for generation: training diffusion Transformers is easier than you think](https://arxiv.org/abs/2410.06940). *ICLR 2025*. <a class="ref-back" href="#cite-19" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} Zheng, B., Ma, N., Tong, S., & Xie, S. (2025). [Diffusion Transformers with representation autoencoders](https://arxiv.org/abs/2510.11690). *ICLR 2026*. <a class="ref-back" href="#cite-20" aria-label="Volver al texto">&#8617;</a>
20. {:#ref-20} Albergo, M. S., & Vanden-Eijnden, E. (2022). [Building normalizing flows with stochastic interpolants](https://arxiv.org/abs/2209.15571). *ICLR 2023*.
{: .tfs-refs}

{% endraw %}
