---
layout: post
lang: es
permalink: /es/blog/2026/transformer-architectures-10-mamba/
title: "Mamba se las arregla sin atención"
date: 2026-10-19 19:00:00
last_updated: 2026-11-10
description: "Un modelo recurrente que se entrena en paralelo y lee con un estado de tamaño fijo. Mamba y Mamba-2 desde cero, lo que recuerdan y lo que se les escapa."
tags: [transformer-architectures, mamba, state-space-models, ssm, selective-scan, mamba-2, hybrids, llm]
categories: machine-learning
thumbnail: /assets/posts/arch/10/es/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/10/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Arquitecturas Transformer, de BERT a la difusión</strong> · lección 10 de 15 · <a href="/teaching/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-10-mamba-and-hybrids">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a10_mamba.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">código en GitHub</a></p>

Todo lo que hemos construido en este curso paga la misma cuenta. La atención guarda cada token que ha leído, en todas las capas y mientras dure la conversación (lección 8), y compara cada token nuevo con todos los anteriores (lección 9).

La cuenta crece con el texto, y los trucos de las tres últimas lecciones solo consiguen que crezca más despacio.

Una red recurrente no paga esa cuenta. Lee un token, actualiza un estado de tamaño fijo y olvida el token, de modo que el número un millón le cuesta lo mismo que el primero. Lo malo es que las redes recurrentes perdieron frente a los Transformers por buenas razones. Se entrenan token a token, y su estado olvida lo importante con la misma facilidad que lo que no importa.

En diciembre de 2023 Albert Gu y Tri Dao, el mismo Tri Dao de FlashAttention, publicaron *Mamba*, un modelo recurrente que resuelve los dos problemas. Se entrena en paralelo, como un Transformer, y su estado decide, token a token, qué conserva y qué olvida.

La idea viene de un lugar inesperado, la teoría de control, y de sus *modelos de espacio de estados*. En ese lenguaje se formula el filtro de Kalman, que ayudó a guiar las naves Apolo hasta la Luna.

En esta lección desmontamos Mamba con los pesos reales de mamba-130m. Veremos de qué ecuación parte, cómo esa ecuación continua se convierte en una capa, qué decide recordar el modelo en una frase real, cómo un barrido (scan) calcula en paralelo una recurrencia y cómo se genera texto con un estado que nunca crece.

Después veremos qué se pierde con un estado fijo y qué lugar ocupa Mamba en los modelos híbridos actuales, y entrenaremos desde cero dos modelos pequeños para ver qué se gana con la selectividad.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/10/es/hero-light.png" width="760" alt="La atención guarda todos los tokens; Mamba, un solo estado. Los mismos ocho tokens leídos de las dos maneras. La atención conserva una clave y un valor por token, y su caché crece con cada token y no encoge nunca. Mamba escribe todos los tokens en un único estado de tamaño fijo, 1536 canales de 16 números por capa en mamba-130m, que ocupa lo mismo después de ocho tokens que después de ocho millones" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/10/es/hero-dark.png" width="760" alt="La atención guarda todos los tokens; Mamba, un solo estado. Los mismos ocho tokens leídos de las dos maneras. La atención conserva una clave y un valor por token, y su caché crece con cada token y no encoge nunca. Mamba escribe todos los tokens en un único estado de tamaño fijo, 1536 canales de 16 números por capa en mamba-130m, que ocupa lo mismo después de ocho tokens que después de ocho millones" loading="lazy">

**Qué vamos a hacer**

1. Escribir un modelo de espacio de estados a partir de su ecuación diferencial y convertirlo en una capa, con discretización exacta y aproximada.
2. Volverlo selectivo, como hace Mamba, y escribir el bloque entero desde cero; cargar en él mamba-130m y comprobar que coincide con Hugging Face.
3. Ver qué escribe en su estado el modelo entrenado y durante cuánto tiempo recuerda cada canal.
4. Escribir el barrido de dos maneras, como un bucle y en paralelo, generar texto con un estado de tamaño fijo y comparar lo que ocupa con la caché de un Transformer, que no deja de crecer.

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
import json
import math
import time

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoTokenizer

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Un estado que no crece
{: id="1-a-state-that-doesnt-grow"}

Un *modelo de espacio de estados* describe un sistema con un vector de números, su estado $$h(t) \in \mathbb{R}^N$$, que cambia con el tiempo por efecto de una entrada $$x(t)$$ y produce una salida $$y(t)$$:

$$h'(t) = A\,h(t) + B\,x(t), \qquad y(t) = C\,h(t).$$

La primera ecuación dice cómo se mueve el estado. $$A$$ ($$N \times N$$) describe cómo evolucionaría por su cuenta, y $$B$$ ($$N \times 1$$), cómo lo empuja la entrada.

La segunda dice qué leemos de él. Rudolf Kálmán hizo de esta formulación el lenguaje de la teoría de control en 1960, y desde entonces se usa en pilotos automáticos, receptores de teléfono y naves espaciales.

Para un modelo de secuencias lo útil es una $$A$$ diagonal con valores negativos $$a_1, \dots, a_N$$. Las ecuaciones se separan entonces en $$N$$ independientes, y cada una es un *integrador con fugas*:

$$h_n'(t) = a_n\,h_n(t) + b_n\,x(t).$$

Imagine un balde con un agujero. La entrada echa agua y por el agujero se escapa, en cada unidad de tiempo, una fracción $$\lvert a_n \rvert$$ de lo que haya dentro. Sin entrada, el nivel baja como $$e^{a_n t}$$. Un balde de agujero pequeño, con $$a_n$$ casi cero, conserva el agua mucho tiempo; uno de agujero grande se olvida de ella enseguida. Un estado de $$N$$ baldes con agujeros de distintos tamaños lleva un registro de la entrada en $$N$$ escalas de tiempo, de lo reciente a lo lejano, y $$C$$ mezcla los niveles para dar la salida.

Aquí hay cuatro baldes así. Reciben un chorro breve en $$t = 1$$ y un caudal constante entre $$t = 4$$ y $$6$$; las curvas son la solución exacta de cada ecuación.

```python
t = np.linspace(0, 10, 1001)
splash = (np.abs(t - 1) < 0.05) * 10.0  # a short burst whose total is 1
stream = ((t > 4) & (t < 6)) * 1.0
dt = t[1] - t[0]

fig, ax = plt.subplots(figsize=(7.4, 3.4))
colors = [COLORS["enc"], COLORS["att"], COLORS["data"], COLORS["dec"]]
for a, color in zip([-0.125, -0.25, -0.5, -1.0], colors):  # four holes, small to large
    level = np.zeros_like(t)
    for i in range(1, len(t)):  # exact step of h' = a h + x for constant x over dt
        x = splash[i - 1] + stream[i - 1]
        level[i] = level[i - 1] * math.exp(a * dt) + (math.exp(a * dt) - 1) / a * x
    ax.plot(t, level, color=color, linewidth=2, label=f"a = {a:g}")
ax.fill_between(t, 0, stream * 0.15, color=COLORS["line"], alpha=0.4, label="input")
ax.set_xlabel("time")
ax.set_ylabel("state")
ax.set_title("Four leaky buckets: the same input, four memories")
ax.legend(frameon=False, fontsize=9)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/10/es/output-01.png" alt="El balde de agujero más pequeño es el que más recuerda. Nivel de cuatro baldes con la misma entrada, un chorro en el instante 1 y un caudal de 4 a 6: con a = −0,125, la curva verde, el nivel baja despacio y llega más alto; con a = −1, la roja, casi se vacía antes de que empiece el caudal" loading="lazy">

El balde de agujero más pequeño todavía guarda buena parte del chorro cuando llega el caudal. El de agujero más grande pierde casi dos tercios en una sola unidad de tiempo, llega al caudal casi vacío y solo registra el presente. Una capa de espacio de estados está hecha de ese abanico de memorias.

## 2. De la ecuación a la capa
{: id="2-from-an-equation-to-a-layer"}

Un texto no transcurre en tiempo continuo; llega token a token. Para convertir la ecuación en una capa suponemos que la entrada se mantiene constante durante un tiempo breve $$\Delta$$, el *paso*, y resolvemos la ecuación exactamente en ese intervalo. En el procesamiento de señales esto se llama *retención de orden cero* (zero-order hold), y con una $$A$$ diagonal da, canal por canal,

$$h_t = \bar a\, h_{t-1} + \bar b\, x_t,$$

donde

$$\bar a = e^{\Delta a}, \qquad \bar b = \frac{e^{\Delta a} - 1}{a}\, b.$$

$$\bar a$$ es la fracción del estado que sobrevive a un paso, siempre entre 0 y 1, porque $$a < 0$$. El modelo de espacio de estados se ha vuelto una recurrencia lineal, una RNN sin ninguna función no lineal dentro del bucle. Gracias a eso, en la sección 6 podremos calcularla en paralelo.

El código de Mamba toma un atajo para $$\bar b$$. Con $$\Delta a$$ pequeño, $$e^{\Delta a} - 1 \approx \Delta a$$, así que $$\bar b \approx \Delta\, b$$, el paso de Euler. ¿Es una aproximación muy burda? El cociente entre los dos es $$(e^{\Delta a} - 1)/(\Delta a)$$ y depende solo del producto $$\Delta a$$:

```python
for product in [0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0]:
    exact_over_euler = (1 - math.exp(-product)) / product
    print(f"|Δa| = {product:<5}  exact b̄ / Euler b̄ = {exact_over_euler:.3f}")
```

<pre class="tfs-printed" markdown="0"><code>|Δa| = 0.001  exact b̄ / Euler b̄ = 1.000
|Δa| = 0.01   exact b̄ / Euler b̄ = 0.995
|Δa| = 0.1    exact b̄ / Euler b̄ = 0.952
|Δa| = 0.5    exact b̄ / Euler b̄ = 0.787
|Δa| = 1.0    exact b̄ / Euler b̄ = 0.632
|Δa| = 2.0    exact b̄ / Euler b̄ = 0.432
|Δa| = 5.0    exact b̄ / Euler b̄ = 0.199</code></pre>

Cuando el paso es pequeño frente a la escala de tiempo del canal, los dos coinciden; cuando es grande, el de Euler exagera el peso de la entrada. En la sección 5 mediremos en qué régimen trabaja el modelo entrenado.

Un modelo con $$A$$, $$B$$, $$C$$ y $$\Delta$$ fijos es *lineal e invariante en el tiempo*, es decir, trata igual a todos los tokens.

S4, el modelo de Gu, Goel y Ré que abrió esta línea de trabajo en 2021, era de este tipo y aprovechaba esa rigidez. Una recurrencia invariante en el tiempo es una convolución con un núcleo fijo, y las convoluciones largas se calculan deprisa con la FFT.

S4 batió récords en Long Range Arena, un benchmark con secuencias de hasta 16 mil elementos en el que los Transformers de su época daban malos resultados. En lenguaje, en cambio, se quedaba atrás, y los baldes explican por qué. Por un agujero fijo, la palabra importante se escapa al mismo ritmo que la de relleno.

## 3. La selectividad
{: id="3-selectivity"}

El cambio de Mamba cabe en una frase: $$\Delta$$, $$B$$ y $$C$$ pasan a ser funciones del token actual. Cada token decide entonces, con su propio $$\Delta_t$$, cuánto se conserva del estado y cuánto de sí mismo se escribe:

$$h_t = e^{\Delta_t a}\, h_{t-1} + \Delta_t\, b_t\, x_t, \qquad y_t = c_t^{\top} h_t.$$

El paso $$\Delta_t$$ funciona como una compuerta. Un $$\Delta_t$$ grande lleva $$e^{\Delta_t a}$$ hacia 0 y multiplica la entrada del token, con lo que el estado se borra y el token queda escrito. Con un $$\Delta_t$$ casi nulo el estado sigue como estaba y el token pasa sin dejar rastro.

Gu y Dao lo llaman *selectividad* y muestran para qué sirve con una tarea de juguete, la *copia selectiva*, que consiste en recordar los tokens de color esparcidos entre tokens de ruido y repetirlos al final.

Un modelo invariante en el tiempo no puede resolverla, porque no distingue un token de color del ruido. Uno selectivo sí, porque a los tokens de ruido les da un $$\Delta$$ casi nulo. En la sección 11 entrenaremos uno de cada clase para comprobarlo.

La selectividad tiene un precio. La recurrencia ya no es una convolución fija y el truco de S4 con la FFT se pierde. Mamba lo compensa con un barrido, que veremos en la sección 6, y con un kernel de GPU escrito para él.

## 4. El bloque de Mamba
{: id="4-the-mamba-block"}

El modelo selectivo de espacio de estados es el centro de un bloque que lleva además una convolución corta y una compuerta. Para una secuencia de $$L$$ vectores de ancho $$D$$, el bloque hace esto:

1. `in_proj` ensancha cada vector hasta $$2E$$, con $$E = 2D$$, y lo parte en un flujo $$u$$ y una compuerta $$z$$.
2. `conv1d` mezcla cada canal de $$u$$ con sus tres vecinos anteriores, una convolución causal de ancho 4, y después aplica SiLU. Así el modelo de espacio de estados dispone de un poco de contexto local para calcular $$\Delta$$, $$B$$ y $$C$$.
3. `x_proj` calcula, a partir de cada $$u_t$$, una semilla de rango bajo para $$\Delta_t$$ (rango $$R$$) y los vectores $$b_t$$ y $$c_t$$, de $$N$$ números cada uno, comunes a los $$E$$ canales.
4. `dt_proj` amplía la semilla a un paso por canal, y una softplus mantiene positivos los pasos.
5. El barrido selectivo recorre $$E$$ canales independientes, cada uno con un estado de $$N$$ números, y suma una conexión directa $$D \odot u$$.
6. La salida se multiplica por $$\mathrm{SiLU}(z)$$, la compuerta, y `out_proj` la devuelve al ancho $$D$$.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/10/es/block-light.png" width="760" alt="Un bloque de mamba-130m con la forma de cada tensor. La entrada, L × 768, pasa por in_proj, que la ensancha hasta L × 3072 y la parte en un flujo u y una compuerta z, de L × 1536 cada uno. El flujo atraviesa una convolución causal de ancho 4 y SiLU. De ahí x_proj saca, por token, una semilla de 48 números para el paso y B y C, de 16 cada uno; dt_proj y softplus dan un paso Δ a cada uno de los 1536 canales. El barrido selectivo recorre los 1536 canales, con un estado de 16 números, A (1536 × 16) y la conexión directa D. Su salida se multiplica por la SiLU de la compuerta, y out_proj la devuelve a L × 768" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/10/es/block-dark.png" width="760" alt="Un bloque de mamba-130m con la forma de cada tensor. La entrada, L × 768, pasa por in_proj, que la ensancha hasta L × 3072 y la parte en un flujo u y una compuerta z, de L × 1536 cada uno. El flujo atraviesa una convolución causal de ancho 4 y SiLU. De ahí x_proj saca, por token, una semilla de 48 números para el paso y B y C, de 16 cada uno; dt_proj y softplus dan un paso Δ a cada uno de los 1536 canales. El barrido selectivo recorre los 1536 canales, con un estado de 16 números, A (1536 × 16) y la conexión directa D. Su salida se multiplica por la SiLU de la compuerta, y out_proj la devuelve a L × 768" loading="lazy">

La matriz $$A$$ se guarda como `A_log`, con $$a = -e^{A_{\log}}$$, y así todos sus valores siguen siendo negativos haga lo que haga el entrenamiento. En mamba-130m $$D = 768$$, $$E = 1536$$, $$N = 16$$ y $$R = 48$$. Son 24 bloques como este, sin atención ni MLP entre ellos, porque el bloque es la capa entera.

```python
REPO = "state-spaces/mamba-130m-hf"
mamba_config = json.load(open(hf_hub_download(REPO, "config.json")))
for key in [
    "hidden_size",
    "intermediate_size",
    "state_size",
    "time_step_rank",
    "conv_kernel",
    "num_hidden_layers",
    "vocab_size",
]:
    print(f"{key:18} {mamba_config[key]}")
```

<pre class="tfs-printed" markdown="0"><code>hidden_size        768
intermediate_size  1536
state_size         16
time_step_rank     48
conv_kernel        4
num_hidden_layers  24
vocab_size         50280</code></pre>

Escribiremos el barrido de dos maneras. `Mixer` guarda en un atributo la que va a usar, para que podamos cambiarla. Aquí está la primera, el bucle, que es la definición misma: la recurrencia avanza de paso en paso, para todos los canales y los $$N$$ números del estado a la vez. La versión en paralelo llegará en la sección 6.

```python
def scan_loop(decay, write, c):
    # decay, write: (batch, channels, L, N); c: (batch, L, N) -> y: (batch, channels, L)
    h = torch.zeros(decay.shape[0], decay.shape[1], decay.shape[3], device=decay.device)
    ys = []
    for t in range(decay.shape[2]):
        h = decay[:, :, t] * h + write[:, :, t]
        ys.append((h * c[:, None, t]).sum(-1))
    return torch.stack(ys, dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x32.to(x.dtype)
```

```python
class Mixer(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, e = c["hidden_size"], c["intermediate_size"]
        self.n, self.rank = c["state_size"], c["time_step_rank"]
        k = c["conv_kernel"]
        self.in_proj = nn.Linear(d, 2 * e, bias=c["use_bias"])
        self.conv1d = nn.Conv1d(e, e, k, groups=e, padding=k - 1, bias=c["use_conv_bias"])
        self.x_proj = nn.Linear(e, self.rank + 2 * self.n, bias=False)
        self.dt_proj = nn.Linear(self.rank, e, bias=True)
        self.A_log = nn.Parameter(torch.zeros(e, self.n))
        self.D = nn.Parameter(torch.ones(e))
        self.out_proj = nn.Linear(e, d, bias=c["use_bias"])
        self.scan = scan_loop
        self.keep = False  # section 5 reads the steps
        self.steps = None

    def forward(self, x):
        L = x.shape[1]
        u, gate = self.in_proj(x).transpose(1, 2).chunk(2, dim=1)  # (batch, E, L) each
        u = F.silu(self.conv1d(u)[..., :L])
        seed, b, c = self.x_proj(u.transpose(1, 2)).split(
            [self.rank, self.n, self.n], dim=-1
        )
        step = F.softplus(self.dt_proj(seed)).transpose(1, 2)  # (batch, E, L)
        if self.keep:
            self.steps = step.detach()
        a = -torch.exp(self.A_log.float())  # (E, N), every entry negative
        decay = torch.exp(step[..., None] * a[:, None, :])  # (batch, E, L, N)
        write = step[..., None] * b[:, None].float() * u[..., None].float()
        y = self.scan(decay, write, c.float()).to(u.dtype)
        y = y + u * self.D[None, :, None]
        y = y * F.silu(gate)
        return self.out_proj(y.transpose(1, 2))
```

```python
class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm = RMSNorm(c["hidden_size"], c["layer_norm_epsilon"])
        self.mixer = Mixer(c)

    def forward(self, x):
        return x + self.mixer(self.norm(x))


class Mamba(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embeddings = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.layers = nn.ModuleList([Block(c) for _ in range(c["num_hidden_layers"])])
        self.norm_f = RMSNorm(c["hidden_size"], c["layer_norm_epsilon"])
        self.lm_head = nn.Linear(c["hidden_size"], c["vocab_size"], bias=False)

    def forward(self, ids):
        x = self.embeddings(ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.norm_f(x)).float()
```

¿En qué se van los parámetros de un bloque? Los contamos a partir de la clase:

```python
block = Block(mamba_config)
rows = []
for name, p in block.mixer.named_parameters():
    rows.append(
        {
            "part": name,
            "shape": " × ".join(str(s) for s in p.shape),
            "parameters": p.numel(),
        }
    )
parts = pd.DataFrame(rows)
parts["share"] = parts.parameters / parts.parameters.sum()
table(parts, digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">part</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">shape</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">parameters</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">share</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A_log</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1536 × 16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24,576</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.007</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">D</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1536</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,536</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">in_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3072 × 768</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,359,296</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.626</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">conv1d.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1536 × 1 × 4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6,144</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.002</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">conv1d.bias</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1536</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,536</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">x_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">80 × 1536</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">122,880</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.033</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">dt_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1536 × 48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">73,728</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.020</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">dt_proj.bias</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1536</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,536</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">out_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">768 × 1536</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,179,648</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.313</td></tr></tbody></table></div>

Las dos proyecciones, la de entrada y la de salida, se llevan casi todo, como las dos matrices del MLP en un Transformer. El modelo de espacio de estados en sí, con $$A$$, $$D$$, la convolución y las proyecciones del paso, es una fracción pequeña. El trabajo de Mamba lo hacen unos ciento cincuenta números por canal que actúan a lo largo del tiempo.

Ahora los pesos. El modelo de la biblioteca se ejecuta aquí en el mismo proceso, porque con 130 millones de parámetros caben dos copias en cualquier parte. La ejecución de prueba (smoke run) usa un modelo pequeño de la misma clase, con pesos aleatorios.

```python
from transformers import MambaConfig, MambaForCausalLM

if SMOKE:
    small = MambaConfig(
        vocab_size=mamba_config["vocab_size"],
        hidden_size=64,
        intermediate_size=128,
        state_size=8,
        time_step_rank=4,
        num_hidden_layers=2,
    )
    torch.manual_seed(0)
    reference = MambaForCausalLM(small).eval()
    mamba_config = small.to_dict()
    state = {k.removeprefix("backbone."): v for k, v in reference.state_dict().items()}
else:
    reference = MambaForCausalLM.from_pretrained(REPO, dtype=torch.float32).eval()
    state = load_file(hf_hub_download(REPO, "model.safetensors"))
    state = {k.removeprefix("backbone."): v for k, v in state.items()}
state.setdefault("lm_head.weight", state["embeddings.weight"])  # tied to the embeddings
mamba = Mamba(mamba_config)
mamba.load_state_dict(state, strict=True)
mamba.eval()

tok = AutoTokenizer.from_pretrained(REPO)


def tokens_of(ids):
    return [tok.decode([i]) for i in ids[0]]


sentence = (
    "In December 1911 Roald Amundsen reached the South Pole with four men and fifty-two "
    "dogs; Robert Falcon Scott arrived thirty-four days later and found a Norwegian tent."
)
ids = tok(sentence, return_tensors="pt").input_ids
with torch.no_grad():
    theirs = reference(ids).logits
    ours = mamba(ids)
print("tokens:", ids.shape[1])
print("largest logit:", f"{theirs.abs().max().item():.1f}")
print("max difference from Hugging Face:", f"{(ours - theirs).abs().max().item():.1e}")
```

<pre class="tfs-printed" markdown="0"><code>tokens: 37
largest logit: 95.9
max difference from Hugging Face: 1.9e-04</code></pre>

Nuestro bucle y el de la biblioteca coinciden hasta el redondeo de los números de 32 bits, acumulado en 24 capas. Ya podemos abrir cualquier bloque de Mamba.

### Una frase a través de un bloque
{: id="one-sentence-through-one-block"}

La clase oculta las formas de los tensores, así que vamos a pasar a mano por el primer bloque la frase de la comprobación anterior, etapa por etapa, y a mostrar cada forma y algunos de los números. Tenga a la vista el esquema del bloque.

```python
m = mamba.layers[0].mixer
with torch.no_grad():
    x = mamba.layers[0].norm(mamba.embeddings(ids))
    print("tokens in, normalised:          ", tuple(x.shape), "  (batch, L, D)")
    both = m.in_proj(x).transpose(1, 2)
    print("in_proj, channels first:        ", tuple(both.shape), "  (batch, 2E, L)")
    u, gate = both.chunk(2, dim=1)
    print("stream u and gate z:            ", tuple(u.shape), "each")
    L = ids.shape[1]
    u = F.silu(m.conv1d(u)[..., :L])
    print("after the convolution and SiLU: ", tuple(u.shape))
    seed, b, c = m.x_proj(u.transpose(1, 2)).split([m.rank, m.n, m.n], dim=-1)
    print(
        "x_proj → step seed, B, C:       ",
        tuple(seed.shape),
        tuple(b.shape),
        tuple(c.shape),
    )
    step = F.softplus(m.dt_proj(seed)).transpose(1, 2)
    print(
        "dt_proj, softplus → Δ:          ",
        tuple(step.shape),
        "  one step per channel and token",
    )
    a = -torch.exp(m.A_log.float())
    print("A, all negative:                ", tuple(a.shape))
    decay = torch.exp(step[..., None] * a[:, None, :])
    write = step[..., None] * b[:, None] * u[..., None]
    print("decay e^(Δa) and write ΔBu:     ", tuple(decay.shape), "  (batch, E, L, N)")
    y = scan_loop(decay, write, c)
    print("the scan, read out by C:        ", tuple(y.shape))
    y = (y + u * m.D[None, :, None]) * F.silu(gate)
    out = m.out_proj(y.transpose(1, 2))
    print(
        "skip D, gate, out_proj:         ",
        tuple(out.shape),
        "  back to the width of the model",
    )
    print("same as the block's own forward:", f"{(out - m(x)).abs().max():.1e}")

print()
word = 4
print(f"channel 0 at token {word} ({tokens_of(ids)[word]!r}):")
print("  step Δ:", f"{step[0, 0, word]:.4f}", "  share of the state kept:", end=" ")
print(" ".join(f"{v:.2f}" for v in decay[0, 0, word, :6].tolist()), "…")
```

<pre class="tfs-printed" markdown="0"><code>tokens in, normalised:           (1, 37, 768)   (batch, L, D)
in_proj, channels first:         (1, 3072, 37)   (batch, 2E, L)
stream u and gate z:             (1, 1536, 37) each
after the convolution and SiLU:  (1, 1536, 37)
x_proj → step seed, B, C:        (1, 37, 48) (1, 37, 16) (1, 37, 16)
dt_proj, softplus → Δ:           (1, 1536, 37)   one step per channel and token
A, all negative:                 (1536, 16)
decay e^(Δa) and write ΔBu:      (1, 1536, 37, 16)   (batch, E, L, N)
the scan, read out by C:         (1, 1536, 37)
skip D, gate, out_proj:          (1, 37, 768)   back to the width of the model
same as the block&#x27;s own forward: 0.0e+00

channel 0 at token 4 (&#x27;ald&#x27;):
  step Δ: 0.4137   share of the state kept: 0.00 0.23 0.96 0.25 0.20 0.00 …</code></pre>

## 5. Qué escribe el modelo en su estado
{: id="5-what-the-model-writes-down"}

Para cada token y cada uno de los 1536 canales de una capa, el modelo elige un paso $$\Delta_t$$. Un solo número por token lo resume bien, la parte del estado que ese token *reemplaza*, $$1 - e^{\Delta_t a}$$, promediada sobre los canales y los números del estado.

Cero quiere decir que el token pasó sin tocar el estado, y uno, que el estado se borró y en su lugar quedó escrito el token.

```python
for layer in mamba.layers:
    layer.mixer.keep = True
with torch.no_grad():
    mamba(ids)
tokens = tokens_of(ids)
replaced = []
for layer in mamba.layers:
    m = layer.mixer
    a = -torch.exp(m.A_log.detach().float())  # (E, N)
    kept = torch.exp(m.steps[0][:, :, None] * a[:, None, :])  # (E, L, N)
    replaced.append((1 - kept).mean(dim=(0, 2)))
    m.keep = False
replaced = torch.stack(replaced)  # (layers, L)
relative = (
    replaced / replaced.mean(dim=1, keepdim=True)
).numpy()  # 1 = the layer's average

show = list(range(0, len(mamba.layers), max(1, len(mamba.layers) // 6)))
fig, ax = plt.subplots(figsize=(9.6, 3.0))
shades = LinearSegmentedColormap.from_list("shades", [COLORS["card"], COLORS["att"]])
ax.imshow(relative[show], cmap=shades, aspect="auto", vmin=0.4, vmax=1.6)
ax.set_xticks(
    range(len(tokens)), [s.strip() or "␣" for s in tokens], rotation=70, fontsize=8
)
ax.set_yticks(range(len(show)), [f"layer {i}" for i in show])
ax.set_title("How much of the state each token replaces, against the layer's average")
plt.show()

middle = relative[len(relative) // 12 : len(relative) // 2 + 2].mean(axis=0)
order = np.argsort(-middle)
print("replace most: ", " · ".join(tokens[i].strip() for i in order[:8]))
print("replace least:", " · ".join(tokens[i].strip() for i in order[-8:]))
```

<img class="tfs-output" src="/assets/posts/arch/10/es/output-02.png" alt="Los tokens que empiezan algo reemplazan más estado que los que lo terminan. Seis capas de mamba-130m, de la 0 a la 20, y los 37 tokens de la frase sobre Amundsen; cuanto más oscura la casilla, mayor es la parte del estado que reemplaza el token respecto a la media de la capa. Destacan In, December, Ro y Robert; quedan casi en blanco two, four y los guiones" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>replace most:  In · December · the · Robert · Ro · thirty · a · four
replace least: days · en · mun · - · ds · - · four · two</code></pre>

Cada capa está dividida entre su propia media, porque las primeras reescriben mucho más estado que las últimas y esa diferencia taparía todo lo demás. Lo que queda es un patrón que se puede leer.

Los tokens que *empiezan* algo son los que más reemplazan, como la primera palabra de la frase, el primer trozo de un nombre, «Robert» o el mes. Los que *terminan* algo son los que menos, como los trozos restantes de «Amundsen», que el tokenizador cortó en cuatro, y la segunda mitad de `fifty-two` y de `thirty-four`.

Con «Ro» y «ald» ya en el estado, el resto del nombre es previsible y queda poco nuevo que escribir. Nadie se lo explicó al modelo, que aprendió esos pasos prediciendo la palabra siguiente.

Los pasos determinan además el *horizonte de memoria* de cada canal, es decir, el número de tokens tras el cual conserva menos de $$e^{-1}$$, algo más de un tercio, de lo que tenía. En un canal con valor $$a$$ y paso típico $$\Delta$$, el horizonte es de $$1 / (\Delta \lvert a\rvert)$$ tokens. Así se reparten, con una página de texto, los horizontes de todos los canales y todos los números del estado:

```python
page = tok(
    "The expedition left the Bay of Whales on 20 October with four sledges. The weather "
    "was clear, the dogs were strong, and by the end of the first week they had covered "
    "more ground than Scott's party would in a month. Amundsen had planned the depots "
    "with care: every one was marked with flags across the line of march, so that a "
    "party returning in poor light could not miss it.",
    return_tensors="pt",
).input_ids
for layer in mamba.layers:
    layer.mixer.keep = True
with torch.no_grad():
    mamba(page)
horizons = []
for layer in mamba.layers:
    m = layer.mixer
    a = torch.exp(m.A_log.detach().float())  # |a|, (E, N)
    typical_step = m.steps[0].median(dim=-1).values  # (E,)
    horizons.append((1 / (typical_step[:, None] * a)).flatten())
    m.keep = False
horizons = torch.cat(horizons).clamp(max=1e6).numpy()

fig, ax = plt.subplots(figsize=(7.2, 3.2))
bins = np.logspace(-2, 6, 50)
ax.hist(horizons, bins=bins, color=COLORS["att"])
ax.set_xscale("log")
ax.set_xlabel("memory horizon, tokens")
ax.set_ylabel("channel × state pairs")
ax.set_title("How long the channels of mamba-130m remember")
plt.show()
for q in [0.1, 0.5, 0.9, 0.99]:
    print(f"{q:.0%} of horizons are under {np.quantile(horizons, q):,.2g} tokens")
```

<img class="tfs-output" src="/assets/posts/arch/10/es/output-03.png" alt="La mayoría de los canales de mamba-130m olvida en unos pocos tokens. Histograma del horizonte de memoria, en tokens y en escala logarítmica, de una centésima a un millón, con todos los pares de canal y número del estado: el pico está cerca de un token, hay otro más bajo hacia 0,04 y una cola larga llega a cientos de miles" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>10% of horizons are under 0.03 tokens
50% of horizons are under 1.7 tokens
90% of horizons are under 4.2e+02 tokens
99% of horizons are under 2.7e+04 tokens</code></pre>

La mayoría de los canales olvida en unos pocos tokens y se ocupa de los detalles locales de la sintaxis. Los de la cola larga conservan su contenido durante cientos o miles de tokens, y son los que mantienen un tema o un nombre a lo largo de la página.

Esto responde también a la pregunta de la sección 2. En los canales de memoria corta $$\Delta \lvert a \rvert$$ es grande y el paso de Euler exagera la entrada, pero esos canales la olvidan en uno o dos tokens de todos modos. En los de memoria larga el producto es pequeño y el atajo resulta, a efectos prácticos, exacto.

## 6. El barrido
{: id="6-the-scan"}

El bucle de la sección 4 es correcto y lento, $$L$$ pasos uno detrás de otro. Un Transformer procesa a la vez todas las posiciones de una secuencia, y a eso debe la mitad de su victoria. Mamba recupera el paralelismo gracias a una propiedad de la recurrencia $$h_t = \bar a_t h_{t-1} + w_t$$. Como es lineal, dos pasos seguidos se componen en uno solo de la misma forma,

$$(\bar a_2, w_2) \circ (\bar a_1, w_1) = (\bar a_2 \bar a_1,\; \bar a_2 w_1 + w_2),$$

y esa composición es asociativa. Las operaciones asociativas se pueden acumular a lo largo de una secuencia en $$\log_2 L$$ rondas en lugar de $$L$$ pasos. Si contamos las rondas desde cero, en la ronda $$k$$ cada posición se combina con la que está $$2^k$$ lugares a la izquierda.

Tras la última ronda, cada posición contiene la composición de todas las anteriores. Es el barrido de Hillis y Steele, de los algoritmos paralelos de los años ochenta, y solo necesita multiplicaciones y sumas elemento a elemento.

```python
def scan_parallel(decay, write, c):
    a, h = decay, write
    shift = 1
    while shift < a.shape[2]:
        a_left = F.pad(
            a[:, :, :-shift], (0, 0, shift, 0), value=1.0
        )  # identity beyond the start
        h_left = F.pad(h[:, :, :-shift], (0, 0, shift, 0), value=0.0)
        h = a * h_left + h
        a = a * a_left
        shift *= 2
    return (h * c[:, None]).sum(-1)


torch.manual_seed(SEED)
decay = torch.rand(1, 3, 37, 4)
write = torch.randn(1, 3, 37, 4)
c = torch.randn(1, 37, 4)
gap = (scan_parallel(decay, write, c) - scan_loop(decay, write, c)).abs().max()
print("parallel against loop:", f"{gap:.1e}")
```

<pre class="tfs-printed" markdown="0"><code>parallel against loop: 9.5e-07</code></pre>

<img class="tfs-figure tfs-light" src="/assets/posts/arch/10/es/scan-light.png" width="760" alt="Con ocho posiciones bastan tres rondas para que cada posición reúna todo lo anterior. En el barrido de Hillis y Steele, en la primera ronda cada posición se combina con su vecina de la izquierda; en la segunda, con la que está dos lugares a la izquierda, y en la tercera, con la que está cuatro. En violeta, las posiciones que ya reúnen todos los pasos desde el primero. Cada ronda es una sola operación elemento a elemento sobre toda la secuencia" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/10/es/scan-dark.png" width="760" alt="Con ocho posiciones bastan tres rondas para que cada posición reúna todo lo anterior. En el barrido de Hillis y Steele, en la primera ronda cada posición se combina con su vecina de la izquierda; en la segunda, con la que está dos lugares a la izquierda, y en la tercera, con la que está cuatro. En violeta, las posiciones que ya reúnen todos los pasos desde el primero. Cada ronda es una sola operación elemento a elemento sobre toda la secuencia" loading="lazy">

El barrido en paralelo hace más trabajo que el bucle, $$L \log_2 L$$ combinaciones en lugar de $$L$$, y mantiene en memoria un tensor de forma (lote, canales, $$L$$, $$N$$), $$N$$ veces más grande que las activaciones de la capa.

Escritos en PyTorch puro y ejecutados en una T4, los dos tardan más o menos lo mismo. Cada paso del bucle ya recorre a la vez los 1536 canales y los 16 números del estado, de modo que el bucle también es paralelo, pero entre canales. El barrido gana tiempo a lo largo de la secuencia, y lo pierde en el trabajo adicional y el tráfico de memoria.

El barrido compensa cuando se hace entero dentro del chip, como en el kernel de Mamba.

```python
sizes = [256, 512] if SMOKE else [256, 1024, 4096]
timing = []
for L in sizes:
    torch.manual_seed(SEED)
    decay = torch.rand(1, 1536, L, 16, device=device)
    write = torch.randn(1, 1536, L, 16, device=device)
    c = torch.randn(1, L, 16, device=device)
    for name, scan in [("loop", scan_loop), ("parallel", scan_parallel)]:
        scan(decay, write, c)
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.time()
        scan(decay, write, c)
        if device == "cuda":
            torch.cuda.synchronize()
        timing.append({"tokens": L, "scan": name, "ms": (time.time() - start) * 1000})
ms = pd.DataFrame(timing).pivot(index="tokens", columns="scan", values="ms")
table(ms.reset_index(), digits=1)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">loop</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">parallel</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13.1</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">63.4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">62.8</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256.8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">303.8</td></tr></tbody></table></div>

Ese kernel va más lejos y aplica a una recurrencia la misma idea que FlashAttention aplicó a la atención. El tensor con todos los estados, (lote, canales, $$L$$, $$N$$), no llega a escribirse nunca en la memoria principal de la GPU. El kernel carga $$\Delta$$, $$A$$, $$B$$, $$C$$ y $$x$$ en la memoria rápida del chip, hace allí el barrido y devuelve solo las salidas $$y$$. En el entrenamiento, durante la pasada hacia atrás, vuelve a calcular los estados en lugar de guardarlos. Según el artículo, así el barrido es entre 20 y 40 veces más rápido que uno estándar de PyTorch.

## 7. Generar con un estado de tamaño fijo
{: id="7-generation-with-a-state-of-fixed-size"}

Para generar, un Transformer guarda su caché KV. Mamba guarda por cada capa el estado $$h$$, $$E \times N$$ números, y las tres últimas entradas de la convolución. Un paso de generación lee el token nuevo, actualiza las dos cosas y olvida el token. Es la recurrencia de la sección 3 para una sola posición:

```python
def mixer_step(m, x, state):
    window, h = (
        state  # the convolution's last inputs (batch, E, k), the state (batch, E, N)
    )
    u, gate = m.in_proj(x).chunk(2, dim=-1)  # (batch, E) each
    window = torch.cat([window[:, :, 1:], u[:, :, None]], dim=-1)
    u = F.silu((window * m.conv1d.weight[:, 0]).sum(-1) + m.conv1d.bias)
    seed, b, c = m.x_proj(u).split([m.rank, m.n, m.n], dim=-1)
    step = F.softplus(m.dt_proj(seed))  # (batch, E)
    a = -torch.exp(m.A_log.float())
    h = torch.exp(step[..., None] * a) * h + step[..., None] * b[:, None] * u[..., None]
    y = (h * c[:, None]).sum(-1) + u * m.D
    return m.out_proj(y * F.silu(gate)), (window, h)


def model_step(model, token, states):
    x = model.embeddings(token)
    new_states = []
    for layer, state in zip(model.layers, states):
        out, state = mixer_step(layer.mixer, layer.norm(x), state)
        x = x + out
        new_states.append(state)
    return model.lm_head(model.norm_f(x)).float(), new_states


def empty_states(model, batch=1):
    states = []
    for layer in model.layers:
        m = layer.mixer
        e, k = m.D.shape[0], m.conv1d.weight.shape[-1]
        dev = m.D.device
        states.append(
            (torch.zeros(batch, e, k, device=dev), torch.zeros(batch, e, m.n, device=dev))
        )
    return states


with torch.no_grad():
    full = mamba(ids)
    states = empty_states(mamba)
    stepped = []
    for t in range(ids.shape[1]):
        logits, states = model_step(mamba, ids[:, t], states)
        stepped.append(logits)
stepped = torch.stack(stepped, dim=1)
state_bytes = sum(w.numel() + h.numel() for w, h in states) * 2  # in 16-bit floats
print("step by step against the whole sequence:", f"{(stepped - full).abs().max():.1e}")
print(f"the whole state of the model: {state_bytes / 1e6:.2f} MB, at any length")
```

<pre class="tfs-printed" markdown="0"><code>step by step against the whole sequence: 3.9e-04
the whole state of the model: 1.47 MB, at any length</code></pre>

En la lección 8 medimos lo que cuesta un token en la caché de un Transformer. Hagamos la misma cuenta con Pythia-160m, el Transformer que EleutherAI entrenó con los mismos 300 mil millones de tokens del Pile que mamba-130m y con el mismo tokenizador:

```python
pythia_config = json.load(open(hf_hub_download("EleutherAI/pythia-160m", "config.json")))
per_token = (
    2 * pythia_config["num_hidden_layers"] * pythia_config["hidden_size"] * 2
)  # K and V, fp16
memory = []
for n in [2048, 32768, 131072, 1_000_000]:
    memory.append(
        {
            "tokens read": n,
            "Pythia-160m cache, MB": per_token * n / 1e6,
            "mamba-130m state, MB": state_bytes / 1e6,
        }
    )
table(pd.DataFrame(memory), digits=2)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens read</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Pythia-160m cache, MB</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">mamba-130m state, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">75.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.47</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32,768</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,207.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.47</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">131,072</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,831.84</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.47</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,000,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">36,864.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.47</td></tr></tbody></table></div>

El estado ocupa más o menos lo que la caché de Pythia tras unas pocas decenas de tokens, y ahí se queda. Esa es toda la promesa de la arquitectura, y trae consigo una pregunta que responden las secciones siguientes: ¿qué no cabe en un estado que nunca crece?

## 8. Mamba-2 visto como atención
{: id="8-mamba-2-the-same-model-as-attention"}

Seis meses después de Mamba, Dao y Gu publicaron Mamba-2 con un título que suena a provocación, *Transformers are SSMs*, los Transformers son modelos de espacio de estados. El cambio en el modelo es pequeño.

$$A$$ pasa a ser un número por cabeza, en lugar de uno por cada canal y cada número del estado; los canales se agrupan en cabezas de 64, como las de la atención; $$B$$ y $$C$$ se calculan a la vez que la entrada y ya no después, y el estado crece de 16 números a 128.

La consecuencia es grande. Si se desenrolla la recurrencia con un escalar $$a$$ por cabeza, la salida en la posición $$t$$ es una suma ponderada de esa posición y todas las anteriores:

$$y_t = \sum_{s \le t} \underbrace{c_t^{\top} b_s}_{\text{como } q_t^{\top} k_s}\;
\underbrace{e^{\,a(\Delta_{s+1} + \dots + \Delta_t)}}_{\text{la máscara}}\; \Delta_s\, x_s.$$

Eso es atención. $$c_t$$ hace de consulta, $$b_s$$ de clave y $$\Delta_s x_s$$ de valor. En el lugar del softmax hay una máscara que multiplica las puntuaciones y decae con la distancia, al ritmo que eligen los tokens.

El artículo llama a esta equivalencia *dualidad de espacio de estados* (state space duality). La misma capa se puede calcular como una recurrencia, barata por token, o como una matriz de atención con máscara, que se reduce a multiplicar matrices y por eso es rápida en una GPU.

El algoritmo que se usa en la práctica combina las dos, atención dentro de trozos de 64 a 256 tokens y recurrencia entre un trozo y otro. Son cuatro pasos, y todos se escriben con `einsum`.

```python
def segment_sums(a):
    # a (..., T) -> (..., T, T): out[t, s] = a[s+1] + ... + a[t] for s <= t,
    # and -inf above the diagonal
    T = a.shape[-1]
    below = torch.ones(T, T, dtype=torch.bool, device=a.device).tril(-1)
    x = a[..., None].expand(*a.shape, T).masked_fill(~below, 0)
    x = torch.cumsum(x, dim=-2)
    on_or_below = torch.ones(T, T, dtype=torch.bool, device=a.device).tril()
    return x.masked_fill(~on_or_below, float("-inf"))


def ssd(x, a, b, c, chunk=64):
    # x (batch, L, heads, P), already times Δ; a (batch, L, heads) = Δ·A;
    # b and c (batch, L, heads, N)
    batch, L, heads, p = x.shape
    pad = (chunk - L % chunk) % chunk
    x, b, c = [F.pad(t, (0, 0, 0, 0, 0, pad)) for t in (x, b, c)]
    a = F.pad(a, (0, 0, 0, pad))
    n = x.shape[1] // chunk
    x, b, c = [t.reshape(batch, n, chunk, heads, -1) for t in (x, b, c)]
    a = a.reshape(batch, n, chunk, heads).permute(
        0, 3, 1, 2
    )  # (batch, heads, chunks, chunk)
    a_cum = torch.cumsum(a, dim=-1)
    # 1. inside each chunk: attention with the decay as its mask
    mask = torch.exp(segment_sums(a))
    y_inside = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", c, b, mask, x)
    # 2. the state each chunk leaves behind
    to_end = torch.exp(a_cum[..., -1:] - a_cum)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", b, to_end, x)
    # 3. the recurrence between chunks
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)
    between = torch.exp(segment_sums(F.pad(a_cum[..., -1], (1, 0))))
    states = torch.einsum("bhzc,bchpn->bzhpn", between, states)[:, :-1]
    # 4. what each position reads from the state that entered its chunk
    y_entering = torch.einsum("bclhn,bchpn,bhcl->bclhp", c, states, torch.exp(a_cum))
    return (y_inside + y_entering).reshape(batch, n * chunk, heads, p)[:, :L]


def ssd_loop(x, a, b, c):
    h = torch.zeros(x.shape[0], x.shape[2], x.shape[3], b.shape[-1], device=x.device)
    ys = []
    for t in range(x.shape[1]):
        h = (
            torch.exp(a[:, t])[..., None, None] * h
            + x[:, t, :, :, None] * b[:, t, :, None, :]
        )
        ys.append((h * c[:, t, :, None, :]).sum(-1))
    return torch.stack(ys, dim=1)


torch.manual_seed(SEED)
x = torch.randn(1, 150, 3, 8)
a = -torch.rand(1, 150, 3) * 0.3
b = torch.randn(1, 150, 3, 16)
c = torch.randn(1, 150, 3, 16)
print(
    "chunks of 32 against the step-by-step loop:",
    f"{(ssd(x, a, b, c, 32) - ssd_loop(x, a, b, c)).abs().max():.1e}",
)
```

<pre class="tfs-printed" markdown="0"><code>chunks of 32 against the step-by-step loop: 6.7e-06</code></pre>

El bloque de Mamba-2 conserva la forma de la sección 4 con los cambios de arriba. Una sola proyección produce a la vez la compuerta, el flujo, $$B$$, $$C$$ y los pasos; la convolución recorre el flujo junto con $$B$$ y $$C$$, y la compuerta se aplica al final, dentro de una RMSNorm. El checkpoint es el Mamba-2 de 130 millones de parámetros que publicaron los autores, en el formato de Hugging Face que preparó la comunidad, `AntonV/mamba2-130m-hf`.

```python
class GatedRMSNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x, gate):
        x32 = x.float() * F.silu(gate.float())
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x32.to(x.dtype)


class Mixer2(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["hidden_size"]
        self.heads, self.p, self.n = c["num_heads"], c["head_dim"], c["state_size"]
        self.groups = c["n_groups"]
        self.e = self.heads * self.p
        conv = self.e + 2 * self.groups * self.n
        k = c["conv_kernel"]
        self.in_proj = nn.Linear(
            d, self.e + conv + self.heads, bias=c.get("use_bias", False)
        )
        self.conv1d = nn.Conv1d(conv, conv, k, groups=conv, padding=k - 1, bias=True)
        self.dt_bias = nn.Parameter(torch.zeros(self.heads))
        self.A_log = nn.Parameter(torch.zeros(self.heads))
        self.D = nn.Parameter(torch.ones(self.heads))
        self.norm = GatedRMSNorm(self.e, c["layer_norm_epsilon"])
        self.out_proj = nn.Linear(self.e, d, bias=c.get("use_bias", False))
        self.chunk = c.get("chunk_size", 64)
        self.keep = False  # the next cell reads the matrix of one head
        self.parts = None

    def select(self, dt, b, c):
        # the step, B and C of every token: what makes the layer selective (section 11)
        return F.softplus((dt + self.dt_bias).float()), b, c  # the step in 32 bits

    def forward(self, x):
        batch, L, _ = x.shape
        sizes = [self.e, self.e + 2 * self.groups * self.n, self.heads]
        gate, xbc, dt = self.in_proj(x).split(sizes, dim=-1)
        xbc = F.silu(self.conv1d(xbc.transpose(1, 2))[..., :L].transpose(1, 2))
        u, b, c = xbc.split([self.e, self.groups * self.n, self.groups * self.n], dim=-1)
        step, b, c = self.select(dt, b, c)
        a = -torch.exp(self.A_log.float())  # one number per head
        u = u.reshape(batch, L, self.heads, self.p)
        share = self.heads // self.groups
        b = b.reshape(batch, L, self.groups, self.n).repeat_interleave(share, dim=2)
        c = c.reshape(batch, L, self.groups, self.n).repeat_interleave(share, dim=2)
        if self.keep:
            self.parts = (u.detach(), step.detach(), a.detach(), b.detach(), c.detach())
        y = ssd(u.float() * step[..., None], step * a, b.float(), c.float(), self.chunk)
        y = y + u * self.D[:, None]
        y = self.norm(y.reshape(batch, L, self.e).to(x.dtype), gate)
        return self.out_proj(y)


class Mamba2(nn.Module):
    def __init__(self, c, mixer=Mixer2):
        super().__init__()
        self.embeddings = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.layers = nn.ModuleList()
        for _ in range(c["num_hidden_layers"]):
            block = nn.Module()
            block.norm = RMSNorm(c["hidden_size"], c["layer_norm_epsilon"])
            block.mixer = mixer(c)
            self.layers.append(block)
        self.norm_f = RMSNorm(c["hidden_size"], c["layer_norm_epsilon"])
        self.lm_head = nn.Linear(c["hidden_size"], c["vocab_size"], bias=False)

    def hidden(self, ids):
        x = self.embeddings(ids)
        for block in self.layers:
            x = x + block.mixer(block.norm(x))
        return self.norm_f(x)

    def forward(self, ids):
        return self.lm_head(self.hidden(ids)).float()
```

```python
from transformers import Mamba2Config, Mamba2ForCausalLM

REPO2 = "AntonV/mamba2-130m-hf"
if SMOKE:
    small2 = Mamba2Config(
        vocab_size=50288,
        hidden_size=64,
        num_heads=4,
        head_dim=32,
        state_size=16,
        n_groups=1,
        num_hidden_layers=2,
        chunk_size=16,
    )
    torch.manual_seed(0)
    reference2 = Mamba2ForCausalLM(small2).eval()
    mamba2_config = small2.to_dict()
    state = {k.removeprefix("backbone."): v for k, v in reference2.state_dict().items()}
else:
    reference2 = Mamba2ForCausalLM.from_pretrained(REPO2, dtype=torch.float32).eval()
    mamba2_config = json.load(open(hf_hub_download(REPO2, "config.json")))
    state = load_file(hf_hub_download(REPO2, "model.safetensors"))
    state = {k.removeprefix("backbone."): v for k, v in state.items()}
state.setdefault("lm_head.weight", state["embeddings.weight"])
mamba2 = Mamba2(mamba2_config)
mamba2.load_state_dict(state, strict=True)
mamba2.eval()
with torch.no_grad():
    gap = (mamba2(ids) - reference2(ids).logits).abs().max()
print("Mamba-2, max difference from Hugging Face:", f"{gap:.1e}")
for key in ["num_heads", "head_dim", "state_size", "chunk_size"]:
    print(f"{key:12} {mamba2_config[key]}")
del reference2
```

<pre class="tfs-printed" markdown="0"><code>Mamba-2, max difference from Hugging Face: 3.1e-04
num_heads    24
head_dim     64
state_size   128
chunk_size   256</code></pre>

Veamos ahora la matriz de atención que Mamba-2 nunca llega a escribir. Para una cabeza de una capa intermedia y la frase de Amundsen, es $$M_{ts} = c_t^{\top} b_s\, e^{a(\Delta_{s+1} + \dots + \Delta_t)}\, \Delta_s$$. Primero comprobamos que, multiplicada por los valores de la cabeza, da lo mismo que el barrido; después la dibujamos junto a la atención de una cabeza de Pythia-160m con los mismos tokens.

```python
layer2 = len(mamba2.layers) // 2
mixer2 = mamba2.layers[layer2].mixer
mixer2.keep = True
with torch.no_grad():
    mamba2(ids)
mixer2.keep = False
u, step, a, b, c = mixer2.parts
head = 0
L = ids.shape[1]
decay = torch.exp(segment_sums(step[0, :, head] * a[head]))  # (L, L)
M = (c[0, :, head] @ b[0, :, head].T) * decay * step[0, None, :, head]
y_matrix = M @ u[0, :, head]
y_scan = ssd(u * step[..., None], step * a, b, c, mixer2.chunk)[0, :, head]
print("matrix form against the chunked scan:", f"{(y_matrix - y_scan).abs().max():.1e}")
```

<pre class="tfs-printed" markdown="0"><code>matrix form against the chunked scan: 7.6e-06</code></pre>

```python
from transformers import AutoModelForCausalLM

PYTHIA = (
    "EleutherAI/pythia-14m" if SMOKE else "EleutherAI/pythia-160m"
)  # 14m: same tokenizer, tiny
pythia = AutoModelForCausalLM.from_pretrained(
    PYTHIA, dtype=torch.float32, attn_implementation="eager"
).eval()
with torch.no_grad():
    attention = pythia(
        ids, output_attentions=True
    ).attentions  # one (1, heads, L, L) per layer
pythia_head = attention[len(attention) // 2][0, 0].numpy()

labels = [s.strip() or "␣" for s in tokens_of(ids)]
fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.0))
weights = M.abs().numpy()
weights = weights / weights.sum(
    axis=1, keepdims=True
)  # each row as a share, like attention
for ax, matrix, title in [
    (axes[0], weights, f"Mamba-2, layer {layer2}, head {head}: |M|, rows as shares"),
    (axes[1], pythia_head, f"Pythia-160m, layer {len(attention) // 2}, head 0: softmax"),
]:
    ax.imshow(np.sqrt(matrix), cmap=shades, vmin=0)
    ax.set_xticks(range(L), labels, rotation=90, fontsize=6)
    ax.set_yticks(range(L), labels, fontsize=6)
    ax.set_title(title, fontsize=9)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/10/es/output-04.png" alt="La atención de Mamba-2 se desvanece hacia el pasado; la de Pythia escoge unos pocos tokens. Dos matrices triangulares con los 37 tokens de la frase en filas y columnas, y más oscuro cuanto mayor es el peso. A la izquierda, |M| de la cabeza 0 de la capa 12 de Mamba-2, con cada fila dividida entre su suma: manchas junto a la diagonal que palidecen hacia la izquierda. A la derecha, el softmax de la cabeza 0 de la capa 6 de Pythia-160m, con casillas sueltas muy oscuras, muchas de ellas en la primera columna" loading="lazy">

Las dos matrices son triangulares inferiores, porque ninguno de los dos modelos mira hacia adelante. La cabeza con softmax concentra la atención en unos pocos tokens escogidos, a menudo el primero, que es el sumidero de atención de la lección 6.

La matriz de Mamba-2 tiene otra textura. Cada fila se desvanece poco a poco hacia el pasado y se corta donde los pasos $$\Delta$$ son grandes, porque un paso grande borra lo anterior. Pythia busca y Mamba-2 va olvidando; en la sección siguiente mediremos qué significa esa diferencia en la práctica.

## 9. Los mismos datos con otra maquinaria
{: id="9-same-data-different-machinery"}

Pythia-160m y mamba-130m son lo más parecido a un experimento controlado que se puede encontrar entre los modelos públicos. Comparten los 300 mil millones de tokens del Pile, el tokenizador y el contexto de entrenamiento, 2048 tokens, y tienen un número parecido de parámetros sin contar los embeddings. Solo cambia la capa. Les haremos dos pruebas.

**Leer más allá de la longitud del entrenamiento.** En la lección 9 vimos cómo un modelo con posiciones rotatorias se hundía en cuanto superaba esa longitud.

Pythia rota la cuarta parte de las dimensiones de cada cabeza. Mamba no tiene posiciones de ninguna clase, solo el orden en que avanza la recurrencia. Esta es la pérdida según la posición, con los mismos libros de PG-19 que en la lección 9:

```python
import pandas as pd

pg19 = pd.read_parquet(
    "hf://datasets/emozilla/pg19-test/data/test-00000-of-00001-29a571947c0b5ccc.parquet"
)
LENGTH = 512 if SMOKE else 8192
N_BOOKS = 2 if SMOKE else 6
book_ids = []
for text in pg19.text:
    t = tok(text[:120_000], return_tensors="pt").input_ids
    if t.shape[1] > LENGTH:
        book_ids.append(t[:, : LENGTH + 1])
    if len(book_ids) == N_BOOKS:
        break

for layer in mamba.layers:
    layer.mixer.scan = scan_parallel
mamba.to(device)
pythia.to(device)


@torch.no_grad()
def position_losses(model_logits, ids):
    logits = model_logits(ids[:, :-1].to(device))
    return F.cross_entropy(logits[0], ids[0, 1:].to(device), reduction="none").cpu()


curves = {"mamba-130m": torch.zeros(LENGTH), "Pythia-160m": torch.zeros(LENGTH)}
for ids_book in book_ids:
    curves["mamba-130m"] += position_losses(mamba, ids_book) / len(book_ids)
    curves["Pythia-160m"] += position_losses(
        lambda x: pythia(x).logits.float(), ids_book
    ) / len(book_ids)

fig, ax = plt.subplots(figsize=(7.4, 3.4))
width = max(4, LENGTH // 64)
for name, color in [("Pythia-160m", COLORS["muted"]), ("mamba-130m", COLORS["att"])]:
    smooth = np.convolve(curves[name].numpy(), np.ones(width) / width, mode="valid")
    ax.plot(smooth, color=color, linewidth=2, label=name)
ax.axvline(2048, color=COLORS["line"], linestyle="--", linewidth=1)
ax.set_xlabel("position in the book")
ax.set_ylabel("loss, nats per token")
ax.set_title(f"{len(book_ids)} PG-19 books, both trained on 2,048 tokens")
ax.legend(frameon=False)
plt.show()
for name in curves:
    inside = curves[name][1024:2048].mean().item()
    beyond = curves[name][-2048:].mean().item()
    print(f"{name:12} loss at 1–2k: {inside:.2f}, at the last 2k: {beyond:.2f}")
```

<img class="tfs-output" src="/assets/posts/arch/10/es/output-05.png" alt="Pasada la longitud del entrenamiento, la pérdida de Pythia se dispara y la de Mamba no se mueve. Media de seis libros de PG-19, en nats por token, según la posición en el libro: las dos curvas van juntas alrededor de 3 hasta poco antes de la posición 3000; ahí la de Pythia-160m salta por encima de 7, llega a 10 y se queda cerca de 8, mientras la de mamba-130m sigue en torno a 3 hasta la 8000" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>mamba-130m   loss at 1–2k: 3.05, at the last 2k: 3.16
Pythia-160m  loss at 1–2k: 3.22, at the last 2k: 7.65</code></pre>

Mamba lee hasta cuatro veces la longitud de su contexto de entrenamiento y la pérdida apenas se mueve. No tiene posiciones en las que equivocarse, solo un estado que se sigue actualizando. Pythia choca con la misma pared que TinyLlama en la lección 9, y por la misma causa, unos pares rotatorios que marcan ángulos nunca vistos en el entrenamiento. En esta prueba el estado fijo gana con holgura.

**Copiar.** La segunda prueba pide justo lo que un estado fijo no puede prometer, repetir una lista de palabras aleatorias. Un Transformer puede volver a mirar cada palabra que ha leído. Mamba tiene que haberlas guardado todas en su estado.

Jelassi y sus colegas encontraron en 2024 que incluso un Pythia de 410 millones de parámetros supera a un Mamba de 2800 millones cuando hay que buscar un número en una guía telefónica larga, y la misma diferencia aparece en esta tarea, la más sencilla de todas. Cada prompt lleva un ejemplo resuelto y después una lista de una longitud dada; la respuesta se da por buena si repite todas las palabras en orden.

```python
import random

rng = random.Random(SEED)
words = sorted(
    {w.lower() for w in pg19.text.iloc[0].split() if w.isalpha() and 3 <= len(w) <= 7}
)


def copy_prompt(n_words):
    example = " ".join(rng.sample(words, 6))
    target = " ".join(rng.sample(words, n_words))
    text = f"Repeat the words exactly.\nWords: {example}\nRepeat: {example}\n\n"
    text += f"Words: {target}\nRepeat:"
    return text, target


@torch.no_grad()
def mamba_continue(model, ids, steps):
    states = empty_states(model)
    for t in range(ids.shape[1]):
        logits, states = model_step(model, ids[:, t].to(device), states)
    out = []
    for _ in range(steps):
        token = logits.argmax(-1)
        out.append(token.item())
        logits, states = model_step(model, token, states)
    return out


@torch.no_grad()
def pythia_continue(ids, steps):
    out = pythia.generate(
        ids.to(device), max_new_tokens=steps, do_sample=False, pad_token_id=tok.eos_token_id
    )
    return out[0, ids.shape[1] :].tolist()


copy_lengths = [5, 10] if SMOKE else [10, 25, 50, 100, 200]
COPY_TRIALS = 2 if SMOKE else 10
copied = {"mamba-130m": [], "Pythia-160m": []}
for n in copy_lengths:
    hits = {"mamba-130m": 0, "Pythia-160m": 0}
    for _ in range(COPY_TRIALS):
        text, target = copy_prompt(n)
        prompt = tok(text, return_tensors="pt").input_ids
        steps = len(tok(" " + target).input_ids) + 2
        said = {
            "mamba-130m": tok.decode(mamba_continue(mamba, prompt, steps)),
            "Pythia-160m": tok.decode(pythia_continue(prompt, steps)),
        }
        for name in hits:
            hits[name] += said[name].strip().startswith(target)
    for name in hits:
        copied[name].append(hits[name] / COPY_TRIALS)

fig, ax = plt.subplots(figsize=(7.2, 3.2))
for name, color in [("Pythia-160m", COLORS["muted"]), ("mamba-130m", COLORS["att"])]:
    ax.plot(copy_lengths, copied[name], color=color, marker="o", linewidth=2, label=name)
ax.set_xscale("log")
ax.set_xticks(copy_lengths, [str(n) for n in copy_lengths])
ax.set_ylim(-0.05, 1.05)
ax.set_xlabel("words to repeat")
ax.set_ylabel("lists repeated exactly")
ax.set_title(f"Repeating a list of random words, {COPY_TRIALS} lists per length")
ax.legend(frameon=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/10/es/output-06.png" alt="Con listas de 25 a 100 palabras, Pythia acierta más que Mamba. Proporción de listas repetidas al pie de la letra, sobre diez de cada longitud, con 10, 25, 50, 100 y 200 palabras: Pythia-160m, 0,7, 0,4, 0,4, 0,1 y 0; mamba-130m, 0,8, 0,2, 0, 0 y 0" loading="lazy">

Con las listas más cortas los dos aciertan más o menos lo mismo. A partir de ahí Mamba se queda atrás enseguida y pronto no copia ni una, mientras que Pythia todavía acierta algunas de las largas, porque cada palabra que necesita sigue en la caché y basta con ir a buscarla. El estado de Mamba tiene que guardar la lista entera en una cantidad fija de números, y cuanto más larga es, menos queda de cada palabra.

Con este tamaño ninguno de los dos es un gran copista, y con las listas más largas fallan ambos, pero la diferencia va en el mismo sentido que la que encontraron Jelassi y sus colegas con modelos mayores. Es el precio de esta arquitectura, porque un estado que no crece no puede guardarlo todo.

En la mayor parte del lenguaje eso no importa, porque casi nada de lo que leemos tiene que recordarse palabra por palabra. Para lo que sí hay que recordar con exactitud, un poco de atención rinde mucho, y esa es la idea de la sección siguiente.

## 10. Los híbridos
{: id="10-hybrids"}

La industria ha terminado por mezclar las dos cosas. La mayoría de las capas son recurrentes, para leer textos largos a bajo costo, y unas pocas son de atención, para poder recuperar cualquier dato.

El propio artículo de Mamba-2 midió la proporción en un modelo de 350 millones de parámetros. La mejor perplejidad, mejor que la de los dos diseños puros, se obtuvo al sustituir por atención más o menos una capa de cada diez. Estas son las disposiciones de siete modelos recientes, leídas de sus configuraciones. Cada archivo de configuración describe la disposición a su manera, así que cada modelo necesita su propia línea de código.

```python
def layout(repo):
    c = read_hybrid_config(repo)
    n = c.get("num_hidden_layers") or c.get("n_layer")
    if "hybrid_override_pattern" in c:  # Nemotron-H: M Mamba, * attention, - an MLP layer
        names = {"M": "ssm", "*": "attention", "-": "mlp"}
        return [names[ch] for ch in c["hybrid_override_pattern"]]
    if "layer_types" in c:  # Granite 4.0
        return ["attention" if "attention" in t else "ssm" for t in c["layer_types"]]
    if "layers_block_type" in c:  # Zamba2: "hybrid" layers add a shared attention block
        return ["attention" if t == "hybrid" else "ssm" for t in c["layers_block_type"]]
    if "attn_layer_period" in c:  # Jamba
        period, offset = c["attn_layer_period"], c["attn_layer_offset"]
        return ["attention" if i % period == offset else "ssm" for i in range(n)]
    if "full_attention_interval" in c:  # Qwen3-Next: Gated DeltaNet, then attention
        k = c["full_attention_interval"]
        return ["attention" if (i + 1) % k == 0 else "linear" for i in range(n)]
    if "linear_attn_config" in c:  # Kimi Linear: its attention layers are counted from 1
        full = c["linear_attn_config"]["full_attn_layers"]
        return ["attention" if i + 1 in full else "linear" for i in range(n)]
    if "attn_layer_idx" in c:  # Mamba-2 with attention, from the Mamba-2 paper
        return ["attention" if i in c["attn_layer_idx"] else "ssm" for i in range(n)]
    return ["ssm"] * n


def read_hybrid_config(repo):
    with open(hf_hub_download(repo, "config.json")) as f:
        c = json.load(f)
    return c.get("text_config", c)


HYBRIDS = [
    ("state-spaces/mamba2attn-2.7b", "Mamba-2 + attention, 2024"),
    ("ai21labs/Jamba-v0.1", "Jamba, AI21, 2024"),
    ("Zyphra/Zamba2-1.2B", "Zamba2, Zyphra, 2024"),
    ("nvidia/Nemotron-H-8B-Base-8K", "Nemotron-H, NVIDIA, 2025"),
    ("ibm-granite/granite-4.0-h-tiny", "Granite 4.0 H, IBM, 2025"),
    ("Qwen/Qwen3-Next-80B-A3B-Instruct", "Qwen3-Next, 2025"),
    ("moonshotai/Kimi-Linear-48B-A3B-Instruct", "Kimi Linear, 2025"),
]
layouts = {name: layout(repo) for repo, name in HYBRIDS}
colors = {
    "attention": COLORS["dec"],
    "ssm": COLORS["att"],
    "linear": COLORS["enc"],
    "mlp": COLORS["line"],
}
fig, ax = plt.subplots(figsize=(10.4, 3.6))
for row, kinds in enumerate(layouts.values()):
    for col, kind in enumerate(kinds):
        ax.add_patch(plt.Rectangle((col, -row - 0.4), 0.9, 0.8, color=colors[kind]))
ax.set_xlim(0, max(len(k) for k in layouts.values()))
ax.set_ylim(-len(layouts) + 0.4, 0.6)
ax.set_yticks([-i for i in range(len(layouts))], list(layouts))
ax.set_xlabel("layer")
for kind, label in [
    ("attention", "attention"),
    ("ssm", "Mamba"),
    ("linear", "linear attention"),
    ("mlp", "MLP only"),
]:
    ax.plot([], [], color=colors[kind], linewidth=8, label=label)
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18))
plt.show()

rows = []
for name, kinds in layouts.items():
    mixing = [k for k in kinds if k != "mlp"]
    rows.append(
        {
            "model": name,
            "layers that mix tokens": len(mixing),
            "attention": mixing.count("attention"),
            "share of attention": mixing.count("attention") / len(mixing),
        }
    )
table(pd.DataFrame(rows), digits=2)
```

<img class="tfs-output" src="/assets/posts/arch/10/es/output-07.png" alt="En los siete híbridos, las capas de atención son minoría y van repartidas por toda la profundidad. Cada fila es un modelo y cada casilla una capa: en rojo, atención; en violeta, Mamba; en verde, atención lineal; en gris, las capas que solo llevan MLP. Mamba-2 con atención tiene 64 capas y 6 son de atención; en Qwen3-Next y Kimi Linear la atención completa vuelve cada cuatro capas; Nemotron-H intercala capas de MLP" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">layers that mix tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">attention</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">share of attention</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Mamba-2 + attention, 2024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.09</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Jamba, AI21, 2024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.12</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Zamba2, Zyphra, 2024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.16</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Nemotron-H, NVIDIA, 2025</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Granite 4.0 H, IBM, 2025</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3-Next, 2025</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Kimi Linear, 2025</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.26</td></tr></tbody></table></div>

La atención ocupa entre una capa de cada cuatro y una de cada diez, siempre repartida por toda la profundidad, y las proporciones más bajas rondan el óptimo que encontró el artículo de Mamba-2. Existen además otros dos diseños.

Falcon-H1, de TII, ejecuta *en paralelo* cabezas de atención y de Mamba-2 dentro de cada capa, en lugar de alternarlas. Qwen3-Next y Kimi Linear cambian Mamba por otra recurrencia, la regla delta con compuertas, que escribe en el estado de manera más selectiva; a esa familia le dediqué [un artículo sobre la atención híbrida](https://modelsofmind.com/blog/2026/hybrid-attention/).

No todos se han quedado con la mezcla. MiniMax usó atención lineal en la mayoría de las capas de MiniMax-01 y en MiniMax-M2 volvió a la atención completa en todas.

## 11. Qué se gana con la selectividad
{: id="11-what-selectivity-buys"}

En la sección 3 dije que una capa cuyo paso, $$B$$ y $$C$$ dependen del token puede hacer algo imposible para una invariante en el tiempo, extraer unos pocos tokens de una corriente de ruido y conservar solo esos. Vamos a comprobarlo con la *copia selectiva*, la tarea de juguete del artículo de Mamba.

Una secuencia de 256 tokens es casi toda ruido. En dieciséis posiciones elegidas al azar hay tokens de color, con dieciséis colores posibles. Después vienen dieciséis marcas, y en ellas el modelo tiene que repetir los colores en orden. Quien conteste al azar acertará uno de cada dieciséis.

Entrenamos desde cero dos modelos, cada uno con dos capas de Mamba-2 de ancho 64, iguales en todo menos en una cosa. En el primero, el paso, $$B$$ y $$C$$ salen de cada token, como en Mamba.

En el segundo son constantes aprendidas, las mismas para todos los tokens, y con eso la parte de espacio de estados queda lineal e invariante en el tiempo, el tipo de capa que era S4. `Mixer2` pide los tres valores a su método `select`, y el segundo modelo solo reemplaza ese método.

```python
COLOURS, TO_COPY = 16, 16
MARKER = COLOURS + 1  # 0 is noise, 1 to 16 are the colours


def copying_batch(n, length):
    # TO_COPY coloured tokens at random places among `length` noise tokens, then markers
    where = torch.rand(n, length).argsort(dim=1)[:, :TO_COPY].sort(dim=1).values
    colours = torch.randint(1, COLOURS + 1, (n, TO_COPY))
    ids = torch.zeros(n, length + TO_COPY, dtype=torch.long)
    ids.scatter_(1, where, colours)
    ids[:, length:] = MARKER
    return ids, colours


class FixedMixer2(Mixer2):
    """The same layer with one step, B and C learned for all tokens, as in S4."""

    def __init__(self, c):
        super().__init__(c)
        self.b_fixed = nn.Parameter(torch.randn(self.groups * self.n) / self.n**0.5)
        self.c_fixed = nn.Parameter(torch.randn(self.groups * self.n) / self.n**0.5)

    def select(self, dt, b, c):
        step = F.softplus(self.dt_bias.float()).expand(dt.shape)
        return step, self.b_fixed.expand(b.shape), self.c_fixed.expand(c.shape)


def copier(mixer):
    c = dict(
        vocab_size=COLOURS + 2,
        hidden_size=64,
        num_heads=4,
        head_dim=32,
        state_size=32,
        n_groups=1,
        conv_kernel=4,
        num_hidden_layers=2,
        layer_norm_epsilon=1e-5,
        chunk_size=64,
    )
    torch.manual_seed(SEED)
    model = Mamba2(c, mixer)
    with torch.no_grad():  # Mamba's initialisation: several time scales, small steps
        for block in model.layers:
            m = block.mixer
            m.A_log.copy_(torch.log(torch.linspace(1, 16, m.heads)))
            step = torch.logspace(-3, -1, m.heads)
            m.dt_bias.copy_(step + torch.log(-torch.expm1(-step)))  # softplus inverse
    return model.to(device)


ids, colours = copying_batch(1, 64)
glyph = {0: "·", MARKER: "?"}
shown = " ".join(glyph.get(t, str(t)) for t in ids[0].tolist())
print("one sequence, 64 noise tokens shown as dots:")
print(shown[:94])
print(shown[94:])
print("the answer:", " ".join(map(str, colours[0].tolist())))
```

<pre class="tfs-printed" markdown="0"><code>one sequence, 64 noise tokens shown as dots:
13 · · · · 1 · 10 14 · 1 · · · · · 10 · · 2 · · · · · 7 · · · · · · · · · · 16 10 · 11 13 9 · 
· 2 · · · · · · · · · 2 · · · · · · · 16 · ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ?
the answer: 13 1 10 14 1 10 2 7 16 10 11 13 9 2 2 16</code></pre>

El modelo contesta como lo hace un modelo de lenguaje, con una posición de adelanto. Su salida en el último token de ruido dice el primer color, y la de cada marca, el siguiente. Los dos tienen el mismo presupuesto, 6000 pasos de 64 secuencias, unos minutos por modelo en una T4.

```python
COPY_LENGTH = 64 if SMOKE else 256
COPY_STEPS = 40 if SMOKE else 6000


def copying_accuracy(model, length, n=512):
    ids, colours = copying_batch(n, length)
    with torch.no_grad():
        guess = model(ids.to(device))[:, length - 1 : length + TO_COPY - 1].argmax(-1)
    return (guess.cpu() == colours).float().mean().item()


def train_copier(mixer):
    model = copier(mixer)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=3e-3, total_steps=COPY_STEPS, pct_start=0.1
    )
    curve = []
    for step in range(1, COPY_STEPS + 1):
        ids, colours = copying_batch(64, COPY_LENGTH)
        logits = model(ids.to(device))[:, COPY_LENGTH - 1 : COPY_LENGTH + TO_COPY - 1]
        target = colours.to(device).reshape(-1)
        loss = F.cross_entropy(logits.reshape(-1, COLOURS + 2), target)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        schedule.step()
        if step % max(1, COPY_STEPS // 24) == 0:
            curve.append((step, copying_accuracy(model, COPY_LENGTH)))
    return model, curve


copiers, curves = {}, {}
for name, mixer in [("selective", Mixer2), ("fixed step, B and C", FixedMixer2)]:
    start = time.time()
    copiers[name], curves[name] = train_copier(mixer)
    print(f"{name:20} accuracy {curves[name][-1][1]:.3f}  in {time.time() - start:.0f} s")

fig, ax = plt.subplots(figsize=(6.4, 3.4))
for name, color in [("selective", COLORS["att"]), ("fixed step, B and C", COLORS["muted"])]:
    steps, accuracy = zip(*curves[name])
    ax.plot(steps, accuracy, color=color, marker="o", markersize=3, label=name)
ax.axhline(1 / COLOURS, color=COLORS["line"], linestyle=":", linewidth=1)
guess_y = 1 / COLOURS + 0.03
ax.text(COPY_STEPS, guess_y, "guessing", color=COLORS["muted"], ha="right", fontsize=9)
ax.set_ylim(0, 1.02)
ax.set_xlabel("training step")
ax.set_ylabel("coloured tokens copied")
ax.set_title(f"Selective copying, {COPY_LENGTH} tokens, two Mamba-2 layers")
ax.legend(frameon=False)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>selective            accuracy 0.997  in 235 s
fixed step, B and C  accuracy 0.065  in 231 s</code></pre>

<img class="tfs-output" src="/assets/posts/arch/10/es/output-08.png" alt="El modelo selectivo aprende a copiar los colores y el otro se queda donde empezó. Proporción de tokens de color copiados según el paso de entrenamiento, con secuencias de 256 tokens y dos capas de Mamba-2: la curva selectiva pasa de 0,8 hacia el paso 2000 y termina casi en 1; la del paso, B y C fijos sigue pegada a la línea del azar, en 0,06, durante los 6000 pasos" loading="lazy">

El modelo selectivo aprende la tarea dentro del presupuesto, casi hasta el último token; el fijo no se despega de la línea del azar. En el artículo entrenaron mucho más tiempo una capa fija de este tipo, y llegó a copiar más o menos la mitad, pero no pasó de ahí. Haga lo que haga, tiene que escribir en el estado todos los tokens de la misma manera, ruido incluido.

¿Por qué uno funciona y el otro no? La respuesta está en los propios pasos del modelo selectivo. Aquí hay una secuencia y, para cada posición, el paso $$\Delta$$ que eligió la segunda capa, promediado sobre sus cuatro cabezas. Un paso grande escribe el token en el estado y deja que lo anterior se borre; con un paso casi nulo, el token pasa como si no estuviera.

```python
model = copiers["selective"]
mixer = model.layers[1].mixer
mixer.keep = True
ids, colours = copying_batch(1, COPY_LENGTH)
with torch.no_grad():
    model(ids.to(device))
mixer.keep = False
chosen = mixer.parts[1][0].mean(-1).cpu().numpy()  # (positions,), the step of every token
kind = ids[0].numpy()

fig, ax = plt.subplots(figsize=(11, 2.8))
for which, color, label in [
    (kind == 0, COLORS["line"], "noise"),
    ((kind > 0) & (kind <= COLOURS), COLORS["dec"], "coloured"),
    (kind == MARKER, COLORS["data"], "marker"),
]:
    where = np.flatnonzero(which)
    ax.bar(where, chosen[where], width=1.0, color=color, label=label)
fixed = copiers["fixed step, B and C"].layers[1].mixer
fixed_step = F.softplus(fixed.dt_bias).mean().item()
ax.axhline(fixed_step, color=COLORS["muted"], linestyle="--", linewidth=1)
note = "the fixed model's step, the same for every token"
ax.text(2, fixed_step * 1.15, note, color=COLORS["muted"], fontsize=9)
ax.set_xlabel("position in the sequence")
ax.set_ylabel("step Δ, layer 2")
ax.set_title("What the selective model writes down: only the coloured tokens")
ax.legend(frameon=False, ncol=3, loc="upper left")
plt.show()
for name, which in [("coloured", (kind > 0) & (kind <= COLOURS)), ("noise", kind == 0)]:
    print(f"mean step on {name} tokens: {chosen[which].mean():.4f}")
```

<img class="tfs-output" src="/assets/posts/arch/10/es/output-09.png" alt="El modelo selectivo abre el estado para los tokens de color y casi lo cierra para el ruido. Paso Δ de la segunda capa en cada posición de una secuencia: los tokens de color, en rojo, son barras altas y aisladas, de 0,13 a casi 0,9; el ruido, en gris, tiene pasos grandes solo al principio y después casi desaparece; las marcas, en naranja, suben un poco al final. La línea discontinua es el paso del modelo fijo, uno para todos los tokens" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>mean step on coloured tokens: 0.3641
mean step on noise tokens: 0.0297</code></pre>

Nadie le dijo al modelo qué tokens importan. Aprendió a dar pasos grandes a los de color y casi nulos a los de ruido, que pasan de largo sin tocar el estado.

La excepción está justo al principio, donde el ruido también recibe pasos grandes. El estado aún no guarda nada, escribir encima no cuesta, y el entrenamiento nunca tuvo motivo para bajarlos.

El modelo fijo tiene un solo paso para todo y escribe el ruido igual que los colores, así que los dieciséis colores se pierden entre cientos de tokens de ruido.

A un estado que solo se abre para lo que importa no debería afectarle cuánto ruido haya alrededor. La prueba siguiente deja los dieciséis tokens de color y alarga el ruido hasta dos, cuatro y ocho veces la longitud del entrenamiento.

```python
rows = []
for factor in [1, 2, 4, 8]:
    length = COPY_LENGTH * factor
    row = {"noise tokens": length}
    for name, model in copiers.items():
        row[name] = copying_accuracy(model, length, n=128)
    rows.append(row)
table(pd.DataFrame(rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">noise tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">selective</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">fixed step, B and C</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.997</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.068</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.999</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.060</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.992</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.061</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.841</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.068</td></tr></tbody></table></div>

Entrenado con 256 tokens, el modelo selectivo copia casi todos los colores con una longitud cuatro veces mayor. Con una ocho veces mayor el ruido empieza a perjudicarlo, y aun así acierta el 84%. Es el caso ideal para la selectividad, unas pocas cosas que conviene guardar en una corriente larga.

Ya vimos su límite en la sección 9. Cuando hay que guardar todas las palabras de una lista larga, el estado de tamaño fijo se queda corto, y ese es el trabajo que los híbridos de la sección 10 le dejan a la atención.

## 12. Dónde están hoy los modelos de espacio de estados
{: id="12-where-state-space-models-are-today"}

**Mamba puro a gran escala.** Mistral publicó Codestral Mamba 7B en julio de 2024 y TII, un mes después, Falcon Mamba 7B, los primeros modelos puros de espacio de estados de ese tamaño que compitieron con los Transformers en los benchmarks habituales. El grupo de Gu y Dao siguió hasta Mamba-3, en 2026, con una actualización del estado más rica y una decodificación más rápida.

**Los híbridos, por defecto.** Cuando importan el contexto largo y un servicio barato, lo que se publica es una mezcla. Jamba, Zamba2, Nemotron-H y Granite 4.0 H reservan unas pocas capas de atención para recordar con exactitud y dejan el resto a Mamba; Falcon-H1 junta las dos en cada capa.

AI21 probó Mamba-2 para Jamba 1.5 y se quedó con Mamba-1, que funcionaba mejor junto a la atención. La versión más nueva no siempre es la mejor pareja.

**Más allá del texto.** Su terreno natural son las secuencias largas de alfabeto sencillo, como el ADN, el audio y las series temporales.

El pasaporte de Mamba, que convirtió los modelos de espacio de estados en una tecnología del lenguaje:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/10/es/passport-light.png" width="760" alt="El pasaporte de Mamba. Publicado en diciembre de 2023 por Albert Gu, de la Universidad Carnegie Mellon, y Tri Dao, de Princeton, con licencia Apache 2.0. Tipo: modelo selectivo de espacio de estados, sin atención ni MLP. Tamaños: de 130 millones a 2800 millones de parámetros. Preentrenamiento: 300 mil millones de tokens del Pile, con contexto de 2048. Estado: en mamba-130m, 1536 canales de 16 números por capa, más las tres últimas entradas de la convolución. Posiciones: ninguna, el orden lo da la recurrencia. Generación: la misma memoria y el mismo tiempo para cada token. Sirve para secuencias largas a costo lineal, ADN y audio. No sirve para recordar con exactitud tramos largos; para eso hay que juntarlo con la atención" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/10/es/passport-dark.png" width="760" alt="El pasaporte de Mamba. Publicado en diciembre de 2023 por Albert Gu, de la Universidad Carnegie Mellon, y Tri Dao, de Princeton, con licencia Apache 2.0. Tipo: modelo selectivo de espacio de estados, sin atención ni MLP. Tamaños: de 130 millones a 2800 millones de parámetros. Preentrenamiento: 300 mil millones de tokens del Pile, con contexto de 2048. Estado: en mamba-130m, 1536 canales de 16 números por capa, más las tres últimas entradas de la convolución. Posiciones: ninguna, el orden lo da la recurrencia. Generación: la misma memoria y el mismo tiempo para cada token. Sirve para secuencias largas a costo lineal, ADN y audio. No sirve para recordar con exactitud tramos largos; para eso hay que juntarlo con la atención" loading="lazy">

## Fuentes
{: id="references"}

1. {:#ref-1} Kalman, R. E. (1960). [A new approach to linear filtering and prediction problems](https://doi.org/10.1115/1.3662552). *Journal of Basic Engineering*, 82(1), 35–45.
2. {:#ref-2} Gu, A., Goel, K., & Ré, C. (2022). [Efficiently modeling long sequences with structured state spaces](https://arxiv.org/abs/2111.00396). *ICLR 2022*.
3. {:#ref-3} Gu, A., & Dao, T. (2023). [Mamba: linear-time sequence modeling with selective state spaces](https://arxiv.org/abs/2312.00752). arXiv:2312.00752.
4. {:#ref-4} Dao, T., & Gu, A. (2024). [Transformers are SSMs: generalized models and efficient algorithms through structured state space duality](https://arxiv.org/abs/2405.21060). *ICML 2024*.
5. {:#ref-5} Biderman, S., Schoelkopf, H., Anthony, Q., et al. (2023). [Pythia: a suite for analyzing large language models across training and scaling](https://arxiv.org/abs/2304.01373). *ICML 2023*.
6. {:#ref-6} Jelassi, S., Brandfonbrener, D., Kakade, S. M., & Malach, E. (2024). [Repeat after me: Transformers are better than state space models at copying](https://arxiv.org/abs/2402.01032). arXiv:2402.01032.
7. {:#ref-7} Arora, S., Eyuboglu, S., Timalsina, A., et al. (2023). [Zoology: measuring and improving recall in efficient language models](https://arxiv.org/abs/2312.04927). arXiv:2312.04927.
8. {:#ref-8} Lieber, O., Lenz, B., Bata, H., et al. (2024). [Jamba: a hybrid Transformer–Mamba language model](https://arxiv.org/abs/2403.19887). arXiv:2403.19887.
9. {:#ref-9} Hillis, W. D., & Steele, G. L. (1986). [Data parallel algorithms](https://doi.org/10.1145/7902.7903). *Communications of the ACM*, 29(12), 1170–1183.
{: .tfs-refs}

{% endraw %}
