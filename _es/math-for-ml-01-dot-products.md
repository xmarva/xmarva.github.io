---
layout: post
lang: es
permalink: /es/blog/2026/math-for-ml-01-dot-products/
title: "El producto escalar y la similitud del coseno en 4096 dimensiones"
date: 2026-12-30 09:01:00
description: "Por qué 0,30 en un modelo vale casi tanto como 0,78 en otro, qué similitud del coseno es buena y cómo la culpa se vuelve la palabra más cercana al lunes."
tags: [math-for-ml, linear-algebra, cosine-similarity, embeddings, attention, johnson-lindenstrauss, qwen3, kimi-k2]
categories: machine-learning
thumbnail: /assets/posts/math/01/es/cover.png
og_image: https://modelsofmind.com/assets/posts/math/01/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Matemáticas del machine learning moderno</strong> · lección 1 de 21 · <a href="/teaching/math-for-machine-learning/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/math-for-ml-01-dot-products-and-cosines">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/math-for-machine-learning/blob/main/notebooks/colab/m01_dot_products.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/math-for-machine-learning">código en GitHub</a></p>

En algún lugar de su código, o del código de un colega al que respeta, hay una línea como `if similarity > 0.7`. Pregunte de dónde salió ese 0,7 y le dirán que parecía razonable.

Pongámoslo a prueba. Un modelo da a dos palabras una similitud de 0,78.

Otro modelo da a dos palabras 0,30. El máximo posible es 1. ¿En qué pareja están más cerca las palabras?

Es la misma pareja, *Monday* y *Tuesday*, lunes y martes. El 0,78 es de Qwen3-0.6B, un modelo de lenguaje tan pequeño que cabe en una portátil, y el 0,30, de Qwen3-8B, un modelo mucho mayor de la misma familia.

El grande conoce perfectamente los días de la semana. Con un umbral de 0,7 tendría que negar que el lunes tenga algo que ver con el martes.

Ese número se llama *similitud del coseno*. De él dependen la búsqueda semántica, las recomendaciones y los chatbots que, antes de responder, consultan los documentos que usted les dio.

La similitud del coseno se comporta como una nota escolar. Hay profesores que nunca ponen más de un ocho sobre diez y hay profesores que ponen un diez solo por asistir a clase.

Para saber cuánto vale una nota, hay que saber qué notas pone el mismo profesor a todos los demás. Con un coseno ocurre igual: hay que compararlo con los cosenos de pares aleatorios de palabras en el mismo modelo.

La cosa se complica. En algunos modelos se pueden cambiar los cosenos a voluntad sin que varíe ninguna de sus respuestas. Para verlo bastan una servilleta, dos películas y un espectador.

Describamos cada película con dos números: cuánto tiene de comedia y cuánto de espacio, el de los astronautas. La película A es $$(1, 1)$$. La película B es $$(1, -1)$$, igual de divertida, y el signo menos dice que en ella nadie sale de la Tierra.

Dibujadas como flechas, las dos películas forman un ángulo recto. El coseno de un ángulo recto es 0, de modo que, según esta medida, no tienen nada en común.

El espectador también se describe con dos números: cuánto le gusta la comedia y cuánto le gusta el espacio, por ejemplo $$(3, 1)$$. Para predecir cuánto le gustará una película, el modelo multiplica los números por parejas y suma los resultados: $$3 \cdot 1 + 1 \cdot 1 = 4$$ para la película A y $$3 \cdot 1 - 1 \cdot 1 = 2$$ para la película B.

Ahora multiplicamos por 3 el primer número de cada película y dividimos entre 3 el segundo. Con el espectador hacemos lo contrario.

Las películas pasan a ser $$(3, \frac13)$$ y $$(3, -\frac13)$$, el espectador pasa a ser $$(1, 3)$$, y las predicciones son $$1 \cdot 3 + 3 \cdot \frac13 = 4$$ y $$1 \cdot 3 - 3 \cdot \frac13 = 2$$, las mismas que antes. El coseno entre las dos películas es ahora 0,98. Si lo hacemos al revés, con el primer número entre 3 y el segundo por 3, sale −0,98.

<figure class="tfs-play tfs-stretch" markdown="0">
<p class="tfs-play-title">Estire el plano y observe los números de abajo</p>
<div class="tfs-stretch-planes">
<svg viewBox="-112 -112 224 224" role="img" aria-label="Dos películas dibujadas como flechas. Sus direcciones cambian con el control deslizante"><path class="axis" d="M-108 0H108M0 -108V108"/><text x="106" y="-6" text-anchor="end">comedia</text><text x="-6" y="-101" text-anchor="end">espacio</text><path class="arc"/><path class="a"/><path class="b"/><text class="a-name">A</text><text class="b-name">B</text></svg>
<svg viewBox="-12 -112 324 224" role="img" aria-label="El espectador dibujado como una flecha, estirado al revés que las películas"><path class="axis" d="M-8 0H306M0 -108V108"/><text x="304" y="-6" text-anchor="end">le gusta la comedia</text><text x="6" y="-101">le gusta el espacio</text><path class="u"/><text class="u-name">espectador</text></svg>
</div>
<dl><div><dt>predicción, película A</dt><dd class="pa">4,00</dd></div><div><dt>predicción, película B</dt><dd class="pb">2,00</dd></div><div class="hot"><dt>coseno de A y B</dt><dd class="cos">0,00</dd></div></dl>
<label><span>comedia <b class="by">× 1,0</b></span><input type="range" min="-100" max="100" step="1" value="0" aria-label="Estiramiento de la columna de la comedia"></label>
<figcaption>En las películas, el primer número se multiplica por el estiramiento y el segundo se divide entre él; en el espectador es al revés. Las predicciones se calculan de nuevo en cada paso.</figcaption>
<script>
(function () {
  var root = document.currentScript.parentNode;
  var pick = function (name) { return root.querySelector(name); };
  var slider = pick("input"), unit = 32;
  function arrow(x, y) {
    var tx = x * unit, ty = -y * unit, size = Math.sqrt(tx * tx + ty * ty), ux = tx / size, uy = ty / size;
    var bx = tx - ux * 9, by = ty - uy * 9;
    return "M0 0L" + bx + " " + by + "M" + tx + " " + ty + "L" + (bx - uy * 4.5) + " " + (by + ux * 4.5) + "L" + (bx + uy * 4.5) + " " + (by - ux * 4.5) + "Z";
  }
  function name(node, x, y, dx, dy) { node.setAttribute("x", x * unit + dx); node.setAttribute("y", -y * unit + dy); }
  function number(value) { return value.toFixed(2).replace(".", ",").replace("-0,00", "0,00").replace("-", "−"); }
  function draw() {
    var s = Math.pow(3, slider.value / 100);
    var a = [s, 1 / s], b = [s, -1 / s], u = [3 / s, s];
    pick(".a").setAttribute("d", arrow(a[0], a[1]));
    pick(".b").setAttribute("d", arrow(b[0], b[1]));
    pick(".u").setAttribute("d", arrow(u[0], u[1]));
    name(pick(".a-name"), a[0], a[1], 5, -5); name(pick(".b-name"), b[0], b[1], 5, 13); name(pick(".u-name"), u[0], u[1], u[0] > 7 ? -44 : 8, u[1] > 2.2 ? 12 : -8);
    var half = Math.atan2(a[1], a[0]), r = 20;
    pick(".arc").setAttribute("d", "M" + r * Math.cos(half) + " " + -r * Math.sin(half) + "A" + r + " " + r + " 0 0 1 " + r * Math.cos(half) + " " + r * Math.sin(half));
    var lengths = Math.sqrt((a[0] * a[0] + a[1] * a[1]) * (b[0] * b[0] + b[1] * b[1]));
    pick(".pa").textContent = number(u[0] * a[0] + u[1] * a[1]);
    pick(".pb").textContent = number(u[0] * b[0] + u[1] * b[1]);
    pick(".cos").textContent = number((a[0] * b[0] + a[1] * b[1]) / lengths);
    pick(".by").textContent = s >= 1 ? "× " + s.toFixed(1).replace(".", ",") : "÷ " + (1 / s).toFixed(1).replace(".", ",");
  }
  slider.addEventListener("input", draw);
  draw();
})();
</script>
</figure>

<noscript><img class="tfs-figure tfs-light" src="/assets/posts/math/01/es/stretch-light.png" width="760" alt="Las mismas dos películas y el mismo espectador en tres versiones de un modelo. En el centro, las películas son flechas en ángulo recto, coseno 0. A la izquierda, el plano está comprimido a lo ancho y las películas apuntan casi a lados opuestos, coseno −0,98. A la derecha está estirado a lo ancho y las flechas casi coinciden, coseno 0,98. En las tres versiones las predicciones son las mismas, 4 para la película A y 2 para la película B" loading="lazy"><img class="tfs-figure tfs-dark" src="/assets/posts/math/01/es/stretch-dark.png" width="760" alt="Las mismas dos películas y el mismo espectador en tres versiones de un modelo. En el centro, las películas son flechas en ángulo recto, coseno 0. A la izquierda, el plano está comprimido a lo ancho y las películas apuntan casi a lados opuestos, coseno −0,98. A la derecha está estirado a lo ancho y las flechas casi coinciden, coseno 0,98. En las tres versiones las predicciones son las mismas, 4 para la película A y 2 para la película B" loading="lazy"></noscript>

Para el espectador no ha cambiado nada, y dos películas que no tenían nada en común se han vuelto gemelas u opuestas, según se prefiera. Harald Steck, Chaitanya Ekanadham y Nathan Kallus, de Netflix, pusieron esa duda en el título de un artículo, [Is cosine-similarity of embeddings really about similarity?](https://arxiv.org/abs/2403.05440) (¿la similitud del coseno entre embeddings mide de verdad la similitud?).

En la sección 5 haremos lo mismo con un modelo de lenguaje en funcionamiento. En la tabla con la que elige la palabra siguiente, la vecina más cercana de <code markdown="0">&nbsp;Monday</code> pasa a ser <code markdown="0">&nbsp;guilt</code> (culpa), como muchos sospechábamos desde hace tiempo, y todas las respuestas del modelo quedan idénticas, hasta el último bit.

Antes de eso veremos de qué está hecha la similitud del coseno y mediremos cinco modelos, cada uno frente a sus propios pares aleatorios. Después tiraremos quince de cada dieciséis columnas de la tabla y veremos qué ángulos sobreviven. Y en las dos últimas secciones volverá la longitud de los vectores, que el coseno descarta, y estropeará el entrenamiento de un modelo grande.

**Qué hace falta**: algo de Python y el álgebra de la escuela. El notebook se ejecuta en una CPU en pocos minutos. Descarga unos 2,6 GB de modelos abiertos del Hub de Hugging Face, de los cuales 164 MB son el trozo de Qwen3-8B.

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
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from huggingface_hub import HfFileSystem, hf_hub_download
from scipy.stats import spearmanr
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

SMOKE = env.smoke()  # a quick check runs the lesson on less data; you run it in full
```

## 1. Qué mide el producto escalar
{: id="1-what-a-dot-product-measures"}

Un *vector* es una lista de números en un orden fijo. Un modelo de lenguaje tiene uno para cada [token](https://modelsofmind.com/glossary/token/), que es una palabra o un trozo de palabra.

En Qwen3-8B, el token <code markdown="0">&nbsp;Monday</code> es una lista de 4096 números, una fila de una tabla grande. La tabla se llenó durante el entrenamiento, y nadie dejó escrito qué significa ninguna de sus columnas.

Una lista de dos números se puede dibujar como una flecha en un papel. Con 4096 números es imposible, pero la aritmética es la misma, y enseguida veremos que la geometría también.

El *producto escalar* toma dos vectores del mismo tamaño y devuelve un solo número. Se multiplican posición por posición y se suma todo, como hicimos con el espectador y las películas:

$$\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{d} a_i\, b_i$$

Aquí $$d$$ es el número de dimensiones y $$a_i$$ es el número que ocupa la posición $$i$$ de $$\mathbf{a}$$. Donde los dos vectores tienen el mismo signo, la suma sube. Donde los signos difieren, baja, y un cero en cualquiera de los dos no aporta nada.

Ese número también se puede ver. Tome $$\mathbf{a} = (3, 4)$$ y $$\mathbf{b} = (5, 0)$$ e ilumine $$\mathbf{b}$$ justo desde arriba. La flecha $$\mathbf{a}$$ proyecta sobre ella una sombra de longitud 3, que se llama *proyección* de $$\mathbf{a}$$ sobre $$\mathbf{b}$$. La sombra multiplicada por la longitud de $$\mathbf{b}$$ es $$3 \cdot 5 = 15$$, y la aritmética da $$3 \cdot 5 + 4 \cdot 0 = 15$$.

<img class="tfs-figure tfs-light" src="/assets/posts/math/01/es/projection-light.png" width="760" alt="El producto escalar como sombra, en tres paneles. La flecha b es (5, 0) en los tres, y la flecha a tiene longitud 5. Cuando a es (3, 4), su sombra sobre b mide 3 y el producto escalar es 15. Cuando a es (0, 5), forma un ángulo recto con b, no da sombra y el producto escalar es 0. Cuando a es (−3, 4), la sombra cae al otro lado del origen y el producto escalar es −15" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/01/es/projection-dark.png" width="760" alt="El producto escalar como sombra, en tres paneles. La flecha b es (5, 0) en los tres, y la flecha a tiene longitud 5. Cuando a es (3, 4), su sombra sobre b mide 3 y el producto escalar es 15. Cuando a es (0, 5), forma un ángulo recto con b, no da sombra y el producto escalar es 0. Cuando a es (−3, 4), la sombra cae al otro lado del origen y el producto escalar es −15" loading="lazy">

La longitud de un vector sale del teorema de Pitágoras: se elevan los números al cuadrado, se suman y se saca la raíz cuadrada. Para $$(3, 4)$$ es $$\sqrt{9 + 16} = 5$$. La suma de los cuadrados es el producto escalar del vector consigo mismo, y por eso $$\lVert \mathbf{a} \rVert = \sqrt{\mathbf{a} \cdot \mathbf{a}}$$, donde las barras dobles indican la longitud.

Escribamos ahora la sombra en símbolos. El ángulo entre los dos vectores es $$\theta$$:

$$\mathbf{a} \cdot \mathbf{b} = \lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert \cos\theta$$

El factor $$\lVert \mathbf{a} \rVert \cos\theta$$ es la sombra, porque en un triángulo rectángulo el lado contiguo al ángulo es la hipotenusa multiplicada por el coseno. Ese factor es negativo cuando el ángulo pasa de 90° y la sombra cae al otro lado del origen.

¿Qué tiene que ver una suma de productos con las sombras? Para averiguarlo, midamos de dos maneras la distancia entre las puntas de las dos flechas. El teorema de Pitágoras, aplicado a las coordenadas, dice que

$$\begin{aligned} \lVert \mathbf{a} - \mathbf{b} \rVert^2 &= \sum_i (a_i - b_i)^2 \\ &= \lVert \mathbf{a} \rVert^2 + \lVert \mathbf{b} \rVert^2 - 2 \sum_i a_i\, b_i. \end{aligned}$$

El teorema del coseno, el que se estudia en la escuela, aplicado al triángulo que forman las dos flechas, dice que

$$\lVert \mathbf{a} - \mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 + \lVert \mathbf{b} \rVert^2 - 2\, \lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert \cos\theta.$$

Es la misma distancia, de modo que los últimos términos son iguales, y esa igualdad es la fórmula de la sombra.

En ningún momento ha hecho falta saber cuántas dimensiones hay. Dos flechas cualesquiera están en un mismo plano, incluso en un espacio de 4096 dimensiones, y en ese plano forman un triángulo corriente. El ángulo entre <code markdown="0">&nbsp;Monday</code> y <code markdown="0">&nbsp;Tuesday</code> es tan real como el de la servilleta.

```python
def dot(a, b):
    return (a * b).sum()


def length(a):
    return dot(a, a) ** 0.5


def cosine(a, b):
    return dot(a, b) / (length(a) * length(b))


b = torch.tensor([5.0, 0.0])
for a in [torch.tensor([3.0, 4.0]), torch.tensor([0.0, 5.0]), torch.tensor([-3.0, 4.0])]:
    print(f"a = {a.tolist()}  a·b = {dot(a, b):5.1f}  length {length(a):.0f}  "
          f"cosine {cosine(a, b):5.2f}")
```

<pre class="tfs-printed" markdown="0"><code>a = [3.0, 4.0]  a·b =  15.0  length 5  cosine  0.60
a = [0.0, 5.0]  a·b =   0.0  length 5  cosine  0.00
a = [-3.0, 4.0]  a·b = -15.0  length 5  cosine -0.60</code></pre>

## 2. La similitud del coseno descarta las longitudes
{: id="2-cosine-similarity-drops-the-lengths"}

Un producto escalar reúne, por tanto, dos cosas: las longitudes de los vectores y el ángulo entre ellos. Si lo dividimos entre las dos longitudes, solo queda el ángulo:

$$\cos\theta = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert}$$

Esta es la similitud del coseno. Vale 1 para dos flechas que apuntan al mismo lado, 0 para un ángulo recto y −1 para dos flechas que apuntan a lados opuestos.

La longitud de un vector se llama también *norma*, y dividir un vector entre su norma, para que su longitud pase a ser 1, es *normalizarlo*. En los vectores normalizados, el coseno y el producto escalar son el mismo número.

Vamos ahora a un modelo real. Los pesos de Qwen3-8B, los números que aprendió en el entrenamiento, ocupan unos 16 GB, y solo nos hace falta el comienzo de una tabla. El archivo empieza con un encabezado que dice dónde está cada tabla, así que podemos pedirle al servidor solo los bytes que necesitamos y dejar el resto donde está.

```python
QWEN_8B = "Qwen/Qwen3-8B"
index = json.load(open(hf_hub_download(QWEN_8B, "model.safetensors.index.json")))
shard = f"{QWEN_8B}/{index['weight_map']['model.embed_tokens.weight']}"

hub = HfFileSystem()
header_size = int.from_bytes(hub.cat_file(shard, start=0, end=8), "little")
header = json.loads(hub.cat_file(shard, start=8, end=8 + header_size))
table_info = header["model.embed_tokens.weight"]
print(table_info["dtype"], table_info["shape"])

ROWS, DIM = 20_000, table_info["shape"][1]
start = 8 + header_size + table_info["data_offsets"][0]
raw = hub.cat_file(shard, start=start, end=start + ROWS * DIM * 2)  # 2 bytes a number
big = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).view(ROWS, DIM).float()
print(f"{len(raw) / 1e6:.0f} MB, {tuple(big.shape)}")
```

<pre class="tfs-printed" markdown="0"><code>BF16 [151936, 4096]
164 MB, (20000, 4096)</code></pre>

Cada fila es un [embedding](https://modelsofmind.com/glossary/embedding/), el vector que el modelo lee en lugar del token. Hemos tomado las 20 000 primeras, que son las de los tokens más comunes. Estos son, según el coseno, los vecinos más cercanos de tres palabras: lunes, cerebro y sueño.

```python
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")  # all Qwen3 models share it


def token_id(word):
    ids = tok.encode(word)
    assert len(ids) == 1, f"{word!r} is {len(ids)} tokens"
    return ids[0]


def visible(token):
    return token.replace(" ", "␣").replace("\n", "⏎")


def normalize(M):
    return M / M.norm(dim=1, keepdim=True)


def neighbours(M, word, k=5):
    unit = normalize(M)
    cosines = unit @ unit[token_id(word)]  # one dot product per row
    values, ids = cosines.topk(k + 1)
    names = [visible(tok.decode([i])) for i in ids[1:].tolist()]
    return [f"{name} {value:.2f}" for name, value in zip(names, values[1:])]


words = [" Monday", " brain", " dream"]
table(pd.DataFrame({visible(w): neighbours(big, w) for w in words}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">␣Monday</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">␣brain</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">␣dream</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Tuesday 0.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣heart 0.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Dream 0.28</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Wednesday 0.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣mind 0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣dreams 0.24</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Thursday 0.26</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣breast 0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">REAM 0.14</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Sunday 0.26</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣bird 0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣fantasy 0.13</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Friday 0.26</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣jaw 0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ream 0.13</td></tr></tbody></table></div>

El signo ␣ representa el espacio que va delante de la palabra y que forma parte del token.

Las palabras de las listas tienen sentido, pero los números que las acompañan parecen muy pobres. El día más cercano a <code markdown="0">&nbsp;Monday</code> obtiene 0,30 en una escala que llega hasta 1. En la sección siguiente veremos si eso es mucho o poco.

Antes, un vistazo a lo que la división ha descartado. Las filas de esta tabla tienen longitudes distintas, y las más cortas tienen algo en común.

```python
lengths = big.norm(dim=1)
place = lengths.argsort().argsort() + 1  # 1 is the shortest row
pairs = [(" lawy", " lawyer"), (" guarante", " guarantee"), (" weap", " weapon"),
         (" oppon", " opponent"), (" strugg", " struggle")]
rows = []
for piece, word in pairs:
    i, j = token_id(piece), token_id(word)
    rows.append([visible(piece), lengths[i].item(), place[i].item(),
                 visible(word), lengths[j].item()])
shortest = [tok.decode([i]) for i in lengths.argsort()[:100].tolist()]
broken = [t for t in shortest if "\ufffd" in t]  # the sign for bytes that make no character
print(f"median length {lengths.median():.2f}")
print(f"of the 100 shortest rows {len(broken)} are pieces of characters, "
      "lower-case ones among the rest:")
leftovers = ", ".join(t for t in shortest if t.isalpha() and t.islower())
print(textwrap.fill(leftovers, 76, initial_indent="  ", subsequent_indent="  "))
table(pd.DataFrame(rows, columns=["piece", "length", "place from the shortest",
                                  "whole word", "its length"]))
```

<pre class="tfs-printed" markdown="0"><code>median length 1.66
of the 100 shortest rows 38 are pieces of characters, lower-case ones among the rest:
  itempty, utowired, umbn, ecycle, unately, edback, redients, antity,
  ereotype, rray, contri, lluminate, theless, stroy, lyphicon, ntax,
  perature, izontal</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">piece</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">length</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">place from the shortest</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">whole word</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">its length</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣lawy</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣lawyer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.54</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣guarante</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.77</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣guarantee</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.70</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣weap</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.92</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣weapon</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.55</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣oppon</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.94</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣opponent</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.63</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣strugg</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.99</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">78</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣struggle</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.65</td></tr></tbody></table></div>

Las cien filas más cortas son sobras, como las virutas en el suelo de una carpintería. Hay finales de palabras, como `unately` y `redients`, y comienzos, como <code markdown="0">&nbsp;lawy</code>. Otras 38 filas contienen solo una parte de los bytes de un carácter, por ejemplo, de un carácter chino.

Esas sobras se deben a la manera en que un *tokenizador* fabrica los tokens. Va uniendo los vecinos que aparecen juntos con frecuencia: primero letras, luego trozos, luego palabras enteras. El de Qwen creó <code markdown="0">&nbsp;lawy</code> de camino a <code markdown="0">&nbsp;lawyer</code> (abogado), y en cuanto la palabra tuvo un token propio, el trozo casi dejó de aparecer en los textos.

Las filas cortas suelen explicarse así. Una fila que el modelo casi nunca lee casi nunca recibe correcciones. Mientras tanto, en la mayoría de los entrenamientos todos los números se acercan un poco a cero en cada paso, lo que se llama *decaimiento de pesos* (weight decay).

Si el decaimiento se aplica a la tabla, la fila olvidada se encoge. Si no se aplica, la fila se queda cerca de los valores pequeños con los que empezó.

Sander Land y Max Bartolo, de Cohere, usaron las filas cortas para buscar *glitch tokens*, tokens defectuosos que hacen que un modelo se comporte de forma extraña porque apenas los vio en el entrenamiento<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Land, S., &amp; Bartolo, M. (2024). Fishing for Magikarp: automatically detecting under-trained tokens in large language models. arXiv:2405.05417.">1</a>]</sup>.

La longitud, entonces, guarda alguna huella de la vida de un token, y el coseno la borra. Si lo que interesa es el significado del token, perderla es un precio razonable.

Si interesa saber cuántas veces ha visto el modelo ese token, hay que mirar la longitud. Volveremos a necesitarla en la sección 7.

## 3. En muchas dimensiones, los vectores aleatorios son casi perpendiculares
{: id="3-random-vectors-in-high-dimensions-are-almost-perpendicular"}

Para decidir si 0,30 es mucho o poco, hay que saber qué da el azar. Tomemos dos flechas que apuntan en direcciones aleatorias. En un dibujo plano, todos los ángulos entre ellas son igual de probables.

En tres dimensiones son más frecuentes los ángulos cercanos a 90°. Si la primera flecha apunta al polo norte de un globo terráqueo, el ángulo recto corresponde al ecuador, y a lo largo del ecuador hay más sitio que alrededor de los polos. Con cada dimensión que se añade, al ecuador le toca una parte mayor del espacio.

Para calcular cuánto crece esa parte, basta un razonamiento de simetría. Girar todo el espacio no cambia el ángulo entre dos flechas, así que lo giramos hasta que la primera apunte a lo largo del primer eje. El coseno es entonces $$u_1$$, la primera coordenada de la segunda flecha $$\mathbf{u}$$, cuya longitud fijamos en 1:

$$u_1^2 + u_2^2 + \dots + u_d^2 = 1.$$

Una dirección aleatoria no prefiere ningún eje, de modo que los $$d$$ cuadrados tienen el mismo promedio, y como suman 1, ese promedio es $$1/d$$. El coseno vale cero en promedio, porque una dirección y su opuesta son igual de probables. Su tamaño típico, la *desviación estándar*, es la raíz cuadrada del promedio de su cuadrado:

$$\text{tamaño típico de } \cos\theta = \frac{1}{\sqrt{d}}$$

En tres dimensiones es 0,58. En 4096, que es 64 al cuadrado, es $$1/64 \approx 0{,}016$$, más o menos un grado de diferencia con la perpendicular. Cada rayo de la figura es un vector aleatorio, dibujado con su ángulo verdadero respecto a la flecha horizontal.

<img class="tfs-figure tfs-light" src="/assets/posts/math/01/es/fans-light.png" width="760" alt="Cuatro semicírculos, para 3, 30, 300 y 4096 dimensiones. En cada uno hay 300 vectores aleatorios dibujados como rayos con su ángulo verdadero respecto a una flecha horizontal. En 3 dimensiones los rayos llenan el semicírculo. En 30 forman un abanico ancho en torno a la vertical, en 300 uno estrecho, y en 4096 un pincel fino y vertical, por lo general a un grado de la vertical. En el último panel, un rayo rojo, Tuesday medido con respecto a Monday en Qwen3-8B, está a 73 grados, muy lejos del pincel" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/01/es/fans-dark.png" width="760" alt="Cuatro semicírculos, para 3, 30, 300 y 4096 dimensiones. En cada uno hay 300 vectores aleatorios dibujados como rayos con su ángulo verdadero respecto a una flecha horizontal. En 3 dimensiones los rayos llenan el semicírculo. En 30 forman un abanico ancho en torno a la vertical, en 300 uno estrecho, y en 4096 un pincel fino y vertical, por lo general a un grado de la vertical. En el último panel, un rayo rojo, Tuesday medido con respecto a Monday en Qwen3-8B, está a 73 grados, muy lejos del pincel" loading="lazy">

El rayo rojo del último dibujo es <code markdown="0">&nbsp;Tuesday</code>, medido con respecto a <code markdown="0">&nbsp;Monday</code> en Qwen3-8B. Un coseno de 0,30 es un ángulo de 73°, y en un dibujo plano diríamos que es casi recto. En 4096 dimensiones está a unos diecinueve tamaños típicos de lo que da el azar.

```python
rows = []
for d in [2, 3, 30, 300, 4096]:
    a, b = torch.randn(20_000, d), torch.randn(20_000, d)
    c = (normalize(a) * normalize(b)).sum(1)
    near = (c.abs() < math.cos(math.radians(80))).float().mean()
    rows.append([d, c.std().item(), 1 / math.sqrt(d), f"{100 * near:.0f}%"])
monday_tuesday = cosine(big[token_id(" Monday")], big[token_id(" Tuesday")]).item()
print(f"Monday–Tuesday: cosine {monday_tuesday:.3f}, "
      f"angle {math.degrees(math.acos(monday_tuesday)):.0f}°, "
      f"{monday_tuesday * math.sqrt(DIM):.0f} times the typical size")
table(pd.DataFrame(rows, columns=["dimensions", "typical size, measured", "1/√d",
                                  "pairs within 10° of a right angle"]), digits=4)
```

<pre class="tfs-printed" markdown="0"><code>Monday–Tuesday: cosine 0.297, angle 73°, 19 times the typical size</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">dimensions</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">typical size, measured</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">1/√d</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">pairs within 10° of a right angle</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.7080</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.7071</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">11%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.5790</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.5774</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">18%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.1818</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.1826</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">65%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">300</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0576</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0577</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0156</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0156</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100%</td></tr></tbody></table></div>

El caso de las tres dimensiones quedó resuelto en el siglo III a. C. En *Sobre la esfera y el cilindro*, Arquímedes demostró que, si se corta una esfera en rodajas del mismo grosor, todas tienen [la misma superficie](https://en.wikipedia.org/wiki/On_the_Sphere_and_Cylinder), por distintas que parezcan.

La altura de un punto de la esfera es su coseno con la flecha vertical, así que en tres dimensiones todos los cosenos entre −1 y 1 son igual de probables.

(A pasos iguales del coseno corresponden pasos desiguales del ángulo: de 0 a 0,1 son unos 6°; de 0,9 a 1, unos 26°. Por eso los ángulos siguen agrupándose cerca de 90°.)

Con más dimensiones, esas mismas rodajas dejan de ser iguales.

<img class="tfs-figure tfs-light" src="/assets/posts/math/01/es/slices-light.png" width="760" alt="Una esfera cortada en diez rodajas del mismo grosor, con la proporción de direcciones aleatorias que cae en cada una. En 3 dimensiones cada rodaja recibe el 10%, como descubrió Arquímedes. En 30 dimensiones las dos rodajas contiguas al ecuador reciben el 36% cada una, y las exteriores, casi nada. En 4096 dimensiones las dos rodajas centrales se quedan con todo, el 50% cada una" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/01/es/slices-dark.png" width="760" alt="Una esfera cortada en diez rodajas del mismo grosor, con la proporción de direcciones aleatorias que cae en cada una. En 3 dimensiones cada rodaja recibe el 10%, como descubrió Arquímedes. En 30 dimensiones las dos rodajas contiguas al ecuador reciben el 36% cada una, y las exteriores, casi nada. En 4096 dimensiones las dos rodajas centrales se quedan con todo, el 50% cada una" loading="lazy">

Esto tiene un lado útil. En un espacio de $$d$$ dimensiones solo caben $$d$$ direcciones *exactamente* perpendiculares entre sí. Si nos conformamos con cosenos de entre −0,2 y 0,2, es decir, con ángulos entre 78° y 102°, caben muchísimas más.

La proporción de direcciones cuyo coseno con una dirección dada supera $$\varepsilon$$ es como mucho $$e^{-d\varepsilon^2/2}$$<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Ball, K. (1997). An elementary introduction to modern convex geometry. In S. Levy (Ed.), Flavors of Geometry, MSRI Publications 31, 1–58. Cambridge University Press.">2</a>]</sup>. Entre $$N$$ vectores aleatorios hay unos $$N^2/2$$ pares, y el coseno de cada par puede salirse del margen por dos lados, por encima de $$\varepsilon$$ o por debajo de $$-\varepsilon$$. Por eso esperamos menos de un par malo mientras se cumpla que

$$N^2 \, e^{-d\varepsilon^2/2} < 1, \qquad \text{es decir,} \qquad N < e^{d\varepsilon^2/4}.$$

Con el margen de ±0,2 y $$d = 1024$$, el límite es de unos 28 000 vectores, 27 por cada dimensión. Para $$d = 4096$$ es de unos $$6 \cdot 10^{17}$$. El primer caso es lo bastante pequeño para comprobarlo, así que generamos 20 000 vectores aleatorios y revisamos los 200 millones de pares.

```python
def largest_cosine(M, block=4_000):
    unit, largest = normalize(M), 0.0
    for i in range(0, len(unit), block):
        cosines = unit[i : i + block] @ unit[i:].T
        cosines.fill_diagonal_(0)  # a vector against itself
        largest = max(largest, cosines.abs().max().item())
    return largest


N = 2_000 if SMOKE else 20_000
worst = largest_cosine(torch.randn(N, 1024))
print(f"{N:,} random vectors in 1,024 dimensions, {N * (N - 1) // 2:,} pairs")
print(f"largest cosine {worst:.3f}, an angle of {math.degrees(math.acos(worst)):.1f}°")
for d in [1024, 4096]:
    room = math.exp(d * 0.2**2 / 4)
    print(f"d = {d}: room for {room:.1e} vectors with cosines within ±0.2")
```

<pre class="tfs-printed" markdown="0"><code>20,000 random vectors in 1,024 dimensions, 199,990,000 pairs
largest cosine 0.180, an angle of 79.6°
d = 1024: room for 2.8e+04 vectors with cosines within ±0.2
d = 4096: room for 6.1e+17 vectors with cosines within ±0.2</code></pre>

Hasta en el par más cercano de los 200 millones, los dos vectores están separados por 80°. Las redes neuronales, al parecer, aprovechan ese espacio.

Un modelo puede guardar muchos más conceptos que dimensiones tiene, cada uno en su propia dirección, a cambio de que se estorben un poco entre sí. Eso se llama *superposición*<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Elhage, N., Hume, T., Olsson, C., et al. (2022). Toy models of superposition. Transformer Circuits Thread.">3</a>]</sup>, y en la lección 20 la veremos por dentro.

## 4. ¿Qué similitud del coseno es buena?
{: id="4-what-is-a-good-cosine-similarity"}

Mucha gente escribe esta pregunta en los buscadores, y una respuesta honesta empieza con otra: ¿en qué modelo? Aquí están los mismos pares de palabras en los dos modelos del principio. Qwen3-0.6B es tan pequeño que se puede cargar entero, y su tabla tiene 1024 columnas.

```python
QWEN_SMALL = "Qwen/Qwen3-0.6B"
small_lm = AutoModelForCausalLM.from_pretrained(QWEN_SMALL, dtype=torch.float32).eval()
small = small_lm.model.embed_tokens.weight.detach()[:ROWS].clone()

pairs = [(" Monday", " Tuesday"), (" three", " four"), (" mother", " father"),
         (" brain", " mind"), (" Paris", " Berlin"), (" Monday", " brain")]
models = {"Qwen3-0.6B": small, "Qwen3-8B": big}
some = torch.randperm(ROWS)[:5_000]
upper = torch.triu_indices(len(some), len(some), offset=1)
chance, columns = {}, {"pair": [f"{a} –{b}" for a, b in pairs]}
for name, M in models.items():
    unit = normalize(M)
    chance[name] = (unit[some] @ unit[some].T)[upper[0], upper[1]]
    values = [(unit[token_id(a)] @ unit[token_id(b)]).item() for a, b in pairs]
    higher = [(chance[name] > v).float().mean().item() for v in values]
    columns[name] = values
    columns[f"{name}, random pairs above"] = [f"{100 * h:.3f}%" for h in higher]
table(pd.DataFrame(columns))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">pair</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Qwen3-0.6B</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Qwen3-0.6B, random pairs above</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Qwen3-8B</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Qwen3-8B, random pairs above</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> Monday – Tuesday</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.78</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.002%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.004%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> three – four</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.007%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.33</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.003%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> mother – father</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.63</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.011%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.006%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> brain – mind</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.036%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.090%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> Paris – Berlin</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.045%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.055%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> Monday – brain</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.04</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">49.984%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.04</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">16.937%</td></tr></tbody></table></div>

Ahí están, 0,78 y 0,30 para los mismos dos días.

Las columnas con porcentajes muestran lo raro que es cada uno de esos números en su modelo. Tomamos 12 millones de pares de tokens aleatorios en cada modelo y contamos cuántos tienen un coseno mayor.

En los dos modelos, solo unos pocos pares de cada cien mil superan a <code markdown="0">&nbsp;Monday</code> y <code markdown="0">&nbsp;Tuesday</code>. Entre los pares aleatorios de su propio modelo, 0,30 es tan raro como 0,78.

¿Cómo son esos dos números por dentro? Si llevamos los dos vectores a longitud 1, su coseno es una suma a lo largo de las columnas.

Una columna suma cuando las dos palabras tienen en ella el mismo signo y resta cuando los signos difieren. Contemos los signos.

```python
rows = []
for name, M in models.items():
    unit = normalize(M)
    steps = unit * unit[token_id(" Monday")]  # what every column adds, for every token
    tuesday = steps[token_id(" Tuesday")]
    angle = math.degrees(math.acos(tuesday.sum()))
    crowd = steps.sum(1)
    crowd = crowd[crowd < 0.999]  # everybody except Monday itself
    rows.append([name, f"{angle:.0f}°", f"{angle / 180:.0%}",
                 f"{(tuesday < 0).float().mean():.0%}", f"{(steps < 0).float().mean():.0%}",
                 tuesday.abs().max().item(),
                 f"{((tuesday.sum() - crowd.mean()) / crowd.std()).item():.1f}"])
table(pd.DataFrame(rows, columns=["model", "angle", "angle ÷ 180°", "signs differ, Tuesday",
                                  "signs differ, any token", "largest step",
                                  "height over the crowd, in its spreads"]), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">angle</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">angle ÷ 180°</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">signs differ, Tuesday</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">signs differ, any token</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">largest step</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">height over the crowd, in its spreads</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3-0.6B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">39°</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">22%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">21%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">48%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.010</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">15.5</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3-8B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">73°</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">40%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">41%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">49%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.003</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">13.7</td></tr></tbody></table></div>

En el modelo grande, <code markdown="0">&nbsp;Monday</code> y <code markdown="0">&nbsp;Tuesday</code> tienen signos distintos en el 41% de las columnas y el mismo signo en el 59%.

Entre <code markdown="0">&nbsp;Monday</code> y cualquier otro token, los signos se reparten más o menos mitad y mitad. En la pareja de los dos días, entonces, los signos iguales tienen una mayoría modesta, pero la mantienen a lo largo de 4096 columnas, y ninguna columna aporta por sí sola más de 0,003.

En el modelo pequeño los signos difieren solo en el 21% de las columnas, y la suma sube hasta 0,78.

Compare en la tabla la columna *signs differ, Tuesday* (signos distintos) con la anterior. La proporción de signos distintos es casi exactamente el ángulo dividido entre 180°.

Para ver por qué, miremos el plano en el que están las dos flechas. Cada columna traza en él una recta que pasa por el origen, con el signo más a un lado de la recta y el menos al otro.

Las dos flechas reciben signos distintos cuando la recta pasa entre ellas. Si la recta tiene una dirección aleatoria, la probabilidad de que eso ocurra es el ángulo dividido entre 180°. Las columnas de un modelo entrenado no son aleatorias, y aun así dan casi lo mismo.

La última columna de la tabla compara <code markdown="0">&nbsp;Tuesday</code> con el grupo de todos los demás tokens, medidos también con respecto a <code markdown="0">&nbsp;Monday</code>. Toma la distancia de <code markdown="0">&nbsp;Tuesday</code> al centro del grupo y la divide entre la dispersión típica del grupo.

El resultado es de unos 14 en el modelo grande y de 15,5 en el pequeño. Es la comparación que nos faltaba al principio, y aquí está, columna por columna:

<figure class="tfs-play tfs-film" markdown="0">
<video class="tfs-light" src="/assets/posts/math/01/walks-film-es-light.mp4" poster="/assets/posts/math/01/walks-film-es-light.webp" width="760" height="560" controls muted loop playsinline preload="none" aria-label="El coseno de Monday y Tuesday crece columna por columna. En la tabla de Qwen3-8B, las 20 primeras columnas dejan la suma cerca de cero y las 4096 la llevan a 0,30, mientras que las sumas de las palabras aleatorias se quedan cerca de cero. En el modelo pequeño, Qwen3-0.6B, las mismas palabras llegan a 0,78, y las palabras aleatorias también están más dispersas. Cuando la figura izquierda se estira hasta que las palabras aleatorias ocupan la misma altura en las dos, 0,30 queda casi tan alto como 0,78"></video>
<video class="tfs-dark" src="/assets/posts/math/01/walks-film-es-dark.mp4" poster="/assets/posts/math/01/walks-film-es-dark.webp" width="760" height="560" controls muted loop playsinline preload="none" aria-label="El mismo video con los colores del tema oscuro"></video>
<div class="tfs-modes" hidden><button type="button" data-film="toggle" data-pause="Pausa">Reproducir</button><button type="button" data-film="restart">Desde el principio</button></div>
<script>
(function () {
  var root = document.currentScript.parentNode, films = root.querySelectorAll("video");
  var toggle = root.querySelector("[data-film='toggle']"), words = { play: toggle.textContent, pause: toggle.dataset.pause };
  var waits = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  function shown() { return getComputedStyle(films[0]).display === "none" ? films[1] : films[0]; }
  function play(film) { film.muted = true; film.play()["catch"](function () {}); }
  function name() { toggle.textContent = shown().paused ? words.play : words.pause; }
  var screen = new IntersectionObserver(function (entries) {
    entries.forEach(function (entry) {
      if (!entry.isIntersecting) entry.target.pause();
      else if (!waits) play(entry.target);
      name();
    });
  }, { threshold: 0.4 });
  films.forEach(function (film) {
    film.controls = false;
    film.addEventListener("play", name);
    film.addEventListener("pause", name);
    screen.observe(film);
  });
  toggle.addEventListener("click", function () {
    waits = !shown().paused;
    if (waits) shown().pause(); else play(shown());
  });
  root.querySelector("[data-film='restart']").addEventListener("click", function () {
    waits = false; shown().currentTime = 0; play(shown());
  });
  root.querySelector(".tfs-modes").hidden = false;
})();
</script>
</figure>

<noscript><img class="tfs-figure tfs-light" src="/assets/posts/math/01/es/walks-light.png" width="760" alt="El coseno de Monday y Tuesday sumado columna por columna en los dos modelos. En Qwen3-8B la suma sube casi en línea recta a lo largo de 4096 columnas y termina en 0,30. En Qwen3-0.6B sube a lo largo de 1024 columnas hasta 0,78. Debajo, las sumas de Monday con cien palabras aleatorias se quedan en un haz estrecho cerca de cero. El panel izquierdo está estirado para que los dos haces tengan la misma altura, y entonces 0,30 queda casi tan alto como 0,78" loading="lazy"><img class="tfs-figure tfs-dark" src="/assets/posts/math/01/es/walks-dark.png" width="760" alt="El coseno de Monday y Tuesday sumado columna por columna en los dos modelos. En Qwen3-8B la suma sube casi en línea recta a lo largo de 4096 columnas y termina en 0,30. En Qwen3-0.6B sube a lo largo de 1024 columnas hasta 0,78. Debajo, las sumas de Monday con cien palabras aleatorias se quedan en un haz estrecho cerca de cero. El panel izquierdo está estirado para que los dos haces tengan la misma altura, y entonces 0,30 queda casi tan alto como 0,78" loading="lazy"></noscript>

La comparación enseña a leer estos números. Por qué el entrenamiento dejó cosenos más pequeños en el modelo grande queda sin explicar.

Cien palabras aleatorias son un grupo pequeño. Aquí están los 12 millones de pares aleatorios.

```python
fig, axes = plt.subplots(2, 1, figsize=(8.5, 4.6), sharex=True)
for ax, (name, M) in zip(axes, models.items()):
    d = M.shape[1]
    grid = np.linspace(-0.2, 0.9, 1200)
    bell = np.exp(-(grid**2) * d / 2) * math.sqrt(d / (2 * math.pi))
    ax.hist(chance[name].numpy(), bins=300, range=(-0.2, 0.9), density=True,
            color=COLORS["data"], alpha=0.55, label="random tokens")
    ax.plot(grid, bell, color=COLORS["muted"], lw=1.4, label="random directions")
    top = ax.get_ylim()[1]
    for (a, b), height in zip([pairs[0], pairs[3]], [0.32, 0.55]):
        value = cosine(M[token_id(a)], M[token_id(b)]).item()
        ax.plot([value, value], [0, top * height], color=COLORS["dec"], lw=1.6)
        ax.text(value + 0.008, top * height * 0.86, f"{a} –{b}", color=COLORS["dec_ink"])
    ax.set_title(f"{name}, {d:,} dimensions")
    ax.set_yticks([])
axes[0].legend(loc="upper right")
axes[1].set_xlabel("cosine")
fig.suptitle("Cosines of random pairs of tokens in two Qwen models", x=0.02, ha="left")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/math/01/es/output-01.png" alt="Cosenos de pares aleatorios de tokens en dos modelos Qwen" loading="lazy">

La línea fina es lo que la sección 3 prometía para las direcciones aleatorias, y la colina de color está hecha de tokens reales. Los tokens cumplen la promesa solo a grandes rasgos. Sus cosenos se dispersan más, y toda la colina queda un poco a la derecha del cero. Por tanto, $$1/\sqrt{d}$$ es una buena vara de medir para direcciones aleatorias, y con ella contamos los diecinueve tamaños típicos de la sección 3. Con palabras reales hay que medir el grupo, como hicimos en la tabla.

El desplazamiento a la derecha tiene una explicación exacta. Tomemos $$N$$ vectores normalizados y promediemos los cosenos de todos los pares, contando también cada vector consigo mismo. La suma doble se separa en un producto de dos sumas idénticas:

$$\begin{aligned} &\frac{1}{N^2} \sum_{i} \sum_{j} \mathbf{u}_i \cdot \mathbf{u}_j \\ &= \Bigl(\frac{1}{N}\sum_i \mathbf{u}_i\Bigr) \cdot \Bigl(\frac{1}{N}\sum_j \mathbf{u}_j\Bigr) \\ &= \boldsymbol{\mu} \cdot \boldsymbol{\mu} = \lVert \boldsymbol{\mu} \rVert^2 \end{aligned}$$

Aquí $$\boldsymbol{\mu}$$ es el vector promedio, y el coseno promedio es el cuadrado de su longitud. Si los vectores apuntan en todas direcciones, se compensan, $$\boldsymbol{\mu}$$ queda cerca de cero y el coseno promedio también. Si comparten una dirección, todos los pares reciben unos puntos de regalo.

En los *codificadores de frases*, los modelos en los que se basa la mayoría de los buscadores semánticos, el regalo puede ser enorme. Un modelo así lee una frase, da a cada token un vector que depende de los tokens vecinos y reduce todos esos vectores a uno solo para la frase entera: MiniLM y E5 los promedian, BGE se queda con el primero.

Tomamos estos tres modelos y el [benchmark STS](https://arxiv.org/abs/1708.00055), cuya parte de prueba tiene 1379 pares de frases. Varias personas puntuaron de 0 a 5 la similitud de cada par.

```python
sts = load_dataset("sentence-transformers/stsb", split="test")
if SMOKE:
    sts = sts.select(range(100))
human = 5 * np.array(sts["score"])
print(sts["sentence1"][0], "|", sts["sentence2"][0], "| people say", human[0])

encoders = {  # name: (repository, how a sentence becomes one vector, required prefix)
    "MiniLM": ("sentence-transformers/all-MiniLM-L6-v2", "mean", ""),
    "BGE": ("BAAI/bge-small-en-v1.5", "first", ""),
    "E5": ("intfloat/e5-small-v2", "mean", "query: "),
}


@torch.no_grad()
def encode(sentences, repo, pooling, prefix):
    tokenizer = AutoTokenizer.from_pretrained(repo)
    encoder = AutoModel.from_pretrained(repo).eval()
    vectors = []
    for i in range(0, len(sentences), 64):
        texts = [prefix + s for s in sentences[i : i + 64]]
        batch = tokenizer(texts, padding=True, return_tensors="pt")
        states = encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        if pooling == "mean":
            vectors.append((states * mask).sum(1) / mask.sum(1))
        else:
            vectors.append(states[:, 0])
    return normalize(torch.cat(vectors))


left, right = {}, {}
for name, how in encoders.items():
    left[name] = encode(list(sts["sentence1"]), *how)
    right[name] = encode(list(sts["sentence2"]), *how)
```

<pre class="tfs-printed" markdown="0"><code>A girl is styling her hair. | A girl is brushing her hair. | people say 2.5</code></pre>

En cada modelo miramos dos grupos de pares: los que las personas puntuaron con 4 o más, cuyas frases significan casi lo mismo, y los formados al azar.

```python
shuffled = torch.randperm(len(sts))


def strangers(A, B):
    return (A * B[shuffled]).sum(1).numpy()  # almost every sentence meets a stranger


fig, axes = plt.subplots(3, 1, figsize=(8.5, 5.2), sharex=True)
rows = []
for ax, name in zip(axes, encoders):
    same = (left[name] * right[name]).sum(1).numpy()
    unrelated = strangers(left[name], right[name])
    mu = torch.cat([left[name], right[name]]).mean(0)
    rows.append([name, unrelated.mean(), dot(mu, mu).item(),
                 f"{100 * (unrelated > 0.7).mean():.0f}%",
                 np.quantile(unrelated, 0.99), same[human >= 4].mean(),
                 spearmanr(same, human).statistic])
    bins = np.linspace(-0.25, 1, 80)
    ax.hist(unrelated, bins, density=True, color=COLORS["data"], alpha=0.6,
            label="random pairs of sentences")
    ax.hist(same[human >= 4], bins, density=True, color=COLORS["enc"], alpha=0.6,
            label="pairs people rated 4 or higher")
    ax.axvline(0.7, color=COLORS["dec"], lw=1.4)
    ax.set_title(name)
    ax.set_yticks([])
axes[2].legend(loc="upper left")
axes[2].set_xlabel("cosine (the rose line is a threshold of 0.7)")
fig.suptitle("Cosines of unrelated and similar sentences", x=0.02, ha="left")
plt.tight_layout()
plt.show()
table(pd.DataFrame(rows, columns=["model", "random pairs, average", "squared length of μ",
                                  "random pairs above 0.7",
                                  "99% of random pairs are below",
                                  "similar pairs, average",
                                  "rank correlation with people"]))
```

<img class="tfs-output" src="/assets/posts/math/01/es/output-02.png" alt="Cosenos de frases sin relación y de frases parecidas" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">random pairs, average</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">squared length of μ</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">random pairs above 0.7</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">99% of random pairs are below</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">similar pairs, average</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">rank correlation with people</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MiniLM</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.02</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.02</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.37</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.84</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.82</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BGE</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.37</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.37</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.62</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.91</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.86</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">E5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">54%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.84</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.86</td></tr></tbody></table></div>

E5 es el profesor que pone un diez solo por asistir a clase. Dos frases que no tienen nada que ver obtienen en promedio 0,71, y más de la mitad de los pares aleatorios supera el umbral de 0,7. En MiniLM no lo supera casi ningún par aleatorio, aunque también queda por debajo más o menos uno de cada ocho pares parecidos.

Los tres modelos coinciden con las personas más o menos en la misma medida. La última columna de la tabla es la *correlación de rangos*, que solo compara el orden de los pares: 1 significa que el modelo los ordena exactamente igual que las personas. E5 juzga tan bien como los demás, solo que empieza a contar desde otro sitio.

Ya podemos contestar la pregunta de esta sección. Una buena similitud del coseno es la que su modelo da a los pares que usted considera parecidos, y para encontrarla ayudan dos mediciones.

La primera es el coseno por debajo del cual queda el 99% de los pares aleatorios. Hasta ahí, un coseno puede ser fruto del azar. En una búsqueda entre un millón de documentos, el 1% son diez mil, así que en ese caso tome un percentil más alto.

La segunda es el promedio de los pares que usted haya juzgado parecidos.

En MiniLM esos dos números son 0,37 y 0,84; en E5, 0,84 y 0,96. El mismo 0,8 indica un parecido claro en el primer modelo y podría ser puro azar en el segundo. Si necesita un solo umbral, búsquelo entre sus dos números, con pares que haya etiquetado usted.

La columna con el cuadrado de la longitud de $$\boldsymbol{\mu}$$ muestra el regalo de la fórmula de arriba. En E5 todas las frases se inclinan hacia una misma dirección, el cuadrado de la longitud del vector promedio es 0,71, y de ahí parte el coseno de dos frases sin relación.

Los autores de E5 [lo dicen en la ficha del modelo](https://huggingface.co/intfloat/e5-small-v2#faq): lo entrenaron con una temperatura muy baja, y «lo que importa es el orden relativo de las puntuaciones». La temperatura es un ajuste del entrenamiento, y de ella depende cuál es la menor diferencia entre dos cosenos que todavía cuenta (lección 7). Cuando basta una centésima, el modelo no tiene motivos para separar más los cosenos.

<img class="tfs-figure tfs-light" src="/assets/posts/math/01/es/cone-light.png" width="760" alt="Por qué dos frases sin relación pueden tener un coseno de 0,7. A la izquierda, los embeddings de las frases son flechas dentro de un cono estrecho en torno a su vector promedio mu, y por eso dos cualesquiera forman un ángulo pequeño. A la derecha se ha restado el promedio: las flechas salen del centro del haz y apuntan en todas direcciones, y las que no tienen relación vuelven a formar un ángulo casi recto" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/01/es/cone-dark.png" width="760" alt="Por qué dos frases sin relación pueden tener un coseno de 0,7. A la izquierda, los embeddings de las frases son flechas dentro de un cono estrecho en torno a su vector promedio mu, y por eso dos cualesquiera forman un ángulo pequeño. A la derecha se ha restado el promedio: las flechas salen del centro del haz y apuntan en todas direcciones, y las que no tienen relación vuelven a formar un ángulo casi recto" loading="lazy">

Si quiere que el cero vuelva a significar «sin relación», reste el vector promedio y normalice otra vez. Jiaqi Mu y Pramod Viswanath lo propusieron para vectores de palabras, y quitaban además unas pocas direcciones que comparten todas las palabras<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Mu, J., &amp; Viswanath, P. (2018). All-but-the-top: simple and effective postprocessing for word representations. ICLR 2018.">4</a>]</sup>.

```python
rows = []
for name in encoders:
    mu = torch.cat([left[name], right[name]]).mean(0)
    A, B = normalize(left[name] - mu), normalize(right[name] - mu)
    same, unrelated = (A * B).sum(1).numpy(), strangers(A, B)
    average = round(unrelated.mean(), 2) + 0.0  # + 0.0 turns −0.00 into 0.00
    rows.append([name, average, np.quantile(unrelated, 0.99),
                 same[human >= 4].mean(), spearmanr(same, human).statistic])
table(pd.DataFrame(rows, columns=["model, average subtracted", "random pairs, average",
                                  "99% of random pairs are below", "similar pairs, average",
                                  "rank correlation with people"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model, average subtracted</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">random pairs, average</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">99% of random pairs are below</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">similar pairs, average</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">rank correlation with people</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MiniLM</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.34</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.83</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.82</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BGE</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.01</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.87</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">E5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.87</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.86</td></tr></tbody></table></div>

Ahora el promedio de los pares aleatorios es cero en los tres modelos, y el de los pares parecidos está entre 0,83 y 0,87. El acuerdo con las personas apenas ha cambiado, de modo que los modelos saben lo mismo que antes y solo se ha movido el cero.

La dispersión de los pares aleatorios sigue siendo distinta en cada modelo, así que hay que seguir midiendo el primero de los dos números, el límite del 99%.

## 5. Un mismo modelo puede tener muchos juegos de cosenos
{: id="5-one-model-can-have-many-sets-of-cosines"}

Hasta aquí cada modelo tenía sus propios cosenos, y solo había que aprender a leerlos. El artículo de Netflix va más lejos.

En algunos modelos el entrenamiento fija solo las predicciones, y los cosenos dependen de una escala de las columnas que cualquiera puede cambiar sin alterar una sola predicción. Es lo que hicimos con las películas.

Tomemos un espectador $$\mathbf{v}$$ y una película $$\mathbf{f}$$. Multiplicamos cada número de la película por un número $$D_i$$ a nuestra elección, cualquiera menos cero, y dividimos entre él el número correspondiente del espectador:

$$\sum_{i=1}^{d} \frac{v_i}{D_i} \cdot f_i D_i = \sum_{i=1}^{d} v_i f_i$$

Cada $$D_i$$ se cancela, la predicción no cambia, y eso vale a la vez para todos los espectadores y todas las películas.

El coseno entre dos películas sí cambia, porque las dos se multiplicaron y nada se cancela. Después del estiramiento, el producto escalar de las películas $$\mathbf{b}$$ y $$\mathbf{c}$$ es

$$\sum_{i=1}^{d} D_i^2\, b_i\, c_i.$$

Cada columna recibe un peso que podemos elegir con libertad. Con pesos grandes en las columnas donde las dos películas coinciden, se vuelven gemelas; con pesos grandes en las columnas donde difieren, se vuelven opuestas. En la servilleta había dos columnas, una de cada clase.

Un modelo de lenguaje tiene la misma libertad en su último paso. Qwen3 convierte el texto leído hasta ese momento en un vector $$\hat{\mathbf{x}}$$, multiplica sus números por una lista de *ganancias* $$\mathbf{g}$$, aprendida en el entrenamiento, y para cada token $$t$$ calcula el producto escalar con su fila $$\mathbf{w}_t$$ de la tabla de salida:

$$\text{puntuación}_t = \sum_{i=1}^{d} \hat{x}_i \; g_i \, w_{ti}$$

Cuanto mayor es la puntuación, más probable es que ese token sea el siguiente. La ganancia y la tabla solo aparecen juntas, en el producto $$g_i w_{ti}$$. Si se multiplica por 4 una columna de la tabla y se divide entre 4 su ganancia, todas las puntuaciones quedan como estaban.

Qwen3-0.6B usa una sola tabla para dos tareas: con ella lee los tokens y con ella los puntúa. No tocamos la lectura y estiramos una copia aparte que solo sirve para puntuar. (Qwen3-8B tiene desde el principio dos tablas separadas.)

El objetivo es que <code markdown="0">&nbsp;Monday</code> quede más cerca de <code markdown="0">&nbsp;guilt</code> que de <code markdown="0">&nbsp;Tuesday</code>. En cada columna comparamos dos productos, el de los números de <code markdown="0">&nbsp;Monday</code> y <code markdown="0">&nbsp;guilt</code> y el de los números de <code markdown="0">&nbsp;Monday</code> y <code markdown="0">&nbsp;Tuesday</code>.

Donde el primer producto es mayor, la columna habla a favor de <code markdown="0">&nbsp;guilt</code>, y la multiplicamos por 4. Las demás columnas se dividen entre 4. Elegimos una potencia de dos porque una computadora multiplica por ella sin redondear.

```python
W = small_lm.lm_head.weight.detach().clone()  # the output table, one row per token
gain = small_lm.model.norm.weight.detach().clone()
monday, tuesday, guilt = [W[token_id(w)] for w in [" Monday", " Tuesday", " guilt"]]
for_guilt = monday * guilt > monday * tuesday
stretch = torch.where(for_guilt, 4.0, 0.25)
print(f"{for_guilt.sum()} columns multiplied by 4, {(~for_guilt).sum()} divided by 4")


@torch.no_grad()
def answer(text):
    inputs = tok(text, return_tensors="pt")
    scores = small_lm(**inputs).logits[0]
    written = small_lm.generate(**inputs, max_new_tokens=12, do_sample=False,
                                pad_token_id=0)
    return scores, tok.decode(written[0])


texts = ["The meeting was moved from Monday to", "What I feel on Monday morning is"]
original = [answer(text) for text in texts]
small_lm.lm_head.weight = torch.nn.Parameter(W * stretch)
small_lm.model.norm.weight.data = gain / stretch
for text, (scores, written) in zip(texts, original):
    new_scores, new_written = answer(text)
    assert torch.equal(new_scores, scores) and new_written == written
    print(f"{scores.numel():,} scores, all equal to the last bit")
    print(textwrap.fill(written, 76, initial_indent="  ", subsequent_indent="  "))

table(pd.DataFrame({"neighbours of Monday": neighbours(W, " Monday", 6),
                    "after the stretch": neighbours(W * stretch, " Monday", 6)}))
```

<pre class="tfs-printed" markdown="0"><code>347 columns multiplied by 4, 677 divided by 4
1,063,552 scores, all equal to the last bit
  The meeting was moved from Monday to Wednesday, and the meeting was held
  in the afternoon. The
1,063,552 scores, all equal to the last bit
  What I feel on Monday morning is that I am going to be a good person. I
  feel</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">neighbours of Monday</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">after the stretch</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Monday 0.79</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣guilt 0.75</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Tuesday 0.78</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Monday 0.74</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Wednesday 0.75</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣monday 0.67</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Thursday 0.75</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Mondays 0.58</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Friday 0.72</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Thursday 0.58</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣monday 0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Sunday 0.56</td></tr></tbody></table></div>

El modelo escribe las mismas palabras con las mismas puntuaciones, hasta el último bit. (El propósito de ser una buena persona, *a good person*, es cosa suya.) En su tabla de salida, <code markdown="0">&nbsp;guilt</code> es ahora la vecina más cercana de <code markdown="0">&nbsp;Monday</code>, por delante de `Monday` sin el espacio, y <code markdown="0">&nbsp;Tuesday</code> ha desaparecido de la lista.

Otro estiramiento enfrenta a los dos días entre sí.

```python
apart = torch.where(monday * tuesday > 0, 0.25, 4.0)
rows = []
for name, D in [("as trained", 1.0), ("towards guilt", stretch), ("days apart", apart)]:
    rows.append([name, cosine(monday * D, tuesday * D).item(),
                 cosine(monday * D, guilt * D).item()])
table(pd.DataFrame(rows, columns=["output table", "Monday – Tuesday", "Monday – guilt"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">output table</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Monday – Tuesday</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Monday – guilt</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">as trained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.78</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.16</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">towards guilt</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.75</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">days apart</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.04</td></tr></tbody></table></div>

Hay que ser justos con Qwen: elegimos estos estiramientos sabiendo lo que queríamos, y nadie entrena así un modelo. Lo que sí muestra el experimento es que las respuestas del modelo no permiten saber cuál de las tres tablas es la correcta.

Por lo general, algo en el entrenamiento elige una. El decaimiento de pesos, aplicado por separado a las dos tablas que se multiplican, como la de los espectadores y la de las películas, prefiere un equilibrio determinado entre ellas. Para el modelo sencillo de la servilleta, Steck y sus coautores demuestran que entonces los cosenos son únicos. Si esos cosenos únicos miden bien la similitud de significado es una pregunta que dejan abierta<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Steck, H., Ekanadham, C., &amp; Kallus, N. (2024). Is cosine-similarity of embeddings really about similarity? Companion Proceedings of the ACM Web Conference 2024. doi:10.1145/3589335.3651526.">5</a>]</sup>.

¿Cuándo se puede confiar, entonces, en un coseno? Mire para qué se entrenó el modelo. Los codificadores de frases de la sección 4 se entrenaron con el propio coseno.

Un estiramiento cambiaría justo los números que el entrenamiento estaba corrigiendo, y por eso sus cosenos están bien determinados.

Un sistema de recomendación o un modelo de lenguaje se entrena con productos escalares, y sus cosenos son un subproducto. Antes de fiarse de ellos, compruébelos con pares que haya juzgado usted.

Esto vale también para la tabla de las secciones 2 y 4, con la que Qwen lee. No se puede estirar con tanta libertad como la tabla de salida: sus filas pasan por todas las capas, y cada capa empieza por dividir el vector entre su tamaño general, que un estiramiento cambiaría. Pero sus cosenos tampoco los entrenó nadie.

## 6. La proyección aleatoria y el lema de Johnson–Lindenstrauss
{: id="6-random-projection-and-the-johnsonlindenstrauss-lemma"}

El estiramiento cambió los cosenos y respetó las respuestas. Hay una operación que hace lo contrario: tira la mayor parte de una tabla y conserva casi intactos los ángulos.

Es útil cuando hay muchos vectores. Un índice de búsqueda guarda uno por cada documento, y cien millones de vectores de 4096 números, a dos bytes por número, ocupan 819 GB de memoria. Con 256 números cada uno, ocupan 51 GB.

La receta parece pensada para estropearlo todo. Para pasar de 4096 números a $$k$$, se llena con números aleatorios una matriz $$\mathbf{P}$$ de 4096 filas y $$k$$ columnas, y cada vector $$\mathbf{x}$$ se sustituye por sus productos escalares con las $$k$$ columnas:

$$\mathbf{x}' = \mathbf{x}\mathbf{P}, \qquad P_{ij} \sim \mathcal{N}(0, 1/k)$$

La notación de la derecha dice que cada número de la matriz se toma de una distribución normal, la campana de Gauss, con media 0 y *varianza* $$1/k$$. La varianza es aquí el promedio del cuadrado de esos números. La matriz no sabe nada de los datos, y no se entrena nada.

Funciona porque cada columna de $$\mathbf{P}$$ hace una medición con ruido de cada producto escalar, y muchas mediciones así, reunidas, dan una buena.

Sea $$\mathbf{p}$$ una de las columnas. Convierte $$\mathbf{x}$$ e $$\mathbf{y}$$ en dos números, $$\mathbf{x} \cdot \mathbf{p}$$ e $$\mathbf{y} \cdot \mathbf{p}$$. Al desarrollar $$(\mathbf{x} \cdot \mathbf{p})(\mathbf{y} \cdot \mathbf{p})$$ aparecen términos $$x_i y_j\, p_i p_j$$.

Cuando $$i$$ y $$j$$ son distintos, los números aleatorios $$p_i$$ y $$p_j$$ son independientes, y el término vale cero en promedio. Cuando son iguales, $$p_i^2$$ vale en promedio $$1/k$$. Una columna da entonces, en promedio, $$\mathbf{x} \cdot \mathbf{y} / k$$, y las $$k$$ columnas juntas dan $$\mathbf{x} \cdot \mathbf{y}$$.

Sumar $$k$$ mediciones independientes equivale a promediarlas, y el error de un promedio disminuye como $$1/\sqrt{k}$$ (la lección 6 muestra por qué). Las longitudes también son productos escalares, de modo que sobreviven igual, y con ellas los cosenos.

```python
sample = big[torch.randperm(ROWS)[:1_500]]
unit = normalize(sample)
upper = torch.triu_indices(len(sample), len(sample), offset=1)  # every pair once
before = (unit @ unit.T)[upper[0], upper[1]]
chosen, closest = torch.randperm(len(before))[:4_000], before.topk(300).indices


def nearest(M, k):  # for each token of the sample, its k nearest among all rows
    cosines = normalize(M)[asked] @ normalize(M).T
    cosines[torch.arange(len(asked)), asked] = -1  # a vector against itself
    return cosines.topk(k).indices


asked = torch.randperm(ROWS)[:1_000]
true_neighbour = nearest(big, 1)
fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.5), sharex=True, sharey=True)
rows = []
for ax, k in zip(axes, [64, 256, 1024]):
    P = torch.randn(DIM, k) / math.sqrt(k)
    squeezed = normalize(sample @ P)
    after = (squeezed @ squeezed.T)[upper[0], upper[1]]
    kept = (nearest(big @ P, 5) == true_neighbour).any(dim=1).float().mean().item()
    rows.append([k, (after - before).std().item(), 1 / math.sqrt(k), f"{100 * kept:.0f}%"])
    ax.plot([-0.4, 0.8], [-0.4, 0.8], color=COLORS["line"], lw=1)
    ax.scatter(before[chosen], after[chosen], s=4, alpha=0.35, color=COLORS["data"], lw=0)
    ax.scatter(before[closest], after[closest], s=5, alpha=0.6, color=COLORS["dec"], lw=0)
    ax.set_title(f"{k} columns kept")
    ax.set_xlabel("cosine in 4,096 dimensions")
    ax.set_xticks([-0.4, 0, 0.4, 0.8])
axes[0].set_ylabel("cosine after the projection")
fig.suptitle("Cosines before and after a random projection", x=0.02, ha="left")
plt.tight_layout()
plt.show()
table(pd.DataFrame(rows, columns=["columns kept", "typical error of a cosine", "1/√k",
                                  "nearest neighbour still in the top 5"]), digits=3)
```

<img class="tfs-output" src="/assets/posts/math/01/es/output-03.png" alt="Cosenos antes y después de una proyección aleatoria" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">columns kept</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">typical error of a cosine</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">1/√k</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">nearest neighbour still in the top 5</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.124</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.125</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">12%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.062</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.062</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">47%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.031</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.031</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">83%</td></tr></tbody></table></div>

Los puntos ámbar son 4000 pares aleatorios de tokens, y los rojos, los 300 pares más cercanos. Un punto sobre la diagonal es un par cuyo coseno no ha cambiado. La mayoría de los pares son casi perpendiculares, y para ellos el error típico es $$1/\sqrt{k}$$, como estaba prometido.

Si eso es bueno o malo depende del coseno que nos interese. Con 256 columnas el error es de 0,06. Un coseno de 0,30 se sigue distinguiendo con claridad, mientras que dos vecinos con 0,13 y 0,12 pueden cambiar de puesto con facilidad.

Lo muestra la última columna de la tabla: con 1024 columnas, el vecino más cercano de un token sigue entre los cinco primeros en unos cinco casos de cada seis; con 256, en cerca de la mitad.

Una regla que lleva cada punto a otro lugar se llama *transformación*, y nuestra proyección es una de ellas. William Johnson y Joram Lindenstrauss demostraron en 1984 que siempre hay una transformación de este tipo que funciona<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Johnson, W. B., &amp; Lindenstrauss, J. (1984). Extensions of Lipschitz mappings into a Hilbert space. Contemporary Mathematics, 26, 189–206.">6</a>]</sup>. Tomemos $$N$$ puntos y elijamos un error $$\varepsilon$$ entre 0 y 1 que nos parezca aceptable.

Los puntos se pueden llevar a $$k$$ dimensiones de modo que el cuadrado de cada distancia entre ellos cambie como mucho en un factor de $$1 \pm \varepsilon$$, y para eso basta con este número de dimensiones<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Dasgupta, S., &amp; Gupta, A. (2003). An elementary proof of a theorem of Johnson and Lindenstrauss. Random Structures &amp; Algorithms, 22(1), 60–65.">7</a>]</sup>:

$$k \ge \frac{4 \ln N}{\varepsilon^2/2 - \varepsilon^3/3}$$

Fíjese en lo que contiene la fórmula. El número de puntos está dentro de un logaritmo, y por eso, al pasar de 20 mil puntos a 20 millones, el número de columnas se multiplica solo por 1,7, como muestra el cálculo siguiente.

El número de columnas de partida no aparece. Una tabla con un millón de columnas no necesitaría más que la nuestra.

```python
eps = 0.2
for N in [20_000, 20_000_000]:
    k = 4 * math.log(N) / (eps**2 / 2 - eps**3 / 3)
    print(f"{N:>10,} points, squared distances within {eps:.0%}: k = {k:,.0f}")
```

<pre class="tfs-printed" markdown="0"><code>    20,000 points, squared distances within 20%: k = 2,285
20,000,000 points, squared distances within 20%: k = 3,880</code></pre>

La fórmula pide muchas más columnas que las 256 de nuestro gráfico, porque el teorema promete más. Habla de los cuadrados de las distancias, y los 200 millones de pares tienen que quedar todos a la vez dentro del 20%. Nosotros medimos el error típico de un coseno, y un error típico deja sitio a pares con peor suerte.

## 7. La mayor puntuación de atención en GPT-2
{: id="7-the-largest-attention-score-in-gpt-2"}

Es hora de recuperar la longitud que tiramos en la sección 2. El producto escalar hace su trabajo más pesado dentro de la [atención](https://modelsofmind.com/glossary/self-attention/), y en GPT-2 lo hace con las longitudes incluidas.

En la atención, cada token produce dos vectores, una *consulta* $$\mathbf{q}$$ que dice qué busca y una *clave* $$\mathbf{k}$$ que dice qué ofrece. Cuánto mira un token a otro lo decide una puntuación:

$$s = \frac{\mathbf{q} \cdot \mathbf{k}}{\sqrt{d}} = \frac{\lVert \mathbf{q} \rVert \, \lVert \mathbf{k} \rVert \cos\theta}{\sqrt{d}}$$

Las puntuaciones de una consulta pasan después por el [softmax](https://modelsofmind.com/glossary/softmax/), que las convierte en proporciones que suman 1. Una ventaja de 1 en la puntuación hace la proporción $$e \approx 2{,}7$$ veces mayor; una ventaja de 10 la hace 22 000 veces mayor.

La raíz $$\sqrt{d}$$ viene de la sección 3. Supongamos que los $$d$$ números de una consulta y de una clave son aleatorios, cada uno de tamaño cercano a 1. Entonces los dos vectores tienen una longitud cercana a $$\sqrt{d}$$, su coseno típico es $$1/\sqrt{d}$$, y el producto escalar típico es $$\sqrt{d} \cdot \sqrt{d} \cdot 1/\sqrt{d} = \sqrt{d}$$.

Al dividirlo entre $$\sqrt{d}$$, vuelve a quedar cerca de 1, sea cual sea el número de dimensiones. Los autores del Transformer dan la misma razón en una nota al pie<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention is all you need. Advances in Neural Information Processing Systems, 30.">8</a>]</sup>.

Con el entrenamiento, las consultas y las claves dejan de ser aleatorias, y las puntuaciones crecen. La segunda forma de la fórmula muestra hasta dónde pueden llegar. El coseno no puede pasar de 1, y las longitudes no tienen límite.

Busquemos la mayor puntuación que da GPT-2 en un texto corto. Tomamos el comienzo de *Planilandia* (*Flatland*, 1884). La narra un cuadrado que acaba de enterarse de que existe una tercera dimensión y que lo pasaría muy mal con las otras 4093.

```python
FLATLAND = (
    "I call our world Flatland, not because we call it so, but to make its nature "
    "clearer to you, my happy readers, who are privileged to live in Space.\n\n"
    "Imagine a vast sheet of paper on which straight Lines, Triangles, Squares, "
    "Pentagons, Hexagons, and other figures, instead of remaining fixed in their "
    "places, move freely about, on or in the surface, but without the power of "
    "rising above or sinking below it, very much like shadows - only hard and "
    "with luminous edges - and you will then have a pretty correct notion of my "
    "country and countrymen."
)
gpt_tok = AutoTokenizer.from_pretrained("gpt2")
gpt = AutoModelForCausalLM.from_pretrained("gpt2").eval()
LAYERS, HEADS, WIDTH = gpt.config.n_layer, gpt.config.n_head, gpt.config.n_embd
d = WIDTH // HEADS  # numbers in one query or key

caught = {}
for number, block in enumerate(gpt.transformer.h):
    def keep(module, inputs, output, number=number):
        caught[number] = output[0].detach()  # queries, keys and values side by side
    block.attn.c_attn.register_forward_hook(keep)
inputs = gpt_tok(FLATLAND, return_tensors="pt")
with torch.no_grad():
    gpt(**inputs)
tokens = [gpt_tok.decode([i]) for i in inputs["input_ids"][0]]
T = len(tokens)
print(f"{T} tokens, {LAYERS} layers of {HEADS} heads, d = {d}")
```

<pre class="tfs-printed" markdown="0"><code>123 tokens, 12 layers of 12 heads, d = 64</code></pre>

Cada capa tiene 12 *cabezas*, pequeños mecanismos de atención que trabajan en paralelo. Para cada cabeza calculamos todas las puntuaciones y guardamos la mayor. Un token solo puede mirarse a sí mismo y mirar a los anteriores, y por eso las puntuaciones que miran hacia adelante se eliminan.

```python
Q, K, S = {}, {}, {}
for layer in range(LAYERS):
    q, k, _ = caught[layer].split(WIDTH, dim=1)
    Q[layer] = q.view(T, HEADS, d).transpose(0, 1)  # heads, tokens, d
    K[layer] = k.view(T, HEADS, d).transpose(0, 1)
    scores = Q[layer] @ K[layer].transpose(1, 2) / math.sqrt(d)
    ahead = torch.ones(T, T, dtype=torch.bool).triu(1)
    S[layer] = scores.masked_fill(ahead, -math.inf)

S_max = torch.stack([S[layer].amax(dim=(1, 2)) for layer in range(LAYERS)])  # layers, heads
rows = []
for flat in S_max.flatten().topk(4).indices.tolist():
    layer, head = divmod(flat, HEADS)
    i, j = divmod(S[layer][head].argmax().item(), T)
    q, k = Q[layer][head, i], K[layer][head, j]
    rows.append([f"{layer + 1}, {head + 1}", visible(tokens[i]), visible(tokens[j]),
                 S_max[layer, head].item(), cosine(q, k).item(),
                 length(q).item(), length(k).item()])
table(pd.DataFrame(rows, columns=["layer, head", "query from", "key from", "score",
                                  "cosine", "length of q", "length of k"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">layer, head</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">query from</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">key from</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">score</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">cosine</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">length of q</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">length of k</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5, 12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">men</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣country</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41.92</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">71.98</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1, 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">angles</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">angles</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.83</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13.48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13.93</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1, 4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣pretty</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣pretty</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.01</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.33</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25.75</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">12, 12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣instead</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">⏎</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10.63</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.92</td></tr></tbody></table></div>

```python
top_layer, top_head = divmod(S_max.argmax().item(), HEADS)
weights = S[top_layer][top_head].softmax(dim=1)
i, j = divmod(S[top_layer][top_head].argmax().item(), T)
previous = (weights[1:].argmax(dim=1) == torch.arange(T - 1)).float().mean()
print(f"{tokens[i]!r} gives {weights[i, j]:.5f} of its attention to {tokens[j]!r}")
print(f"this head looks mostly at the previous token in {previous:.0%} of the cases")

fig, ax = plt.subplots(figsize=(8.5, 3.6))
for layer in range(LAYERS):
    ax.scatter([layer + 1] * HEADS, S_max[layer], s=26, color=COLORS["att"],
               alpha=0.55, lw=0)
ax.annotate("“men” looks at “ country”", (top_layer + 1, S_max.max()),
            xytext=(12, -4), textcoords="offset points", color=COLORS["dec_ink"])
ax.scatter([top_layer + 1], [S_max.max()], s=46, color=COLORS["dec"])
ax.set_xticks(range(1, LAYERS + 1))
ax.set_xlabel("layer")
ax.set_title("The largest attention score of every head on this text")
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>&#x27;men&#x27; gives 0.99998 of its attention to &#x27; country&#x27;
this head looks mostly at the previous token in 98% of the cases</code></pre>

<img class="tfs-output" src="/assets/posts/math/01/es/output-04.png" alt="La mayor puntuación de atención de cada cabeza en este texto" loading="lazy">

El récord es de la cabeza 12 de la capa 5, donde el final de *countrymen* (compatriotas) mira hacia su comienzo. El coseno es allí de solo 0,17, poco más que el tamaño típico del azar, que en 64 dimensiones es $$1/\sqrt{64} = 0{,}125$$.

Por su ángulo, este par nunca habría entrado en una lista de vecinos cercanos. Pero la clave tiene una longitud de 72, mucho más que las demás de la tabla, y eso eleva la puntuación por encima del resto.

Compárela con la mejor puntuación de las demás cabezas. En la capa 1 un token se mira a sí mismo con un coseno de 0,83, un ángulo de solo 34°, y obtiene menos de la mitad de la puntuación, porque los dos vectores son cortos.

En GPT-2 no hay nada averiado. Esta cabeza tiene una sola tarea, mirar al token anterior ([Wang et al., 2022](https://arxiv.org/abs/2211.00593) la encontraron entre las piezas de un circuito que maneja nombres; allí es la cabeza 4.11, porque ellos cuentan desde cero).

Para dar toda la atención a un solo token, su puntuación tiene que estar muy por encima de las demás. En una prueba aparte, con pasajes de 1024 tokens, lo máximo que puede leer GPT-2, la puntuación superó los 100.

El problema empieza cuando las puntuaciones siguen creciendo mientras el modelo se entrena. El entrenamiento mueve un poco los pesos y observa cómo responde la *pérdida*, el número que dice cuánto se equivoca el modelo. Cuando la puntuación de un token va muy por delante, el softmax le da toda la atención, un cambio pequeño no altera nada y la cabeza no tiene de qué aprender.

Un cambio mayor es peligroso. Cuando una consulta cambia un poco, su puntuación cambia en una cantidad igual al producto escalar de ese cambio y la clave, y por eso, cuanto más larga es la clave, mayor es el salto. Con claves y consultas largas, un solo paso de entrenamiento puede hacer que la atención de una cabeza salte de un token a otro, y la pérdida salta con ella.

## 8. Cómo QK-Clip acorta las consultas y las claves en Kimi K2
{: id="8-how-qk-clip-in-kimi-k2-shortens-queries-and-keys"}

En julio de 2025, Moonshot AI publicó el [informe técnico de Kimi K2](https://arxiv.org/abs/2507.20534), un modelo con un billón de parámetros entrenado con 15,5 billones de tokens sin que la pérdida se disparara ni una sola vez.

El *optimizador* que usaron, es decir, la regla que convierte los errores del modelo en cambios de sus pesos, cabe en las páginas 3 y 4: media página de fórmulas y unos diez símbolos que los autores dan por conocidos.

Si usted no los conoce, está en el lugar adecuado, porque la meta de este curso son esas dos páginas. Aquí está su núcleo, con el número de la lección que explica cada línea.

En la lección 21 las leeremos de arriba abajo. Las líneas de color ámbar se pueden leer hoy mismo.

<img class="tfs-figure tfs-light" src="/assets/posts/math/01/es/k2-page-light.png" width="760" alt="El núcleo del algoritmo de entrenamiento del informe de Kimi K2 en seis fórmulas, cada una con la lección de este curso que la explica. El momento, lección 11. El paso de Newton–Schulz de Muon, lección 12. La actualización de los pesos con decaimiento de pesos, lección 11. En color ámbar, para la lección 1: la mayor puntuación de atención de una cabeza, el factor gamma que la baja hasta el tope y el reescalado de los pesos de las consultas y las claves por la raíz cuadrada de gamma" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/01/es/k2-page-dark.png" width="760" alt="El núcleo del algoritmo de entrenamiento del informe de Kimi K2 en seis fórmulas, cada una con la lección de este curso que la explica. El momento, lección 11. El paso de Newton–Schulz de Muon, lección 12. La actualización de los pesos con decaimiento de pesos, lección 11. En color ámbar, para la lección 1: la mayor puntuación de atención de una cabeza, el factor gamma que la baja hasta el tope y el reescalado de los pesos de las consultas y las claves por la raíz cuadrada de gamma" loading="lazy">

Las líneas ámbar tratan de las puntuaciones que no dejan de crecer. En un ensayo con un modelo más pequeño, de 53 mil millones de parámetros y entrenado con el optimizador Muon, la mayor puntuación de atención superó enseguida los 1000.

Con esos valores, cuenta el equipo, la pérdida suele dispararse y el entrenamiento a veces se derrumba. Por eso definieron, para cada cabeza $$h$$, la cantidad que hay que vigilar:

$$S^{h}_{\max} = \frac{1}{\sqrt{d}} \, \max_{\mathbf{X} \in B} \, \max_{i,j} \, \bigl[\mathbf{Q}^{h} \mathbf{K}^{h\top}\bigr]_{ij}$$

<img class="tfs-figure tfs-light" src="/assets/posts/math/01/es/attention-line-light.png" width="760" alt="La fórmula de la mayor puntuación de atención, parte por parte. Una cuadrícula muestra las puntuaciones de una cabeza: las filas son las consultas de los tokens i, las columnas son las claves de los tokens j, y cada celda es el producto escalar de una consulta y una clave. Las celdas a la derecha de la diagonal están vacías, porque un token no puede mirar hacia adelante. La celda mayor está resaltada. Los rótulos explican cada parte de la fórmula: dividir entre la raíz cuadrada de d, tomar todos los textos X del lote B, tomar todos los pares de tokens y quedarse con el mayor" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/01/es/attention-line-dark.png" width="760" alt="La fórmula de la mayor puntuación de atención, parte por parte. Una cuadrícula muestra las puntuaciones de una cabeza: las filas son las consultas de los tokens i, las columnas son las claves de los tokens j, y cada celda es el producto escalar de una consulta y una clave. Las celdas a la derecha de la diagonal están vacías, porque un token no puede mirar hacia adelante. La celda mayor está resaltada. Los rótulos explican cada parte de la fórmula: dividir entre la raíz cuadrada de d, tomar todos los textos X del lote B, tomar todos los pares de tokens y quedarse con el mayor" loading="lazy">

Usted acaba de calcularla. $$\mathbf{Q}^h \mathbf{K}^{h\top}$$ es la tabla de los productos escalares de cada consulta con cada clave en la cabeza $$h$$, y $$[\;]_{ij}$$ elige la celda de los tokens $$i$$ y $$j$$.

El máximo interior recorre los pares de tokens de un texto $$\mathbf{X}$$, y el exterior, los textos del lote (batch) $$B$$. Nuestro `S_max` hizo lo mismo con un lote de un solo texto.

Las dos líneas siguientes de la página dicen qué hacer con ese máximo. Cuando la mayor puntuación supera un tope $$\tau$$, que el equipo fijó en 100, se calcula el factor $$\gamma$$ que la baja hasta el tope y se acortan las consultas y las claves:

$$\begin{aligned} \gamma &= \frac{\tau}{S^{h}_{\max}} \\ \mathbf{W}_q &\leftarrow \sqrt{\gamma}\, \mathbf{W}_q, \quad \mathbf{W}_k \leftarrow \sqrt{\gamma}\, \mathbf{W}_k \end{aligned}$$

$$\mathbf{W}_q$$ y $$\mathbf{W}_k$$ son las tablas de pesos que producen las consultas y las claves, y la flecha significa «se sustituye por». Supongamos que la mayor puntuación es 400. Entonces $$\gamma = 1/4$$ y $$\sqrt{\gamma} = 1/2$$. Todas las consultas y todas las claves de la cabeza quedan en la mitad de su longitud, todas las puntuaciones bajan a la cuarta parte y la mayor queda en 100.

Los autores lo llamaron QK-Clip. Todos los ángulos quedan como estaban, y solo cambian las longitudes.

```python
tau = 20.0  # this text never gets to 100, so we set the cap lower
q, k = Q[top_layer][top_head], K[top_layer][top_head]
gamma = tau / S_max[top_layer, top_head]
clipped = (gamma.sqrt() * q) @ (gamma.sqrt() * k).T / math.sqrt(d)
print(f"largest score {S_max[top_layer, top_head]:.1f}, gamma {gamma:.3f}, "
      f"after the clip {clipped[i, j]:.1f}")
print(f"cosine before {cosine(q[i], k[j]):.4f}, "
      f"after {cosine(gamma.sqrt() * q[i], gamma.sqrt() * k[j]):.4f}")
```

<pre class="tfs-printed" markdown="0"><code>largest score 41.9, gamma 0.477, after the clip 20.0
cosine before 0.1710, after 0.1710</code></pre>

Esta es la regla para la atención corriente. En Kimi K2 todas las cabezas comparten una parte de cada clave, y esa parte no se puede acortar para una sola cabeza.

Por eso la parte de la consulta que se multiplica por ella carga con el factor $$\gamma$$ entero, y allí los ángulos sí se mueven un poco. Volveremos a ello en la lección 21.

Hay otras maneras de controlar las longitudes. Qwen3, el que nos dio *Monday* y *Tuesday*, divide cada consulta y cada clave entre su tamaño general antes de multiplicarlas y después aplica unas ganancias aprendidas en el entrenamiento.

Las demás líneas de la página trabajan con tablas enteras de números: los pesos $$\mathbf{W}$$, la suma acumulada $$\mathbf{M}$$ y el paso $$\mathbf{O}$$. La lección 2 trata de cómo se multiplican esas tablas, es decir, de miles de productos escalares como los de hoy, hechos a la vez.

¿Y el 0,7 de su código? Vaya a verlo esta semana. Tome mil pares aleatorios de sus propios datos y mire qué cosenos les da su modelo.

Después tome cincuenta pares que usted considere parecidos. Si 0,7 queda entre los dos grupos, déjelo en paz. Ahora ya sabe qué hace ahí.

## Fuentes
{: id="references"}

1. {:#ref-1} Land, S., & Bartolo, M. (2024). [Fishing for Magikarp: automatically detecting under-trained tokens in large language models](https://arxiv.org/abs/2405.05417). arXiv:2405.05417. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Ball, K. (1997). [An elementary introduction to modern convex geometry](https://library.slmath.org/books/Book31/files/ball.pdf). In S. Levy (Ed.), *Flavors of Geometry*, MSRI Publications 31, 1–58. Cambridge University Press. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Elhage, N., Hume, T., Olsson, C., et al. (2022). [Toy models of superposition](https://arxiv.org/abs/2209.10652). *Transformer Circuits Thread*. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Mu, J., & Viswanath, P. (2018). [All-but-the-top: simple and effective postprocessing for word representations](https://arxiv.org/abs/1702.01417). *ICLR 2018*. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Steck, H., Ekanadham, C., & Kallus, N. (2024). [Is cosine-similarity of embeddings really about similarity?](https://arxiv.org/abs/2403.05440) *Companion Proceedings of the ACM Web Conference 2024*. [doi:10.1145/3589335.3651526](https://doi.org/10.1145/3589335.3651526). <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Johnson, W. B., & Lindenstrauss, J. (1984). [Extensions of Lipschitz mappings into a Hilbert space](https://doi.org/10.1090/conm/026/737400). *Contemporary Mathematics*, 26, 189–206. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Dasgupta, S., & Gupta, A. (2003). [An elementary proof of a theorem of Johnson and Lindenstrauss](https://doi.org/10.1002/rsa.10073). *Random Structures & Algorithms*, 22(1), 60–65. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). *Advances in Neural Information Processing Systems*, 30. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Kimi Team (2025). [Kimi K2: open agentic intelligence](https://arxiv.org/abs/2507.20534). arXiv:2507.20534.
10. {:#ref-10} Yang, A., Li, A., Yang, B., et al. (2025). [Qwen3 technical report](https://arxiv.org/abs/2505.09388). arXiv:2505.09388. Pesos: [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), Apache 2.0.
11. {:#ref-11} Arquímedes (siglo III a. C.). [*On the Sphere and Cylinder*](https://en.wikipedia.org/wiki/On_the_Sphere_and_Cylinder).
12. {:#ref-12} Cer, D., Diab, M., Agirre, E., Lopez-Gazpio, I., & Specia, L. (2017). [SemEval-2017 task 1: semantic textual similarity, multilingual and cross-lingual focused evaluation](https://arxiv.org/abs/1708.00055). *SemEval 2017*. Datos: [sentence-transformers/stsb](https://huggingface.co/datasets/sentence-transformers/stsb).
13. {:#ref-13} Wang, L., Yang, N., Huang, X., et al. (2022). [Text embeddings by weakly-supervised contrastive pre-training](https://arxiv.org/abs/2212.03533). arXiv:2212.03533. Pesos: [e5-small-v2](https://huggingface.co/intfloat/e5-small-v2), MIT.
14. {:#ref-14} Xiao, S., Liu, Z., Zhang, P., et al. (2023). [C-Pack: packed resources for general Chinese embeddings](https://arxiv.org/abs/2309.07597). arXiv:2309.07597. Pesos: [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), MIT.
15. {:#ref-15} Wang, W., Wei, F., Dong, L., et al. (2020). [MiniLM: deep self-attention distillation for task-agnostic compression of pre-trained Transformers](https://arxiv.org/abs/2002.10957). arXiv:2002.10957. Pesos: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Apache 2.0.
16. {:#ref-16} Wang, K., Variengien, A., Conmy, A., Shlegeris, B., & Steinhardt, J. (2022). [Interpretability in the wild: a circuit for indirect object identification in GPT-2 small](https://arxiv.org/abs/2211.00593). arXiv:2211.00593.
17. {:#ref-17} Abbott, E. A. (1884). [*Flatland: A Romance of Many Dimensions*](https://www.gutenberg.org/ebooks/201). Seeley & Co.
{: .tfs-refs}

{% endraw %}
