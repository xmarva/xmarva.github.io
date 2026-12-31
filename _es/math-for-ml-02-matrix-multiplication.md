---
layout: post
lang: es
permalink: /es/blog/2026/math-for-ml-02-matrix-multiplication/
title: "La multiplicación de matrices y einsum en un Transformer"
date: 2026-12-30 09:02:00
description: "Cuatro maneras de leer un producto de matrices, la atención de Qwen3 escrita con einsum y un par de paréntesis que acelera la cuenta más de cien veces."
tags: [math-for-ml, linear-algebra, matrix-multiplication, einsum, attention, strassen, alphaevolve, qwen3, gpt-2]
categories: machine-learning
thumbnail: /assets/posts/math/02/es/cover.png
og_image: https://modelsofmind.com/assets/posts/math/02/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Matemáticas del machine learning moderno</strong> · lección 2 de 21 · <a href="/teaching/math-for-machine-learning/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/math-for-ml-02-matrix-multiplication-and-einsum">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/math-for-machine-learning/blob/main/notebooks/colab/m02_matrix_multiplication.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/math-for-machine-learning">código en GitHub</a></p>

Multiplique de cabeza 37 × 25 × 4.

Si empezó por la izquierda, en este momento guarda un 925 en la memoria y se tiene un poco de lástima. Otra persona miró primero el otro extremo, vio que 25 × 4 son cien, dijo «3700» y se fue a preparar un té.

Los números eran los mismos, estaban en los mismos lugares y el resultado es el mismo. Lo único que se movió fue un par de paréntesis, de (37 × 25) × 4 a 37 × (25 × 4).

Un modelo de lenguaje se pasa el día haciendo cuentas como esta, con tablas enteras en lugar de números. Qwen3-0.6B, un modelo tan pequeño que cabe en una portátil, hace unos 600 millones de multiplicaciones por cada token (una palabra o un trozo de palabra) de un texto corto. Estaría bien saber a cuál de las dos personas se parece.

En mayo de 2025 Google DeepMind [anunció](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) que su agente AlphaEvolve sabe multiplicar dos tablas de números de 4 × 4 con 48 multiplicaciones. El método de la escuela necesita 64.

En 1969 Volker Strassen publicó un esquema al que le bastan 49 multiplicaciones y que funciona también cuando los números son, a su vez, tablas. Ahorrar una más sin perder esta propiedad llevó 56 años, si dejamos aparte la aritmética exótica en la que 1 + 1 = 0.

Uno esperaría que ese mismo fin de semana todas las computadoras se pasaran al esquema nuevo. La mía no lo hizo, y estoy segura de que la suya tampoco. Siguen multiplicando como se enseña en la escuela.

Esta lección explica por qué hacen bien y dónde se esconde el ahorro grande. En la sección 7 moveremos un par de paréntesis en un producto de tres tablas, y con un texto largo la misma cuenta se hará más de cien veces más rápido. Después averiguaremos qué le impide a un Transformer corriente hacer lo mismo.

Primero aprenderá a leer un producto de matrices de cuatro maneras, a escribirlo con `einsum`, la notación que se usa en el código de hoy, y a ver cuánto cuesta antes de calcularlo. Al final comprobaremos por nuestra cuenta, con una sola línea de código, las 48 multiplicaciones de DeepMind.

**Qué hace falta**: algo de Python y el producto escalar de la [lección 1](https://modelsofmind.com/blog/2026/math-for-ml-01-dot-products/). El notebook se ejecuta en una CPU en unos minutos y descarga dos modelos abiertos, Qwen3-0.6B y GPT-2, que juntos ocupan unos 2 GB.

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
import itertools
import json
import math
import time
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)  # we only read models, nothing is trained
SMOKE = env.smoke()  # a quick check runs the lesson on less data; you run it in full
```

## 1. Cuatro maneras de leer un producto de matrices
{: id="1-four-ways-to-read-a-matrix-product"}

Una *matriz* es una tabla de números. Volvamos a las películas de la lección 1 y sentemos delante a tres espectadores.

Cada espectador es una fila de la tabla $$\mathbf{V}$$: el primer número dice cuánto le gusta la comedia y el segundo, cuánto le gusta el espacio. En la tabla $$\mathbf{F}$$ hay, del mismo modo, cuatro películas, cada una con lo que tiene de comedia y de espacio:

$$\mathbf{V} = \begin{pmatrix} 3 & 1 \\ 1 & 2 \\ 0 & 1 \end{pmatrix}, \qquad \mathbf{F} = \begin{pmatrix} 1 & 1 \\ 1 & -1 \\ 2 & 0 \\ 0 & 3 \end{pmatrix}$$

El tamaño de una tabla se escribe como filas × columnas, así que $$\mathbf{V}$$ es de 3 × 2 y $$\mathbf{F}$$ es de 4 × 2. Al tercer espectador los chistes no le interesan nada, y la cuarta película no tiene ninguno. Acuérdese de este espectador, porque lo necesitaremos en la sección 2.

Queremos saber qué le parecerá cada película a cada espectador. Un producto de matrices empareja las filas de la primera tabla con las *columnas* de la segunda, y nuestras películas están acostadas en filas.

Por eso las ponemos de pie, y cada fila pasa a ser una columna. Esto se llama *trasponer* y se indica con una T pequeña:

$$\mathbf{F}^\top = \begin{pmatrix} 1 & 1 & 2 & 0 \\ 1 & -1 & 0 & 3 \end{pmatrix}$$

Ahora el producto $$\mathbf{P} = \mathbf{V}\mathbf{F}^\top$$ es la tabla de todas las predicciones. La celda del espectador $$v$$ y la película $$f$$ es su producto escalar, una suma en la que $$t$$ recorre los gustos:

$$P_{vf} = \sum_{t} V_{vt}\, F_{ft}$$

Para el primer espectador y la primera película es $$3 \cdot 1 + 1 \cdot 1 = 4$$, como en la lección 1.

Los tamaños dicen enseguida si dos tablas se pueden multiplicar. Escríbalos uno al lado del otro, (3 × 2)(2 × 4).

Los números de dentro tienen que ser iguales, porque ambos dicen cuántos términos tiene la suma (aquí son dos, uno por gusto). En el resultado desaparecen, y quedan los números de fuera: 3 espectadores × 4 películas.

De los tamaños sale también la factura, es decir, cuántas multiplicaciones cuesta el producto. Cada espectador se cruza con cada película en cada gusto, y eso da $$3 \cdot 4 \cdot 2 = 24$$ multiplicaciones. Con dos tablas de 4 × 4 son, del mismo modo, $$4 \cdot 4 \cdot 4 = 64$$, y esas son las 64 que Strassen y AlphaEvolve lograron reducir.

El orden en que se hacen las multiplicaciones lo elige usted, y cada orden deja ver algo que los demás esconden. Pruebe los cuatro:

<figure class="tfs-play tfs-readings" markdown="0">
<p class="tfs-play-title">Construya el producto paso a paso</p>
<div class="tfs-modes" role="group" aria-label="Maneras de leer el producto"><button type="button" aria-pressed="true">por celdas</button><button type="button" aria-pressed="false">por filas</button><button type="button" aria-pressed="false">por columnas</button><button type="button" aria-pressed="false">por hojas</button></div>
<div class="tfs-readings-board">
<svg viewBox="0 0 320 206" role="img" aria-label="A la izquierda, la tabla de espectadores; arriba, la de películas, y entre ambas el resultado, que se llena paso a paso"></svg>
<dl><div><dt>este paso</dt><dd class="sum" aria-live="polite"></dd></div><div class="hot"><dt>multiplicaciones hasta ahora</dt><dd><span class="count">2</span> de 24</dd></div></dl>
</div>
<label><span>paso <b class="step">1 de 12</b></span><input type="range" min="1" max="12" step="1" value="1" aria-label="Paso de la multiplicación"></label>
<figcaption>En ámbar, la tabla de espectadores; en verde azulado, la de películas, ya traspuesta; en rosa, el resultado. Las cuatro lecturas terminan en la misma tabla y con las mismas 24 multiplicaciones.</figcaption>
<script>
(function () {
  var root = document.currentScript.parentNode;
  var pick = function (name) { return root.querySelector(name); };
  var svg = pick("svg"), slider = pick("input"), buttons = root.querySelectorAll("button");
  var V = [[3, 1], [1, 2], [0, 1]], F = [[1, 1, 2, 0], [1, -1, 0, 3]], size = 38, gap = 4;
  var steps = [12, 3, 4, 3], cost = [2, 8, 6, 12], mode = 0;
  function sign(value) { return String(value).replace("-", "−"); }
  function list(values) { return "(" + values.map(sign).join(", ") + ")"; }
  function board(x, y, rows, columns, kind) {
    var cells = [];
    for (var i = 0; i < rows; i++) for (var j = 0; j < columns; j++) {
      var g = document.createElementNS(svg.namespaceURI, "g"), box = document.createElementNS(svg.namespaceURI, "rect"), text = document.createElementNS(svg.namespaceURI, "text");
      box.setAttribute("x", x + j * size); box.setAttribute("y", y + i * size); box.setAttribute("width", size - gap); box.setAttribute("height", size - gap); box.setAttribute("rx", 5);
      text.setAttribute("x", x + j * size + (size - gap) / 2); text.setAttribute("y", y + i * size + (size - gap) / 2 + 5); text.setAttribute("text-anchor", "middle");
      g.appendChild(box); g.appendChild(text); svg.appendChild(g);
      cells.push({ node: g, text: text, i: i, j: j, kind: kind });
    }
    return cells;
  }
  var films = board(88, 2, 2, 4, "films"), viewers = board(2, 90, 3, 2, "viewers"), answer = board(88, 90, 3, 4, "answer");
  ["comedia", "espacio"].forEach(function (taste, t) {
    var text = document.createElementNS(svg.namespaceURI, "text");
    text.setAttribute("x", 246); text.setAttribute("y", 24 + t * size); text.setAttribute("class", "taste"); text.textContent = taste; svg.appendChild(text);
  });
  function paint(cells, value, hot) {
    cells.forEach(function (c) {
      var shown = value(c.i, c.j);
      c.text.textContent = shown === null ? "" : sign(shown);
      c.node.setAttribute("class", c.kind + (hot(c.i, c.j) ? " on" : "") + (shown === null ? " empty" : ""));
    });
  }
  function draw() {
    var s = slider.value - 1, row = mode === 0 ? Math.floor(s / 4) : s, column = mode === 0 ? s % 4 : s;
    var product = function (i, j) { return V[i][0] * F[0][j] + V[i][1] * F[1][j]; };
    var done = [function (i, j) { return i * 4 + j <= s; }, function (i) { return i <= s; }, function (i, j) { return j <= s; }, function () { return true; }][mode];
    var hot = [function (i, j) { return i === row && j === column; }, function (i) { return i === row; }, function (i, j) { return j === column; }, function () { return true; }][mode];
    paint(viewers, function (i, j) { return V[i][j]; }, function (i, j) { return mode === 2 || (mode === 3 ? s === 2 || j === s : i === row); });
    paint(films, function (i, j) { return F[i][j]; }, function (i, j) { return mode === 1 || (mode === 3 ? s === 2 || i === s : j === column); });
    paint(answer, function (i, j) { return !done(i, j) ? null : mode === 3 && s < 2 ? V[i][s] * F[s][j] : product(i, j); }, hot);
    var v = V.map(function (r) { return r[mode === 3 ? s % 2 : 0]; }), all = [0, 1, 2, 3], sum;
    if (mode === 0) sum = V[row][0] + " · " + sign(F[0][column]) + " + " + V[row][1] + " · " + (F[1][column] < 0 ? "(" + sign(F[1][column]) + ")" : F[1][column]) + " = " + sign(product(row, column));
    if (mode === 1) sum = V[row][0] + " · " + list(F[0]) + " + " + V[row][1] + " · " + list(F[1]) + " = " + list(all.map(function (j) { return product(row, j); }));
    if (mode === 2) sum = F[0][column] + " · " + list(v) + " + " + (F[1][column] < 0 ? "(" + sign(F[1][column]) + ")" : F[1][column]) + " · " + list(V.map(function (r) { return r[1]; })) + " = " + list([0, 1, 2].map(function (i) { return product(i, column); }));
    if (mode === 3) sum = s === 2 ? "las dos hojas sumadas celda a celda" : "columna " + list(v) + " por fila " + list(F[s]);
    pick(".sum").textContent = sum;
    pick(".count").textContent = Math.min(24, (s + 1) * cost[mode]);
    pick(".step").textContent = (s + 1) + " de " + steps[mode];
  }
  buttons.forEach(function (button, k) {
    button.addEventListener("click", function () {
      mode = k; slider.max = steps[k]; slider.value = 1;
      buttons.forEach(function (other, n) { other.setAttribute("aria-pressed", String(n === k)); });
      draw();
    });
  });
  slider.addEventListener("input", draw);
  draw();
})();
</script>
</figure>

<noscript><img class="tfs-figure tfs-light" src="/assets/posts/math/02/es/readings-light.png" width="760" alt="El mismo producto de una tabla de espectadores de 3 por 2 y una tabla de películas de 2 por 4, leído de cuatro maneras. Por celdas: la fila del primer espectador, (3, 1), se cruza con la columna de la primera película, (1, 1), y da la celda 4. Por filas: 3 partes de la fila de la comedia y 1 parte de la fila del espacio dan la primera fila del resultado, (4, 2, 6, 3). Por columnas: 1 parte de la primera columna de los espectadores y 1 parte de la segunda dan la primera columna, (4, 3, 1). Por hojas: la columna de la comedia por la fila de la comedia da una tabla entera, la columna del espacio por la fila del espacio da otra, y la suma de las dos es el resultado" loading="lazy"><img class="tfs-figure tfs-dark" src="/assets/posts/math/02/es/readings-dark.png" width="760" alt="El mismo producto de una tabla de espectadores de 3 por 2 y una tabla de películas de 2 por 4, leído de cuatro maneras. Por celdas: la fila del primer espectador, (3, 1), se cruza con la columna de la primera película, (1, 1), y da la celda 4. Por filas: 3 partes de la fila de la comedia y 1 parte de la fila del espacio dan la primera fila del resultado, (4, 2, 6, 3). Por columnas: 1 parte de la primera columna de los espectadores y 1 parte de la segunda dan la primera columna, (4, 3, 1). Por hojas: la columna de la comedia por la fila de la comedia da una tabla entera, la columna del espacio por la fila del espacio da otra, y la suma de las dos es el resultado" loading="lazy"></noscript>

Por celdas, cada número del resultado es un producto escalar: un espectador, una película, un veredicto. Así se leen las puntuaciones de atención $$\mathbf{Q}\mathbf{K}^\top$$ de la lección 1, donde cada consulta se cruza con cada clave.

Por filas, cada fila del resultado es un cóctel. Las filas de la segunda tabla son las botellas y la primera tabla trae la receta: para el primer espectador, tres partes de comedia y una de espacio. Así se lee la salida de la atención.

El nuevo vector de un token es una mezcla de los vectores de los tokens que ese token mira, el suyo incluido, y los pesos de atención dicen cuánto echar de cada uno.

Por columnas, cada columna del resultado es una mezcla de las columnas de la primera tabla. Es lo que hace una capa cuando multiplica una tabla de pesos $$\mathbf{W}$$, es decir, de números aprendidos en el entrenamiento, por un vector $$\mathbf{x}$$: los números de $$\mathbf{x}$$ dicen cuánto tomar de cada columna de $$\mathbf{W}$$.

Por hojas, una columna multiplicada por una fila da una tabla entera, que llamaremos hoja, y el resultado es la suma de las hojas. Aquí hay dos, una de la comedia y otra del espacio.

Una hoja suelta es bastante aburrida, porque todas sus filas son múltiplos de una misma fila. De una tabla así se dice que tiene *rango uno*.

Sume 8 o 16 de estas hojas aburridas y tendrá un adaptador [LoRA](https://modelsofmind.com/glossary/lora/), que se añade a una tabla grande de pesos para enseñarle algo nuevo al modelo.

En el código, cada lectura ocupa una línea. Si no le he mentido, las cuatro dan la misma tabla (*the same* en la salida).

```python
V = np.array([[3, 1], [1, 2], [0, 1]])
F = np.array([[1, 1], [1, -1], [2, 0], [0, 3]])
comedy, space = F.T

cells = np.array([[viewer @ film for film in F] for viewer in V])
rows = np.array([viewer[0] * comedy + viewer[1] * space for viewer in V])
columns = np.array([film[0] * V[:, 0] + film[1] * V[:, 1] for film in F]).T
sheets = [np.outer(V[:, t], F[:, t]) for t in range(2)]

print(V @ F.T)
for name, answer in [("cells", cells), ("rows", rows), ("columns", columns),
                     ("sheets", sum(sheets))]:
    print(f"by {name}:", "the same" if np.array_equal(answer, V @ F.T) else "different")
```

<pre class="tfs-printed" markdown="0"><code>[[ 4  2  6  3]
 [ 3 -1  2  6]
 [ 1 -1  0  3]]
by cells: the same
by rows: the same
by columns: the same
by sheets: the same</code></pre>

## 2. Cuántas multiplicaciones cuesta un token
{: id="2-how-many-multiplications-one-token-costs"}

Volvamos al espectador al que no le interesan los chistes. Sus números son $$(0, 1)$$, y su fila del resultado es la fila del espacio, copiada sin cambios.

Una fila con un solo 1 y ceros en los demás lugares, al multiplicarse por una tabla, elige una de sus filas y no hace caso del resto. A una fila así se la llama *one-hot*.

Todo modelo de lenguaje empieza eligiendo filas. Para él, un [token](https://modelsofmind.com/glossary/token/) es un número, y el modelo toma la fila que lleva ese número en su tabla de [embeddings](https://modelsofmind.com/glossary/embedding/).

En las fórmulas este paso se escribe como un producto con filas one-hot. Hagamos al pie de la letra lo que dice la fórmula y miremos la factura. El modelo es Qwen3-0.6B, y su tabla tiene 151 936 filas de 1024 números.

```python
QWEN = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(QWEN)
qwen = AutoModelForCausalLM.from_pretrained(
    QWEN, dtype=torch.float32, attn_implementation="eager").eval()
E = qwen.model.embed_tokens.weight

text = ("On Tuesday the committee agreed to postpone the meeting, "
        "because on Monday nobody had read the report.")
ids = tok(text, return_tensors="pt")["input_ids"]
length = ids.shape[1]
one_hot = torch.zeros(length, len(E))
one_hot[torch.arange(length), ids[0]] = 1

print(f"one-hot rows {tuple(one_hot.shape)} times the table {tuple(E.shape)}")
print("the product equals the picked rows:", torch.equal(one_hot @ E, E[ids[0]]))
print(f"multiplications spent on it: {length * E.numel():,}")
```

<pre class="tfs-printed" markdown="0"><code>one-hot rows (19, 151936) times the table (151936, 1024)
the product equals the picked rows: True
multiplications spent on it: 2,956,066,816</code></pre>

El producto es correcto, y copiar 19 filas ha costado tres mil millones de multiplicaciones. Casi todas fueron por cero.

Nadie trabaja así, claro. Los programas copian las filas, y el producto se queda en las fórmulas, donde no cuesta nada.

Recuerde este ejemplo. Una fórmula dice cuál es el resultado, y el camino para llegar a él lo elige usted.

El resto del modelo no tiene un atajo tan bueno. Cuando un vector de 1024 números pasa por una tabla de 2048 × 1024 pesos, cada peso participa en una sola multiplicación. Por eso, para saber cuánto cuesta un token, basta con contar los números de las tablas.

La tabla siguiente hace esa cuenta para una capa. Las cuatro primeras filas son de la atención: producen las consultas, las claves y los valores (de estos últimos habla la sección 4) y devuelven el resultado a su tamaño de 1024 números.

Las otras tres son de la red [feed-forward](https://modelsofmind.com/glossary/feed-forward/), que trabaja con cada token por separado. Después de la última capa, la tabla de embeddings se usa por segunda vez. El modelo calcula el producto escalar del vector con cada una de sus 151 936 filas, y así cada token del vocabulario recibe una puntuación.

```python
layer = qwen.model.layers[0]
rows = []
for name, weights in layer.named_parameters():
    if weights.dim() == 2:
        size = "{:,} × {:,}".format(*weights.shape)
        rows.append([name.split(".")[1], size, f"{weights.numel():,}"])
one_layer = sum(w.numel() for w in layer.parameters() if w.dim() == 2)
all_layers = len(qwen.model.layers) * one_layer
rows.append(["one layer", "", f"{one_layer:,}"])
rows.append([f"{len(qwen.model.layers)} layers", "", f"{all_layers:,}"])
rows.append(["scores of all tokens", "{:,} × {:,}".format(*E.shape), f"{E.numel():,}"])
rows.append(["one token", "", f"{all_layers + E.numel():,}"])
table(pd.DataFrame(rows, columns=["table", "size", "multiplications"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">table</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">size</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">multiplications</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">q_proj</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2,048 × 1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2,097,152</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">k_proj</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1,024 × 1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1,048,576</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">v_proj</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1,024 × 1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1,048,576</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">o_proj</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1,024 × 2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2,097,152</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gate_proj</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3,072 × 1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3,145,728</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">up_proj</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3,072 × 1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3,145,728</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">down_proj</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1,024 × 3,072</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3,145,728</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one layer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">15,728,640</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">28 layers</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">440,401,920</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scores of all tokens</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">151,936 × 1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">155,582,464</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one token</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">595,984,384</td></tr></tbody></table></div>

El 0.6B del nombre resulta ser también una etiqueta con el precio. El modelo tiene 600 millones de parámetros, que es otro nombre de los pesos, y cada token le cuesta 600 millones de multiplicaciones. (Volver la vista al texto anterior se paga aparte, y cuanto más largo es el texto, más caro sale. Esa factura llega en la sección 7.)

Imagine ahora la misma etiqueta en Kimi K2, el modelo de la lección 1, que tiene un billón de parámetros. Sus autores también la imaginaron, y construyeron el modelo de manera que cada token pase por solo [32 mil millones](https://arxiv.org/abs/2507.20534) de ellos.

## 3. Por qué las matrices se multiplican filas por columnas
{: id="3-a-matrix-product-is-one-map-after-another"}

Es una regla bastante rara, y probablemente le dijeron que se la aprendiera de memoria. Hay una razón, sin embargo, y cabe en un dibujo.

Una tabla se puede leer como una *transformación*, es decir, una regla que lleva cada punto del plano a otro lugar. Aquí tiene dos:

$$\mathbf{R} = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}, \qquad \mathbf{S} = \begin{pmatrix} 2 & 0 \\ 0 & 1 \end{pmatrix}$$

$$\mathbf{R}$$ gira el plano 90° a la izquierda, y $$\mathbf{S}$$ duplica el ancho de todo. Se ve en las columnas. La flecha del primer eje es $$(1, 0)$$, y una tabla multiplicada por esta flecha da su primera columna tal cual y nada de la segunda. Por eso la primera flecha acaba en la primera columna, y la segunda flecha, $$(0, 1)$$, en la segunda.

Supongamos que primero estiramos y después giramos. El punto $$\mathbf{x}$$ va a $$\mathbf{S}\mathbf{x}$$ y de ahí a $$\mathbf{R}(\mathbf{S}\mathbf{x})$$. Nos gustaría tener una sola tabla que diera los dos pasos a la vez, y esa tabla es el producto $$\mathbf{R}\mathbf{S}$$. Leído por columnas, es lo que $$\mathbf{R}$$ hace con las columnas de $$\mathbf{S}$$:

$$\mathbf{R}\mathbf{S} = \begin{pmatrix} 0 & -1 \\ 2 & 0 \end{pmatrix}, \qquad \mathbf{S}\mathbf{R} = \begin{pmatrix} 0 & -2 \\ 1 & 0 \end{pmatrix}$$

La regla de filas por columnas se hizo para esto. Cuando Arthur Cayley estableció el álgebra de las matrices en 1858, un producto significaba hacer una sustitución de variables después de otra<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Cayley, A. (1858). A memoir on the theory of matrices. Philosophical Transactions of the Royal Society of London, 148, 17–37.">1</a>]</sup>.

Los dos productos de arriba son distintos, y una casita muestra por qué. Si la estira y después la gira, obtiene una casa ancha y baja, acostada de lado. Si primero la gira, al estirarla crece en la dirección de su propia altura, y lo que obtiene es una torre acostada de lado.

<img class="tfs-figure tfs-light" src="/assets/posts/math/02/es/maps-light.png" width="760" alt="Una casita dibujada en el plano pasa por dos transformaciones en los dos órdenes posibles. En la fila de arriba primero se estira al doble de ancho y después gira 90 grados a la izquierda, y acaba como una casa ancha y baja, acostada de lado, que mide 1,5 a lo ancho y 2 a lo alto. En la fila de abajo primero gira y después se estira, y acaba como una torre acostada de lado, que mide 3 a lo ancho y 1 a lo alto. Las flechas de los dos ejes, una ámbar y otra verde azulada, viajan con la casa, y el lugar al que llegan da las columnas del producto" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/02/es/maps-dark.png" width="760" alt="Una casita dibujada en el plano pasa por dos transformaciones en los dos órdenes posibles. En la fila de arriba primero se estira al doble de ancho y después gira 90 grados a la izquierda, y acaba como una casa ancha y baja, acostada de lado, que mide 1,5 a lo ancho y 2 a lo alto. En la fila de abajo primero gira y después se estira, y acaba como una torre acostada de lado, que mide 3 a lo ancho y 1 a lo alto. Las flechas de los dos ejes, una ámbar y otra verde azulada, viajan con la casa, y el lugar al que llegan da las columnas del producto" loading="lazy">

Las tablas, por tanto, no se pueden cambiar de lugar, igual que no se puede echar una carta al correo y escribirla después.

Con los paréntesis es distinto. En $$\mathbf{A}\mathbf{B}\mathbf{C}$$ puede empezar por las dos primeras tablas o por las dos últimas, porque en ambos casos las tres transformaciones actúan en el mismo orden.

En matemáticas esto se llama *propiedad asociativa*, y es lo que aprovechó la persona del té con 37 × 25 × 4.

Un aviso para quienes pasan de los artículos científicos al código, donde las cosas suelen estar al revés. En una fórmula como $$\mathbf{W}\mathbf{x}$$ el vector de un token es una columna, y la transformación está a su izquierda. En $$\mathbf{Q}\mathbf{K}^\top$$ y en el código un token es una fila, y las transformaciones están a su derecha, en el orden en que se usan. Las dos maneras de escribir están unidas por la fórmula $$(\mathbf{W}\mathbf{x})^\top = \mathbf{x}^\top \mathbf{W}^\top$$: al trasponer, las columnas pasan a ser filas, y por eso los factores cambian de lugar.

Las bibliotecas tampoco se han puesto de acuerdo en qué guardar. PyTorch guarda la tabla como se escribe en los artículos, salida × entrada, y por eso `q_proj` medía 2048 × 1024 en la sección anterior.

GPT-2 guarda la traspuesta, entrada × salida, y sus tablas se pueden leer de izquierda a derecha. Es lo que vamos a hacer ahora.

## 4. Una cabeza de GPT-2 que convierte el lunes en martes
{: id="4-a-head-of-gpt-2-that-turns-monday-into-tuesday"}

Si varias transformaciones seguidas equivalen a una sola, un trozo de un modelo de lenguaje se puede reunir en una tabla y leer como un horario de trenes. Hagámoslo con una cabeza de [atención](https://modelsofmind.com/glossary/self-attention/).

Una cabeza tiene dos tareas. Con las consultas y las claves de la lección 1 decide qué token mirar.

Con otras dos tablas decide qué traer de allí: $$\mathbf{W}_V$$ comprime los 768 números del token en 64, que se llaman *valores*, y $$\mathbf{W}_O$$ los despliega de nuevo en 768. Supongamos que la cabeza mira <code markdown="0">&nbsp;Monday</code>, «lunes». ¿Con qué vuelve?

Para obtener la respuesta en palabras, hagamos entrar los siete días de la semana por un extremo de la cadena de tablas y recojamos en el otro los votos para esos mismos siete días:

$$\underset{7 \times 7}{\mathbf{N}} = \underset{7 \times 768}{\mathbf{X}} \;\; \underset{768 \times 64}{\mathbf{W}_V} \;\; \underset{64 \times 768}{\mathbf{W}_O} \;\; \underset{768 \times 7}{\mathbf{D}^\top}$$

Aquí $$\mathbf{X}$$ es lo que sale de la parte feed-forward de la primera capa de GPT-2 cuando entran los días. $$\mathbf{D}$$ son siete filas de la tabla que asigna a cada token su puntuación, y con ellas se ve a qué día le da su voto la cabeza.

La celda de la fila <code markdown="0">&nbsp;Monday</code> y la columna <code markdown="0">&nbsp;Tuesday</code> muestra con cuánta fuerza empuja la cabeza hacia la respuesta <code markdown="0">&nbsp;Tuesday</code>, «martes», cuando mira <code markdown="0">&nbsp;Monday</code>.

<img class="tfs-figure tfs-light" src="/assets/posts/math/02/es/chain-light.png" width="760" alt="Cuatro tablas en fila, que no están dibujadas a escala. X contiene los siete días de la semana, con 768 números cada uno. La tabla de los valores comprime 768 números en 64, la tabla de salida despliega los 64 de nuevo en 768, y la última compara el resultado con los siete días. Los lados que se tocan miden lo mismo: 768, 64 y 768. Queda una tabla de 7 por 7, que va del día que mira la cabeza al día hacia el que empuja" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/02/es/chain-dark.png" width="760" alt="Cuatro tablas en fila, que no están dibujadas a escala. X contiene los siete días de la semana, con 768 números cada uno. La tabla de los valores comprime 768 números en 64, la tabla de salida despliega los 64 de nuevo en 768, y la última compara el resultado con los siete días. Los lados que se tocan miden lo mismo: 768, 64 y 768. Queda una tabla de 7 por 7, que va del día que mira la cabeza al día hacia el que empuja" loading="lazy">

También aquí importa por dónde se empieza. Si empieza por $$\mathbf{W}_V\mathbf{W}_O$$, paga casi 38 millones de multiplicaciones por una tabla de 768 × 768, y así con cada cabeza.

Si empieza por los siete días, la cadena entera cuesta unos 0,7 millones. El código de abajo empieza por los días.

Dejamos fuera tres cosas: la atención de la primera capa, el vector de la propia palabra, que el modelo suma al resultado, y todos los cambios de escala que vienen después de la primera capa. Por eso salen números del orden de las centenas, y solo tiene sentido compararlos entre sí.

GPT-2 tiene 144 cabezas, y ninguna lleva un letrero que diga a qué se dedica. Así que les preguntamos a todas por los días de la semana, los meses y los números, y contamos cuántas veces el número mayor de una fila corresponde al elemento siguiente de la serie.

```python
gpt_tok = AutoTokenizer.from_pretrained("gpt2")
gpt = AutoModelForCausalLM.from_pretrained("gpt2").eval()
blocks, vocabulary = gpt.transformer.h, gpt.transformer.wte.weight

DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
MONTHS = ("January February March April May June July August September "
          "October November December").split()
WORDS = "one two three four five six seven eight nine ten".split()
DIGITS = [str(n) for n in range(1, 11)]


def token_ids(words):
    return torch.tensor([gpt_tok.encode(" " + word)[0] for word in words])


def head_table(layer, head, words):
    D = vocabulary[token_ids(words)]
    X = blocks[0].mlp(blocks[0].ln_2(D))  # what the first block makes of each word
    part = slice(64 * head, 64 * (head + 1))
    W_V = blocks[layer].attn.c_attn.weight[:, 2 * 768:][:, part]  # stored as Q, K, V
    W_O = blocks[layer].attn.c_proj.weight[part]
    return X @ W_V @ W_O @ D.T


def next_ones(scores, circle):  # how many rows have their largest number at the next item
    best = scores.argmax(dim=1).tolist()
    steps = len(scores) if circle else len(scores) - 1  # after ten the list ends
    return sum(best[i] == (i + 1) % len(scores) for i in range(steps))


rows = []
for layer in range(12):
    for head in range(12):
        days = next_ones(head_table(layer, head, DAYS), circle=True)
        months = next_ones(head_table(layer, head, MONTHS), circle=True)
        words = next_ones(head_table(layer, head, WORDS), circle=False)
        digits = next_ones(head_table(layer, head, DIGITS), circle=False)
        rows.append([layer + 1, head + 1, days, months, words, digits,
                     days + months + words + digits])
heads = pd.DataFrame(rows, columns=["layer", "head", "days, of 7", "months, of 12",
                                    "words, of 9", "digits, of 9", "all, of 37"])
table(heads.sort_values("all, of 37", ascending=False).head(4))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">layer</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">head</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">days, of 7</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">months, of 12</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">words, of 9</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">digits, of 9</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">all, of 37</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td></tr></tbody></table></div>

```python
best = heads["all, of 37"].idxmax()
week = head_table(best // 12, best % 12, DAYS) / 100
fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4.2), width_ratios=[1, 1.15])
fig.suptitle("Which heads of GPT-2 know what comes next", x=0.02, ha="left")
left.scatter(heads["layer"], heads["all, of 37"], s=26, color=COLORS["att"], alpha=0.5,
             lw=0)
left.scatter([best // 12 + 1], [heads["all, of 37"].max()], s=46, color=COLORS["dec"])
left.set_xticks(range(1, 13))
left.set_xlabel("layer")
left.set_title("correct answers of each head, of 37")
right.imshow(week, cmap="YlOrBr", vmin=0)
for i in range(7):
    for j in range(7):
        label = f"{week[i, j]:.0f}".replace("-0", "0").replace("-", "−")
        right.text(j, i, label, ha="center", va="center",
                   color="white" if week[i, j] > 9 else "#33353B")
right.set_xticks(range(7), [day[:3] for day in DAYS])
right.set_yticks(range(7), [day[:3] for day in DAYS])
right.grid(False)
right.set_xlabel("the day it pushes")
right.set_ylabel("the day the head looks at")
right.set_title(f"layer {best // 12 + 1}, head {best % 12 + 1}, in hundreds")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/math/02/es/output-01.png" alt="Qué cabezas de GPT-2 saben qué viene después. A la izquierda, las respuestas correctas de cada cabeza, capa por capa: casi todas tienen 7 o menos, y la cabeza 2 de la capa 10 llega a 34 de 37. A la derecha, la tabla de 7 por 7 de esa cabeza, donde las celdas más oscuras están un paso a la derecha de la diagonal" loading="lazy">

Una cabeza ha dejado muy atrás a las demás. A la derecha está su tabla, y las celdas más oscuras quedan un paso a la derecha de la diagonal: el lunes vota por el martes, y el martes, por el miércoles.

La cabeza sabe incluso que la semana vuelve a empezar, porque en la fila del domingo la celda más oscura es la del lunes. (El 12 de la primera fila significa 1200, el empuje que <code markdown="0">&nbsp;Monday</code> le da a <code markdown="0">&nbsp;Tuesday</code> en nuestra cuenta simplificada.)

La cabeza 2 de la capa 10 da 34 respuestas correctas de 37. A GPT-2 nadie le enseñó el calendario a propósito. Aprendió a adivinar la palabra siguiente, y en algún punto del camino le creció una pieza que pasa de cada elemento de una serie al siguiente.

Hemos encontrado esta pieza sin mostrarle al modelo una sola frase. Los investigadores que describieron piezas así las llaman *cabezas sucesoras* (successor heads) y las han encontrado en GPT-2, Pythia y Llama 2<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Gould, R., Ong, E., Ogden, G., &amp; Conmy, A. (2023). Successor heads: recurring, interpretable attention heads in the wild. arXiv:2312.09230.">2</a>]</sup>.

En este momento es muy tentador anunciar que hemos encontrado el lugar donde GPT-2 guarda su calendario. Prefiero comprobarlo antes. La tabla muestra lo que dice la cabeza, y cuánto caso le hace el resto del modelo es otra pregunta.

Así que démosle a GPT-2 el comienzo «Monday, Tuesday, Wednesday,» y los otros seis comienzos del mismo tipo, apaguemos la cabeza y comparemos la puntuación del día correcto con el promedio de los otros seis días.

```python
starts = [f"{DAYS[i]}, {DAYS[(i + 1) % 7]}, {DAYS[(i + 2) % 7]}," for i in range(7)]
prompts = gpt_tok(starts, return_tensors="pt")
right_day = torch.tensor([(i + 3) % 7 for i in range(7)])


def without_head(module, inputs):
    kept = inputs[0].clone()
    kept[..., 64 * (best % 12) : 64 * (best % 12 + 1)] = 0
    return (kept,)


def lead():
    scores = gpt(**prompts).logits[:, -1][:, token_ids(DAYS)]
    right = scores[torch.arange(7), right_day]
    others = (scores.sum(dim=1) - right) / 6
    return (right - others).mean().item(), (scores.argmax(dim=1) == right_day).sum().item()


print("all heads:        lead {:.2f}, correct days {} of 7".format(*lead()))
hook = blocks[best // 12].attn.c_proj.register_forward_pre_hook(without_head)
print("without this one: lead {:.2f}, correct days {} of 7".format(*lead()))
hook.remove()
```

<pre class="tfs-printed" markdown="0"><code>all heads:        lead 4.28, correct days 7 of 7
without this one: lead 3.39, correct days 7 of 7</code></pre>

Sin la cabeza, la ventaja del día correcto (*lead* en la salida) se reduce en una quinta parte, pero GPT-2 sigue poniendo el día correcto por encima de los otros seis en las siete pruebas. La cabeza ayuda, y el modelo se orienta en la semana también sin ella. Menos mal que no anunciamos nada.

## 5. Cómo funciona einsum
{: id="5-how-einsum-works"}

Hasta ahora nuestras tablas tenían dos lados, filas y columnas. Las consultas de una capa tienen cuatro: uno para los textos, otro para las cabezas, otro para los tokens y otro para los números de cada cabeza.

Una tabla con cualquier número de lados se llama *tensor*. Para las consultas la regla de «fila por columna» ya no sirve, porque nadie sabe decir cuál de los cuatro lados es la fila. Los lados necesitan nombres.

La manera de nombrarlos vino de la física. En 1916 Einstein estaba escribiendo la relatividad general, y sus fórmulas se habían llenado de signos de sumatoria.

Notó que el índice que va debajo del signo aparece siempre dos veces en la expresión, como la $$t$$ de nuestra suma $$\sum_t V_{vt} F_{ft}$$, de modo que el signo se puede quitar y no se pierde nada<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Einstein, A. (1916). Die Grundlage der allgemeinen Relativitätstheorie. Annalen der Physik, 354(7), 769–822.">3</a>]</sup>. Más tarde le [dijo en broma a un amigo](https://mathworld.wolfram.com/EinsteinSummation.html) que ese era su gran descubrimiento en matemáticas.

En 2011 el descubrimiento llegó a [NumPy](https://numpy.org/doc/stable/release/1.6.0-notes.html) con el nombre de `einsum`, abreviatura de *Einstein summation*, la suma de Einstein. Cada lado de cada tabla recibe una letra:

<img class="tfs-figure tfs-light" src="/assets/posts/math/02/es/einsum-light.png" width="760" alt="Cómo se lee la cadena de einsum vt,ft-&gt;vf. Antes de la coma están los lados de la primera tabla: v recorre de arriba abajo los tres espectadores y t, de izquierda a derecha, los dos gustos. Después de la coma están los lados de la segunda tabla: f recorre cuatro películas y t, dos gustos. Después de la flecha están los lados del resultado, v y f. Allí falta la letra t, y por eso se suma sobre ella. Debajo, la misma cadena escrita como tres bucles de Python" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/02/es/einsum-dark.png" width="760" alt="Cómo se lee la cadena de einsum vt,ft-&gt;vf. Antes de la coma están los lados de la primera tabla: v recorre de arriba abajo los tres espectadores y t, de izquierda a derecha, los dos gustos. Después de la coma están los lados de la segunda tabla: f recorre cuatro películas y t, dos gustos. Después de la flecha están los lados del resultado, v y f. Allí falta la letra t, y por eso se suma sobre ella. Debajo, la misma cadena escrita como tres bucles de Python" loading="lazy">

Cada letra es un bucle. Las letras que van después de la flecha son los lados del resultado.

Si una letra falta allí, se suma sobre ella. Estas tres frases describen el lenguaje entero, y un `einsum` que funciona cabe en veinte líneas.

```python
def my_einsum(formula, *tables):
    inputs, output = formula.split("->")
    inputs = inputs.split(",")
    size = {}
    for letters, one in zip(inputs, tables):
        for letter, n in zip(letters, one.shape):
            size[letter] = n

    answer = np.zeros([size[letter] for letter in output])
    for step in itertools.product(*[range(n) for n in size.values()]):
        at = dict(zip(size, step))  # the current value of every letter
        product = 1
        for letters, one in zip(inputs, tables):
            product *= one[tuple(at[letter] for letter in letters)]
        answer[tuple(at[letter] for letter in output)] += product
    return answer


rows = []
for formula, tables, meaning in [
    ("vt,ft->vf", [V, F], "all predictions"),
    ("vt,ft->vft", [V, F], "the sheets of section 1, before they are added"),
    ("vt->tv", [V], "the table transposed"),
    ("vt,vt->v", [V, V], "squared length of every viewer"),
    ("vt,ft->", [V, F], "the sum of all predictions"),
]:
    mine = my_einsum(formula, *tables)
    assert np.array_equal(mine, np.einsum(formula, *tables))
    rows.append([formula, meaning, " × ".join(map(str, mine.shape)) or "one number"])
table(pd.DataFrame(rows, columns=["formula", "what it computes", "size of the answer"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">formula</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">what it computes</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">size of the answer</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vt,ft-&gt;vf</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all predictions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3 × 4</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vt,ft-&gt;vft</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the sheets of section 1, before they are added</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3 × 4 × 2</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vt-&gt;tv</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the table transposed</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2 × 3</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vt,vt-&gt;v</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">squared length of every viewer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vt,ft-&gt;</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the sum of all predictions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one number</td></tr></tbody></table></div>

En la primera fórmula las películas siguen acostadas en filas, y nadie tiene que ponerlas de pie. Einsum reconoce por las letras los lados que se cruzan, y da igual en qué lugar estén.

La segunda fórmula muestra para qué sirve la flecha. Si deja la letra `t` después de la flecha, obtiene las dos hojas de la sección 1, una junto a otra. Si la quita, las hojas se suman en una sola tabla.

Sin einsum, el código de la atención está lleno de llamadas como `transpose(1, 2)`. Qué lados eran el número 1 y el número 2 lo sabe el autor, y un mes después ya no lo sabe nadie. En einsum las letras están en la propia cadena de texto, y así no hay nada que recordar.

## 6. La atención de Qwen3 escrita con einsum
{: id="6-attention-in-qwen3-written-with-einsum"}

Ahora, una atención de verdad. Tomemos la primera capa de Qwen3-0.6B y reescribamos su atención de manera que cada producto sea una cadena de einsum.

La capa tiene 16 cabezas, y viven en parejas. Cada cabeza hace sus propias consultas, pero las claves y los valores son comunes a la pareja, como la cocina en un apartamento compartido. Es la [atención de consultas agrupadas](https://modelsofmind.com/glossary/grouped-query-attention/), y ahorra memoria cuando el modelo escribe textos largos<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Ainslie, J., Lee-Thorp, J., de Jong, M., et al. (2023). GQA: training generalized multi-query transformer models from multi-head checkpoints. arXiv:2305.13245.">4</a>]</sup>.

Necesitamos seis letras: `g` para las 8 parejas, `h` para las 2 cabezas de una pareja, `q` para el token que mira, `k` para el token al que se mira, `c` para los 128 números de una cabeza y `d` para los 1024 números de un token.

<img class="tfs-figure tfs-light" src="/assets/posts/math/02/es/attention-light.png" width="760" alt="La atención de una pareja de cabezas de Qwen3-0.6B, de izquierda a derecha. Dos tablas de consultas, una por cabeza, se cruzan con una sola tabla de claves, común a las dos. Cada cabeza obtiene su propio triángulo de pesos de atención para los tokens On Tuesday the committee agreed to («el martes el comité acordó»): en la primera cada token reparte su atención, y en la segunda se mira casi solo a sí mismo. Los dos triángulos mezclan filas de una misma tabla de valores. Debajo de cada paso está su cadena de einsum" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/02/es/attention-dark.png" width="760" alt="La atención de una pareja de cabezas de Qwen3-0.6B, de izquierda a derecha. Dos tablas de consultas, una por cabeza, se cruzan con una sola tabla de claves, común a las dos. Cada cabeza obtiene su propio triángulo de pesos de atención para los tokens On Tuesday the committee agreed to («el martes el comité acordó»): en la primera cada token reparte su atención, y en la segunda se mira casi solo a sí mismo. Los dos triángulos mezclan filas de una misma tabla de valores. Debajo de cada paso está su cadena de einsum" loading="lazy">

Lea en voz alta la primera cadena, `ghcd,qd->ghqc`. Para cada pareja `g`, cada cabeza `h` y cada token `q`, einsum multiplica los 1024 números del token por los pesos de la tabla y suma sobre `d`. Lo que queda son los 128 números `c` de una consulta.

La cadena en la que conviene detenerse es la de las puntuaciones, `ghqc,gkc->ghqk`. Las consultas tienen la letra `h`, y las claves no la tienen. La atención de consultas agrupadas consiste en esa letra que falta: las dos cabezas de una pareja se cruzan con la misma clave y, en la cadena siguiente, con el mismo valor.

El código de la biblioteca hace una copia de las claves para la segunda cabeza antes de multiplicar. En einsum basta con no escribir la letra.

Los demás pasos se quedan en código corriente, porque en ellos no se cruzan dos tablas. Las consultas y las claves se normalizan, con una función que tomamos prestada de la biblioteca, y [RoPE](https://modelsofmind.com/glossary/rope/) las gira un ángulo que depende de la posición del token.

Las puntuaciones se dividen entre $$\sqrt{c}$$. Las de los tokens posteriores se ocultan, para que ningún token mire palabras que todavía no se han escrito. Después el [softmax](https://modelsofmind.com/glossary/softmax/) convierte cada fila de puntuaciones en proporciones, que juntas suman uno.

```python
G, H, C = 8, 2, 128  # pairs of heads, heads in a pair, numbers in a head


def turn(x, cos, sin):  # RoPE
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-right, left], dim=-1) * sin


def attention(x, layer, rope, steps=None):
    W_Q = layer.q_proj.weight.view(G, H, C, -1)
    W_K = layer.k_proj.weight.view(G, C, -1)
    W_V = layer.v_proj.weight.view(G, C, -1)
    W_O = layer.o_proj.weight.view(-1, G, H, C)

    queries = layer.q_norm(torch.einsum("ghcd,qd->ghqc", W_Q, x))
    keys = layer.k_norm(torch.einsum("gcd,kd->gkc", W_K, x))
    values = torch.einsum("gcd,kd->gkc", W_V, x)
    cos, sin = rope[0][0], rope[1][0]
    queries, keys = turn(queries, cos, sin), turn(keys, cos, sin)

    scores = torch.einsum("ghqc,gkc->ghqk", queries, keys) / math.sqrt(C)
    ahead = torch.ones(len(x), len(x), dtype=torch.bool).triu(1)
    weights = scores.masked_fill(ahead, -math.inf).softmax(dim=-1)

    mixed = torch.einsum("ghqk,gkc->ghqc", weights, values)
    answer = torch.einsum("ghqc,dghc->qd", mixed, W_O)
    if steps is not None:
        steps += [("queries", queries), ("keys", keys), ("values", values),
                  ("weights", weights), ("mixed values", mixed), ("answer", answer)]
    return answer


caught = {}


def keep(module, args, kwargs, output):
    caught["x"], caught["answer"] = kwargs["hidden_states"][0], output[0][0]


hook = qwen.model.layers[0].self_attn.register_forward_hook(keep, with_kwargs=True)
library = qwen(ids).logits[0]
hook.remove()

rope = qwen.model.rotary_emb(caught["x"], torch.arange(length)[None])
steps = []
mine = attention(caught["x"], qwen.model.layers[0].self_attn, rope, steps)
error = (mine - caught["answer"]).abs().max() / caught["answer"].abs().max()
print(f"largest difference from the library: {error:.0e} of the largest number")

letters = ["ghqc", "gkc", "gkc", "ghqk", "ghqc", "qd"]
table(pd.DataFrame([[name, " ".join(sides), " × ".join(f"{n:,}" for n in value.shape)]
                    for (name, value), sides in zip(steps, letters)],
                   columns=["table", "letters", "size"]))
```

<pre class="tfs-printed" markdown="0"><code>largest difference from the library: 1e-06 of the largest number</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">table</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">letters</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">size</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">queries</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">g h q c</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 × 2 × 19 × 128</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">keys</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">g k c</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 × 19 × 128</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">values</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">g k c</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 × 19 × 128</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">weights</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">g h q k</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 × 2 × 19 × 19</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">mixed values</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">g h q c</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 × 2 × 19 × 128</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">answer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">q d</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">19 × 1,024</td></tr></tbody></table></div>

Nuestro resultado y el de la biblioteca coinciden en seis cifras, y el resto es redondeo. Pero eso era una sola capa y una sola frase. Ahora quitemos la atención de las 28 capas, pongamos la nuestra en su lugar y dejemos que el modelo escriba.

```python
prompt = tok("The day before yesterday was Monday, so tomorrow is", return_tensors="pt")


def write(tokens=12):
    out = qwen.generate(**prompt, max_new_tokens=tokens, do_sample=False, use_cache=False,
                        pad_token_id=0)
    return tok.decode(out[0])


def our_forward(hidden_states, position_embeddings, layer, **unused):
    return attention(hidden_states[0], layer, position_embeddings)[None], None


before = write()
for block in qwen.model.layers:
    layer = block.self_attn
    layer.forward = lambda layer=layer, **inputs: our_forward(layer=layer, **inputs)
ours = qwen(ids).logits[0]
print("the same most likely token at every place:",
      torch.equal(ours.argmax(dim=1), library.argmax(dim=1)))
print("the same text:", write() == before)
print(before)
```

<pre class="tfs-printed" markdown="0"><code>the same most likely token at every place: True
the same text: True
The day before yesterday was Monday, so tomorrow is...? Let&#x27;s see, if the day before yesterday was</code></pre>

El texto es el mismo hasta el último carácter. Por cierto, si anteayer fue lunes, como dice la frase, mañana es jueves. El modelo apenas estaba ordenando sus ideas cuando se acabaron los doce tokens que le habíamos concedido.

## 7. El orden de los paréntesis y el precio de la atención
{: id="7-the-order-of-brackets-and-the-price-of-attention"}

Volvamos ahora a la persona que se fue a preparar un té.

Con einsum, el precio de un producto se ve antes de calcularlo. Cada letra es un bucle, así que multiplique los tamaños de todas las letras de la cadena. Para `vt,ft->vf` es $$3 \cdot 2 \cdot 4 = 24$$, el número de la sección 1.

Con tres tablas se puede elegir. Tome una columna $$\mathbf{u}$$ de 1000 números, una fila $$\mathbf{v}$$ de 1000 y otra columna $$\mathbf{w}$$ de 1000. De izquierda a derecha, $$(\mathbf{u}\mathbf{v})\mathbf{w}$$ construye una tabla de un millón de números y después la multiplica por $$\mathbf{w}$$, dos millones de multiplicaciones en total.

Desde el otro extremo, $$\mathbf{v}\mathbf{w}$$ es un producto escalar, un solo número, y $$\mathbf{u}(\mathbf{v}\mathbf{w})$$ queda listo con dos mil multiplicaciones. El resultado es el mismo. Quien va de izquierda a derecha construye una tabla de un millón de números solo para tirarla.

Busque, entonces, el orden en el que la tabla grande nunca llega a construirse. El `@` normal de Python no lo busca por usted, porque va de izquierda a derecha. `torch.einsum` con tres tablas sí lo busca, siempre que esté instalado el paquete `opt_einsum`, y NumPy lo hace si usted añade `optimize=True`.

LoRA se apoya en esta elección. Deja como está una tabla grande de pesos y entrena una pequeña corrección, $$\mathbf{B}\mathbf{A}$$, que se le suma. Tome un modelo con 4096 números por token y una corrección hecha con 16 de las hojas aburridas de la sección 1. De una corrección así se dice que tiene rango 16. Las columnas de las hojas forman $$\mathbf{B}$$, de 4096 × 16, y las filas forman $$\mathbf{A}$$, de 16 × 4096.

Calculada como $$\mathbf{B}(\mathbf{A}\mathbf{x})$$, la corrección cuesta $$2 \cdot 16 \cdot 4096 = 131\,072$$ multiplicaciones por token. Si antes construye la tabla $$\mathbf{B}\mathbf{A}$$, cada token se cruza con los $$4096^2$$ números de esa tabla, que son casi 17 millones, 128 veces más.

Ahora, la atención. Para un texto de $$n$$ tokens y cabezas de $$c$$ números, tome las consultas $$\mathbf{Q}$$, las claves $$\mathbf{K}$$ y los valores $$\mathbf{V}$$, tres tablas de $$n \times c$$. Su producto $$\mathbf{Q}\mathbf{K}^\top\mathbf{V}$$ se puede calcular de dos maneras, cada una con dos multiplicaciones de tablas:

$$\begin{aligned} (\mathbf{Q}\mathbf{K}^\top)\,\mathbf{V} &: \quad 2\,n^2 c \text{ multiplicaciones} \\ \mathbf{Q}\,(\mathbf{K}^\top\mathbf{V}) &: \quad 2\,n\,c^2 \text{ multiplicaciones} \end{aligned}$$

La primera construye por el camino una tabla de $$n \times n$$, y la segunda, una de $$c \times c$$. El texto puede ser tan largo como quiera, mientras que en nuestro modelo $$c$$ es siempre 128. Con un texto de más de $$c$$ tokens la segunda manera cuesta menos, $$n/c$$ veces menos.

<figure class="tfs-play tfs-film" markdown="0">
<video class="tfs-light" src="/assets/posts/math/02/brackets-film-es-light.mp4" poster="/assets/posts/math/02/brackets-film-es-light.webp" width="760" height="560" controls muted loop playsinline preload="none" aria-label="Dos caminos para multiplicar las mismas tres tablas, a la misma velocidad. El que empieza por las consultas y las claves tiene que llenar antes una gran tabla cuadrada. El que empieza por las claves y los valores llena una pequeña y termina 4 veces antes. Cuando el texto se hace el doble de largo, la tabla grande pasa a ser 4 veces mayor, la pequeña sigue igual y la diferencia llega a 8 veces. El softmax necesita la tabla grande, así que a un Transformer corriente le toca el camino largo"></video>
<video class="tfs-dark" src="/assets/posts/math/02/brackets-film-es-dark.mp4" poster="/assets/posts/math/02/brackets-film-es-dark.webp" width="760" height="560" controls muted loop playsinline preload="none" aria-label="El mismo video con los colores del tema oscuro"></video>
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

<noscript><img class="tfs-figure tfs-light" src="/assets/posts/math/02/es/brackets-light.png" width="760" alt="El producto de consultas, claves y valores calculado en dos órdenes, dibujado a escala. En el primero, la tabla alta de consultas por la tabla ancha de claves da un gran cuadrado de n por n, que después se cruza con los valores. En el segundo, las claves por los valores dan un cuadrado pequeño de c por c, que después se cruza con las consultas. Los resultados son iguales, el primer orden cuesta 2 n al cuadrado por c multiplicaciones y el segundo, 2 n por c al cuadrado" loading="lazy"><img class="tfs-figure tfs-dark" src="/assets/posts/math/02/es/brackets-dark.png" width="760" alt="El producto de consultas, claves y valores calculado en dos órdenes, dibujado a escala. En el primero, la tabla alta de consultas por la tabla ancha de claves da un gran cuadrado de n por n, que después se cruza con los valores. En el segundo, las claves por los valores dan un cuadrado pequeño de c por c, que después se cruza con las consultas. Los resultados son iguales, el primer orden cuesta 2 n al cuadrado por c multiplicaciones y el segundo, 2 n por c al cuadrado" loading="lazy"></noscript>

```python
def fastest(function, *tables, seconds=1):  # the best of all runs that fit into a second
    results = []
    while len(results) < 3 or sum(results) < seconds:
        start = time.perf_counter()
        answer = function(*tables)
        results.append(time.perf_counter() - start)
    return min(results), answer


rows = []
for n in [512, 1024] if SMOKE else [1024, 4096, 16384]:
    Q, K, values = torch.randn(3, n, C)
    slow, first = fastest(lambda Q, K, V: (Q @ K.T) @ V, Q, K, values)
    fast, second = fastest(lambda Q, K, V: Q @ (K.T @ V), Q, K, values)
    difference = ((first - second).abs().max() / first.abs().max()).item()
    rows.append([n, f"{1000 * slow:,.1f} ms", f"{1000 * fast:,.2f} ms", f"{n / C:.0f}",
                 f"{slow / fast:.0f}", f"{difference:.0e}"])
table(pd.DataFrame(rows, columns=[
    "tokens", "(QKᵀ)V", "Q(KᵀV)", "times cheaper, by count", "times faster, by the clock",
    "difference of the answers"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">(QKᵀ)V</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Q(KᵀV)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">times cheaper, by count</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">times faster, by the clock</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">difference of the answers</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.5 ms</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.06 ms</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2e-06</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">13.3 ms</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.22 ms</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3e-06</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,384</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">216.9 ms</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1.28 ms</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">169</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8e-06</td></tr></tbody></table></div>

Con 16 384 tokens, un par de paréntesis acelera el producto más de cien veces, y los resultados solo difieren en el redondeo. Strassen y AlphaEvolve no pueden ni soñar con cifras así.

En mi portátil, la ventaja que marca el reloj es incluso mayor que la que prometía la cuenta. Una tabla de 16 384 × 16 384 ocupa un gigabyte, y llevarla a la memoria y traerla de vuelta también cuesta tiempo.

Pero un Transformer corriente no puede aprovecharlo. La atención es $$\operatorname{softmax}(\mathbf{Q}\mathbf{K}^\top)\,\mathbf{V}$$, y el softmax convierte una fila de puntuaciones en proporciones, así que necesita la fila entera antes de que se puedan mezclar los valores. En el orden $$\mathbf{Q}(\mathbf{K}^\top\mathbf{V})$$ las puntuaciones nunca aparecen, y el softmax se queda sin nada que convertir.

El modelo se parece, entonces, a la persona que guarda un 925 en la memoria. No puede elegir, y la razón es el softmax.

Aquí está la factura prometida en la sección 2. Por cada token anterior que mira, una cabeza de Qwen3-0.6B hace 128 multiplicaciones para la puntuación y otras 128 para añadir el valor a la mezcla. Con 16 cabezas y 28 capas son $$2 \cdot 128 \cdot 16 \cdot 28 = 114\,688$$.

Hacia el token 5200 de un texto, mirar atrás cuesta ya tanto como pasar por todos los pesos del modelo, y la factura sigue creciendo. Si el texto entero se hace el doble de largo, esta parte sale cuatro veces más cara.

Hay quien ha renunciado al softmax. La [atención lineal](https://modelsofmind.com/glossary/linear-attention/) aplica una función sencilla a las consultas y a las claves por separado, y así el orden barato vuelve a ser posible<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Katharopoulos, A., Vyas, A., Pappas, N., &amp; Fleuret, F. (2020). Transformers are RNNs: fast autoregressive transformers with linear attention. ICML 2020.">5</a>]</sup>. En un modelo que escribe de izquierda a derecha, $$\mathbf{K}^\top\mathbf{V}$$ se convierte en una suma acumulada, a la que cada token nuevo añade su parte.

Pero el softmax era útil. Sin él, a una cabeza le cuesta más elegir un token entre muchos, y por eso muchos modelos recientes mezclan los dos tipos de capas, por ejemplo [Kimi Linear](https://arxiv.org/abs/2510.26692). Escribí sobre ellos en el artículo dedicado a la [atención híbrida](https://modelsofmind.com/blog/2026/hybrid-attention/).

La página del informe de Kimi K2 que aprendemos a leer en este curso plantea la misma elección. El optimizador de ese modelo, una versión de Muon, toma una tabla $$\mathbf{X}$$ con los cambios previstos para los pesos y calcula $$\mathbf{X}\mathbf{X}^\top\mathbf{X}$$ varias veces seguidas. Para qué lo hace se explica en la lección 12, y el precio podemos calcularlo hoy.

Las tablas más grandes de una capa de Qwen3-0.6B son de 3072 × 1024. Con una tabla así $$\mathbf{X}(\mathbf{X}^\top\mathbf{X})$$ cuesta tres veces menos que $$(\mathbf{X}\mathbf{X}^\top)\mathbf{X}$$, y el [código publicado de Muon](https://kellerjordan.github.io/posts/muon/) se ocupa de que la tabla intermedia sea la más pequeña de las dos posibles.

## 8. El algoritmo de Strassen en un procesador real
{: id="8-strassens-algorithm-on-a-real-processor"}

Los paréntesis cambian el orden de los productos y dejan los productos como están. Strassen cambió el propio producto por dentro. Para dos tablas de 2 × 2 el método de la escuela hace 8 multiplicaciones, y él encontró una manera de hacer 7, si antes se suman y se restan algunos de los números:

<img class="tfs-figure tfs-light" src="/assets/posts/math/02/es/strassen-light.png" width="760" alt="Los siete productos de Strassen en el ejemplo (1, 2; 3, 4) por (5, 6; 7, 8), un producto por columna. En cada columna, un tablero ámbar muestra qué celdas de la primera tabla se suman o se restan, uno verde azulado muestra lo mismo de la segunda, después vienen las dos sumas y su producto, y un tablero rosa muestra en qué celdas del resultado se suma o se resta ese producto. Los productos son 65, 35, −2, 8, 24, 22 y −30, y el resultado es (19, 22; 43, 50)" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/02/es/strassen-dark.png" width="760" alt="Los siete productos de Strassen en el ejemplo (1, 2; 3, 4) por (5, 6; 7, 8), un producto por columna. En cada columna, un tablero ámbar muestra qué celdas de la primera tabla se suman o se restan, uno verde azulado muestra lo mismo de la segunda, después vienen las dos sumas y su producto, y un tablero rosa muestra en qué celdas del resultado se suma o se resta ese producto. Los productos son 65, 35, −2, 8, 24, 22 y −30, y el resultado es (19, 22; 43, 50)" loading="lazy">

Tome el producto 1. Sume el 1 y el 4 de la primera tabla, sume el 5 y el 8 de la segunda y multiplique: $$5 \cdot 13 = 65$$. El tablero rosa dice adónde va el producto: a la celda superior izquierda y a la inferior derecha del resultado. La celda superior izquierda reúne así cuatro productos, $$65 + 8 - 24 - 30 = 19$$. El método de la escuela da lo mismo, $$1 \cdot 5 + 2 \cdot 7 = 19$$.

Se ahorra una multiplicación y se paga con 18 sumas y restas, mientras que el método de la escuela tiene 4. Para dos tablas de 2 × 2 es un pésimo negocio.

El negocio se vuelve bueno cuando los cuatro «números» de cada tabla son, a su vez, tablas. Corte una tabla de 4 × 4 en cuatro bloques de 2 × 2. El esquema de Strassen hace 7 productos de bloques, y cada uno de ellos necesita 7 multiplicaciones con el mismo esquema, 49 en total.

Esto funciona porque el esquema nunca intercambia los dos factores de un producto. Con bloques, un intercambio cambiaría el resultado, como mostró la casita de la sección 3.

Desde 1968 existe un esquema con 48 multiplicaciones, pero intercambia factores y por eso no se puede repetir con bloques<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Winograd, S. (1968). A new algorithm for inner product. IEEE Transactions on Computers, C-17(7), 693–694.">6</a>]</sup>. El de AlphaEvolve sí se puede, y por esta razón su 48 cuenta como récord.

Cuanto más grandes son las tablas, más veces se pueden cortar, y sobre el papel cada corte ahorra más. Cortemos una vez y miremos el reloj.

```python
def strassen(A, B):
    n = len(A) // 2
    a, b, c, d = A[:n, :n], A[:n, n:], A[n:, :n], A[n:, n:]
    e, f, g, h = B[:n, :n], B[:n, n:], B[n:, :n], B[n:, n:]
    p1 = (a + d) @ (e + h)
    p2 = (c + d) @ e
    p3 = a @ (f - h)
    p4 = d @ (g - e)
    p5 = (a + b) @ h
    p6 = (c - a) @ (e + f)
    p7 = (b - d) @ (g + h)
    top = torch.cat([p1 + p4 - p5 + p7, p3 + p5], dim=1)
    bottom = torch.cat([p2 + p4, p1 - p2 + p3 + p6], dim=1)
    return torch.cat([top, bottom])


print(strassen(torch.tensor([[1, 2], [3, 4]]), torch.tensor([[5, 6], [7, 8]])).tolist())
rows = []
for n in [256, 512] if SMOKE else [1024, 2048, 4096]:
    A, B = torch.randn(2, n, n)
    usual, _ = fastest(torch.matmul, A, B)
    clever, _ = fastest(strassen, A, B)
    rows.append([n, f"{usual:.3f} s", f"{clever:.3f} s", clever / usual])
table(pd.DataFrame(rows, columns=["rows", "usual", "Strassen", "ratio"]))
```

<pre class="tfs-printed" markdown="0"><code>[[19, 22], [43, 50]]</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">rows</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">usual</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Strassen</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ratio</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.002 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.003 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.46</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.017 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.020 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.17</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.151 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.151 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td></tr></tbody></table></div>

En mi portátil el método de Strassen pierde con tablas pequeñas y con 4096 filas queda más o menos empatado con el habitual. La tabla más grande de una capa de Qwen3-0.6B tiene 3072, así que la portátil no pierde nada por multiplicar como se enseña en la escuela.

Un corte ahorra una octava parte de las multiplicaciones, y las sumas adicionales de bloques enteros se comen la ganancia. Multiplicar dos bloques de $$n$$ filas cuesta $$n^3$$ multiplicaciones, y sumarlos cuesta $$n^2$$ sumas, de modo que con bloques muy grandes las sumas dejan de importar.

Con mil o dos mil filas todavía importan, porque cada suma tiene que traer dos bloques de la memoria, y un procesador pasa más tiempo esperando a la memoria que haciendo cuentas.

Los especialistas sí le sacan algún provecho al método. Jianyu Huang, Chenhan Yu y Robert van de Geijn reescribieron para una GPU el código más interno de la multiplicación de matrices, de manera que las sumas de Strassen se hicieran de paso. Con un corte la multiplicación fue hasta un 11% más rápida, a partir de unas 1500 filas, y con dos cortes, hasta un 19%, a partir de 7680<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Huang, J., Yu, C. D., &amp; van de Geijn, R. A. (2018). Implementing Strassen&#x27;s algorithm with CUTLASS on NVIDIA Volta GPUs. arXiv:1808.07984.">7</a>]</sup>.

De modo que el ahorro existe. Es de una décima o una quinta parte, y se lo llevan quienes están dispuestos a reescribir el nivel más bajo del código. Los paréntesis de la sección 7 nos costaron dos caracteres.

## 9. Cómo comprobar AlphaEvolve con una línea de einsum
{: id="9-checking-alphaevolve-with-one-line-of-einsum"}

Nada de esto le quita belleza al 48. Cuando una máquina dice que ha logrado ahorrar una multiplicación más, algo que la gente buscaba desde 1969, quiero comprobarlo con mis propias manos.

Mire otra vez el dibujo de Strassen. Dice qué números de la primera tabla entran en cada uno de los siete productos, qué números de la segunda y adónde van a parar los productos. El algoritmo entero cabe, entonces, en tres tablas hechas de 1, −1 y 0, con 4 filas para las cuatro celdas y 7 columnas para los siete productos. En los artículos se llaman $$\mathbf{U}$$, $$\mathbf{V}$$ y $$\mathbf{W}$$, y aquí estas letras no tienen nada que ver con espectadores, valores ni pesos.

AlphaEvolve tenía que encontrar tres tablas así con 16 filas, para las 16 celdas de una tabla de 4 × 4, y con el menor número posible de columnas. Empezó con un programa sencillo que las buscaba.

Un modelo de lenguaje, Gemini, reescribía el programa una y otra vez, y las versiones que encontraban tablas con menos columnas se conservaban y se volvían a reescribir. DeepMind ha [publicado el resultado](https://github.com/google-deepmind/alphaevolve_results), y podemos cargarlo.

```python
SOURCE = ("https://raw.githubusercontent.com/google-deepmind/alphaevolve_results/"
          "4226acbf237ff9ad10ba7673a2af127a2d8a5971/mathematical_results.ipynb")
notebook = json.load(urllib.request.urlopen(SOURCE))
cells = ["".join(cell["source"]) for cell in notebook["cells"]]
numbers = next(cell for cell in cells if "decomposition_444 = " in cell).split(" = ", 1)[1]
numbers = numbers.replace("np.array(", "(").replace("dtype=np.complex64", "")
found = ast.literal_eval(numbers)  # it reads numbers and runs no code
alpha = [np.array(one[0]) for one in found]

strassen_tables = [
    np.array([[1, 0, 1, 0, 1, -1, 0], [0, 0, 0, 0, 1, 0, 1],
              [0, 1, 0, 0, 0, 1, 0], [1, 1, 0, 1, 0, 0, -1]]),
    np.array([[1, 1, 0, -1, 0, 1, 0], [0, 0, 1, 0, 0, 1, 0],
              [0, 0, 0, 1, 0, 0, 1], [1, 0, -1, 0, 1, 0, 1]]),
    np.array([[1, 0, 0, 1, -1, 0, 1], [0, 0, 1, 0, 1, 0, 0],
              [0, 1, 0, 1, 0, 0, 0], [1, -1, 1, 0, 0, 1, 0]]),
]
print("Strassen:   ", [one.shape for one in strassen_tables])
print("AlphaEvolve:", [one.shape for one in alpha])
```

<pre class="tfs-printed" markdown="0"><code>Strassen:    [(4, 7), (4, 7), (4, 7)]
AlphaEvolve: [(16, 48), (16, 48), (16, 48)]</code></pre>

Podríamos multiplicar con este algoritmo unas cuantas tablas aleatorias y ver que los resultados son correctos. Eso demostraría que es correcto para esas tablas. Queremos comprobarlo para todas a la vez.

Para describir un método de multiplicar tablas basta con decir qué celdas se multiplican y a qué celda del resultado va cada producto. En el método de la escuela la celda $$(i, j)$$ de la primera tabla se cruza con la celda $$(j, k)$$ de la segunda, y el producto va a la celda $$(i, k)$$ del resultado.

Escríbalo como un tensor con tres lados: las celdas de la primera tabla, las de la segunda y las del resultado. Ponga un 1 donde el método de la escuela hace un producto y un 0 en los demás lugares. Con tablas de 2 × 2 el tensor tiene $$4 \cdot 4 \cdot 4 = 64$$ celdas, y ocho de ellas contienen un 1, uno por cada multiplicación.

Tome ahora un algoritmo descrito por tres tablas. Su multiplicación número $$r$$ toma la celda $$a$$ de la primera tabla con el peso $$U_{ar}$$ y la celda $$b$$ de la segunda con el peso $$V_{br}$$, y el producto se suma a la celda $$c$$ del resultado con el peso $$W_{cr}$$. En total, la pareja de celdas $$a$$ y $$b$$ llega a la celda $$c$$ con este peso:

$$\sum_{r} U_{ar}\, V_{br}\, W_{cr}$$

Si este número es 1 para los ocho tríos de celdas del método de la escuela y 0 para todos los demás, el algoritmo da el mismo resultado que el método de la escuela con dos tablas cualesquiera. En einsum la comprobación es una sola cadena, `ar,br,cr->abc`.

```python
def usual_method(n):
    tensor = np.zeros((n * n, n * n, n * n))
    for i, j, k in itertools.product(range(n), repeat=3):
        tensor[i * n + j, j * n + k, i * n + k] = 1
    return tensor


# DeepMind lists the cells of the answer column by column, we go row by row
alpha[2] = alpha[2].reshape(4, 4, -1).transpose(1, 0, 2).reshape(16, -1)
for name, n, (U, V, W) in [("Strassen", 2, strassen_tables), ("AlphaEvolve", 4, alpha)]:
    built = np.einsum("ar,br,cr->abc", U, V, W)
    wrong = (built != usual_method(n)).sum()
    print(f"{name}: {U.shape[1]} multiplications replace {int(usual_method(n).sum())}, "
          f"{wrong} wrong cells out of {built.size:,}")
```

<pre class="tfs-printed" markdown="0"><code>Strassen: 7 multiplications replace 8, 0 wrong cells out of 64
AlphaEvolve: 48 multiplications replace 64, 0 wrong cells out of 4,096</code></pre>

No hay ni una celda equivocada entre las 4096. Todos los pesos están hechos de mitades, que una computadora suma sin redondear. Por eso la comprobación es exacta, y las 48 multiplicaciones son correctas para dos tablas cualesquiera.

Los pesos son $$\frac12$$, $$\frac12 i$$ y sumas de ambos, con un signo más o menos, donde $$i$$ es la raíz cuadrada de −1. Las multiplicaciones por estos pesos no se cuentan, porque dividir entre dos un bloque grande no cuesta más que sumar dos bloques.

Hay un inconveniente, sin embargo. Con la $$i$$ dentro, los 48 productos son productos de números complejos, y cada uno cuesta al menos tres multiplicaciones normales. Para tablas de números normales son, como mínimo, 144 multiplicaciones, frente a las 64 del método de la escuela. Un mes después del anuncio Jean-Guillaume Dumas, Clément Pernet y Alexandre Sedoglavic publicaron una versión [sin $$i$$](https://arxiv.org/abs/2506.13242), también con 48.

Los siete productos de Strassen se pueden aprender de memoria en una tarde. Aquí están los 48 de AlphaEvolve, dibujados de la misma manera, pero sin los pesos. Cada grupo de tres cuadrados es una multiplicación: qué celdas toma de la primera tabla, cuáles de la segunda y adónde va el producto.

En el primer grupo las dos primeras columnas de la primera tabla se cruzan con la primera columna de la segunda, y el producto va a las columnas 1, 2 y 4 del resultado. Yo no intentaría memorizar los demás.

```python
fig, ax = plt.subplots(figsize=(9.5, 5))
colors = [COLORS["data"], COLORS["enc"], COLORS["dec"]]
for board, (one, color) in enumerate(zip(alpha, colors)):
    cell, product = np.nonzero(np.ones_like(one))
    x = 18 * (product % 6) + 5 * board + cell % 4
    y = 6.5 * (product // 6) + cell // 4
    used = one[cell, product] != 0
    ax.scatter(x[~used], y[~used], s=18, marker="s", color=COLORS["line"], lw=0)
    ax.scatter(x[used], y[used], s=18, marker="s", color=color, lw=0)
ax.set_aspect("equal")
ax.invert_yaxis()
ax.axis("off")
ax.set_title("The 48 multiplications found by AlphaEvolve")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/math/02/es/output-02.png" alt="Las 48 multiplicaciones que encontró AlphaEvolve. Cada una es un grupo de tres cuadrados de 4 por 4 celdas: en ámbar, las celdas que toma de la primera tabla; en verde azulado, las de la segunda; en rosa, las celdas del resultado a las que va el producto" loading="lazy">

El mismo anuncio traía un segundo resultado. Al agente le pidieron que acelerara la multiplicación de matrices con la que Google entrena a Gemini. Esta vez dejó la fórmula como estaba, con todas sus $$n^3$$ multiplicaciones, y encontró una manera mejor de cortar las tablas grandes en trozos que quepan en el chip.

La operación se volvió un 23% más rápida, y el entrenamiento de Gemini, un 1% más corto<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Novikov, A., Vũ, N., Eisenberger, M., et al. (2025). AlphaEvolve: a coding agent for scientific and algorithmic discovery. arXiv:2506.13131. Data: alphaevolveresults, CC BY 4.0.">8</a>]</sup>. Así que, cuando AlphaEvolve tuvo que ganarse el sueldo, también él se puso a cambiar el orden del trabajo.

Usted puede hacer lo mismo esta semana. Busque en su código tres tablas que se multipliquen seguidas, fíjese en la tabla más grande que se construye por el camino y pregúntese si alguien la necesita.

En la lección 3 volveremos a la tabla de los días de la semana. Mueve cada día un paso hacia adelante, y después de siete pasos el lunes vuelve a ser lunes. En geometría un movimiento así es un giro, y buscaremos dentro de un modelo de lenguaje el círculo en el que giran los días.

## Fuentes
{: id="references"}

1. {:#ref-1} Cayley, A. (1858). [A memoir on the theory of matrices](https://doi.org/10.1098/rstl.1858.0002). *Philosophical Transactions of the Royal Society of London*, 148, 17–37. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Gould, R., Ong, E., Ogden, G., & Conmy, A. (2023). [Successor heads: recurring, interpretable attention heads in the wild](https://arxiv.org/abs/2312.09230). arXiv:2312.09230. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Einstein, A. (1916). [Die Grundlage der allgemeinen Relativitätstheorie](https://doi.org/10.1002/andp.19163540702). *Annalen der Physik*, 354(7), 769–822. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Ainslie, J., Lee-Thorp, J., de Jong, M., et al. (2023). [GQA: training generalized multi-query transformer models from multi-head checkpoints](https://arxiv.org/abs/2305.13245). arXiv:2305.13245. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Katharopoulos, A., Vyas, A., Pappas, N., & Fleuret, F. (2020). [Transformers are RNNs: fast autoregressive transformers with linear attention](https://arxiv.org/abs/2006.16236). *ICML 2020*. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Winograd, S. (1968). [A new algorithm for inner product](https://doi.org/10.1109/TC.1968.227420). *IEEE Transactions on Computers*, C-17(7), 693–694. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Huang, J., Yu, C. D., & van de Geijn, R. A. (2018). [Implementing Strassen's algorithm with CUTLASS on NVIDIA Volta GPUs](https://arxiv.org/abs/1808.07984). arXiv:1808.07984. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Novikov, A., Vũ, N., Eisenberger, M., et al. (2025). [AlphaEvolve: a coding agent for scientific and algorithmic discovery](https://arxiv.org/abs/2506.13131). arXiv:2506.13131. Datos: [alphaevolve_results](https://github.com/google-deepmind/alphaevolve_results), CC BY 4.0. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Strassen, V. (1969). [Gaussian elimination is not optimal](https://doi.org/10.1007/BF02165411). *Numerische Mathematik*, 13(4), 354–356.
10. {:#ref-10} Dumas, J.-G., Pernet, C., & Sedoglavic, A. (2025). [A non-commutative algorithm for multiplying 4 × 4 matrices using 48 non-complex multiplications](https://arxiv.org/abs/2506.13242). arXiv:2506.13242.
11. {:#ref-11} Yang, A., Li, A., Yang, B., et al. (2025). [Qwen3 technical report](https://arxiv.org/abs/2505.09388). arXiv:2505.09388. Pesos: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), Apache 2.0.
12. {:#ref-12} Hu, E. J., Shen, Y., Wallis, P., et al. (2021). [LoRA: low-rank adaptation of large language models](https://arxiv.org/abs/2106.09685). arXiv:2106.09685.
13. {:#ref-13} Kimi Team (2025). [Kimi Linear: an expressive, efficient attention architecture](https://arxiv.org/abs/2510.26692). arXiv:2510.26692.
14. {:#ref-14} Kimi Team (2025). [Kimi K2: open agentic intelligence](https://arxiv.org/abs/2507.20534). arXiv:2507.20534.
15. {:#ref-15} Jordan, K., Jin, Y., Boza, V., et al. (2024). [Muon: an optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/).
16. {:#ref-16} Radford, A., Wu, J., Child, R., et al. (2019). [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). Pesos: [gpt2](https://huggingface.co/openai-community/gpt2), MIT.
{: .tfs-refs}

{% endraw %}
