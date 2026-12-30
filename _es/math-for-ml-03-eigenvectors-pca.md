---
layout: post
lang: es
permalink: /es/blog/2026/math-for-ml-03-eigenvectors-pca/
title: "Vectores propios, PCA y el anillo de los días de la semana dentro de un modelo de lenguaje"
date: 2026-12-30 09:03:00
description: "Cómo encuentra el PCA la vista más ancha de 768 números, por qué también el azar dibuja curvas bonitas y qué responde GPT-2 si giramos su anillo de días."
tags: [math-for-ml, linear-algebra, eigenvectors, pca, covariance, power-method, gpt-2, interpretability]
categories: machine-learning
thumbnail: /assets/posts/math/03/es/cover.png
og_image: https://modelsofmind.com/assets/posts/math/03/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Matemáticas del machine learning moderno</strong> · lección 3 de 21 · <a href="/teaching/math-for-machine-learning/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/math-for-ml-03-eigenvectors-and-pca">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/math-for-machine-learning/blob/main/notebooks/colab/m03_eigenvectors_pca.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/math-for-machine-learning">código en GitHub</a></p>

Dibuje una bicicleta. Basta con el dorso de un recibo, porque nadie va a colgar el dibujo en un museo.

La dibujó de perfil, ¿verdad? Nadie se lo pidió. De frente, una bicicleta es una franja estrecha que se ensancha a la altura de las manos; desde arriba, una franja más larga. De perfil se ven dos ruedas, un cuadro y un asiento, y cualquiera la reconoce.

Sin pensarlo, giró la bicicleta de manera que en el dibujo entrara la mayor parte posible de ella.

Mire ahora la cadena de su dibujo. En 2006 la psicóloga Rebecca Lawson, de la Universidad de Liverpool, preguntó a la gente cómo está hecha una bicicleta.

Más de un tercio de quienes no usan bicicleta creía que la cadena pasa por las dos ruedas<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Lawson, R. (2006). The science of cycology: failures to understand how everyday objects work. Memory &amp; Cognition, 34(8), 1667–1675.">1</a>]</sup>. En el papel, una bicicleta así queda muy bien. Lo malo es que no puede tomar una curva, porque la cadena no deja que la rueda delantera gire hacia los lados.

Ante un dibujo, entonces, hay que hacerse dos preguntas: desde qué lado está hecho y si lo que muestra funcionaría. En esta lección nos haremos las dos sobre algo que nadie ha visto nunca.

GPT-2, un modelo de lenguaje pequeño, de 2019, guarda la palabra <code markdown="0">&nbsp;Monday</code>, «lunes», como una lista de 768 números. Una cosa con 768 dimensiones tiene muchísimos lados, y desde casi todos ellos los siete días de la semana se ven amontonados.

Desde uno de ellos, en cambio, forman un anillo, en el orden del calendario, y después del domingo viene otra vez el lunes.

Ese lado lo encuentra el *análisis de componentes principales*, o PCA por sus siglas en inglés, que se apoya en los *vectores propios*. El PCA hace lo mismo que hizo usted al dibujar la bicicleta: busca el lado desde el que la cosa se ve más ancha.

También comparte el punto débil de aquel dibujo. Una buena vista muestra qué aspecto tiene una cosa, pero no dice si funcionaría.

Primero encontraremos el anillo. Después empezaremos a desconfiar, porque el PCA también dibuja curvas preciosas con números aleatorios. Verá una que pone siempre los días en el orden correcto, sin saber siquiera que los días existen.

Y al final nos subiremos a la bicicleta y pedalearemos. Giraremos el anillo dentro del modelo en marcha y veremos si con él se mueve la respuesta a «Today is Monday. Tomorrow is» (hoy es lunes; mañana es).

Por el camino habrá cuatro semanas de café, el método con el que el primer Google ordenaba las páginas web y una pila de periódicos viejos en los que ese mismo anillo ha estado siempre, sin ninguna red neuronal cerca.

**Qué hace falta**: algo de Python, el producto escalar de la [lección 1](https://modelsofmind.com/blog/2026/math-for-ml-01-dot-products/) y la matriz como transformación de la [lección 2](https://modelsofmind.com/blog/2026/math-for-ml-02-matrix-multiplication/). El notebook se ejecuta en una CPU en uno o dos minutos y descarga GPT-2 y una colección de noticias, que juntos ocupan unos 0,6 GB.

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
import math
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)  # we only read the model, nothing is trained
SMOKE = env.smoke()  # a quick check runs the lesson on less data; you run it in full
```

## 1. Qué dice una matriz de covarianza
{: id="1-what-a-covariance-matrix-tells-you"}

Empecemos con algo más pequeño que un modelo de lenguaje: cuatro semanas de una vida laboral. De cada semana anotamos dos números, cuántas tazas de café al día y cuántas entregas, es decir, trabajos con fecha límite: (5, 4), (4, 5), (2, 1) y (1, 2).

La semana promedio tiene 3 tazas y 3 entregas. La restamos de todas, como el fotógrafo que primero apunta la cámara al centro del grupo. Ahora cada semana queda descrita por lo que se aparta del promedio:

$$\mathbf{X} = \begin{pmatrix} 2 & 1 \\ 1 & 2 \\ -1 & -2 \\ -2 & -1 \end{pmatrix}$$

En la primera semana hubo 2 tazas más de lo habitual y 1 entrega más. Las dos últimas fueron tranquilas en ambas cosas.

Queremos describir cada semana con un solo número en lugar de dos y perder lo menos posible.

En el lenguaje de la lección 1, eso significa elegir una dirección, una flecha $$\mathbf{u}$$ de longitud 1, y dejar que cada punto proyecte su sombra sobre la recta que sigue esa dirección. La sombra de un punto $$\mathbf{x}$$ es el producto escalar $$\mathbf{x} \cdot \mathbf{u}$$.

Cuanto más separadas caen las sombras, más fácil es distinguir una semana de otra. Para medir esa separación, se elevan las sombras al cuadrado y se calcula el promedio. Este número se llama *varianza*, y yo lo llamaré también dispersión.

<img class="tfs-figure tfs-light" src="/assets/posts/math/03/es/shadows-light.png" width="760" alt="Las mismas cuatro semanas en un plano de café y entregas, vistas en tres direcciones. En la dirección de solo el café, las sombras de los puntos son 2, 1, −1 y −2, y el promedio de sus cuadrados es 2,5. En la de los dos a la vez, (1, 1), las sombras son 2,12; 2,12; −2,12 y −2,12, y la dispersión es 4,5. En la de uno contra otro, (1, −1), las sombras son 0,71 y −0,71, y la dispersión es 0,5" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/03/es/shadows-dark.png" width="760" alt="Las mismas cuatro semanas en un plano de café y entregas, vistas en tres direcciones. En la dirección de solo el café, las sombras de los puntos son 2, 1, −1 y −2, y el promedio de sus cuadrados es 2,5. En la de los dos a la vez, (1, 1), las sombras son 2,12; 2,12; −2,12 y −2,12, y la dispersión es 4,5. En la de uno contra otro, (1, −1), las sombras son 0,71 y −0,71, y la dispersión es 0,5" loading="lazy">

Miremos primero solo el café, $$\mathbf{u} = (1, 0)$$. Las sombras son 2, 1, −1 y −2, y la dispersión es $$(4 + 1 + 1 + 4)/4 = 2{,}5$$. Si miramos solo las entregas, sale también 2,5.

Miremos ahora los dos a la vez, $$\mathbf{u} = (1, 1)/\sqrt2$$, donde la raíz solo sirve para que la longitud sea 1. La dispersión es 4,5. Y si miramos uno contra otro, $$(1, -1)/\sqrt2$$, las cuatro semanas casi se juntan, con una dispersión de 0,5.

¿Por qué al cuadrado? Porque con cuadrados trabaja el teorema de Pitágoras. El cuadrado de la distancia de un punto al centro es la suma de los cuadrados de sus sombras sobre dos rectas perpendiculares.

Por eso las dispersiones en dos direcciones perpendiculares suman siempre lo mismo, $$2{,}5 + 2{,}5 = 4{,}5 + 0{,}5 = 5$$, y tiene sentido hablar de qué parte del total reúne cada una.

La dirección $$(1, 1)$$ reúne 4,5 de 5, el 90% de todo lo que distingue a estas semanas. Además es fácil ponerle nombre: lo dura que fue la semana.

Probar las direcciones una por una es aburrido, así que hagamos la cuenta una sola vez para todas. Las sombras de todos los puntos son el producto $$\mathbf{X}\mathbf{u}$$, una columna. El promedio de sus cuadrados es esa columna multiplicada por sí misma y dividida entre el número de puntos $$n$$:

$$\text{dispersión}(\mathbf{u}) = \frac{1}{n}\,(\mathbf{X}\mathbf{u})^\top(\mathbf{X}\mathbf{u}) = \mathbf{u}^\top \Big(\frac{1}{n}\,\mathbf{X}^\top\mathbf{X}\Big)\, \mathbf{u} = \mathbf{u}^\top \mathbf{C}\, \mathbf{u}$$

Lo único que hicimos fue mover los paréntesis, como en la lección 2. Los puntos quedaron reunidos en el centro, en una tabla $$\mathbf{C}$$ en la que no aparece $$\mathbf{u}$$. Se llama *matriz de covarianza*. Para nuestras semanas es

$$\mathbf{C} = \frac{1}{4}\,\mathbf{X}^\top\mathbf{X} = \begin{pmatrix} 2{,}5 & 2 \\ 2 & 2{,}5 \end{pmatrix}$$

En la diagonal están las dispersiones del café y de las entregas. El 2 que tienen al lado es el promedio del producto de ambos, y dice que el café y las entregas suben y bajan a la vez.

Ese 2 está en las dos esquinas, porque café por entregas es lo mismo que entregas por café. Una tabla que no cambia cuando sus filas pasan a ser columnas se llama *simétrica*. Recuerde esta palabra, porque la sección siguiente se apoya en ella.

Ahora la tabla da enseguida la dispersión en cualquier dirección. Para $$(1, 1)/\sqrt2$$ da $$\frac12 (2{,}5 + 2 + 2 + 2{,}5) = 4{,}5$$, lo mismo que las sombras.

```python
X = torch.tensor([[2.0, 1], [1, 2], [-1, -2], [-2, -1]])  # weeks minus the average
C = X.T @ X / len(X)
print(C)

rows = []
for name, direction in [("coffee alone", [1.0, 0]), ("deadlines alone", [0, 1.0]),
                        ("both together", [1.0, 1]), ("one against the other", [1.0, -1])]:
    u = torch.tensor(direction)
    u = u / u.norm()
    shadows = X @ u
    rows.append([name, ", ".join(f"{s:.2f}" for s in shadows.tolist()),
                 (shadows**2).mean().item(), (u @ C @ u).item()])
table(pd.DataFrame(rows, columns=["direction", "four shadows", "average of their squares",
                                  "uᵀCu"]), digits=2)
```

<pre class="tfs-printed" markdown="0"><code>tensor([[2.5000, 2.0000],
        [2.0000, 2.5000]])</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">direction</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">four shadows</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">average of their squares</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">uᵀCu</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">coffee alone</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2.00, 1.00, -1.00, -2.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">deadlines alone</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1.00, 2.00, -2.00, -1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">both together</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2.12, 2.12, -2.12, -2.12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one against the other</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.71, -0.71, 0.71, -0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td></tr></tbody></table></div>

## 2. Los vectores propios son las direcciones que una matriz no gira
{: id="2-eigenvectors-are-the-directions-a-matrix-doesnt-turn"}

En la lección 2 una tabla era una transformación, una regla que lleva cada punto del plano a otro lugar. Veamos adónde lleva las flechas la transformación $$\mathbf{C}$$.

La flecha del café puro, $$(1, 0)$$, va a parar a $$(2{,}5;\, 2)$$. Ha girado 39° hacia las entregas.

La flecha de las entregas puras gira hacia el café. Tome casi cualquier otra flecha, y $$\mathbf{C}$$ también la girará.

Pero $$(1, 1)$$ va a parar a $$(4{,}5;\, 4{,}5)$$. La flecha es 4,5 veces más larga y apunta adonde apuntaba. Y $$(1, -1)$$ va a parar a $$(0{,}5;\, -0{,}5)$$, con la mitad de la longitud y en la misma dirección.

Una dirección que una matriz no gira es un *vector propio* de esa matriz, y el número por el que se multiplica su longitud es el *valor propio*, que se escribe $$\lambda$$:

$$\mathbf{C}\mathbf{u} = \lambda \mathbf{u}$$

El nombre viene del alemán. «Propio» traduce *eigen*, una palabra que nos llegó con un artículo de David Hilbert de 1904<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Miller, J. Earliest known uses of some of the words of mathematics. MacTutor, University of St Andrews.">2</a>]</sup>. El inglés la dejó sin traducir y dice *eigenvector*. Los vectores propios son, entonces, las direcciones propias de la matriz.

(Un $$\lambda$$ negativo daría la vuelta a la flecha y la dejaría sobre la misma recta. Una matriz de covarianza no tiene valores propios negativos, como verá enseguida.)

<figure class="tfs-play tfs-widest" markdown="0">
<p class="tfs-play-title">Mire las cuatro semanas desde cualquier dirección</p>
<div class="tfs-widest-planes">
<svg viewBox="-128 -122 256 244" role="img" aria-label="Cuatro semanas dibujadas como puntos, sus sombras sobre una recta, la dirección de la recta y el lugar al que la lleva la matriz"><path class="axis" d="M-124 0H124M0 -118V118"/><text x="124" y="-6" text-anchor="end">café</text><text x="-6" y="-108" text-anchor="end">entregas</text><path class="line"/><path class="drops"/><g class="weeks"></g><g class="feet"></g><path class="cu"/><path class="u"/></svg>
<svg viewBox="-34 -8 250 208" role="img" aria-label="La dispersión de las sombras para cada dirección, una onda con el punto más alto a 45 grados y el más bajo a 135"><path class="axis" d="M0 0V160H208"/><text x="-6" y="24" text-anchor="end">4,5</text><text x="-6" y="150" text-anchor="end">0,5</text><text x="0" y="178" text-anchor="middle">0°</text><text x="52" y="178" text-anchor="middle">45°</text><text x="156" y="178" text-anchor="middle">135°</text><text x="104" y="196" text-anchor="middle">dirección</text><text x="8" y="6">dispersión</text><path class="curve"/><circle class="now" r="5.5"/></svg>
</div>
<dl><div class="hot"><dt>dispersión de las sombras</dt><dd class="spread">2,50</dd></div><div><dt>longitud de la flecha rosa</dt><dd class="long">3,20</dd></div><div><dt>ángulo entre las flechas</dt><dd class="angle">39°</dd></div></dl>
<label><span>dirección <b class="by">0°</b></span><input type="range" min="0" max="180" step="1" value="0" aria-label="Dirección en la que se mira"></label>
<figcaption>Los puntos de color ámbar son las semanas, y los de color verde azulado, sus sombras. La flecha verde azulada, de longitud 1, es la dirección, y la rosa muestra adónde la lleva la matriz. A 45° y a 135° las dos flechas quedan sobre la misma recta, y la longitud se multiplica exactamente por la dispersión.</figcaption>
<script>
(function () {
  var root = document.currentScript.parentNode;
  var pick = function (name) { return root.querySelector(name); };
  var slider = pick("input"), unit = 34, weeks = [[2, 1], [1, 2], [-1, -2], [-2, -1]];
  function dots(place, name) {
    return weeks.map(function () {
      var dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      dot.setAttribute("class", name); dot.setAttribute("r", name === "week" ? 5.5 : 4);
      place.appendChild(dot);
      return dot;
    });
  }
  var points = dots(pick(".weeks"), "week"), feet = dots(pick(".feet"), "foot");
  weeks.forEach(function (week, i) { points[i].setAttribute("cx", week[0] * unit); points[i].setAttribute("cy", -week[1] * unit); });
  function arrow(x, y) {
    var tx = x * unit, ty = -y * unit, size = Math.sqrt(tx * tx + ty * ty), ux = tx / size, uy = ty / size, head = Math.min(9, size * 0.6);
    var bx = tx - ux * head, by = ty - uy * head;
    return "M0 0L" + bx + " " + by + "M" + tx + " " + ty + "L" + (bx - uy * head / 2) + " " + (by + ux * head / 2) + "L" + (bx + uy * head / 2) + " " + (by - ux * head / 2) + "Z";
  }
  function spread(t) { return 2.5 + 2 * Math.sin(2 * t); }
  function spot(t) { return [t / Math.PI * 208, 160 - spread(t) * 31]; }
  var wave = [];
  for (var k = 0; k <= 90; k++) wave.push(spot(k * Math.PI / 90).join(" "));
  pick(".curve").setAttribute("d", "M" + wave.join("L"));
  function draw() {
    var t = slider.value * Math.PI / 180, x = Math.cos(t), y = Math.sin(t), cx = 2.5 * x + 2 * y, cy = 2 * x + 2.5 * y;
    var size = Math.sqrt(cx * cx + cy * cy), gap = Math.acos(Math.min(1, (x * cx + y * cy) / size)) * 180 / Math.PI, drops = "";
    pick(".line").setAttribute("d", "M" + -116 * x + " " + 116 * y + "L" + 116 * x + " " + -116 * y);
    weeks.forEach(function (week, i) {
      var shadow = (week[0] * x + week[1] * y) * unit;
      feet[i].setAttribute("cx", shadow * x); feet[i].setAttribute("cy", -shadow * y);
      drops += "M" + week[0] * unit + " " + -week[1] * unit + "L" + shadow * x + " " + -shadow * y;
    });
    pick(".drops").setAttribute("d", drops);
    pick(".u").setAttribute("d", arrow(x, y));
    pick(".cu").setAttribute("d", arrow(cx, cy));
    var top = pick(size < 1 ? ".cu" : ".u");
    if (top.nextSibling) top.parentNode.appendChild(top);
    pick(".now").setAttribute("cx", spot(t)[0]); pick(".now").setAttribute("cy", spot(t)[1]);
    pick(".spread").textContent = spread(t).toFixed(2).replace(".", ",");
    pick(".long").textContent = size.toFixed(2).replace(".", ",");
    pick(".angle").textContent = Math.round(gap) + "°";
    pick(".by").textContent = slider.value + "°";
  }
  slider.addEventListener("input", draw);
  draw();
})();
</script>
</figure>

<noscript><img class="tfs-figure tfs-light" src="/assets/posts/math/03/es/arrows-light.png" width="760" alt="Flechas de longitud 1 y los lugares a los que las lleva la matriz, en dos paneles. Las filas de la matriz son (2,5; 2) y (2; 2,5). A la izquierda, la flecha (1, 0) va a parar a (2,5; 2) y la flecha (0, 1) va a parar a (2; 2,5), y las dos han girado. A la derecha, la flecha en la dirección (1, 1) se hace 4,5 veces más larga y la flecha en la dirección (1, −1) se queda en la mitad, y ninguna de las dos ha girado. Las puntas de todas las flechas de longitud 1 forman un círculo, y la matriz lo convierte en una elipse larga y estrecha" loading="lazy"><img class="tfs-figure tfs-dark" src="/assets/posts/math/03/es/arrows-dark.png" width="760" alt="Flechas de longitud 1 y los lugares a los que las lleva la matriz, en dos paneles. Las filas de la matriz son (2,5; 2) y (2; 2,5). A la izquierda, la flecha (1, 0) va a parar a (2,5; 2) y la flecha (0, 1) va a parar a (2; 2,5), y las dos han girado. A la derecha, la flecha en la dirección (1, 1) se hace 4,5 veces más larga y la flecha en la dirección (1, −1) se queda en la mitad, y ninguna de las dos ha girado. Las puntas de todas las flechas de longitud 1 forman un círculo, y la matriz lo convierte en una elipse larga y estrecha" loading="lazy"></noscript>

Las flechas de color verde azulado son las direcciones en las que se mira, y las de color rosa muestran adónde las lleva $$\mathbf{C}$$. Las dos quedan sobre la misma recta en $$(1, 1)$$ y en $$(1, -1)$$.

Son la vista más ancha y la más estrecha, y en ellas la longitud se multiplica por 4,5 y por 0,5, los mismos números que las dispersiones. Siempre sale así, y tres pasos cortos muestran por qué.

Primero, la longitud. Si $$\mathbf{u}$$ es un vector propio de longitud 1, la dispersión en su dirección es $$\mathbf{u}^\top \mathbf{C}\mathbf{u} = \lambda\, \mathbf{u}^\top \mathbf{u} = \lambda$$. El valor propio es la dispersión, y un promedio de cuadrados nunca es menor que cero.

Segundo, la dirección más ancha tiene que ser un vector propio. Suponga que ha encontrado la dirección más ancha, $$\mathbf{u}$$, y que, aun así, $$\mathbf{C}$$ la gira. Entonces una parte de $$\mathbf{C}\mathbf{u}$$ apunta hacia un lado. Llamemos $$\mathbf{w}$$ a la dirección de esa parte lateral, una flecha de longitud 1 perpendicular a $$\mathbf{u}$$. Inclinemos la vista desde $$\mathbf{u}$$ hacia $$\mathbf{w}$$ un ángulo pequeño $$t$$. La flecha inclinada es $$\cos t\,\mathbf{u} + \sin t\,\mathbf{w}$$. Si la ponemos en $$\mathbf{u}^\top\mathbf{C}\mathbf{u}$$ en lugar de $$\mathbf{u}$$ y multiplicamos término a término, la dispersión es

$$\cos^2 t \;\, \mathbf{u}^\top\mathbf{C}\mathbf{u} \;+\; 2 \sin t \cos t \;\, \mathbf{w}^\top\mathbf{C}\mathbf{u} \;+\; \sin^2 t \;\, \mathbf{w}^\top\mathbf{C}\mathbf{w}$$

Tome $$t = 0{,}01$$. El primer factor ha bajado de 1 a 0,9999 y el último ha subido de 0 a 0,0001, mientras que el del centro ya vale 0,02. Ese factor multiplica a $$\mathbf{w}^\top\mathbf{C}\mathbf{u}$$, la longitud de la parte lateral, que es mayor que cero. Por eso una inclinación lo bastante pequeña hace la vista más ancha. Pero habíamos supuesto que $$\mathbf{u}$$ ya era la más ancha. No puede haber, entonces, ninguna parte lateral, y $$\mathbf{C}\mathbf{u}$$ apunta en la dirección de $$\mathbf{u}$$.

El 2 del centro es el lugar donde entra la simetría. Había dos términos, $$\mathbf{u}^\top\mathbf{C}\mathbf{w}$$ y $$\mathbf{w}^\top\mathbf{C}\mathbf{u}$$, y en una tabla simétrica los dos son iguales.

Tercero, la vista que sigue a la más ancha. Hay que buscarla entre las direcciones perpendiculares a la primera. Si $$\mathbf{w}$$ es perpendicular a $$\mathbf{u}$$, también lo es $$\mathbf{C}\mathbf{w}$$, porque $$\mathbf{u}^\top\mathbf{C}\mathbf{w} = (\mathbf{C}\mathbf{u})^\top\mathbf{w} = \lambda\, \mathbf{u}^\top\mathbf{w} = 0$$. La transformación nunca nos saca de estas direcciones, así que todo el razonamiento se puede repetir entre ellas, y después otra vez, hasta que las direcciones se acaben.

Con $$d$$ columnas se obtienen $$d$$ direcciones, todas perpendiculares entre sí y todas vectores propios, ordenadas de la vista más ancha a la más estrecha. Esto vale para cualquier matriz simétrica y se llama *teorema espectral*. Augustin-Louis Cauchy lo demostró en la década de 1820<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: O&#x27;Connor, J. J., &amp; Robertson, E. F. Matrices and determinants. MacTutor, University of St Andrews.">3</a>]</sup>.

Una matriz que no es simétrica no promete nada parecido. La matriz $$\mathbf{R}$$ de la lección 2, un cuarto de vuelta, gira 90° cualquier flecha, de modo que en el plano no tiene ninguna dirección propia.

El PCA es todo esto aplicado a unos datos. Se resta el promedio, se buscan los vectores propios de la matriz de covarianza, se conservan los dos o tres que tienen los valores propios más grandes y se miran las sombras de los puntos sobre ellos.

Esas direcciones se llaman *componentes principales*. Yo las llamaré vistas, porque eso son para nosotros.

Con dos vistas se hace una fotografía. La sombra sobre la primera dice cuánto a la derecha hay que poner cada punto, y la sombra sobre la segunda, cuánto hacia arriba.

Su bicicleta está dibujada así. La dirección más ancha sigue el camino, y la segunda va hacia arriba. La tercera, de una mano del ciclista a la otra, se quedó fuera del dibujo.

Karl Pearson describió la idea en 1901, cuando buscaba la recta y el plano que pasan más cerca de una nube de puntos<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Pearson, K. (1901). On lines and planes of closest fit to systems of points in space. Philosophical Magazine, 2(11), 559–572.">4</a>]</sup>. Harold Hotelling llegó de nuevo a ella en 1933 y le dio el nombre que usamos<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Hotelling, H. (1933). Analysis of a complex of statistical variables into principal components. Journal of Educational Psychology, 24(6), 417–441, and 24(7), 498–520.">5</a>]</sup>.

## 3. Cómo el método de la potencia encuentra un vector propio
{: id="3-how-the-power-method-finds-an-eigenvector"}

En un plano, la dirección más ancha se encuentra a ojo. En 768 dimensiones, uno no sabe ni por dónde empezar.

Por suerte, da igual por dónde empiece. Tome una flecha cualquiera y multiplíquela por la matriz una y otra vez.

Empecemos por el café puro, $$(1, 0)$$. Es la mitad de $$(1, 1)$$ más la mitad de $$(1, -1)$$. La matriz multiplica la primera mitad por 4,5 y la segunda por 0,5, de modo que después de un paso estamos en $$\frac12 \cdot 4{,}5 \cdot (1, 1) + \frac12 \cdot 0{,}5 \cdot (1, -1) = (2{,}5;\, 2)$$. Después de dos pasos estamos en $$(10{,}25;\, 10)$$, y después de tres, en $$(45{,}625;\, 45{,}5)$$.

<img class="tfs-figure tfs-light" src="/assets/posts/math/03/es/power-light.png" width="760" alt="La flecha (1, 0), multiplicada por la matriz tres veces y recortada cada vez a la misma longitud. Al principio está hecha de dos partes iguales, una en la dirección (1, 1) y otra en la dirección (1, −1), y se encuentra a 45 grados de la respuesta. Después de un paso, la segunda parte es 9 veces más pequeña que la primera y la flecha está a 6,3 grados; después de dos pasos, a 0,7 grados, y después de tres, a 0,08 grados" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/03/es/power-dark.png" width="760" alt="La flecha (1, 0), multiplicada por la matriz tres veces y recortada cada vez a la misma longitud. Al principio está hecha de dos partes iguales, una en la dirección (1, 1) y otra en la dirección (1, −1), y se encuentra a 45 grados de la respuesta. Después de un paso, la segunda parte es 9 veces más pequeña que la primera y la flecha está a 6,3 grados; después de dos pasos, a 0,7 grados, y después de tres, a 0,08 grados" loading="lazy">

En cada paso, la mitad que no queremos se hace 9 veces más pequeña en comparación con la otra, porque $$4{,}5 / 0{,}5 = 9$$. Después de tres pasos, la flecha está a menos de una décima de grado de la respuesta.

Empiece por donde empiece, gana la dirección con el valor propio más grande. (Solo una flecha que apunte exactamente en la dirección $$(1, -1)$$ se quedaría donde está, y una flecha aleatoria nunca cae exactamente ahí.)

Este es el *método de la potencia*. Sin ningún freno, la flecha sería muy pronto más larga que el universo, así que después de cada paso la recortamos a longitud 1.

En 1998, dos estudiantes de posgrado de Stanford lo usaron para averiguar qué páginas web importan. Anotaron en una tabla enorme qué página enlaza a cuál y multiplicaron por ella hasta que los números se estabilizaron.

Con 26 millones de páginas tardaron unas horas en una sola estación de trabajo, y la importancia de cada página se leía en el vector propio principal de la tabla<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Brin, S., &amp; Page, L. (1998). The anatomy of a large-scale hypertextual Web search engine. Computer Networks and ISDN Systems, 30(1–7), 107–117.">6</a>]</sup>. A su buscador lo llamaron Google.

Ni siquiera tenemos que construir $$\mathbf{C}$$, que para GPT-2 tendría $$768 \times 768$$ celdas. Mire los paréntesis, como en la lección 2: $$(\mathbf{X}^\top\mathbf{X})\mathbf{u}$$ necesita la tabla grande, y $$\mathbf{X}^\top(\mathbf{X}\mathbf{u})$$ no la necesita. La división entre $$n$$ también sobra, porque solo cambia la longitud.

¿Y la segunda vista? Quite a cada punto su sombra sobre la primera y empiece de nuevo. En lo que queda, la dirección más ancha es el segundo vector propio.

```python
def widest(X, steps=200):
    u = torch.randn(X.shape[1])
    for _ in range(steps):
        u = X.T @ (X @ u)
        u = u / u.norm()
    return u


def pca(X, k=2):
    X = X - X.mean(0)
    total = (X**2).sum()
    directions, shares = [], []
    for _ in range(k):
        u = widest(X)
        shadows = X @ u
        directions.append(u)
        shares.append(((shadows**2).sum() / total).item())
        X = X - torch.outer(shadows, u)  # what is left after this view
    return torch.stack(directions), shares


directions, shares = pca(X)
print("our directions:\n", directions)
print("their shares of the spread:", [round(s, 3) for s in shares])
found = torch.linalg.eigh(C).eigenvalues
print("eigenvalues from the library:", [round(v, 3) for v in found.tolist()])
```

<pre class="tfs-printed" markdown="0"><code>our directions:
 tensor([[ 0.7071,  0.7071],
        [ 0.7071, -0.7071]])
their shares of the spread: [0.9, 0.1]
eigenvalues from the library: [0.5, 4.5]</code></pre>

Nuestras direcciones son $$(1, 1)$$ y $$(1, -1)$$, recortadas a longitud 1. Reúnen 0,9 y 0,1 de la dispersión, y eso coincide con los valores propios que da la biblioteca PyTorch, 4,5 y 0,5.

El mismo truco se usa en Muon, el optimizador con el que se entrenó Kimi K2, el modelo cuyo informe aprendemos a leer en este curso.

También Muon multiplica varias veces seguidas por la misma tabla. Pero en cada paso mezcla el resultado con lo que tenía antes, en proporciones elegidas para que todas las direcciones acaben con una fuerza parecida. La lección 12 explica para qué.

## 4. PCA de 5000 tokens en GPT-2
{: id="4-pca-of-5000-tokens-in-gpt-2"}

Pasemos ahora al modelo. Un [token](https://modelsofmind.com/glossary/token/), que es una palabra o un trozo de palabra, pasa por las 12 capas de GPT-2, y de cada capa sale con una lista nueva de 768 números. Miraremos en el medio, después de la capa 6.

Primero vamos a fotografiar a una multitud. Tomamos los 5000 primeros tokens del vocabulario, que empieza con caracteres sueltos y sigue con los trozos de palabra más frecuentes, y se los mostramos al modelo uno por uno.

Delante de cada uno ponemos la marca que separa los textos. GPT-2 tiene aquí una particularidad: los números del primer token de un texto salen unas 36 veces más grandes que los de los demás. Bastaría un gigante así en la multitud para que el PCA no mostrara nada más.

```python
tok = AutoTokenizer.from_pretrained("gpt2")
gpt = AutoModelForCausalLM.from_pretrained("gpt2").eval()
LAYER = 6

N = 1_000 if SMOKE else 5_000
START = tok.eos_token_id  # the mark that separates texts
pairs = torch.stack([torch.full((N,), START), torch.arange(N)], dim=1)
crowd = torch.cat([gpt(part, output_hidden_states=True).hidden_states[LAYER][:, 1]
                   for part in pairs.split(500)])
print("tokens and numbers in each:", tuple(crowd.shape))
first = gpt(pairs[:1], output_hidden_states=True).hidden_states[LAYER][0, 0]
print(f"length of an average list: {crowd.norm(dim=1).mean():.0f}, "
      f"of the first one in a text: {first.norm():.0f}")

views, shares = pca(crowd)
places = (crowd - crowd.mean(0)) @ views.T
rows = []
for k in range(2):
    order = places[:, k].argsort().tolist()
    for end, ids in [("one end", order[:9]), ("other end", order[::-1][:9])]:
        names = "  ".join(tok.decode([i]).replace(" ", "␣") for i in ids)
        rows.append([k + 1, f"{shares[k]:.1%}", end, names])
table(pd.DataFrame(rows, columns=["view", "share of the spread", "where", "tokens"]))
```

<pre class="tfs-printed" markdown="0"><code>tokens and numbers in each: (5000, 768)
length of an average list: 83, of the first one in a text: 3029</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">view</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">share of the spread</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">where</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">tokens</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5.7%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one end</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣public  ␣custom  ␣limited  ␣private  ␣slow  ␣fast  ␣transport  ␣search  ␣starting</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5.7%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">other end</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ue  ech  ild  ict  omen  uth  ead  og  uf</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3.8%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one end</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0  +  ␣|  |  ]  #  ␣*  ␣]  ␣+</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3.8%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">other end</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣scient  ␣charact  ␣histor  ␣indust  ␣conserv  ␣manufact  ␣sens  ␣differe  ␣wom</td></tr></tbody></table></div>

El signo ␣ representa el espacio que va delante de la palabra y que forma parte del token.

La vista más ancha de los cinco mil tokens los ordena según la manera en que se escriben. En un extremo están las palabras enteras con un espacio delante; en el otro, `ech` e `ild`, trozos sacados del interior de las palabras.

En la segunda vista, uno de los extremos lo ocupan las cifras y los signos. En el otro están nuestros conocidos de la lección 1, los comienzos de palabra sueltos, como <code markdown="0">&nbsp;scient</code> y <code markdown="0">&nbsp;histor</code>, cortados de los términos ingleses *scientist* (científico) y *history* (historia).

Los días de la semana también están en esta multitud, y en esta fotografía los siete caen en el mismo punto. Lo mediremos en la sección siguiente. Las dos vistas conservan menos de una milésima de lo que distingue a unos días de otros.

El PCA elige sus vistas para los datos que recibe, y le dimos cinco mil tokens. Desde la última fila de un estadio se ve cómo se han llenado las gradas, y siete amigos sentados en la fila 12 parecen un solo punto. Si al PCA le damos solo los siete días, buscará el lado desde el que más se diferencian.

## 5. El anillo de los días de la semana en GPT-2
{: id="5-the-ring-of-weekdays-in-gpt-2"}

Mandamos a casa a los otros 4993 tokens, y delante de la cámara quedan los siete días.

Ponemos cada día en las mismas doce frases, como «We met on Monday» (nos vimos el lunes) o «The shop is closed every Monday» (la tienda cierra todos los lunes). Tomamos la lista de números con la que el día sale de la capa 6 y calculamos su promedio en las doce frases.

Las frases son las mismas para todos los días, así que al restar el día promedio desaparece casi todo lo que ellas añadieron. Con los meses hacemos lo mismo.

<figure class="tfs-play tfs-film" markdown="0">
<video class="tfs-light" src="/assets/posts/math/03/sides-film-es-light.mp4" poster="/assets/posts/math/03/sides-film-es-light.webp" width="760" height="560" controls muted loop playsinline preload="none" aria-label="De frente, una bicicleta es una franja estrecha que reúne el 32 por ciento de su dispersión. Gira, la imagen se ensancha, y por su lado más ancho reúne el 99 por ciento y se ve lo que es. Después aparecen los siete días de la semana en GPT-2, cada uno una lista de 768 números. Desde un lado al azar están amontonados, con el 0,3 por ciento de la dispersión, y bajo la lupa no siguen ningún orden. Giran hacia su lado más ancho, que reúne el 68 por ciento, y se abren en un anillo en el orden del calendario, con el lunes junto al domingo"></video>
<video class="tfs-dark" src="/assets/posts/math/03/sides-film-es-dark.mp4" poster="/assets/posts/math/03/sides-film-es-dark.webp" width="760" height="560" controls muted loop playsinline preload="none" aria-label="El mismo video con los colores del tema oscuro"></video>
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

<noscript><img class="tfs-figure tfs-light" src="/assets/posts/math/03/es/sides-light.png" width="760" alt="El lado más ancho de una bicicleta y de una semana, en dos filas de tres vistas. Arriba, la bicicleta vista de frente es una franja estrecha que se abre a la altura de las manos; un poco girada se ensancha, y por su lado más ancho se ven las ruedas y el cuadro. Abajo, los siete días de la semana en GPT-2, vistos desde dos lados al azar, se amontonan sin ningún orden, y por su lado más ancho forman un anillo en el orden del calendario" loading="lazy"><img class="tfs-figure tfs-dark" src="/assets/posts/math/03/es/sides-dark.png" width="760" alt="El lado más ancho de una bicicleta y de una semana, en dos filas de tres vistas. Arriba, la bicicleta vista de frente es una franja estrecha que se abre a la altura de las manos; un poco girada se ensancha, y por su lado más ancho se ven las ruedas y el cuadro. Abajo, los siete días de la semana en GPT-2, vistos desde dos lados al azar, se amontonan sin ningún orden, y por su lado más ancho forman un anillo en el orden del calendario" loading="lazy"></noscript>

```python
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
MONTHS = ("January February March April May June July August September "
          "October November December").split()
ON = ["We met on", "The shop is closed every", "It rained all day on",
      "The letter arrived on", "She was born on a", "I will call you on",
      "The train leaves on", "They got married last", "The report is due next",
      "He never works on", "The concert was moved to", "Nobody came on"]
IN = ["We met in", "The shop is closed every", "It rained all through",
      "The letter arrived in", "She was born in", "I will call you in",
      "The museum opens in", "They got married last", "The report is due next",
      "He never works in", "The concert was moved to", "Nobody came in"]


def average_vectors(words, beginnings):  # words × 13 depths × 768
    result = []
    for word in words:
        seen = []
        for beginning in beginnings:
            ids = tok(f"{beginning} {word}", return_tensors="pt").input_ids
            states = gpt(ids, output_hidden_states=True).hidden_states
            seen.append(torch.stack([state[0, -1] for state in states]))
        result.append(torch.stack(seen).mean(0))
    return torch.stack(result)


def in_order(places):  # do the points go round the middle in the order of the list?
    angles = torch.atan2(places[:, 1], places[:, 0])
    round_trip = angles.argsort().tolist()
    start = round_trip.index(0)
    round_trip = round_trip[start:] + round_trip[:start]
    n = len(places)
    return round_trip in (list(range(n)), [0] + list(range(n - 1, 0, -1)))


def draw_ring(ax, places, words, color, closed=True):
    line = torch.cat([places, places[:1]]) if closed else places
    ax.plot(line[:, 0], line[:, 1], color=COLORS["line"], lw=1.6, zorder=1)
    ax.scatter(places[:, 0], places[:, 1], s=46, color=COLORS[color], zorder=2)
    for word, (x, y) in zip(words, places.tolist()):
        size = math.hypot(x, y)
        ax.annotate(word[:3], (x, y), (16 * x / size, 16 * y / size), ha="center",
                    va="center", textcoords="offset points")
    ax.set_aspect("equal")
    ax.margins(0.16)
    ax.axis("off")


last_step = gpt.transformer.ln_f  # rescales the list after layer 12, let it wait
gpt.transformer.ln_f = torch.nn.Identity()
day_states, month_states = average_vectors(DAYS, ON), average_vectors(MONTHS, IN)
gpt.transformer.ln_f = last_step

fig, axes = plt.subplots(1, 2, figsize=(9.5, 5.2))
fig.suptitle("Days and months in GPT-2 from their widest side", x=0.02, ha="left")
for ax, words, states in [(axes[0], DAYS, day_states), (axes[1], MONTHS, month_states)]:
    points = states[:, LAYER]
    print(words[0], "…", words[-1], tuple(points.shape))
    views, shares = pca(points)
    places = (points - points.mean(0)) @ views.T
    draw_ring(ax, places, words, "dec")
    ax.set_title(f"{sum(shares):.0%} of the spread, calendar order: "
                 f"{'yes' if in_order(places) else 'no'}")
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>Monday … Sunday (7, 768)
January … December (12, 768)</code></pre>

<img class="tfs-output" src="/assets/posts/math/03/es/output-01.png" alt="Los días y los meses en GPT-2, vistos por su lado más ancho. A la izquierda, los siete días forman un anillo en el orden del calendario, y las dos vistas reúnen el 68% de la dispersión. A la derecha, los doce meses forman otro anillo, también en su orden, con el 41% de la dispersión" loading="lazy">

Recorra la figura de la izquierda y lea los nombres. Lunes, martes, miércoles, y así hasta el domingo, y junto al domingo está otra vez el lunes.

El PCA no sabía nada del calendario. Recibió siete listas de números, y los nombres se los pusimos nosotros a los puntos después.

Estas dos vistas reúnen el 68% de todo lo que diferencia a los días. El anillo es un poco irregular, y el sábado y el domingo quedan más lejos del centro que los días laborables. Los doce meses forman su propio anillo, y tampoco allí hay nadie fuera de su sitio, aunque las dos vistas reúnen solo el 41% de su dispersión.

Ahora, las demás capas y el número que le prometí sobre la multitud.

```python
found = []
for depth in range(13):
    points = day_states[:, depth]
    views, _ = pca(points)
    found.append(in_order((points - points.mean(0)) @ views.T))
print("calendar order after 0, 1, … 12 layers:", *["yes" if ok else "no" for ok in found])
crowd_views, _ = pca(crowd)
days = day_states[:, LAYER] - day_states[:, LAYER].mean(0)
kept = ((days @ crowd_views.T) ** 2).sum() / (days**2).sum()
print(f"spread of the days in the two views of the crowd: {kept:.2%}")

tries = 50 if SMOKE else 1_000
lucky = sum(in_order(days @ torch.linalg.qr(torch.randn(768, 2)).Q) for _ in range(tries))
print(f"calendar order from a random side: {lucky} of {tries:,}")
```

<pre class="tfs-printed" markdown="0"><code>calendar order after 0, 1, … 12 layers: yes yes yes yes yes yes yes yes yes yes yes yes yes
spread of the days in the two views of the crowd: 0.06%
calendar order from a random side: 65 of 1,000</code></pre>

El anillo ya está ahí antes de que la primera capa haga nada, en la tabla donde el modelo busca sus tokens, y sigue ahí después de cada una de las doce capas.

La fotografía de la multitud, en cambio, conserva solo el 0,06% de lo que distingue a los días. Tampoco sirve de mucho elegir el lado a ciegas.

De mil lados al azar, 65 muestran los días en el orden correcto. Recuerde este número, porque en la sección siguiente veremos cuántos serían por pura suerte.

Joshua Engels y sus colegas encontraron este anillo en GPT-2 y en Mistral 7B por otro camino, con una herramienta a la que llegaremos en la lección 20<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Engels, J., Michaud, E. J., Liao, I., Gurnee, W., &amp; Tegmark, M. (2025). Not all language model features are one-dimensionally linear. ICLR 2025.">7</a>]</sup>.

## 6. Qué dibuja el PCA con números aleatorios
{: id="6-what-pca-draws-from-random-numbers"}

La figura es preciosa, y por eso es un buen momento para empezar con las preguntas incómodas.

Quizá solo tuvimos suerte. Siete puntos siempre forman algún dibujo, y siempre se puede dar una vuelta que pase por todos. ¿De cuántas maneras?

Empiece por el lunes. Los otros seis días pueden seguirlo en $$6! = 720$$ órdenes, y el anillo es el mismo si se recorre en el sentido de las agujas del reloj o en el contrario, de modo que hay 360 anillos.

Uno de ellos es el calendario. Por pura suerte, entonces, el orden correcto habría salido en unos 3 lados de cada mil.

Nosotros contamos 65, de modo que hasta un lado al azar capta algo del anillo, y el PCA encontró el lado en el que el anillo es más ancho. Con los meses hay $$11!/2$$ anillos, casi 20 millones. GPT-2 acertó en los dos casos, así que la suerte queda descartada.

Hay una segunda explicación, mucho más traicionera. Tome un *paseo aleatorio*. El primer punto se elige al azar, y cada uno de los siguientes es el anterior más un paso aleatorio, todo en 768 dimensiones.

En un paseo así no hay más que puntos, cada uno cerca del anterior. Ponga a siete de esos puntos los nombres de los días, en el orden del paseo, y tome una fotografía.

```python
def look(points):
    views, shares = pca(points)
    places = (points - points.mean(0)) @ views.T
    steps = (points - points.roll(-1, 0)).norm(dim=1)  # the last leads back to the first
    return sum(shares), in_order(places), (steps[-1] / steps[:-1].mean()).item(), places


rows, pictures = [], []
for name, make in [("random points", lambda: torch.randn(7, 768)),
                   ("a random walk", lambda: torch.randn(7, 768).cumsum(0))]:
    looks = [look(make()) for _ in range(tries)]
    share, order, back, _ = zip(*looks)
    rows.append([name, f"{np.mean(share):.0%}", f"{sum(order)} of {tries:,}",
                 np.mean(back)])
    pictures.append((name, looks[0][3]))
share, order, back, places = look(day_states[:, LAYER])
rows.append(["weekdays in GPT-2", f"{share:.0%}", "yes" if order else "no", back])
pictures.append(("weekdays in GPT-2", places))
table(pd.DataFrame(rows, columns=["seven points", "share of the two views",
                                  "calendar order", "from last to first, in steps"]),
      digits=2)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">seven points</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">share of the two views</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">calendar order</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">from last to first, in steps</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random points</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">37%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">7 of 1,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">a random walk</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">80%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1000 of 1,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.45</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">weekdays in GPT-2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">68%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.27</td></tr></tbody></table></div>

El paseo aleatorio puso los «días» en el orden del calendario 1000 veces de 1000. Sus dos vistas reúnen el 80% de la dispersión, más que las de GPT-2.

```python
fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.9))
fig.suptitle("Seven points through PCA, two sets of them random", x=0.02, ha="left")
for ax, (name, places) in zip(axes, pictures):
    draw_ring(ax, places, DAYS, "dec" if "GPT-2" in name else "att", closed=False)
    ax.set_title(name)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/math/03/es/output-02.png" alt="Siete puntos vistos con el PCA en tres casos, dos de ellos aleatorios. A la izquierda, siete puntos aleatorios sin ningún orden. En el centro, un paseo aleatorio dibuja un arco suave con los nombres de los días en el orden correcto. A la derecha, los días de la semana en GPT-2, en el orden del calendario y casi cerrados en un anillo" loading="lazy">

Si yo le hubiera mostrado solo la figura del centro, con los nombres puestos, usted bien podría haber creído que los números aleatorios conocen los días de la semana. (El anillo de GPT-2 va ahora en el otro sentido. Un vector propio no tiene delante ni detrás, y por eso una fotografía puede salir invertida, como en un espejo.)

El PCA dibuja una curva suave a partir de cualquier cosa que cambie poco a poco. Joseph Antognini y Jascha Sohl-Dickstein calcularon que todos los paseos aleatorios largos en muchas dimensiones se ven iguales con el PCA.

Se convierten en curvas de Lissajous, que quizá recuerde de la pantalla de un osciloscopio, y por largo que sea el paseo, las dos primeras vistas reúnen entre tres cuartas partes y el 80% de la dispersión<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Antognini, J. M., &amp; Sohl-Dickstein, J. (2018). PCA of high dimensional random walks with comparison to neural network training. NeurIPS 2018.">8</a>]</sup>.

Ya hubo quien cayó en esta trampa. Luigi Luca Cavalli-Sforza y sus colegas dibujaron mapas de los componentes principales de los genes humanos, vieron ondas que recorrían los continentes y las leyeron como huellas de antiguas migraciones.

En 2008, John Novembre y Matthew Stephens mostraron que el PCA produce esas ondas siempre que las personas que viven cerca unas de otras tienen genes parecidos, aunque nunca haya habido una gran migración<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Novembre, J., &amp; Stephens, M. (2008). Interpreting principal component analyses of spatial population genetic variation. Nature Genetics, 40(5), 646–649.">9</a>]</sup>.

El orden correcto en una fotografía demuestra, entonces, que los puntos vecinos se parecen, y en un paseo aleatorio también se parecen. ¿Qué tiene la semana que no tenga el paseo?

Mire la última columna de la tabla, que mide en pasos la distancia del último punto al primero. El paseo se aleja y no vuelve. Sus seis pasos son casi perpendiculares entre sí, como lo son las flechas aleatorias en muchas dimensiones (lección 1), y por el teorema de Pitágoras su final queda a unos $$\sqrt6 \approx 2{,}45$$ pasos del principio. En GPT-2, el camino del domingo al lunes mide 1,27 veces el paso promedio, y en un anillo perfecto esa cifra sería 1.

Los puntos aleatorios también dan 1, pero en nuestra tabla quedaron en el orden correcto 7 veces de cada mil. Es decir, los puntos aleatorios vuelven y no tienen orden, el paseo tiene orden y no vuelve, y la semana tiene orden y además vuelve.

Con esto, el dibujo queda aclarado. Todavía no sabemos si la bicicleta funciona, es decir, si el modelo usa el anillo. Nos subiremos a ella en la sección 9, y antes veremos de dónde sale el anillo.

## 7. Por qué unos vecinos parecidos forman un anillo
{: id="7-why-similar-neighbours-make-a-ring"}

¿Por qué precisamente un anillo? Bastan las cuatro estaciones del año para verlo, y todas las cuentas se pueden hacer de cabeza.

Anotemos cuánto se parecen las estaciones entre sí, en forma de productos escalares. Digamos que cada estación tiene un 4 consigo misma, un 2 con sus dos vecinas y un 1 con la opuesta. En el orden invierno, primavera, verano, otoño sale esta tabla de semejanza:

$$\mathbf{G} = \begin{pmatrix} 4 & 2 & 1 & 2 \\ 2 & 4 & 2 & 1 \\ 1 & 2 & 4 & 2 \\ 2 & 1 & 2 & 4 \end{pmatrix}$$

Cada fila es la de arriba, desplazada un lugar. Lo único que sabe esta tabla es a qué distancia están dos estaciones.

Busquemos sus vectores propios. Aquí un vector propio es un patrón, un número para cada estación. Tome $$(1, 0, -1, 0)$$, el invierno con un más y el verano con un menos. La primera fila da $$4 - 1 = 3$$, la segunda $$2 - 2 = 0$$, la tercera $$1 - 4 = -3$$ y la cuarta $$2 - 2 = 0$$. Es el mismo patrón, tres veces más grande.

Desplace el patrón una estación, a $$(0, 1, 0, -1)$$, y volverá a multiplicarse por 3, porque en esta tabla ninguna estación es especial. El patrón $$(1, -1, 1, -1)$$ se multiplica por 1. Y $$(1, 1, 1, 1)$$ se multiplica por 9, pero este patrón representa lo que todas las estaciones tienen en común, y el PCA lo resta antes de empezar.

<img class="tfs-figure tfs-light" src="/assets/posts/math/03/es/seasons-light.png" width="760" alt="Cuatro estaciones y tres patrones de más y menos sobre ellas. El patrón con el invierno en más y el verano en menos se hace tres veces más grande al multiplicarlo por la tabla de semejanza. El mismo patrón desplazado una estación, con la primavera en más y el otoño en menos, también se hace tres veces más grande. El patrón que alterna más y menos se queda como estaba. Si el primer patrón se toma como la distancia hacia la derecha y el segundo como la distancia hacia arriba, el invierno, la primavera, el verano y el otoño quedan en un anillo" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/03/es/seasons-dark.png" width="760" alt="Cuatro estaciones y tres patrones de más y menos sobre ellas. El patrón con el invierno en más y el verano en menos se hace tres veces más grande al multiplicarlo por la tabla de semejanza. El mismo patrón desplazado una estación, con la primavera en más y el otoño en menos, también se hace tres veces más grande. El patrón que alterna más y menos se queda como estaba. Si el primer patrón se toma como la distancia hacia la derecha y el segundo como la distancia hacia arriba, el invierno, la primavera, el verano y el otoño quedan en un anillo" loading="lazy">

Las dos vistas más anchas tienen, entonces, la misma anchura, 3 y 3. El primer patrón dice cuánto a la derecha hay que poner cada estación, y el segundo, cuánto hacia arriba.

Al invierno le toca $$(1, 0)$$; a la primavera, $$(0, 1)$$; al verano, $$(-1, 0)$$, y al otoño, $$(0, -1)$$. Si unimos los cuatro puntos, ahí está el anillo, aunque nadie ha hablado de círculos. Solo dijimos que la semejanza disminuye con la distancia y que el año se cierra sobre sí mismo.

Con siete días o doce meses los patrones son ondas, un coseno y un seno que dan una vuelta al calendario. Estas ondas vienen en parejas de la misma anchura, y de ellas trata la lección 5. Cuando el número de puntos es par, un patrón se queda sin pareja, como nuestro más, menos, más, menos.

Queda algo que no encaja. El PCA buscaba los vectores propios de $$\mathbf{C}$$, una tabla de 768 × 768, y aquí tenemos $$\mathbf{G}$$, con una fila para cada estación. Las dos están hechas de los mismos puntos: una es $$\mathbf{X}^\top\mathbf{X}$$ (dividida entre $$n$$), y la otra, $$\mathbf{X}\mathbf{X}^\top$$. Si un patrón $$\mathbf{p}$$ es un vector propio de la tabla pequeña, movamos una vez más los paréntesis:

$$\mathbf{X}^\top\mathbf{X}\,(\mathbf{X}^\top\mathbf{p}) = \mathbf{X}^\top(\mathbf{X}\mathbf{X}^\top\mathbf{p}) = \lambda\,(\mathbf{X}^\top\mathbf{p})$$

De modo que $$\mathbf{X}^\top\mathbf{p}$$ es un vector propio de la tabla grande con el mismo $$\lambda$$. Y las sombras de los puntos sobre él son $$\mathbf{X}(\mathbf{X}^\top\mathbf{p}) = \lambda\,\mathbf{p}$$, es decir, el propio patrón, solo que estirado. Para obtener la fotografía entera de los siete días de GPT-2 basta una tabla de 7 × 7.

```python
G = days @ days.T
G = G / G.diag().mean()
by_distance = [torch.stack([G[i, (i + k) % 7] for i in range(7)]).mean().item()
               for k in range(4)]
print("likeness of days that are 0, 1, 2 and 3 apart:", [round(s, 2) for s in by_distance])

small = torch.linalg.eigvalsh(days @ days.T).flip(0)
print("eigenvalues of the 7 × 7 table:", [round(v) for v in small.tolist()])
views, _ = pca(days)
large = ((days @ views.T) ** 2).sum(0)
print("from the 768 numbers:          ", [round(v) for v in large.tolist()])

even = torch.tensor([[by_distance[min((i - j) % 7, (j - i) % 7)] for j in range(7)]
                     for i in range(7)])
print("eigenvalues of the evened-out week:",
      [round(v, 2) for v in torch.linalg.eigvalsh(even).flip(0).tolist()])
```

<pre class="tfs-printed" markdown="0"><code>likeness of days that are 0, 1, 2 and 3 apart: [1.0, 0.26, -0.27, -0.49]
eigenvalues of the 7 × 7 table: [953, 671, 294, 227, 201, 43, 0]
from the 768 numbers:           [953, 671]
eigenvalues of the evened-out week: [2.33, 2.33, 0.76, 0.76, 0.41, 0.41, 0.0]</code></pre>

En GPT-2 la semejanza disminuye con la distancia de la misma manera. Un día tiene 1 consigo mismo, 0,26 con sus vecinos, −0,27 con los días que están a dos pasos y −0,49 con los que están a tres. (Los signos menos aparecen porque restamos el día promedio.)

La tabla pequeña y los 768 números dan los mismos valores propios, 953 y 671. Estos dos no son iguales entre sí, porque la semana real es un poco irregular.

Si la hacemos regular, de modo que la semejanza dependa solo de la distancia entre los días, los valores propios salen por parejas: 2,33 y 2,33; 0,76 y 0,76; 0,41 y 0,41. Cada pareja es una onda.

## 8. El mismo anillo en una pila de periódicos
{: id="8-the-same-ring-in-a-pile-of-newspapers"}

¿De dónde sacó GPT-2, entonces, esta semejanza? Nunca ha visto un calendario en una pared. Lo único que tuvo fue texto.

Si es así, el anillo tiene que estar en los textos, y deberíamos poder encontrarlo sin ninguna red neuronal.

Tomemos 120 000 noticias antiguas<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Referencia 10: Zhang, X., Zhao, J., &amp; LeCun, Y. (2015). Character-level convolutional networks for text classification. NeurIPS 2015. Data: AG News.">10</a>]</sup> y contemos, para cada pareja de días, las que nombran a los dos. Después dividamos esa cantidad entre la que cabría esperar si cada día apareciera en las noticias con independencia de los demás, y tomemos como 1 el valor de la pareja promedio.

¿Qué escribimos en la diagonal? Preguntar cuántas veces coincide el lunes con el lunes es una tontería, así que ponemos 0 en las siete celdas. Cualquier número positivo daría la misma fotografía. Sumar $$t$$ a toda la diagonal suma $$t$$ al valor propio de cada patrón que miramos y deja los patrones como están, ya que $$\mathbf{G}\mathbf{p} + t\,\mathbf{p} = (\lambda + t)\,\mathbf{p}$$.

```python
items = load_dataset("fancyzhx/ag_news", split="train[:20000]" if SMOKE else "train")
news, topics = items["text"], items["label"]
named = torch.tensor([[bool(re.search(rf"\b{day}\b", item)) for day in DAYS]
                      for item in news], dtype=torch.float64)
several = named[named.sum(1) > 1]
print(f"{len(news):,} items, {len(several):,} of them name two days or more")


def ring_of(several):
    together = several.T @ several  # items that name both days
    alone = named.sum(0)
    ratio = together / torch.outer(alone, alone)
    ratio.fill_diagonal_(0)
    ratio = ratio / (ratio.sum() / 42)  # 1 is the average pair
    centred = ratio - ratio.mean(0) - ratio.mean(1, keepdim=True) + ratio.mean()
    patterns = torch.linalg.eigh(centred).eigenvectors
    return ratio, patterns[:, -2:].flip(1)  # the two with the largest eigenvalues


ratio, places = ring_of(several)
fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4.8), width_ratios=[1.05, 1])
fig.suptitle("The days of the week in 120,000 news items", x=0.02, ha="left")
left.imshow(ratio, cmap="YlOrBr", vmin=0, vmax=2.4)
for i in range(7):
    for j in range(7):
        if i != j:
            left.text(j, i, f"{ratio[i, j]:.1f}", ha="center", va="center",
                      color="white" if ratio[i, j] > 1.5 else "#33353B")
left.set_xticks(range(7), [day[:3] for day in DAYS])
left.set_yticks(range(7), [day[:3] for day in DAYS])
left.grid(False)
left.set_title("two days in one news item, 1 is the average pair")
draw_ring(right, places, DAYS, "data")
right.set_title("the ring this table gives")
plt.tight_layout()
plt.show()

again = sum(in_order(ring_of(several[torch.randint(len(several), (len(several),))])[1])
            for _ in range(tries))
shuffled = sum(in_order(ring_of(several)[1][torch.randperm(7)]) for _ in range(tries))
print(f"calendar order with items drawn anew: {again} of {tries:,}")
print(f"calendar order with the names of the days shuffled: {shuffled} of {tries:,}")
```

<pre class="tfs-printed" markdown="0"><code>120,000 items, 1,055 of them name two days or more</code></pre>

<img class="tfs-output" src="/assets/posts/math/03/es/output-03.png" alt="Los días de la semana en 120 000 noticias. A la izquierda, una tabla de 7 por 7 que dice con qué frecuencia dos días aparecen en la misma noticia, donde 1 es la pareja promedio. Los números más altos están junto a la diagonal y en las esquinas, donde se encuentran el lunes y el domingo; el mayor de todos, 3,4, es el del sábado y el domingo. A la derecha, el anillo que sale de esa tabla, abollado y en el orden del calendario" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>calendar order with items drawn anew: 967 of 1,000
calendar order with the names of the days shuffled: 3 of 1,000</code></pre>

Un periodista escribe el martes sobre lo que pasó el lunes, y por eso la frecuencia con la que el lunes y el martes comparten noticia es 1,3 veces la de la pareja promedio. El lunes y el jueves tienen poco que decirse, 0,3.

Tratemos ahora esta tabla como la tabla de semejanza de la sección anterior. Si quitamos lo que todos los días tienen en común y buscamos los dos patrones más anchos, obtenemos el lugar de cada día en la figura de la derecha. Es el mismo anillo, y bastaron 1055 noticias y una tabla de 7 × 7.

También aquí queda descartada la suerte. Si volvemos a sacar las noticias al azar, dejando que se repitan, el orden del calendario se mantiene en 967 casos de 1000. Si barajamos los nombres de los días, ese orden sale 3 veces de 1000, que es el 1 de cada 360 que habíamos calculado.

El anillo está abollado, y las abolladuras tienen explicación.

```python
TOPICS = ["world", "sport", "business", "science and technology"]
topics = torch.tensor(topics)
rows = []
for a, b in [("Monday", "Tuesday"), ("Saturday", "Sunday"), ("Friday", "Monday")]:
    both = (named[:, DAYS.index(a)] * named[:, DAYS.index(b)]) > 0
    counts = topics[both].bincount(minlength=4).tolist()
    rows.append([f"{a} and {b}", sum(counts)] + counts)
table(pd.DataFrame(rows, columns=["items that name", "all"] + TOPICS))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">items that name</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">all</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">world</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">sport</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">business</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">science and technology</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Monday and Tuesday</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">102</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">21</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">37</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Saturday and Sunday</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Friday and Monday</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td></tr></tbody></table></div>

El sábado y el domingo casi se han juntado por culpa del deporte: de las 89 noticias que nombran a los dos, 58 son deportivas.

El viernes y el lunes están a tres días de distancia y aun así llegan a 1,2, mientras que el lunes y el jueves, también a tres días, se quedaban en 0,3. De las 85 noticias con el viernes y el lunes, 56 son de negocios (*business* en la tabla), y sospecho de la bolsa, que cierra el viernes y abre el lunes.

Con los meses esto se ha hecho a una escala mayor. Dhruva Karkada y sus colegas tomaron los textos de Wikipedia y encontraron que la frecuencia con la que dos meses coinciden en un texto depende solo del tiempo que hay entre ellos. De ahí dedujeron, con lápiz y papel, el anillo que muestran los vectores de palabras y los modelos de lenguaje<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Referencia 11: Karkada, D., Korchinski, D. J., Nava, A., Wyart, M., &amp; Bahri, Y. (2026). Symmetry in language statistics shapes the geometry of model representations. ICML 2026.">11</a>]</sup>.

## 9. ¿Usa GPT-2 el anillo de los días de la semana?
{: id="9-does-gpt-2-use-the-ring-of-weekdays"}

Es hora de subirse a la bicicleta.

El anillo está en el modelo, y en una pila de periódicos hay otro igual. Pero hasta ahora solo hemos visto el dibujo. Puede que el anillo sea un simple resto de los textos y que el modelo conteste las preguntas sobre los días con algo completamente distinto.

Así que a pedalear. GPT-2 lee «Today is Monday. Tomorrow is», y, de los siete días, el que obtiene la puntuación más alta es *Tuesday*, martes. Detenemos el modelo después de la capa 6, en la palabra *Monday*, y cambiamos dos números, sus sombras sobre las dos vistas del anillo.

En su lugar ponemos las sombras de *Thursday*, jueves. En las otras 766 direcciones sigue siendo *Monday*. Si el modelo lee el día en el anillo, ahora debería responder *Friday*, viernes.

<img class="tfs-figure tfs-light" src="/assets/posts/math/03/es/turning-light.png" width="760" alt="Qué se cambia dentro de GPT-2. El modelo lee Today is Monday. Tomorrow is, y después de la capa 6 la lista de 768 números de la palabra Monday se separa en dos partes: su lugar en el anillo, que son dos números, y sus sombras en las otras 766 direcciones. El lugar en el anillo pasa del lunes al jueves, el resto se queda como estaba, y las capas 7 a 12 continúan desde ahí. Sin el cambio, el modelo responde Tuesday, y si lee el día en el anillo, ahora debería responder Friday" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/03/es/turning-dark.png" width="760" alt="Qué se cambia dentro de GPT-2. El modelo lee Today is Monday. Tomorrow is, y después de la capa 6 la lista de 768 números de la palabra Monday se separa en dos partes: su lugar en el anillo, que son dos números, y sus sombras en las otras 766 direcciones. El lugar en el anillo pasa del lunes al jueves, el resto se queda como estaba, y las capas 7 a 12 continúan desde ahí. Sin el cambio, el modelo responde Tuesday, y si lee el día en el anillo, ahora debería responder Friday" loading="lazy">

Lo hacemos con seis frases, siete días y seis giros, de uno a seis días, lo que da 252 preguntas.

¿Con qué lo comparamos? Siete puntos difieren como mucho en seis direcciones, así que los días solo tienen seis vistas en total. Cambiemos del mismo modo las vistas 3 y 4, después las 5 y 6, después las seis juntas y, por último, los 768 números.

```python
PROMPTS = ["If today is {}, then tomorrow is", "Today is {} and tomorrow is",
           "Today is {}. Tomorrow is", "Yesterday was {}, so today is",
           "Yesterday was {}. Today is", "If yesterday was {}, today is"]
day_ids = torch.tensor([tok.encode(" " + day)[0] for day in DAYS])


def answers(ids):  # the number of the day with the highest score
    return gpt(ids).logits[:, -1][:, day_ids].argmax(dim=1)


def exchange(prompt, directions):  # moved[k, m]: a turn by k moved the answer by m
    ids = tok([prompt.format(day) for day in DAYS], return_tensors="pt").input_ids
    place = (ids[0] == day_ids[0]).nonzero().item()
    states = gpt(ids, output_hidden_states=True).hidden_states[LAYER][:, place]
    moved = np.zeros((7, 7), dtype=int)
    for k in range(7):
        other = states.roll(-k, 0)  # the vector of the day k days later
        new = states + (other - states) @ directions.T @ directions

        def put_in(module, inputs, new=new):
            hidden = inputs[0].clone()
            hidden[:, place] = new
            return (hidden,) + inputs[1:]

        hook = gpt.transformer.h[LAYER].register_forward_pre_hook(put_in)
        said = answers(ids)
        hook.remove()
        for i in range(7):
            moved[k, (said[i] - i - 1) % 7] += 1
    return moved


views, _ = pca(day_states[:, LAYER], k=6)
rows, moves = [], {}
for name, directions in [("the ring, views 1 and 2", views[:2]),
                         ("views 3 and 4", views[2:4]), ("views 5 and 6", views[4:]),
                         ("all six views", views), ("all 768 numbers", torch.eye(768))]:
    moved = sum(exchange(prompt, directions) for prompt in PROMPTS)
    moves[name] = moved
    followed, middle = np.trace(moved[1:, 1:]), np.trace(moved[2:6, 2:6])
    held = ((days @ directions.T) ** 2).sum() / (days**2).sum()
    rows.append([name, f"{held:.0%}", f"{followed} of {moved[1:].sum()}",
                 f"{middle} of {moved[2:6].sum()}"])
print("right answers with nothing exchanged:", moved[0, 0], "of", moved[0].sum())
table(pd.DataFrame(rows, columns=["what was exchanged", "its share of the spread",
                                  "answers that followed", "in turns by 2 to 5 days"]))
```

<pre class="tfs-printed" markdown="0"><code>right answers with nothing exchanged: 39 of 42</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">what was exchanged</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">its share of the spread</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">answers that followed</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">in turns by 2 to 5 days</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the ring, views 1 and 2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">68%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">129 of 252</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">104 of 168</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">views 3 and 4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">22%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">39 of 252</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">6 of 168</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">views 5 and 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">10%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5 of 252</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2 of 168</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all six views</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">232 of 252</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">155 of 168</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all 768 numbers</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">239 of 252</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">161 of 168</td></tr></tbody></table></div>

La mitad de las respuestas siguió al anillo, 129 de 252. Con las seis vistas son 232, casi tantas como con los 768 números.

La última columna de la tabla está ahí para que no nos engañemos. A veces el modelo, aturdido por nuestra cirugía, repite el día que se le dio. Un *Monday* en lugar de *Tuesday* parece exactamente un giro de seis días, aunque no ha girado nada.

Por eso en esa columna dejé solo los giros de dos, tres, cuatro y cinco días, donde una repetición así no pasa por un acierto. El anillo movió 104 respuestas de 168, y las vistas 3 y 4 movieron 6.

```python
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6))
fig.suptitle("Where the answers of GPT-2 went after a turn", x=0.02, y=1.03, ha="left")
for ax, name in zip(axes, ["the ring, views 1 and 2", "views 3 and 4"]):
    ax.imshow(moves[name], cmap="YlOrBr", vmin=0, vmax=42)
    for k in range(7):
        for m in range(7):
            if moves[name][k, m]:
                ax.text(m, k, moves[name][k, m], ha="center", va="center",
                        color="white" if moves[name][k, m] > 22 else "#33353B")
    ax.set_title(name)
    ax.set_xlabel("days the answer moved")
    ax.grid(False)
axes[0].set_ylabel("days we turned by")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/math/03/es/output-04.png" alt="Adónde fueron las respuestas de GPT-2 después de un giro. En las dos tablas, la fila dice cuántos días giramos y la columna, cuántos días se movió la respuesta. A la izquierda, con el anillo, las celdas oscuras bajan por la diagonal, salvo en las filas 1 y 6, donde cerca de la mitad de las respuestas se queda en la columna 0. A la derecha, con las vistas 3 y 4, la mayoría queda en las columnas 0 y 6 y no hay diagonal" loading="lazy">

Cada fila es un giro. A la izquierda, las celdas oscuras bajan por la diagonal, es decir, si se gira el anillo tres días, la respuesta se mueve tres días, 30 veces de 42. Cuando falla, por lo general falla por un día.

A la derecha no hay ninguna diagonal. Hagamos lo que hagamos con las vistas 3 y 4, la respuesta suele quedarse donde estaba, y más o menos una de cada cuatro veces el modelo repite el día que se le dio. Solo el giro de un día arrastra allí algunas respuestas, 15 de 42.

El anillo también tiene puntos débiles, las filas 1 y 6 de la izquierda, que son un giro de un día hacia adelante y otro de un día hacia atrás. Allí solo siguieron al anillo 12 y 13 respuestas de 42, y cerca de la mitad se quedó donde estaba. El punto se movió un solo lugar a lo largo del anillo, y las demás direcciones siguen diciendo *Monday*.

La bicicleta, entonces, funciona. GPT-2 usa de verdad el anillo, y dos direcciones de 768 arrastran consigo la mitad de las respuestas. Para la otra mitad no basta con el anillo, porque otras cuatro vistas siguen diciendo *Monday*.

Algo parecido se ha hecho con modelos más grandes. En Mistral 7B y Llama 3 8B, Engels y sus colegas movieron un día a lo largo de un círculo así y sustituyeron por el promedio todo lo que quedaba fuera del círculo.

En las primeras capas, las puntuaciones de las respuestas a «Two days from Monday is» (dos días después del lunes es) cambiaron casi tanto como si se hubiera sustituido la lista entera de números.

En menos de una semana se encontrará con una figura hecha con PCA, porque las hay en uno de cada dos artículos. Pregúntese qué parte de la dispersión muestra, quién estaba en la multitud y qué habría dibujado en su lugar un paseo aleatorio. Y si alguien le dice que el modelo usa lo que se ve ahí, pregúntele si ha intentado girarlo.

Los vectores propios piden tablas cuadradas, y el juego completo, con todos perpendiculares entre sí, solo está garantizado en las simétricas. Las tablas de pesos de un modelo de lenguaje no suelen ser ni cuadradas ni simétricas. En la lección 4 salvaremos este obstáculo con la descomposición en valores singulares y aprenderemos a distinguir lo que un modelo ha aprendido del ruido con el que empezó.

## Fuentes
{: id="references"}

1. {:#ref-1} Lawson, R. (2006). [The science of cycology: failures to understand how everyday objects work](https://doi.org/10.3758/BF03195929). *Memory & Cognition*, 34(8), 1667–1675. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Miller, J. [Earliest known uses of some of the words of mathematics](https://mathshistory.st-andrews.ac.uk/Miller/mathword/e/). MacTutor, University of St Andrews. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} O'Connor, J. J., & Robertson, E. F. [Matrices and determinants](https://mathshistory.st-andrews.ac.uk/HistTopics/Matrices_and_determinants/). MacTutor, University of St Andrews. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Pearson, K. (1901). [On lines and planes of closest fit to systems of points in space](https://doi.org/10.1080/14786440109462720). *Philosophical Magazine*, 2(11), 559–572. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Hotelling, H. (1933). [Analysis of a complex of statistical variables into principal components](https://doi.org/10.1037/h0071325). *Journal of Educational Psychology*, 24(6), 417–441, and 24(7), 498–520. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Brin, S., & Page, L. (1998). [The anatomy of a large-scale hypertextual Web search engine](https://snap.stanford.edu/class/cs224w-readings/Brin98Anatomy.pdf). *Computer Networks and ISDN Systems*, 30(1–7), 107–117. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Engels, J., Michaud, E. J., Liao, I., Gurnee, W., & Tegmark, M. (2025). [Not all language model features are one-dimensionally linear](https://arxiv.org/abs/2405.14860). *ICLR 2025*. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Antognini, J. M., & Sohl-Dickstein, J. (2018). [PCA of high dimensional random walks with comparison to neural network training](https://arxiv.org/abs/1806.08805). *NeurIPS 2018*. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Novembre, J., & Stephens, M. (2008). [Interpreting principal component analyses of spatial population genetic variation](https://doi.org/10.1038/ng.139). *Nature Genetics*, 40(5), 646–649. <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Zhang, X., Zhao, J., & LeCun, Y. (2015). [Character-level convolutional networks for text classification](https://arxiv.org/abs/1509.01626). *NeurIPS 2015*. Datos: [AG News](https://huggingface.co/datasets/fancyzhx/ag_news). <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Karkada, D., Korchinski, D. J., Nava, A., Wyart, M., & Bahri, Y. (2026). [Symmetry in language statistics shapes the geometry of model representations](https://arxiv.org/abs/2602.15029). *ICML 2026*. <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Kimi Team (2025). [Kimi K2: open agentic intelligence](https://arxiv.org/abs/2507.20534). arXiv:2507.20534.
13. {:#ref-13} Radford, A., Wu, J., Child, R., et al. (2019). [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). Pesos: [gpt2](https://huggingface.co/openai-community/gpt2), MIT.
{: .tfs-refs}

{% endraw %}
