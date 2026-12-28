---
layout: post
lang: es
permalink: /es/blog/2026/transformer-architectures-04-gpt/
title: "GPT-2 desde cero y un pequeño GPT que juega al ajedrez"
date: 2026-04-28 13:00:00
last_updated: 2026-11-03
description: "Escribimos GPT-2 con los pesos de OpenAI y entrenamos con partidas de Lichess un GPT pequeño que casi siempre cumple las reglas y lleva dentro un tablero."
tags: [transformer-architectures, gpt-2, gpt, chess, interpretability, nlp]
categories: machine-learning
thumbnail: /assets/posts/arch/04/es/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/04/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Arquitecturas Transformer, de BERT a la difusión</strong> · lección 4 de 15 · <a href="/teaching/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-04-gpt-chess">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a04_gpt.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">código en GitHub</a></p>

En septiembre de 2023 OpenAI publicó gpt-3.5-turbo-instruct, un modelo sin nada de particular, hecho para completar textos, y a los pocos días la gente se dio cuenta de que jugaba al ajedrez.

Nicholas Carlini le daba las jugadas de una partida en PGN, la notación de los libros y las bases de datos de ajedrez, y le pedía la siguiente. Contó así el resultado: «GPT-4, por ejemplo, ni siquiera es capaz de jugar una partida entera contra mí sin hacer unas cuantas jugadas ilegales. GPT-3.5-turbo-instruct me puede ganar»<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Carlini, N. (2023). Playing chess with large language models.">1</a>]</sup>.

Más tarde, en partidas contra los bots de Lichess, alcanzó los 1755 puntos, el nivel de un buen aficionado<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Ruoss, A., Delétang, G., Medapati, S., Grau-Moya, J., Wenliang, L. K., Catt, E., Reid, J., Lewis, C. A., Veness, J., &amp; Genewein, T. (2024). Amortized planning with large-scale transformers: a case study on chess. NeurIPS 2024.">2</a>]</sup>. Al año siguiente el blog Dynomight probó una docena de modelos de lenguaje más, entre ellos varios abiertos y otros de chat, más nuevos, de la propia OpenAI, y a todos les puso la misma nota, «pésimo»<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Dynomight (2024). Something weird is happening with LLMs and chess.">3</a>]</sup>.

Parte de la explicación está en el apéndice de un artículo de OpenAI. Los datos de preentrenamiento de GPT-4 «incluían partidas de ajedrez en forma de secuencias de jugadas, en la notación conocida como Portable Game Notation (PGN)», y solo las de jugadores de 1800 puntos o más<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Burns, C., Izmailov, P., Kirchner, J. H., Baker, B., Gao, L., Aschenbrenner, L., Chen, Y., Ecoffet, A., Joglekar, M., Leike, J., Sutskever, I., &amp; Wu, J. (2023). Weak-to-strong generalization: eliciting strong capabilities with weak supervision. arXiv:2312.09390.">4</a>]</sup>.

A estos modelos nadie les enseñó las reglas. Leyeron partidas anotadas, y una partida anotada es un texto raro, porque enumera las jugadas y no muestra nunca la posición.

Para escribir una jugada legal hay que saber dónde están las piezas, y el texto no lo dice. Un modelo que solo ha aprendido a predecir el carácter siguiente de una partida, ¿guarda en su interior un tablero? Para averiguarlo basta una GPU gratuita.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/04/es/hero-light.png" width="760" alt="Un GPT lee una partida carácter a carácter y una sonda busca dentro de él el tablero. Entran un punto y coma, un 1, un punto, e, 4, un espacio, e, 5…, y el modelo predice el carácter siguiente; nada en la entrada dice dónde están las piezas. La sonda lineal, una sola matriz, lee el flujo residual después de una capa intermedia y recupera lo que hay en cada una de las 64 casillas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/04/es/hero-dark.png" width="760" alt="Un GPT lee una partida carácter a carácter y una sonda busca dentro de él el tablero. Entran un punto y coma, un 1, un punto, e, 4, un espacio, e, 5…, y el modelo predice el carácter siguiente; nada en la entrada dice dónde están las piezas. La sonda lineal, una sola matriz, lee el flujo residual después de una capa intermedia y recupera lo que hay en cada una de las 64 casillas" loading="lazy">

Todos estos modelos son GPT, descendientes de uno que OpenAI entrenó en 2018 para una sola cosa, predecir el token siguiente. En esta lección escribiremos GPT-2, cargaremos en nuestro código los pesos de OpenAI y lo veremos generar texto y cambiar de opinión capa tras capa.

Después entrenaremos durante 25 minutos un GPT pequeño con partidas de Lichess, comprobaremos qué tal juega y buscaremos el tablero en su interior.

**Qué vamos a hacer**

1. Ver con qué tarea se entrena un modelo que es solo decodificador y por qué una sola regla resultó suficiente.
2. Leer los planos de GPT-1 y de los cuatro GPT-2 en sus archivos de configuración y calcular en qué partes del modelo están los parámetros.
3. Escribir GPT-2 en PyTorch, cargarle los pesos de OpenAI y obtener las mismas salidas que Hugging Face.
4. Generar texto con una caché KV y medir cuánto ahorra.
5. Observar con la lente de logits (logit lens) cómo GPT-2 cambia de opinión capa tras capa.
6. Pedirle a GPT-2 que juegue al ajedrez, y luego entrenar un GPT propio con partidas de Lichess y ver cuántas de sus jugadas son legales.
7. Abrir el modelo de ajedrez y encontrar el tablero con una sonda lineal.

**Qué hace falta**: una GPU. En Kaggle, *Settings → Accelerator → GPU*; en Colab, *Runtime → Change runtime type → T4 GPU*. El notebook descarga GPT-2 (550 MB) y un gigabyte de partidas de Lichess, y entrena un modelo de ajedrez durante 25 minutos. En una T4, el notebook completo tarda unos 40 minutos.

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
import importlib.util
import json
import math
import random
import re
import subprocess
import sys
import time
from collections import Counter

# python-chess knows the rules of chess; our models will never be told them
if importlib.util.find_spec("chess") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "chess==1.11.2"])
import chess
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import get_safetensors_metadata, hf_hub_download
from IPython.display import display
from safetensors.torch import load_file
from tfs.viz import heatmap
from transformers import AutoTokenizer
# the reference implementation, for the check
from transformers import GPT2LMHeadModel

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda" or SMOKE, "This lesson trains a model for 25 minutes: use a GPU."
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Una sola regla, predecir el token siguiente
{: id="1-one-rule-predict-the-next-token"}

BERT, en la primera lección, leía una frase con huecos y los rellenaba mirando a los dos lados.

Un GPT lee el texto de izquierda a derecha y en cada posición adivina el token siguiente. En eso consiste todo el entrenamiento. La probabilidad de un texto $$x_1, \dots, x_T$$ se escribe como una cadena de esas predicciones,

$$p(x_1, \dots, x_T) = \prod_{t=1}^{T} p(x_t \mid x_1, \dots, x_{t-1}),$$

y la igualdad es exacta, sin aproximaciones. Es la regla de la cadena de la probabilidad, y con ella se puede escribir cualquier distribución sobre secuencias. El trabajo del modelo es dar el valor de cada factor. El entrenamiento minimiza la media, con el signo cambiado, del logaritmo de la probabilidad que el modelo asignó al token que de verdad venía después:

$$\mathcal{L} = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t}).$$

Aquí $$\theta$$ son los pesos y $$x_{<t}$$ es todo lo que hay antes de la posición $$t$$. Una pérdida de $$\mathcal{L}$$ significa que el modelo asignó a los tokens correctos probabilidades cuya media geométrica es $$e^{-\mathcal{L}}$$.

Entrenar con esta regla sale barato por dos motivos. Las respuestas correctas son el propio texto desplazado una posición, así que cualquier texto sirve de datos de entrenamiento y nadie tiene que etiquetar nada.

Además, una sola pasada por una secuencia de $$T$$ tokens entrena las $$T$$ predicciones a la vez. La máscara causal deja que la posición $$t$$ vea las posiciones de la $$1$$ a la $$t$$ y ninguna posterior, de modo que el modelo no puede espiar la respuesta que se le pide.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/04/es/objective-light.png" width="760" alt="Las respuestas correctas las pone el propio texto. La entrada es el texto y el objetivo es ese mismo texto desplazado una posición a la izquierda. La máscara causal es una cuadrícula triangular: cada posición ve su propio token y todos los anteriores, nunca los posteriores, y así una sola pasada da una predicción en cada posición, hecha solo con el contexto de la izquierda" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/04/es/objective-dark.png" width="760" alt="Las respuestas correctas las pone el propio texto. La entrada es el texto y el objetivo es ese mismo texto desplazado una posición a la izquierda. La máscara causal es una cuadrícula triangular: cada posición ve su propio token y todos los anteriores, nunca los posteriores, y así una sola pasada da una predicción en cada posición, hecha solo con el contexto de la izquierda" loading="lazy">

Terminado el entrenamiento, la regla tiene una segunda vida. Para generar texto, el modelo predice una distribución sobre el token siguiente; de ella se escoge un token, se añade al final, y el texto alargado vuelve a entrar en el modelo. Todo lo que escribe un chatbot sale así, token a token.

## 2. Tres GPT
{: id="2-three-gpts"}

El primer GPT de OpenAI, de junio de 2018, era un decodificador Transformer de 12 capas entrenado con BooksCorpus, una colección de más de 7000 libros inéditos, todos distintos, que se eligió porque «contiene largos tramos de texto continuo»<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Radford, A., Narasimhan, K., Salimans, T., &amp; Sutskever, I. (2018). Improving language understanding by generative pre-training. OpenAI.">5</a>]</sup>.

El preentrenamiento ocupó 8 GPU durante un mes. Después se ajustó una copia del modelo para cada tarea, y en 9 de las 12 tareas estudiadas superó el mejor resultado conocido.

Cuatro meses más tarde BERT superó a GPT en GLUE porque leía en las dos direcciones, y durante dos años pareció que el codificador se impondría.

GPT-2, de febrero de 2019, fue «el mismo GPT a mayor escala, con más de 10 veces sus parámetros y entrenado con más de 10 veces sus datos»<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: OpenAI, 2019. openai.com.">6</a>]</sup>.

Los datos, WebText, eran el texto de las páginas enlazadas desde mensajes de Reddit con al menos 3 puntos de karma, algo que el artículo considera «un indicador heurístico de si a otros usuarios el enlace les pareció interesante, instructivo o simplemente gracioso». En total, 8 millones de documentos y 40 GB.

El modelo más grande, de 1500 millones de parámetros, no se ajustó para ninguna tarea y aun así obtuvo el mejor resultado conocido en 7 de 8 benchmarks de modelado del lenguaje. Incluso resumía artículos cuando el prompt terminaba en «TL;DR:», el «demasiado largo, no lo leí» de los foros en inglés<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., &amp; Sutskever, I. (2019). Language models are unsupervised multitask learners. OpenAI.">7</a>]</sup>.

OpenAI no publicó ese modelo, y lo explicó así: «Nos preocupan los usos malintencionados de la tecnología, y por eso no vamos a publicar el modelo entrenado».

En los periódicos pasó a ser un modelo «demasiado peligroso para publicarlo», una frase que OpenAI no usó nunca. Los pesos se publicaron en cuatro etapas, desde los del modelo más pequeño, en febrero, hasta los del más grande, en noviembre de 2019.

GPT-3, de mayo de 2020, conservó el diseño de GPT-2, aunque alternaba capas de atención completa con otras de atención local en bandas, y lo llevó a 175 mil millones de parámetros en 96 capas, entrenadas con 300 mil millones de tokens<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Brown, T. B., Mann, B., Ryder, N., Subbiah, M., et al. (2020). Language models are few-shot learners. NeurIPS 2020.">8</a>]</sup>.

Su artículo le puso nombre al *aprendizaje en contexto* (in-context learning). Al modelo se le muestran en el prompt unos cuantos ejemplos de una tarea, y con eso la resuelve, sin que cambie ninguno de sus pesos.

Las personas a las que se pidió distinguir las noticias escritas por GPT-3 de las auténticas acertaron alrededor del 52% de las veces, apenas más que si hubieran tirado una moneda. Los pesos no se publicaron nunca. Los modelos de chat que llegaron después, de ChatGPT a Llama, Qwen y DeepSeek, pertenecen todos a esta familia, la de las redes de solo decodificador que predicen el token siguiente.

Las configuraciones de GPT-1 y de los cuatro GPT-2 están en el Hub de Hugging Face, y para saber cuántos números guardan los archivos safetensors no hace falta descargarlos:

```python
GPT_FAMILY = ["openai-gpt", "gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"]
rows = []
for name in GPT_FAMILY:
    repo = "openai-community/" + name
    with open(hf_hub_download(repo, "config.json")) as f:
        c = json.load(f)
    stored = sum(get_safetensors_metadata(repo).parameter_count.values())
    rows.append({"model": name, "layers": c["n_layer"], "width": c["n_embd"],
                 "heads": c["n_head"], "context": c["n_positions"],
                 "vocabulary": c["vocab_size"], "numbers stored": stored})
family = pd.DataFrame(rows)
table(family)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">layers</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">width</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">heads</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">context</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">vocabulary</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">numbers stored</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">openai-gpt</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">768</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40,478</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">119,680,512</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gpt2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">768</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50,257</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">137,022,720</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gpt2-medium</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50,257</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">379,988,992</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gpt2-large</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,280</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50,257</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">811,778,816</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gpt2-xl</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,600</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50,257</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,607,942,848</td></tr></tbody></table></div>

El ancho $$d$$, el número de capas $$L$$ y el vocabulario $$V$$ determinan el tamaño del modelo. Cada capa tiene cuatro matrices de atención ($$Q$$, $$K$$, $$V$$ y la proyección de salida, $$4d^2$$ pesos) y dos de la red feed-forward, de $$d \times 4d$$ y $$4d \times d$$ ($$8d^2$$). Con los términos de sesgo y las dos LayerNorm suman $$12d^2 + 13d$$ por capa. Los embeddings añaden $$Vd$$ por los tokens y $$Cd$$ por las posiciones, donde $$C$$ es el contexto, y la capa de salida no añade nada, por una razón que enseguida veremos. Comprobemos la fórmula con los archivos:

```python
def gpt_parameters(layers, d, vocab, context):
    per_layer = 12 * d * d + 13 * d
    embeddings = vocab * d + context * d
    final_norm = 2 * d  # GPT-2 has one more LayerNorm at the end
    return layers * per_layer + embeddings + final_norm


family["by the formula"] = [gpt_parameters(r.layers, r.width, r.vocabulary, r.context)
                            for r in family.itertuples()]
family["gap"] = family["numbers stored"] - family["by the formula"]
family["one mask per layer"] = family["layers"] * family["context"] ** 2
table(family[["model", "numbers stored", "by the formula", "gap", "one mask per layer"]])
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">numbers stored</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">by the formula</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">gap</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">one mask per layer</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">openai-gpt</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">119,680,512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">116,536,320</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3,144,192</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3,145,728</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gpt2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">137,022,720</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">124,439,808</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12,582,912</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12,582,912</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gpt2-medium</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">379,988,992</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">354,823,168</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25,165,824</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25,165,824</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gpt2-large</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">811,778,816</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">774,030,080</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">37,748,736</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">37,748,736</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gpt2-xl</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,607,942,848</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,557,611,200</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50,331,648</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50,331,648</td></tr></tbody></table></div>

La fórmula es correcta, salvo por una diferencia que tiene una explicación curiosa. Los checkpoints de OpenAI guardan en cada capa, como un tensor más, la máscara causal, un triángulo de unos y ceros de $$C \times C$$, así que en los archivos de los GPT-2 hay un millón de números por capa que no son pesos. En GPT-1 la diferencia se queda $$2d$$ por debajo de lo que ocupan las máscaras, porque ese modelo no tiene la LayerNorm final que la fórmula sí cuenta.

El GPT-2 más pequeño tiene 124 millones de parámetros. En su artículo figuran 117 millones, y 345 y 762 para los dos modelos siguientes. OpenAI reconoció después en su repositorio que «nuestros recuentos originales de parámetros estaban mal» ([openai/gpt-2](https://github.com/openai/gpt-2)). Los 117 millones son el tamaño de GPT-1, al que el GPT-2 más pequeño debía igualar; los casi ocho millones de más vienen del vocabulario, que es mayor, y del contexto, que es más largo.

El reparto de esos parámetros depende del tamaño. En el GPT-2 más pequeño los embeddings de los tokens son casi un tercio del modelo; en GPT-2 XL son un pequeño porcentaje, y casi todos los parámetros están en las capas:

```python
fig, ax = plt.subplots(figsize=(6.4, 2.6))
names = family["model"][1:]
for k, r in enumerate(family[1:].itertuples()):
    embed = (r.vocabulary + r.context) * r.width / 1e6
    layers_part = r.layers * (12 * r.width ** 2 + 13 * r.width) / 1e6
    ax.barh(k, embed, color=COLORS["data"], label="embeddings" if k == 0 else None)
    ax.barh(k, layers_part, left=embed, color=COLORS["dec"],
            label="layers" if k == 0 else None)
    share = embed / (embed + layers_part)
    ax.text(embed + layers_part + 20, k, f"embeddings {share:.0%}", va="center",
            color=COLORS["muted"])
ax.set_yticks(range(len(names)), names)
ax.invert_yaxis()
ax.set_xlabel("millions of parameters")
ax.set_xlim(0, 2100)
ax.legend(loc="upper right", frameon=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/04/es/output-01.png" alt="Cuanto más grande es el modelo, menor es la parte de los embeddings. Millones de parámetros de los cuatro GPT-2, repartidos entre embeddings y capas: los embeddings bajan del 32% en gpt2 al 15% en gpt2-medium, el 8% en gpt2-large y el 5% en gpt2-xl" loading="lazy">

## 3. GPT-2 en PyTorch
{: id="3-gpt-2-in-pytorch"}

Una capa de GPT-2 tiene las dos partes de cualquier capa de Transformer, la autoatención y después una red feed-forward, cada una envuelta en una conexión residual. Respecto a BERT cambian dos cosas.

La primera es que la máscara es causal. La segunda, que la LayerNorm ha cambiado de sitio. BERT normaliza después de sumar el residuo; GPT-2 normaliza la entrada de cada parte y no toca el camino residual. El artículo de GPT-2 lo cuenta en una frase, y añade una LayerNorm final después de la última capa.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/04/es/prenorm-light.png" width="760" alt="GPT-2 saca la normalización del camino principal. En la capa post-norm de BERT, la LayerNorm está en ese camino, detrás de cada suma, así que la salida de cada capa se vuelve a normalizar. En la capa pre-norm de GPT-2 está en la rama lateral, antes de la atención y antes de la red feed-forward; el camino principal, el flujo residual, va de los embeddings a la LayerNorm final y en él solo hay sumas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/04/es/prenorm-dark.png" width="760" alt="GPT-2 saca la normalización del camino principal. En la capa post-norm de BERT, la LayerNorm está en ese camino, detrás de cada suma, así que la salida de cada capa se vuelve a normalizar. En la capa pre-norm de GPT-2 está en la rama lateral, antes de la atención y antes de la red feed-forward; el camino principal, el flujo residual, va de los embeddings a la LayerNorm final y en él solo hay sumas" loading="lazy">

La diferencia se nota al entrenar modelos profundos. En una pila post-norm, el gradiente que llega a la primera capa ha atravesado una LayerNorm en cada una de las capas superiores.

En una pila pre-norm hay un camino directo, hecho solo de sumas, desde la pérdida hasta los embeddings. Se llama *flujo residual*, y cada capa se limita a sumarle su resultado. Los modelos pre-norm profundos se entrenan sin el calentamiento cuidadoso de la tasa de aprendizaje (warm-up) que necesitan los post-norm<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Xiong, R., Yang, Y., He, D., Zheng, K., Zheng, S., Xing, C., Zhang, H., Lan, Y., Wang, L., &amp; Liu, T.-Y. (2020). On layer normalization in the Transformer architecture. ICML 2020.">9</a>]</sup>, y casi todos los decodificadores grandes posteriores a GPT-2 son pre-norm.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

En un modelo pre-norm cada capa lee el flujo residual y le suma su resultado. El flujo es un borrador que reúne todo lo que el modelo ha averiguado hasta ese punto, y por eso podremos leerlo después de cualquier capa, en la sección 6 y con las sondas de la sección 11.
</div>

La atención es la del primer curso, con la máscara causal. La escribimos una vez a mano y después usamos `scaled_dot_product_attention`, de PyTorch, que calcula lo mismo en una sola operación fusionada, sin guardar nunca la matriz de pesos de $$T \times T$$. Comprobemos que las dos versiones dan el mismo resultado:

```python
def attention_by_hand(q, k, v):
    length = q.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    causal = torch.ones(length, length, dtype=torch.bool, device=q.device).tril()
    scores = scores.masked_fill(~causal, float("-inf"))
    return scores.softmax(dim=-1) @ v


# batch 1, 2 heads, 5 positions, 4 dimensions
q, k, v = torch.randn(3, 1, 2, 5, 4).unbind(0)
fused = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print("largest difference:", (attention_by_hand(q, k, v) - fused).abs().max().item())
```

<pre class="tfs-printed" markdown="0"><code>largest difference: 5.960464477539063e-08</code></pre>

La capa de atención lleva una `cache` opcional, un diccionario donde guarda las claves y los valores que ha calculado. Hasta la sección 5 no hará nada; allí acelerará la generación.

```python
class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config["n_embd"]
        self.heads = config["n_head"]
        self.qkv = nn.Linear(d, 3 * d)  # queries, keys and values in one matrix
        self.out = nn.Linear(d, d)

    def split(self, x):
        batch, length, d = x.shape
        return x.view(batch, length, self.heads, d // self.heads).transpose(1, 2)

    def forward(self, x, cache=None):
        q, k, v = self.qkv(x).split(x.shape[-1], dim=-1)
        q, k, v = self.split(q), self.split(k), self.split(v)
        if cache is not None and "k" in cache:  # the keys and values of earlier tokens
            k = torch.cat([cache["k"], k], dim=2)
            v = torch.cat([cache["v"], v], dim=2)
        if cache is not None:
            cache["k"], cache["v"] = k, v
        # one new token may look at everything; several new tokens need the causal mask
        y = F.scaled_dot_product_attention(q, k, v, is_causal=q.shape[2] > 1)
        y = y.transpose(1, 2).reshape(x.shape)
        return self.out(y)
```

La red feed-forward usa GELU, como la de BERT, pero en la aproximación del código de OpenAI, con una tanh:

$$\text{GELU}(x) \approx \tfrac{1}{2}\,x\left(1 + \tanh\!\left(\sqrt{2/\pi}\,\left(x + 0{,}044715\,x^3\right)\right)\right).$$

La GELU exacta, $$x\,\Phi(x)$$, necesita la función error, que era lenta en el hardware de 2018; la diferencia entre ella y la versión con tanh no llega a 0,001 en ningún punto. Para trasplantar unos pesos a otro código hay que usar la misma versión con la que se entrenaron; si no, las salidas se desvían. PyTorch tiene las dos, y la configuración dice cuál quiere cada modelo:

```python
x = torch.linspace(-6, 6, 10001)
print("largest gap, tanh GELU against exact:",
      f"{(F.gelu(x, approximate='tanh') - F.gelu(x)).abs().max().item():.1e}")


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, eps = config["n_embd"], config["layer_norm_epsilon"]
        self.norm1 = nn.LayerNorm(d, eps=eps)
        self.attention = Attention(config)
        self.norm2 = nn.LayerNorm(d, eps=eps)
        self.up = nn.Linear(d, 4 * d)
        self.down = nn.Linear(4 * d, d)
        # OpenAI's "gelu_new" is the tanh approximation
        self.approximate = "tanh" if config["activation_function"] == "gelu_new" else "none"

    def forward(self, x, cache=None):
        x = x + self.attention(self.norm1(x), cache)
        hidden = F.gelu(self.up(self.norm2(x)), approximate=self.approximate)
        return x + self.down(hidden)
```

<pre class="tfs-printed" markdown="0"><code>largest gap, tanh GELU against exact: 4.7e-04</code></pre>

Falta lo que rodea a las capas. A la entrada, los embeddings de los tokens se suman a unos embeddings de posición aprendidos, un vector por posición hasta la longitud del contexto, como en BERT. A la salida están la LayerNorm final y la capa de salida, que en rigor ni siquiera es una capa.

GPT-2 puntúa cada token del vocabulario con el producto escalar del último estado oculto y el embedding de *entrada* de ese token. La misma matriz lee los tokens al entrar y los escribe al salir.

Compartir así los pesos (*weight tying*) ahorra $$V \times d$$ parámetros, 38,6 millones en el GPT-2 más pequeño, y funciona porque una buena representación de «el token siguiente es *Paris*» debería parecerse al embedding de *Paris*<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Referencia 10: Press, O., &amp; Wolf, L. (2017). Using the output embedding to improve language models. EACL 2017.">10</a>]</sup>.

`forward` puede devolver también el flujo residual después de cada capa, con `keep_states=True`; nos servirá en las secciones 6 y 11.

```python
class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config["n_embd"]
        self.tokens = nn.Embedding(config["vocab_size"], d)
        self.positions = nn.Embedding(config["n_positions"], d)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config["n_layer"]))
        self.norm = nn.LayerNorm(d, eps=config["layer_norm_epsilon"])

    def forward(self, ids, caches=None, keep_states=False):
        past = 0
        if caches is not None and "k" in caches[0]:
            past = caches[0]["k"].shape[2]  # tokens already in the cache
        positions = torch.arange(past, past + ids.shape[1], device=ids.device)
        x = self.tokens(ids) + self.positions(positions)
        states = [x]
        for i, block in enumerate(self.blocks):
            x = block(x, caches[i] if caches is not None else None)
            states.append(x)
        logits = self.unembed(x)
        return (logits, states) if keep_states else logits

    def unembed(self, x):
        return self.norm(x) @ self.tokens.weight.T  # tied: the input table, read backwards
```

## 4. Los pesos de OpenAI en nuestro código
{: id="4-openais-weights-in-our-code"}

El checkpoint de OpenAI llama a sus tensores de otra manera, así que escribimos a cuál de los nuestros corresponde cada uno. Hay otra diferencia, menos visible, en las dimensiones.

El código de OpenAI guardaba las capas lineales como `Conv1D`, un nombre heredado del código de GPT-1, con los pesos en el orden (entradas, salidas), el traspuesto del de `nn.Linear`, que es (salidas, entradas). Por eso cuatro matrices de cada capa entran traspuestas. Si falta o sobra algún tensor, `load_state_dict` da un error:

```python
GPT2 = "openai-community/gpt2"
tokenizer = AutoTokenizer.from_pretrained(GPT2)
with open(hf_hub_download(GPT2, "config.json")) as f:
    config = json.load(f)


def openai_names(config):
    names = {"tokens.weight": "wte.weight", "positions.weight": "wpe.weight",
             "norm.weight": "ln_f.weight", "norm.bias": "ln_f.bias"}
    parts = {"norm1": "ln_1", "attention.qkv": "attn.c_attn",
             "attention.out": "attn.c_proj", "norm2": "ln_2",
             "up": "mlp.c_fc", "down": "mlp.c_proj"}
    for i in range(config["n_layer"]):
        for ours, theirs in parts.items():
            for kind in ("weight", "bias"):
                names[f"blocks.{i}.{ours}.{kind}"] = f"h.{i}.{theirs}.{kind}"
    return names


CONV1D = ("qkv.weight", "out.weight", "up.weight", "down.weight")
weights = load_file(hf_hub_download(GPT2, "model.safetensors"))
state = {}
for ours, theirs in openai_names(config).items():
    tensor = weights[theirs]
    if ours.endswith(CONV1D):
        tensor = tensor.T
    state[ours] = tensor
gpt2 = GPT(config)
gpt2.load_state_dict(state, strict=True)
gpt2 = gpt2.to(device).eval()
left_over = sorted(set(weights) - set(openai_names(config).values()))
print(f"loaded {sum(p.numel() for p in gpt2.parameters()):,} parameters")
example = left_over[0]
print(f"not loaded: {len(left_over)} tensors, e.g. {example}, "
      f"of shape {tuple(weights[example].shape)}")
```

<pre class="tfs-printed" markdown="0"><code>loaded 124,439,808 parameters
not loaded: 12 tensors, e.g. h.0.attn.bias, of shape (1, 1, 1024, 1024)</code></pre>

Los tensores que han quedado fuera son las máscaras causales de la sección 2. Falta la comprobación con `GPT2LMHeadModel`, la implementación de referencia de Hugging Face. Damos el mismo texto a su modelo y al nuestro y comparamos las puntuaciones de los 50 257 tokens en todas las posiciones.

```python
reference = GPT2LMHeadModel.from_pretrained(GPT2).to(device).eval()
CHECK = ("In 1997 Deep Blue beat Garry Kasparov, the world chess champion, "
         "in a six-game match.")
check = tokenizer(CHECK, return_tensors="pt").to(device)
with torch.no_grad():
    theirs = reference(**check).logits
    ours = gpt2(check["input_ids"])
gap = (ours - theirs).abs().max().item()
print(f"largest difference in the scores: {gap:.1e}")
print(f"the scores themselves reach {theirs.abs().max():.0f}")
assert gap < 1e-2
del reference
```

<pre class="tfs-printed" markdown="0"><code>largest difference in the scores: 6.1e-05
the scores themselves reach 181</code></pre>

La diferencia es, otra vez, de redondeo, porque las dos implementaciones suman los mismos números en distinto orden. Nuestras cien líneas son GPT-2.

Para ver qué piensa el modelo de un texto basta una pasada con teacher forcing, es decir, dándole en cada posición el texto verdadero en lugar de lo que él habría escrito. Así se obtiene la probabilidad que asignó a cada token que vino después. Probemos con una frase de una noticia de 2016, que GPT-2 bien pudo haber leído:

```python
def next_token_probabilities(text):
    ids = tokenizer(text, return_tensors="pt")["input_ids"].to(device)
    with torch.no_grad():
        logits = gpt2(ids)
    probs = logits[0, :-1].float().softmax(dim=-1)
    targets = ids[0, 1:]
    chosen = probs[torch.arange(len(targets)), targets]
    return tokenizer.convert_ids_to_tokens(ids[0]), chosen.cpu()


TEXT = ("AlphaGo, a program developed by Google DeepMind, beat Lee Sedol "
        "four games to one in Seoul.")
tokens, chosen = next_token_probabilities(TEXT)
print(f"loss {-chosen.log().mean():.2f}")
print("the probability of each token, given the ones before it:")
labels = [token.replace("Ġ", "␣") for token in tokens[1:]]
heatmap(chosen[None].numpy(), cols=labels, role="dec", vmin=0, vmax=1, annotate=True,
        cell=0.42)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>loss 3.88
the probability of each token, given the ones before it:</code></pre>

<img class="tfs-output" src="/assets/posts/arch/04/output-02.png" alt="GPT-2 acierta lo que se deduce del contexto y no ve venir la noticia. Probabilidad de cada token de la frase sobre AlphaGo, dados los anteriores: «ol», de Sedol, tiene 1,00; «Mind», 0,95; «to», 0,76; «by», 0,68; «Deep», «beat», «Lee», «four» y «Seoul», 0,00" loading="lazy">

La pérdida de 3,88 es el promedio de predicciones muy distintas. Donde el contexto de la izquierda delata el token siguiente, GPT-2 está casi seguro: *Mind* después de *Deep*, el *ol* de *Sedol* en cuanto ha salido *Sed*, *to* después de *four games*.

Donde la frase da una noticia, GPT-2 falla. *Lee*, *Sed* y *Seoul* reciben probabilidades casi nulas, aunque los textos con que se entrenó llegan hasta finales de 2017, bastante después del encuentro. Esos tokens son la información de la frase, y justo en ellos la pérdida es más alta. Un modelo de lenguaje es, entre otras cosas, un medidor de sorpresas.

## 5. Generar texto con una caché KV
{: id="5-generating-text-and-the-kv-cache"}

Generar es un bucle:

<p class="flow"><span>puntuaciones en la última posición</span><span>se escoge un token</span><span>se añade al final</span><span>vuelta a empezar</span></p>

Lo más sencillo es escoger siempre el token más probable, la *decodificación voraz*. Veamos cómo continúa GPT-2 la apertura más famosa del ajedrez, la española o Ruy López, escrita como la escriben los libros y las páginas web:

```python
@torch.no_grad()
def generate(model, ids, steps, use_cache=True, temperature=0.0, generator=None):
    caches = [{} for _ in model.blocks] if use_cache else None
    new = ids
    for _ in range(steps):
        logits = model(new if use_cache else ids, caches)[:, -1].float()
        if temperature == 0:
            token = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = (logits / temperature).softmax(dim=-1)
            token = torch.multinomial(probs, 1, generator=generator)
        ids = torch.cat([ids, token], dim=1)
        new = token  # with a cache, only the new token goes in
    return ids


RUY_LOPEZ = "1. e4 e5 2. Nf3 Nc6 3. Bb5"
prompt = tokenizer(RUY_LOPEZ, return_tensors="pt")["input_ids"].to(device)
print(tokenizer.decode(generate(gpt2, prompt, 40)[0]))
```

<pre class="tfs-printed" markdown="0"><code>1. e4 e5 2. Nf3 Nc6 3. Bb5 Nc6 4. Nf3 Nc6 5. Bd3 Nc6 6. Bd2 Nc6 7. Bd3 Nc6 8. Bd2</code></pre>

GPT-2 sabe qué aspecto tiene una partida anotada, con su número, su punto, su letra y su casilla. Del juego no sabe nada.

Su primera jugada, 3…Nc6, manda un caballo (la N es de *knight*) a la casilla donde las negras ya tienen uno. Las blancas contestan 4.Nf3, el mismo error, y desde entonces los dos bandos mueven de un lado a otro piezas que no están. La decodificación voraz agrava el problema, porque cuando un patrón ya se ha repetido, lo más probable es que se repita otra vez.

Fíjese en cuánto se vuelve a calcular. En el paso $$t$$ el modelo recorre los $$t$$ tokens, aunque las claves y los valores de los primeros $$t-1$$ se calcularon en el paso anterior y no han cambiado. No pueden cambiar, porque con la atención causal ninguna posición ve las que vienen después.

La *caché KV* guarda las claves y los valores de cada capa. En cada paso entra solo el token nuevo, y su consulta atiende a las claves guardadas.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/04/es/kvcache-light.png" width="760" alt="Con la caché KV, en cada paso el modelo procesa un solo token. Sin caché, en cada paso vuelve a pasar la secuencia entera por el modelo, de modo que el costo del paso t es proporcional a t y los pasos son cada vez más lentos. Con caché, cada capa conserva las claves y los valores de los tokens ya vistos; se calculan la consulta, la clave y el valor del token nuevo, los dos últimos se añaden a la caché, y la consulta atiende a todo lo que hay en ella" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/04/es/kvcache-dark.png" width="760" alt="Con la caché KV, en cada paso el modelo procesa un solo token. Sin caché, en cada paso vuelve a pasar la secuencia entera por el modelo, de modo que el costo del paso t es proporcional a t y los pasos son cada vez más lentos. Con caché, cada capa conserva las claves y los valores de los tokens ya vistos; se calculan la consulta, la clave y el valor del token nuevo, los dos últimos se añaden a la caché, y la consulta atiende a todo lo que hay en ella" loading="lazy">

La caché no debe cambiar el resultado. Para comprobarlo, repetimos la decodificación voraz del mismo prompt con ella y sin ella:

```python
with_cache = generate(gpt2, prompt, 40, use_cache=True)
without_cache = generate(gpt2, prompt, 40, use_cache=False)
print("same tokens with and without the cache:", torch.equal(with_cache, without_cache))
assert torch.equal(with_cache, without_cache)
```

<pre class="tfs-printed" markdown="0"><code>same tokens with and without the cache: True</code></pre>

Ahora midamos lo que tarda cada token nuevo, con caché y sin ella, a medida que crece el texto:

```python
@torch.no_grad()
def time_per_token(use_cache, steps):
    caches = [{} for _ in gpt2.blocks] if use_cache else None
    ids = prompt
    new = prompt
    times = []
    for _ in range(steps):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        logits = gpt2(new if use_cache else ids, caches)[:, -1]
        token = logits.argmax(dim=-1, keepdim=True)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        ids = torch.cat([ids, token], dim=1)
        new = token
    return np.array(times) * 1000


STEPS = 60 if SMOKE else 900
time_per_token(True, 5)  # warm up the GPU
slow = time_per_token(False, STEPS)
fast = time_per_token(True, STEPS)
print(f"{STEPS} tokens: {slow.sum() / 1000:.1f} s without the cache, "
      f"{fast.sum() / 1000:.1f} s with it")

fig, ax = plt.subplots(figsize=(6.4, 3.0))
length = prompt.shape[1] + np.arange(STEPS)
ax.plot(length, slow, color=COLORS["line"], label="no cache: the whole text every step")
ax.plot(length, fast, color=COLORS["dec"], label="KV cache: one token every step")
ax.set_xlabel("tokens in the text")
ax.set_ylabel("ms for the next token")
ax.set_ylim(bottom=0)
ax.legend(frameon=False)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>900 tokens: 36.1 s without the cache, 4.9 s with it</code></pre>

<img class="tfs-output" src="/assets/posts/arch/04/es/output-03.png" alt="Con la caché, el tiempo por token deja de crecer. Milisegundos por token nuevo según los tokens que tiene ya el texto: sin caché, la línea sube a escalones de unos 6 a más de 80; con ella se mantiene plana, alrededor de 6" loading="lazy">

Sin caché, cada paso vuelve a recorrer el texto entero, así que el tiempo por token crece con la longitud, y el total, con su cuadrado. Los escalones se deben a que la GPU trabaja en bloques de tamaño fijo, y el costo da un salto cada cierto número de tokens.

Con caché, el token 900 cuesta lo mismo que el 20. En una T4, generar 900 tokens lleva 36,1 segundos sin caché y 4,9 con ella, y la diferencia crece con cada token.

A cambio, la caché ocupa memoria, porque guarda dos vectores de ancho $$d$$ por token en cada capa. En GPT-2 es poco; en los modelos de ahora es lo que más limita cuántas conversaciones caben en una GPU, y de eso trata la lección 8 de este curso. Con números de 16 bits:

```python
def kv_bytes_per_token(layers, d):
    return 2 * layers * d * 2  # keys and values, every layer, 2 bytes per number


for name, layers, d in [("GPT-2", 12, 768), ("GPT-2 XL", 48, 1600), ("GPT-3", 96, 12288)]:
    per_token = kv_bytes_per_token(layers, d)
    print(f"{name:9s} {per_token / 1024:7,.0f} KB per token, "
          f"{per_token * 2048 / 2**30:5.2f} GB for 2,048 tokens")
```

<pre class="tfs-printed" markdown="0"><code>GPT-2          36 KB per token,  0.07 GB for 2,048 tokens
GPT-2 XL      300 KB per token,  0.59 GB for 2,048 tokens
GPT-3       4,608 KB per token,  9.00 GB for 2,048 tokens</code></pre>

Los números de GPT-3 son los de su artículo, porque sus pesos no son públicos. En ese modelo, una sola conversación de 2048 tokens ocupa 9 GB de caché, antes de atender a ningún otro usuario.

Para escribir prosa, la decodificación voraz da malos resultados. Escoge siempre el token más seguro, y los textos seguros se repiten, como se ha visto en el ajedrez de GPT-2.

El muestreo escoge el token siguiente al azar, según la distribución del modelo, que se suele agudizar con una *temperatura* $$\tau$$. Las puntuaciones se dividen por $$\tau$$ antes del softmax, así que con $$\tau < 1$$ los tokens probables lo son todavía más, y con $$\tau \to 0$$ se vuelve a la decodificación voraz. Estas son tres continuaciones del mismo prompt con $$\tau = 0{,}8$$:

```python
generator = torch.Generator(device=device).manual_seed(SEED)
START = "The strangest chess game ever played"
start = tokenizer(START, return_tensors="pt")["input_ids"].to(device)
for _ in range(3):
    sample = generate(gpt2, start, 30, temperature=0.8, generator=generator)
    print("·", tokenizer.decode(sample[0]).replace("\n", " "))
```

<pre class="tfs-printed" markdown="0"><code>· The strangest chess game ever played, the only way to receive the prize?  I have been making chess updates since last November, and when it comes to chess, the most
· The strangest chess game ever played for a mere four years in a single day.  I&#x27;m not speaking of the grand tournament, here, about the Russian chess grandmaster —
· The strangest chess game ever played is Chess Guides. It&#x27;s a game of chess, at least, but it could be more apt to be released on consoles right now. </code></pre>

## 6. La lente de logits y los cambios de opinión de GPT-2
{: id="6-the-logit-lens-gpt-2-changing-its-mind"}

El flujo residual es, después de cualquier capa, un vector del mismo ancho que el último, y nada impide aplicarle antes de tiempo la LayerNorm final y la proyección al vocabulario.

Lo que sale es la conjetura sobre el token siguiente que el modelo tiene *en ese punto*, después de esa capa. La idea se llama *lente de logits*<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Referencia 11: nostalgebraist (2020). interpreting GPT: the logit lens. LessWrong.">11</a>]</sup>, y con GPT-2 funciona porque una pila pre-norm no hace más que sumar al flujo, de modo que cada capa va refinando la misma conjetura.

Nos fijaremos en la última palabra de dos prompts. Después de cada capa, ¿qué espera GPT-2 a continuación?

```python
@torch.no_grad()
def logit_lens(text):
    ids = tokenizer(text, return_tensors="pt")["input_ids"].to(device)
    _, states = gpt2(ids, keep_states=True)
    rows = []
    for layer, state in enumerate(states):
        probs = gpt2.unembed(state[0, -1]).float().softmax(dim=-1)
        best = probs.argmax().item()
        rows.append((layer, tokenizer.decode(best), probs[best].item()))
    return rows


PROMPTS = ["In 1997, IBM's Deep Blue defeated the world chess champion Garry",
           "Bobby Fischer won the 1972 World Chess Championship against Boris"]
lens = {text: logit_lens(text) for text in PROMPTS}
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)
for ax, text in zip(axes, PROMPTS):
    rows = lens[text]
    layers = [layer for layer, _, _ in rows]
    top = [p for _, _, p in rows]
    ax.barh(layers, top, color=COLORS["dec"], height=0.7)
    for layer, word, p in rows:
        ax.text(p + 0.02, layer, repr(word), va="center", fontsize=9, color=COLORS["ink"])
    ax.set_xlim(0, 1.45)
    ax.set_title("… " + " ".join(text.split()[-5:]), fontsize=10)
    ax.set_xlabel("probability of the top token")
axes[0].set_ylabel("after layer (0 = embeddings)")
axes[0].set_yticks(range(len(lens[PROMPTS[0]])))
axes[0].invert_yaxis()
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/04/es/output-04.png" alt="GPT-2 va cambiando de respuesta capa tras capa. Token más probable después de cada capa en dos prompts. A la izquierda, el de Deep Blue: «Garry» hasta la capa 7 y «Kas» desde la 8, con un «Chess» en la 9 y una probabilidad cercana a 1 al final. A la derecha, el de Bobby Fischer: «Boris» hasta la capa 6, «Johnson» de la 7 a la 10, «Chess» en la 11 y «Becker» en la 12, con una probabilidad de alrededor de 0,15" loading="lazy">

En el prompt de Deep Blue, las siete primeras capas se limitan a repetir la última palabra del prompt, *Garry*. Al principio de la pila el flujo es todavía, sobre todo, la entrada, y eso es lo que lee la lente. En la capa 8 pasa al primer puesto *Kas*, el comienzo de Kasparov, que vacila una vez y termina con plena seguridad.

El segundo prompt pregunta por el rival de Bobby Fischer en 1972, Boris Spassky. Las capas intermedias apuestan por *Johnson*, el Boris de la política británica; la última se decide, con poca convicción, por *Becker*, el tenista.

Spassky no encabeza la lista después de ninguna capa. El GPT-2 más pequeño no lo conoce, y la lente muestra cómo se equivoca, pasando de un Boris famoso a otro.

La lente tiene un sesgo. La LayerNorm final y la proyección al vocabulario aprendieron a leer la última capa, y aplicadas a las intermedias dan una conjetura peor que lo que esas capas ya saben. La *lente afinada* (tuned lens) lo corrige con una pequeña transformación afín, entrenada para cada capa<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Referencia 12: Belrose, N., Ostrovsky, I., McKinney, L., Furman, Z., Smith, L., Halawi, D., Biderman, S., &amp; Steinhardt, J. (2023). Eliciting latent predictions from transformers with the tuned lens. arXiv:2303.08112.">12</a>]</sup>.

En GPT-2 la lente sencilla basta para ver lo principal. La respuesta se construye poco a poco, y en el flujo residual se puede observar cómo ocurre. En la sección 11 leeremos ese mismo flujo con una sonda propia.

## 7. Un gigabyte de ajedrez
{: id="7-a-gigabyte-of-chess"}

Lichess, el servidor de ajedrez gratuito y de código abierto, publica mes a mes todas las partidas puntuadas que se juegan en él, con licencia CC0, es decir, sin ningún derecho reservado. En noviembre de 2026 la base de datos pasaba de 8,3 mil millones de partidas estándar, y desde abril de 2017 registra también el reloj de cada jugador<sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Referencia 13: Lichess (2026). Lichess open database. CC0.">13</a>]</sup>.

Hugging Face tiene una copia en archivos Parquet, ordenada por año y mes. El mes que usaremos, enero de 2025, está partido en 72 archivos de alrededor de un gigabyte, y con uno tenemos de sobra.

```python
LICHESS = "Lichess/standard-chess-games"
SHARD = "data/year=2025/month=01/train-00000-of-00072.parquet"
path = hf_hub_download(LICHESS, SHARD, repo_type="dataset")
lichess = pd.read_parquet(path, columns=["Event", "WhiteElo", "BlackElo", "movetext"])
if SMOKE:
    lichess = lichess.head(100_000)
print(f"{len(lichess):,} games")
print(lichess["movetext"][0][:240], "…")
```

<pre class="tfs-printed" markdown="0"><code>1,394,617 games
1. Nc3 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. e4 { [%clk 0:02:59] } 2... Bc5 { [%clk 0:02:59] } 3. Qh5 { [%clk 0:02:57] } 3... Nf6 { [%clk 0:02:58] } 4. Qxe5+ { [%clk 0:02:56] } 4... Be7 { [%clk 0:02:55] } 5. d3 { [%clk 0:02:55] } …</code></pre>

Cada jugada viene con el tiempo que le quedaba en el reloj al jugador, `{ [%clk 0:02:59] }`, y las de las negras repiten el número de la jugada como `1...`. Hay partidas de todas clases, desde las bullet, de un minuto, hasta las clásicas:

```python
# "Rated Blitz game", "Blitz swiss https://lichess.org/swiss/…" -> "Blitz"
SPEEDS = r"(UltraBullet|Bullet|Blitz|Rapid|Classical|Correspondence)"
kind = lichess["Event"].str.extract(SPEEDS)[0]
table(kind.value_counts().rename_axis("time control").reset_index(name="games"))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">time control</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">games</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Blitz</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">652,645</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Bullet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">505,274</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Rapid</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">212,558</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">UltraBullet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13,939</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Classical</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8,846</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Correspondence</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,355</td></tr></tbody></table></div>

En las partidas bullet el reloj decide tanto como las jugadas, y un modelo entrenado con ellas aprende los errores graves que se cometen con el tiempo casi agotado. Nos quedamos con las blitz, las rápidas y las clásicas en las que los dos jugadores tienen 1800 puntos o más.

Después quitamos los relojes y escribimos cada partida como hizo Adam Karvonen para su GPT ajedrecista<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Referencia 14: Karvonen, A. (2024). Emergent world models and latent variable estimation in chess-playing language models. COLM 2024.">14</a>]</sup>, con un `;` que marca el principio, los números pegados a las jugadas de las blancas y nada más.

```python
CLOCK = re.compile(r"\{[^}]*\}")  # { [%clk 0:02:59] } and the like
BLACK_NUMBER = re.compile(r"\d+\.\.\. ")  # "1... " before Black's moves
GLYPHS = re.compile(r"[?!]")  # annotations such as ?? and !?
NUMBER = re.compile(r"(\d+)\. ")  # "1. e4" -> "1.e4"
RESULT = re.compile(r" ?(1-0|0-1|1/2-1/2|\*)$")


def clean(movetext):
    text = CLOCK.sub("", movetext)
    text = BLACK_NUMBER.sub("", text)
    text = GLYPHS.sub("", text)
    text = NUMBER.sub(r"\1.", text)
    text = " ".join(text.split())  # one space between moves
    text = RESULT.sub("", text)
    return ";" + text


slow = kind.isin(["Blitz", "Rapid", "Classical"])
strong = (lichess["WhiteElo"] >= 1800) & (lichess["BlackElo"] >= 1800)
games = [clean(movetext) for movetext in lichess["movetext"][slow & strong]]
games = [game for game in games if game.count(" ") >= 10]  # at least five moves each
print(f"{len(games):,} games kept, e.g.\n{games[0][:200]} …")
```

<pre class="tfs-printed" markdown="0"><code>250,635 games kept, e.g.
;1.e4 c6 2.d4 d5 3.exd5 cxd5 4.Bd3 Nf6 5.h3 Nc6 6.c3 e5 7.dxe5 Nxe5 8.Be2 Bd6 9.Nf3 Nxf3+ 10.Bxf3 Be6 11.O-O Qc7 12.Nd2 Rd8 13.Nb3 h6 14.Nd4 O-O 15.Re1 a6 16.Rxe6 fxe6 17.Nxe6 Qa5 18.Nxf8 Rxf8 19.Be3  …</code></pre>

Todo el idioma de estas partidas cabe en unas pocas decenas de caracteres:

```python
VOCAB = sorted(set("".join(games)))
print(len(VOCAB), "characters:", "".join(VOCAB))
stoi = {char: i for i, char in enumerate(VOCAB)}
lengths = np.array([len(game) for game in games])
print(f"a game is {np.median(lengths):.0f} characters long in the median, "
      f"{np.percentile(lengths, 90):.0f} at the 90th percentile")
```

<pre class="tfs-printed" markdown="0"><code>32 characters:  #+-.0123456789;=BKNOQRabcdefghx
a game is 387 characters long in the median, 663 at the 90th percentile</code></pre>

Son treinta y dos: las columnas, de la `a` a la `h`; las filas, del `1` al `8`; las piezas, `K Q R B N`, que por sus nombres en inglés son rey, dama, torre, alfil y caballo; la `x` de las capturas; `+` y `#` para el jaque y el mate; `O-O` para el enroque; `=` para la coronación; las cifras de los números de jugada, el punto, el espacio y el `;`.

A un modelo que lee este alfabeto nadie le dice qué es un caballo. Ve una `N` seguida de una casilla, una y otra vez, en los sitios adonde fueron los caballos.

Apartamos 4000 partidas para la prueba y juntamos las demás en una sola secuencia larga de identificadores de caracteres. Un ejemplo de entrenamiento es una ventana de esa secuencia que empieza donde empieza una partida.

```python
CONTEXT = 512  # characters the model reads at once: most games fit
rng = np.random.default_rng(SEED)
order = rng.permutation(len(games))
test_games = [games[i] for i in order[:4000]]
train_games = [games[i] for i in order[4000:]]

lookup = np.zeros(128, dtype=np.uint8)
for char, i in stoi.items():
    lookup[ord(char)] = i
stream = lookup[np.frombuffer("".join(train_games).encode("ascii"), dtype=np.uint8)]
stream = torch.from_numpy(stream.astype(np.int64))
starts = np.flatnonzero(stream.numpy() == stoi[";"])
starts = starts[starts + CONTEXT + 1 <= len(stream)]  # every window must fit in the stream
print(f"{len(train_games):,} training games, {len(stream) / 1e6:.0f} million characters; "
      f"{len(test_games):,} held out")
```

<pre class="tfs-printed" markdown="0"><code>246,635 training games, 102 million characters; 4,000 held out</code></pre>

## 8. GPT-2 ante el tablero
{: id="8-gpt-2-at-the-chessboard"}

La notación del ajedrez está por toda la web, en crónicas de partidas, foros y archivos PGN, así que GPT-2 habrá leído algo. En una posición corriente hay «del orden de 30 jugadas legales», según calculó Claude Shannon en 1950, entre los miles de cadenas de caracteres que parecen una jugada. ¿Con qué frecuencia acierta GPT-2 con una de las legales?

Una parte del problema se ve antes de ejecutar el modelo. El tokenizador de GPT-2 se hizo para prosa inglesa, y corta la notación en trozos que no coinciden con las jugadas:

```python
LINE = "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7"
pieces = [tokenizer.decode([i]) for i in tokenizer(LINE)["input_ids"]]
token_chips([pieces], labels=["GPT-2 tokens"], max_width=640)
plt.show()
print(f"10 moves, {len(pieces)} tokens")
```

<img class="tfs-output" src="/assets/posts/arch/04/es/output-05.png" alt="El tokenizador de GPT-2 despedaza la notación. Diez jugadas de la apertura española partidas en 35 tokens: Nf3 queda en tres trozos, N, f y 3, y Ba4 en dos, Ba y 4" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>10 moves, 35 tokens</code></pre>

Para examinar a un jugador, sea un programa de ajedrez o un modelo de lenguaje, sacamos posiciones de las partidas apartadas. Cortamos la partida en una jugada elegida al azar, le damos como prompt lo jugado hasta ahí y le preguntamos qué viene después. `python-chess` repite las jugadas y juzga la respuesta. Las mismas posiciones servirán luego para nuestro modelo, escritas en su formato.

```python
def moves_of(game):
    return [word.split(".")[-1] for word in game[1:].split(" ")]  # "12.Nf3" -> "Nf3"


def prompt_for(moves, upto, spaced):
    # the game before move number `upto` (counted from 0), ready for that move
    text = ""
    for i in range(upto):
        if i % 2 == 0:
            text += f"{i // 2 + 1}." + (" " if spaced else "")
        text += moves[i] + " "
    if upto % 2 == 0:  # White to move: the move number comes first
        text += f"{upto // 2 + 1}."
    return text


def test_positions(games, n, seed):
    rng = random.Random(seed)
    positions = []
    for game in games:
        moves = moves_of(game)
        upto = rng.randrange(1, min(len(moves), 70))
        if len(prompt_for(moves, upto, spaced=False)) > CONTEXT - 10:
            continue  # longer than our model's context
        board = chess.Board()
        for move in moves[:upto]:
            board.push_san(move)
        positions.append({"moves": moves, "upto": upto, "board": board,
                          "played": moves[upto]})
        if len(positions) == n:
            break
    return positions


positions = test_positions(test_games, 100 if SMOKE else 1000, SEED)
example = positions[0]
moves, upto = example["moves"], example["upto"]
print("GPT-2 gets:    ", repr(prompt_for(moves, upto, spaced=True).rstrip()))
print("our model gets:", repr(";" + prompt_for(moves, upto, spaced=False)))
print("the player played:", example["played"])
```

<pre class="tfs-printed" markdown="0"><code>GPT-2 gets:     &#x27;1. d4 Nf6 2. c4 e6 3. Nf3 d5 4. Bg5 Bb4+ 5. Nbd2 dxc4 6. Qa4+ Nc6 7. a3 Bxd2+ 8. Nxd2 Qxd4 9. Nxc4 O-O 10. Rd1 Qc5 11. Bxf6&#x27;
our model gets: &#x27;;1.d4 Nf6 2.c4 e6 3.Nf3 d5 4.Bg5 Bb4+ 5.Nbd2 dxc4 6.Qa4+ Nc6 7.a3 Bxd2+ 8.Nxd2 Qxd4 9.Nxc4 O-O 10.Rd1 Qc5 11.Bxf6 &#x27;
the player played: gxf6</code></pre>

Una jugada puede fallar de varias maneras, y `python-chess` las distingue. La respuesta puede no ser siquiera una jugada. Puede ser una jugada que ninguna pieza es capaz de hacer, como un caballo que va a una casilla a la que no llega o un peón que atraviesa otra pieza. Puede ser una jugada que la pieza haría si el rey no estuviera en jaque o si ella misma no estuviera clavada; los programadores de ajedrez llaman *pseudolegales* a esas jugadas. Y puede ser ambigua, cuando vale para dos piezas a la vez.

```python
def judge(board, move):
    try:
        board.parse_san(move)
        return "legal"
    except chess.InvalidMoveError:
        return "not a move"
    except chess.AmbiguousMoveError:
        return "ambiguous"
    except chess.IllegalMoveError:
        pass
    pseudo_legal = {board.san(m).rstrip("+#") for m in board.pseudo_legal_moves}
    if move.rstrip("+#") in pseudo_legal:
        return "leaves the king in check"
    return "no piece can do that"


def score(make_move, positions):
    verdicts, same_as_player = [], 0
    for position in positions:
        move = make_move(position)
        verdicts.append(judge(position["board"], move))
        same_as_player += move.rstrip("+#") == position["played"].rstrip("+#")
    shares = {}
    for verdict, count in Counter(verdicts).items():
        shares[verdict] = count / len(positions)
    return shares, same_as_player / len(positions)


@torch.no_grad()
def gpt2_move(position):
    prompt = prompt_for(position["moves"], position["upto"], spaced=True).rstrip()
    ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
    continuation = tokenizer.decode(generate(gpt2, ids, 5)[0, ids.shape[1]:])
    words = continuation.split()
    return words[0] if words else ""


gpt2_shares, gpt2_same = score(gpt2_move, positions)
print(f"GPT-2: {gpt2_shares.get('legal', 0.0):.1%} legal moves, "
      f"{gpt2_same:.1%} the same move as the player")
table(pd.DataFrame({"verdict": list(gpt2_shares), "share": list(gpt2_shares.values())}))
```

<pre class="tfs-printed" markdown="0"><code>GPT-2: 27.8% legal moves, 3.2% the same move as the player</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">verdict</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">share</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no piece can do that</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.68</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">legal</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.28</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">leaves the king in check</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">not a move</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.02</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ambiguous</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td></tr></tbody></table></div>

GPT-2 escribe casi siempre algo con forma de jugada, y solo un 2% de sus respuestas no lo parece. Pero el 68% son jugadas que ninguna pieza del tablero puede hacer, y apenas el 28% son legales. Ha aprendido la notación, pero no el juego.

## 9. Un GPT que solo ha leído ajedrez
{: id="9-a-gpt-that-has-read-nothing-but-chess"}

Tomemos la misma clase `GPT`, con un vocabulario de 32 caracteres y un cuerpo más pequeño, de 8 capas, 512 de ancho, 8 cabezas y un contexto de 512 caracteres. Salvo en el contexto, tiene el tamaño del modelo pequeño de Karvonen, y eso nos será muy útil.

Lo inicializamos como se inicializó GPT-2. Los pesos salen de una distribución normal con desviación estándar de 0,02, y las dos matrices de cada capa que escriben en el flujo residual se multiplican además por $$1/\sqrt{2L}$$, para que al principio el flujo no crezca con la profundidad.

```python
chess_config = {"vocab_size": len(VOCAB), "n_positions": CONTEXT, "n_embd": 512,
                "n_head": 8, "n_layer": 8, "layer_norm_epsilon": 1e-5,
                "activation_function": "gelu_new"}


def init_like_gpt2(model, layers):
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.bias)
    for block in model.blocks:  # the two matrices that add to the residual stream
        nn.init.normal_(block.attention.out.weight, std=0.02 / math.sqrt(2 * layers))
        nn.init.normal_(block.down.weight, std=0.02 / math.sqrt(2 * layers))


torch.manual_seed(SEED)
chess_gpt = GPT(chess_config)
init_like_gpt2(chess_gpt, chess_config["n_layer"])
chess_gpt = chess_gpt.to(device)
print(f"{sum(p.numel() for p in chess_gpt.parameters()) / 1e6:.1f} million parameters")
```

<pre class="tfs-printed" markdown="0"><code>25.5 million parameters</code></pre>

El bucle de entrenamiento es el del primer curso, con los ajustes habituales en los modelos del estilo de GPT-2: AdamW con $$\beta_2 = 0{,}95$$ y decaimiento de los pesos (weight decay) de 0,1, solo en las matrices; un calentamiento corto y una tasa de aprendizaje que baja siguiendo un coseno; gradientes recortados a norma 1. La T4 calcula deprisa con números de 16 bits, así que la pasada hacia adelante se hace bajo `autocast`, y un `GradScaler` impide que en ese formato los gradientes pequeños se redondeen a cero. `torch.compile` convierte el modelo en operaciones de GPU fusionadas para el entrenamiento; la generación y las pruebas usan el modelo sin compilar. Cada pocos minutos paramos y lo probamos en 200 posiciones apartadas, con la función `chess_move`, que está al principio de la celda.

```python
@torch.no_grad()
def chess_move(model, position, generator=None):
    prompt = ";" + prompt_for(position["moves"], position["upto"], spaced=False)
    ids = torch.tensor([[stoi[char] for char in prompt]], device=device)
    caches = [{} for _ in model.blocks]
    move = ""
    for _ in range(8):  # the longest move, "exd8=Q+", has 7 characters
        logits = model(ids, caches)[0, -1].float()
        if generator is None:
            char = logits.argmax().item()
        else:
            char = torch.multinomial(logits.softmax(dim=-1), 1, generator=generator).item()
        if VOCAB[char] == " ":
            break
        move += VOCAB[char]
        ids = torch.tensor([[char]], device=device)
    return move


def windows(rng, size):
    picked = starts[rng.integers(0, len(starts), size)]
    rows = torch.stack([stream[s:s + CONTEXT + 1] for s in picked]).to(device)
    return rows[:, :-1], rows[:, 1:]  # inputs, and the same characters shifted by one


BATCH, PEAK_LR, WARMUP = 64, 1e-3, 300
STEPS = 30 if SMOKE else 3400
EVAL_EVERY = 10 if SMOKE else 500


def learning_rate(step):
    if step < WARMUP:
        return PEAK_LR * (step + 1) / WARMUP
    progress = (step - WARMUP) / max(1, STEPS - WARMUP)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return PEAK_LR * (0.1 + 0.9 * cosine)  # down to a tenth of the peak


matrices = [p for p in chess_gpt.parameters() if p.dim() == 2]
others = [p for p in chess_gpt.parameters() if p.dim() < 2]
groups = [{"params": matrices, "weight_decay": 0.1},
          {"params": others, "weight_decay": 0.0}]
optimizer = torch.optim.AdamW(groups, lr=PEAK_LR, betas=(0.9, 0.95))
scaler = torch.amp.GradScaler(enabled=device == "cuda")
# the compiler fuses the training passes into fewer GPU kernels; the first steps wait for it
compiled = torch.compile(chess_gpt) if device == "cuda" else chess_gpt
quick_test = positions[:200]

rng = np.random.default_rng(SEED)
curve = []
start = time.time()
for step in range(STEPS):
    for group in optimizer.param_groups:
        group["lr"] = learning_rate(step)
    inputs, targets = windows(rng, BATCH)
    with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        logits = compiled(inputs)
    loss = F.cross_entropy(logits.float().view(-1, len(VOCAB)), targets.reshape(-1))
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(chess_gpt.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    if (step + 1) % EVAL_EVERY == 0 or step + 1 == STEPS:
        chess_gpt.eval()
        shares, _ = score(lambda position: chess_move(chess_gpt, position), quick_test)
        chess_gpt.train()
        minutes = (time.time() - start) / 60
        curve.append({"step": step + 1, "minutes": minutes, "loss": loss.item(),
                      "legal": shares.get("legal", 0.0)})
        print(f"step {step + 1:5d}  {minutes:5.1f} min  loss {loss.item():.3f}  "
              f"legal moves {shares.get('legal', 0.0):.1%}")
chess_gpt = chess_gpt.eval()
```

<pre class="tfs-printed" markdown="0"><code>step   500    4.3 min  loss 0.789  legal moves 52.5%
step  1000    8.2 min  loss 0.611  legal moves 75.0%
step  1500   12.1 min  loss 0.559  legal moves 84.5%
step  2000   16.0 min  loss 0.530  legal moves 87.5%
step  2500   19.8 min  loss 0.482  legal moves 91.0%
step  3000   23.7 min  loss 0.460  legal moves 91.5%
step  3400   26.9 min  loss 0.447  legal moves 92.0%</code></pre>

En veinticinco minutos el modelo ha leído 111 millones de caracteres, más o menos una pasada completa por las partidas de entrenamiento. A los cuatro minutos ya encuentra una jugada legal en la mitad de las posiciones, muy por encima de GPT-2; a los veinte se estabiliza alrededor de nueve de cada diez. Nadie le ha contado qué es un caballo.

```python
curve = pd.DataFrame(curve)
fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.0))
left.plot(curve["minutes"], curve["loss"], color=COLORS["dec"], marker="o", markersize=3)
left.set_xlabel("minutes of training")
left.set_ylabel("loss per character")
right.plot(curve["minutes"], curve["legal"], color=COLORS["dec"], marker="o", markersize=3,
           label="our chess GPT")
right.axhline(gpt2_shares.get("legal", 0.0), color=COLORS["line"], linestyle="--",
              label="GPT-2")
right.set_xlabel("minutes of training")
right.set_ylabel("legal moves, 200 positions")
right.set_ylim(0, 1)
right.legend(frameon=False, loc="lower right")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/04/es/output-06.png" alt="A los cuatro minutos de entrenamiento nuestro GPT ya supera a GPT-2. A la izquierda, la pérdida por carácter baja de 0,79 a 0,45 en 27 minutos; a la derecha, la proporción de jugadas legales en 200 posiciones sube de 0,52 a 0,92, y la línea discontinua marca el 0,28 de GPT-2" loading="lazy">

## 10. ¿Juega al ajedrez?
{: id="10-does-it-play-chess"}

Hagámosle ahora el examen completo, con las mismas 1000 posiciones que a GPT-2, escritas esta vez en el formato de nuestro modelo:

```python
chess_shares, chess_same = score(lambda p: chess_move(chess_gpt, p), positions)
print(f"our chess GPT: {chess_shares.get('legal', 0.0):.1%} legal moves, "
      f"{chess_same:.1%} the same move as the player")
```

<pre class="tfs-printed" markdown="0"><code>our chess GPT: 89.5% legal moves, 32.5% the same move as the player</code></pre>

Nueve de cada diez jugadas son legales, y una de cada tres es justo la que hizo el jugador humano, en posiciones con unas treinta opciones legales. Además de las reglas, el modelo ha aprendido cómo les gusta mover a los jugadores de 1800 puntos.

¿Qué se ganaría con más entrenamiento? Karvonen publicó los modelos de su artículo en el Hub de Hugging Face, con licencia MIT, y el de 8 capas tiene la misma forma que el nuestro, 512 de ancho, 8 cabezas y los mismos 32 caracteres, con un contexto el doble de largo.

Lo entrenó con [nanoGPT](https://github.com/karpathy/nanoGPT) y 16 millones de partidas de Lichess, y tardó 72 horas en una sola GPU, una RTX 3090. Nuestra clase puede ejecutarlo después de otro trasplante de pesos.

Se diferencia del checkpoint de GPT-2 en tres cosas. Las capas lineales de nanoGPT son `nn.Linear`, así que no hay nada que trasponer. No tienen términos de sesgo, de modo que ponemos a cero los nuestros, y la función que se calcula es la misma. Y nanoGPT usa la GELU exacta, cosa que se indica en la configuración.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

El archivo es un checkpoint de PyTorch, o sea, un pickle, y al abrir un pickle se puede ejecutar cualquier código que lleve dentro. Con `weights_only=True`, `torch.load` rechaza todo lo que no sean tensores y valores sencillos. Nunca cargue sin esa opción un checkpoint bajado de internet.
</div>

```python
path = hf_hub_download("adamkarvonen/chess_llms", "lichess_8layers_ckpt_no_optimizer.pt")
checkpoint = torch.load(path, map_location="cpu", weights_only=True)
args = checkpoint["model_args"]
print(args)
seen = checkpoint["iter_num"] * checkpoint["config"]["batch_size"] * args["block_size"]
print(f"characters seen in training: {seen / 1e9:.0f} billion; "
      f"ours: {STEPS * BATCH * CONTEXT / 1e6:.0f} million")

assert "".join(VOCAB) == " #+-.0123456789;=BKNOQRabcdefghx"  # his alphabet, in his order
karvonen_config = {"vocab_size": args["vocab_size"], "n_positions": args["block_size"],
                   "n_embd": args["n_embd"], "n_head": args["n_head"],
                   "n_layer": args["n_layer"], "layer_norm_epsilon": 1e-5,
                   "activation_function": "gelu"}  # the exact GELU
weights = checkpoint["model"]
karvonen = GPT(karvonen_config)
state = karvonen.state_dict()
zeroed = 0
for ours, theirs in openai_names(karvonen_config).items():
    key = "_orig_mod.transformer." + theirs  # torch.compile added "_orig_mod."
    if key in weights:
        state[ours] = weights[key]
    else:  # trained without biases: a zero bias is the same thing
        state[ours] = torch.zeros_like(state[ours])
        zeroed += 1
karvonen.load_state_dict(state, strict=True)
karvonen = karvonen.to(device).eval()
output_layer = weights["_orig_mod.lm_head.weight"]
tied = torch.equal(output_layer, weights["_orig_mod.transformer.wte.weight"])
print(f"{len(weights)} tensors in the file; {zeroed} biases of ours set to zero; "
      f"output layer tied to the embeddings: {tied}")
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;n_layer&#x27;: 8, &#x27;n_head&#x27;: 8, &#x27;n_embd&#x27;: 512, &#x27;block_size&#x27;: 1023, &#x27;bias&#x27;: False, &#x27;vocab_size&#x27;: 32, &#x27;dropout&#x27;: 0.0}
characters seen in training: 61 billion; ours: 111 million
52 tensors in the file; 49 biases of ours set to zero; output layer tied to the embeddings: True</code></pre>

El mismo examen para los tres:

```python
karvonen_shares, karvonen_same = score(lambda p: chess_move(karvonen, p), positions)
verdicts = ["legal", "leaves the king in check", "no piece can do that", "ambiguous",
            "not a move"]
by_model = {"GPT-2, 124M": gpt2_shares, "ours, 25 minutes": chess_shares,
            "Karvonen's, 72 hours": karvonen_shares}
comparison = pd.DataFrame({"verdict": verdicts})
for name, shares in by_model.items():
    comparison[name] = [shares.get(verdict, 0.0) for verdict in verdicts]
display(table(comparison, digits=3))
print(f"the move the player actually made: GPT-2 {gpt2_same:.1%}, ours {chess_same:.1%}, "
      f"Karvonen's {karvonen_same:.1%}")
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">verdict</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">GPT-2, 124M</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ours, 25 minutes</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Karvonen&#x27;s, 72 hours</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">legal</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.278</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.895</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.996</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">leaves the king in check</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.014</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.009</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.001</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no piece can do that</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.682</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.088</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.002</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ambiguous</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.005</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.008</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">not a move</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.021</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.001</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>the move the player actually made: GPT-2 3.2%, ours 32.5%, Karvonen&#x27;s 52.1%</code></pre>

El modelo de Karvonen hace una jugada legal en el 99,6% de las posiciones, y en más de la mitad elige la misma que el jugador. El nuestro, con la misma arquitectura y 550 veces menos entrenamiento, hace una jugada legal el 89,5% de las veces, y más de ocho de cada diez de sus errores son jugadas que ninguna pieza puede hacer. Domina la notación, pero le falta el tablero.

<p class="takeaway" markdown="1">Con los mismos 25 millones de parámetros y 550 veces más entrenamiento, las jugadas legales pasan de nueve de cada diez a todas salvo unas pocas de cada mil.</p>

Hacer una jugada legal en una posición de una partida humana es una cosa. Jugar una partida entera es más difícil, porque la posición que el modelo tiene que entender la han ido construyendo sus propias jugadas. Los dos modelos jugarán con blancas contra un rival que elige al azar entre las jugadas legales.

Cuando un modelo propone una jugada ilegal, tiene cuatro intentos más, con muestreo en lugar de decodificación voraz; al quinto fallo pierde la partida. Si la partida deja de caber en el contexto del modelo, se interrumpe y cuenta como inacabada, igual que si llega a 150 medias jugadas (una media jugada es la de un solo bando).

```python
def play_against_random(model, seed, max_moves=150):
    rng = random.Random(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    limit = model.positions.num_embeddings  # the model's context
    board = chess.Board()
    moves, illegal = [], 0
    while not board.is_game_over() and len(moves) < max_moves:
        if board.turn == chess.WHITE:
            if len(prompt_for(moves, len(moves), spaced=False)) > limit - 10:
                return "unfinished", moves, illegal
            position = {"moves": moves, "upto": len(moves)}
            move = None
            for attempt in range(5):
                candidate = chess_move(model, position, generator if attempt > 0 else None)
                if judge(board, candidate) == "legal":
                    move = candidate
                    break
                illegal += 1
            if move is None:
                return "forfeit", moves, illegal
        else:
            move = board.san(rng.choice(list(board.legal_moves)))
        move = board.san(board.parse_san(move))  # the standard spelling, + where it checks
        board.push_san(move)
        moves.append(move)
    if not board.is_game_over():
        return "unfinished", moves, illegal
    return board.result(), moves, illegal


played = []
for name, model in [("ours, 25 minutes", chess_gpt), ("Karvonen's, 72 hours", karvonen)]:
    for seed in range(10 if SMOKE else 100):
        result, moves, illegal = play_against_random(model, seed)
        played.append({"model": name, "result": result, "half-moves": len(moves),
                       "illegal tries": illegal, "game": moves})
played = pd.DataFrame(played)
outcomes = pd.crosstab(played["model"], played["result"])
outcomes["illegal tries per game"] = played.groupby("model")["illegal tries"].mean()
table(outcomes.reset_index())
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">1-0</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">1/2-1/2</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">forfeit</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">unfinished</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">illegal tries per game</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Karvonen&#x27;s, 72 hours</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">74</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ours, 25 minutes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13.95</td></tr></tbody></table></div>

Aquí la diferencia se vuelve un abismo. El modelo de Karvonen le da mate al rival en 74 partidas de 100 y hace tablas en 18. El nuestro pierde cerca de la mitad de las suyas por cinco jugadas ilegales seguidas, y casi todas las demás dejan de caber en su contexto antes de que gane alguien.

La causa probable es el rival. Quien mueve al azar construye posiciones que ningún humano de 1800 puntos consentiría, con piezas indefensas y reyes que pasean por el tablero, y nuestro modelo no ha visto nunca nada parecido. Su 89,5% en posiciones humanas se debía en buena parte a las costumbres de las partidas humanas.

El de Karvonen ha leído 61 mil millones de caracteres, suficientes para no desorientarse cuando la partida se aleja de lo conocido. Carlini observó que a gpt-3.5-turbo-instruct sí le pasa. Si a la misma posición se llega por una secuencia de jugadas inverosímil, «¡juega la mitad de bien!».

Esta fue la victoria más corta, y así quedó el tablero:

```python
# White in capitals, Black in small letters; class 0 is an empty square
PIECES = "PNBRQKpnbrqk"


def board_classes(board):
    classes = np.zeros(64, dtype=np.int64)  # square 0 is a1, 7 is h1, 63 is h8
    for square, piece in board.piece_map().items():
        classes[square] = 1 + PIECES.index(piece.symbol())
    return classes


def draw_board(ax, classes, title, truth=None):
    for square in range(64):
        file, rank = square % 8, square // 8
        light = (file + rank) % 2 == 1
        color = COLORS["card"] if light else COLORS["grid"]
        ax.add_patch(plt.Rectangle((file, rank), 1, 1, color=color))
        if truth is not None and classes[square] != truth[square]:
            ax.add_patch(plt.Rectangle((file + 0.04, rank + 0.04), 0.92, 0.92, fill=False,
                                       edgecolor=COLORS["dec"], linewidth=2))
        if classes[square] > 0:
            piece = PIECES[classes[square] - 1]
            ax.text(file + 0.5, rank + 0.47, piece, ha="center", va="center", fontsize=13,
                    weight="bold", family="monospace",
                    color=COLORS["ink"] if piece.isupper() else COLORS["muted"])
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 8)
    ax.set_xticks(np.arange(8) + 0.5, list("abcdefgh"))
    ax.set_yticks(np.arange(8) + 0.5, range(1, 9))
    ax.tick_params(length=0)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_title(title, fontsize=10)


wins = played[played["result"] == "1-0"]
if len(wins):
    shortest = wins.loc[wins["half-moves"].idxmin()]
    game = shortest["game"]
    print(shortest["model"] + ":", prompt_for(game, len(game), spaced=True).strip())
    board = chess.Board()
    for move in game:
        board.push_san(move)
    fig, ax = plt.subplots(figsize=(3.2, 3.4))
    draw_board(ax, board_classes(board), f"after {len(game)} half-moves: checkmate")
    plt.show()
```

<pre class="tfs-printed" markdown="0"><code>Karvonen&#x27;s, 72 hours: 1. e4 f5 2. exf5 a6 3. Qh5+ g6 4. fxg6 Nc6 5. g7#</code></pre>

<img class="tfs-output" src="/assets/posts/arch/04/es/output-07.png" alt="Mate en cinco jugadas. El tablero después de 9 medias jugadas, con las blancas en mayúsculas y las negras en minúsculas: el peón blanco ha llegado a g7 y ha abierto la línea por la que la dama, desde h5, da jaque al rey negro de e8" loading="lazy">

## 11. ¿Dónde está el tablero?
{: id="11-where-is-the-board"}

El modelo escribe jugadas legales la mayor parte de las veces, y que una jugada sea legal depende de dónde está cada pieza. Nada en la entrada se lo indica. El texto enumera jugadas, y una casilla solo se nombra cuando una pieza va a ella.

Para acertar con `Nc6` después de veinte jugadas, el modelo tiene que haber llevado la cuenta de dónde está cada caballo y qué casillas quedan libres. ¿Guarda un tablero en algún sitio, o ha encontrado otro truco?

La pregunta tiene su historia. En 2022 Kenneth Li y sus colegas entrenaron un GPT de 8 capas con jugadas de Othello, un juego que se escribe con «un vocabulario de 60 palabras», y se preguntaron si llevaba el tablero dentro<sup class="cite">[<a href="#ref-15" id="cite-15" data-ref="15" aria-label="Referencia 15: Li, K., Hopkins, A. K., Bau, D., Viégas, F., Pfister, H., &amp; Wattenberg, M. (2023). Emergent world representations: exploring a sequence model trained on a synthetic task. ICLR 2023.">15</a>]</sup>.

Las sondas lineales fracasaron. Su tasa de error no bajaba nunca del 20%, y el artículo concluyó que el tablero estaba ahí, pero en forma no lineal.

Un año después Neel Nanda y sus colegas descubrieron que el tablero sí era lineal si se hacía la pregunta adecuada. El modelo no guarda de qué color es la ficha de cada casilla; guarda de quién es, «en relación con el jugador al que le toca en cada momento (MÍA, TUYA, VACÍA)», y una sonda lineal que pregunta eso acierta el 99,6%<sup class="cite">[<a href="#ref-16" id="cite-16" data-ref="16" aria-label="Referencia 16: Nanda, N., Lee, A., &amp; Wattenberg, M. (2023). Emergent linear representations in world models of self-supervised sequence models. BlackboxNLP 2023.">16</a>]</sup>.

Adam Karvonen hizo después lo mismo con el ajedrez. En su modelo de 8 capas, como el nuestro pero entrenado durante 72 horas con 16 millones de partidas de Lichess, la sonda leyó el tablero con un acierto del 99,1%<sup class="cite">[<a href="#ref-14" id="cite-17" data-ref="14" aria-label="Referencia 14: Karvonen, A. (2024). Emergent world models and latent variable estimation in chess-playing language models. COLM 2024.">14</a>]</sup>. El nuestro se ha entrenado 25 minutos.

Una *sonda lineal* es la manera más sencilla de preguntar. Se toma el flujo residual después de alguna capa, en un punto de la partida, que es un vector $$h \in \mathbb{R}^{512}$$, y se entrena una función lineal $$W h + b$$ para que prediga cuál de 13 cosas hay en cada una de las 64 casillas: nada, una de las seis piezas blancas o una de las seis negras.

Si una función lineal puede leer el tablero en el flujo, el tablero está *ahí*, y en la forma más simple en que una red puede guardar algo, como direcciones de su espacio<sup class="cite">[<a href="#ref-17" id="cite-18" data-ref="17" aria-label="Referencia 17: Alain, G., &amp; Bengio, Y. (2016). Understanding intermediate layers using linear classifier probes. arXiv:1610.01644.">17</a>]</sup>. La sonda se entrena con los estados del modelo congelado; los pesos del modelo no cambian.

Leemos el flujo en el carácter «.» que sigue a cada número de jugada, cuando les toca mover a las blancas, en partidas que el modelo no vio durante el entrenamiento.

En ese momento «mía» siempre quiere decir blanca, y las dos maneras de etiquetar el tablero coinciden. Como control, entrenamos otra sonda igual con un modelo de la misma arquitectura, pero sin entrenar. Lo que esa sonda consiga leer vendrá de la propia entrada.

```python
@torch.no_grad()
def residual_states(model, games):
    features = [[] for _ in range(len(model.blocks) + 1)]
    labels = []
    for game in games:
        board = chess.Board()
        text, dots, boards = ";", [], []
        for i, move in enumerate(moves_of(game)):
            if i % 2 == 0:
                text += f"{i // 2 + 1}."
                if len(text) > CONTEXT:
                    break
                dots.append(len(text) - 1)  # the dot: White is about to move
                boards.append(board_classes(board))
            text += move + " "
            board.push_san(move)
        ids = torch.tensor([[stoi[char] for char in text[:CONTEXT]]], device=device)
        _, states = model(ids, keep_states=True)
        for layer, state in enumerate(states):
            features[layer].append(state[0, dots].float().cpu())
        labels.append(torch.from_numpy(np.stack(boards)))
    return [torch.cat(layer) for layer in features], torch.cat(labels)


def train_probe(features, labels, epochs=12):
    mean, std = features.mean(dim=0), features.std(dim=0) + 1e-5  # standardised features
    x, y = ((features - mean) / std).to(device), labels.to(device)
    probe = nn.Linear(features.shape[1], 64 * 13).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=0.01)
    for _ in range(epochs):
        for batch in torch.randperm(len(x), device=device).split(1024):
            logits = probe(x[batch]).view(-1, 13)
            loss = F.cross_entropy(logits, y[batch].view(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    def read(h):
        logits = probe(((h - mean) / std).to(device)).view(-1, 64, 13)
        return logits.argmax(dim=-1).cpu()
    return read


def probe_scores(read, features, labels):
    with torch.no_grad():
        predicted = read(features)
    correct = predicted == labels
    return {"all squares": correct.float().mean().item(),
            "occupied squares": correct[labels > 0].float().mean().item(),
            "whole board right": correct.all(dim=1).float().mean().item()}


probe_train, probe_test = test_games[:400 if SMOKE else 3000], test_games[3000:3600]
if SMOKE:
    probe_test = test_games[400:480]
torch.manual_seed(SEED)
untrained = GPT(chess_config)
init_like_gpt2(untrained, chess_config["n_layer"])
untrained = untrained.to(device).eval()

MODELS = {"untrained": untrained, "ours, 25 minutes": chess_gpt,
          "Karvonen's, 72 hours": karvonen}
rows, readers, test_features = [], {}, {}
for name, model in MODELS.items():
    train_x, train_y = residual_states(model, probe_train)
    test_x, test_y = residual_states(model, probe_test)
    for layer in range(len(train_x)):
        read = train_probe(train_x[layer], train_y)
        readers[name, layer] = read
        scores = probe_scores(read, test_x[layer], test_y)
        rows.append({"model": name, "layer": layer, **scores})
    test_features[name] = test_x
probes = pd.DataFrame(rows)
print(f"{len(train_y):,} positions to train each probe, {len(test_y):,} to test it")
```

<pre class="tfs-printed" markdown="0"><code>103,308 positions to train each probe, 20,693 to test it</code></pre>

Esto es lo que cada capa deja ver del tablero en las casillas ocupadas. Las vacías son fáciles, porque la mayor parte del tablero está vacía la mayor parte del tiempo:

```python
fig, ax = plt.subplots(figsize=(6.4, 3.4))
styles = {"untrained": COLORS["line"], "ours, 25 minutes": COLORS["data"],
          "Karvonen's, 72 hours": COLORS["dec"]}
for name, color in styles.items():
    part = probes[probes["model"] == name]
    ax.plot(part["layer"], part["occupied squares"], marker="o", color=color, label=name)
ax.set_xlabel("residual stream after layer (0 = embeddings)")
ax.set_ylabel("probe accuracy, occupied squares")
ax.set_ylim(0, 1)
ax.legend(frameon=False, loc="lower right")
plt.show()
best_rows = probes.loc[probes.groupby("model")["occupied squares"].idxmax()]
table(best_rows.set_index("model").loc[list(MODELS)].reset_index(), digits=3)
```

<img class="tfs-output" src="/assets/posts/arch/04/es/output-08.png" alt="En el modelo de Karvonen el tablero se lee casi entero después de la capa 6. Acierto de la sonda en las casillas ocupadas, capa por capa: con el modelo sin entrenar se queda en 0,52; con el nuestro, de 25 minutos, sube hasta 0,69 en la capa 8; con el de Karvonen, de 72 horas, llega a 0,97 en la 6 y luego baja un poco" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">layer</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">all squares</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">occupied squares</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">whole board right</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.769</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.523</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.055</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ours, 25 minutes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.842</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.691</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.113</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Karvonen&#x27;s, 72 hours</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.984</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.972</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.523</td></tr></tbody></table></div>

El modelo sin entrenar marca el nivel mínimo. Alrededor de la mitad de las casillas ocupadas se puede leer en el flujo de cualquier red, porque la entrada ya revela mucho. Una pieza que no se ha movido está donde empezó, y la última jugada dice adónde ha ido una de ellas.

El modelo de Karvonen supera con mucho ese mínimo hacia la mitad de la pila. Después de la capa 6 la sonda lee el 97,2% de las casillas ocupadas, el 98,4% de todas y, en el 52% de las posiciones, el tablero entero sin un solo error. En las dos últimas capas el acierto baja un poco, mientras el tablero se convierte en la jugada siguiente.

En el artículo de Karvonen, el modelo de 8 capas alcanza el acierto máximo en esa misma capa 6.

En nuestro modelo, a los 25 minutos, se lee el 69% de las casillas ocupadas, y la curva todavía sube en la última capa. El tablero sigue en construcción. A ninguno de los dos modelos le pidió nadie un tablero. Les bastó con predecir el carácter siguiente de una partida para construirlo, y a nosotros nos basta una matriz para leerlo.

Esto es lo que ven las sondas en una posición de una partida apartada. A la izquierda, el tablero de verdad; al lado, el que se lee en el flujo residual de cada modelo entrenado, en la capa donde mejor lo guarda el de Karvonen. Las casillas en las que una sonda se equivoca van recuadradas.

```python
layer = int(best_rows.set_index("model").loc["Karvonen's, 72 hours", "layer"])
index = len(test_y) // 2
truth = test_y[index].numpy()
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6))
draw_board(axes[0], truth, "the real board")
for ax, name in zip(axes[1:], ["ours, 25 minutes", "Karvonen's, 72 hours"]):
    features = test_features[name][layer][index:index + 1]
    board_read = readers[name, layer](features)[0].numpy()
    draw_board(ax, board_read, f"{name}, layer {layer}", truth)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/04/es/output-09.png" alt="La sonda de nuestro modelo se equivoca en un solo peón. A la izquierda, el tablero real; en el centro, el que se lee en nuestro modelo después de la capa 6, con a4 y a2 recuadradas, porque sitúa todavía en a2 el peón que ya está en a4; a la derecha, el que se lee en el de Karvonen, sin errores" loading="lazy">

En el modelo de Karvonen esta posición se lee sin un fallo. En el nuestro se lee entera, salvo un peón, y el error es revelador. El peón pasó hace tiempo de a2 a a4, y nuestra sonda lo sigue encontrando en a2, su casilla del principio de la partida.

Un modelo que ha aprendido a medias a seguir el tablero se apoya en cómo suelen ser los tableros.

## 12. Para qué sirve hoy un GPT
{: id="12-where-gpt-is-the-right-tool-today"}

A GPT-2 le quedan hoy dos usos. Es el animal de laboratorio de la interpretabilidad, porque es abierto, cabe en cualquier máquina y está tan estudiado que los métodos nuevos suelen probarse primero con él, como ocurrió con la lente de logits.

Y es el decodificador de referencia, el que la gente reconstruye para entender cómo funcionan estos modelos, como acaba de hacer usted. Para escribir, contestar y seguir instrucciones, use un modelo abierto moderno; de lo que ha cambiado desde entonces trata la lección 6.

El diseño de solo decodificador, en cambio, está en todas partes. Así son todos los modelos de chat, y también los que escriben código o tratan las proteínas, la música o los clics como secuencias de tokens.

En el modelo de ajedrez se ve por qué se extendió tanto. Dele a un GPT una secuencia de símbolos con estructura, y aprenderá esa estructura con solo predecir el token siguiente. Aquí eran las reglas y el tablero, que nadie le escribió. También se ve el límite.

Predecir la próxima jugada de un jugador de 1800 puntos no es lo mismo que jugar bien. El gpt-3.5-turbo-instruct de Carlini contestó a una de las peores aperturas del ajedrez con esa misma apertura.

<blockquote class="pull" markdown="1">
Conviene recordar, de todos modos, que este modelo no juega para ganar. Juega para maximizar la verosimilitud del texto PGN que se le ha dado.

<cite>Nicholas Carlini, 2023</cite>
</blockquote>

DeepMind entrenó un Transformer de 270 millones de parámetros con las evaluaciones de posiciones del programa Stockfish, en lugar de jugadas humanas. Contra personas, el modelo llegó a 2895 puntos de blitz en Lichess sin calcular ninguna variante por adelantado<sup class="cite">[<a href="#ref-2" id="cite-19" data-ref="2" aria-label="Referencia 2: Ruoss, A., Delétang, G., Medapati, S., Grau-Moya, J., Wenliang, L. K., Catt, E., Reid, J., Lewis, C. A., Veness, J., &amp; Genewein, T. (2024). Amortized planning with large-scale transformers: a case study on chess. NeurIPS 2024.">2</a>]</sup>.

Cuando Kaggle y Google DeepMind organizaron, en agosto de 2025, un torneo de ajedrez entre los modelos de lenguaje más avanzados, o3 le ganó la final a Grok 4 por 4–0, y los organizadores escribieron que motores como Stockfish «ganarían sin ninguna duda a todos los modelos de frontera»<sup class="cite">[<a href="#ref-18" id="cite-20" data-ref="18" aria-label="Referencia 18: Google, 2025. blog.google.">18</a>]</sup>. Un modelo de lenguaje juega como juegan sus datos.

El pasaporte de GPT-2:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/04/es/passport-light.png" width="760" alt="Pasaporte de GPT-2. Publicado en febrero de 2019 por OpenAI, con el modelo completo en noviembre de 2019. Tipo: solo decodificador. Preentrenamiento: predicción del token siguiente en WebText, 40 GB de páginas web. Atención: causal, con 12 cabezas por capa en el modelo más pequeño. Posiciones: aprendidas, hasta 1024 tokens. Normalización: LayerNorm antes de cada subcapa y una más al final. Activación: GELU, en su aproximación con tanh. Vocabulario: BPE por bytes, 50 257 tokens, con la salida unida a los embeddings de entrada. Tamaños: 124, 355, 774 y 1500 millones de parámetros. Sirve para investigar la interpretabilidad, enseñar y tener un modelo de referencia pequeño. No sirve para consultar hechos, seguir instrucciones ni leer entradas largas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/04/es/passport-dark.png" width="760" alt="Pasaporte de GPT-2. Publicado en febrero de 2019 por OpenAI, con el modelo completo en noviembre de 2019. Tipo: solo decodificador. Preentrenamiento: predicción del token siguiente en WebText, 40 GB de páginas web. Atención: causal, con 12 cabezas por capa en el modelo más pequeño. Posiciones: aprendidas, hasta 1024 tokens. Normalización: LayerNorm antes de cada subcapa y una más al final. Activación: GELU, en su aproximación con tanh. Vocabulario: BPE por bytes, 50 257 tokens, con la salida unida a los embeddings de entrada. Tamaños: 124, 355, 774 y 1500 millones de parámetros. Sirve para investigar la interpretabilidad, enseñar y tener un modelo de referencia pequeño. No sirve para consultar hechos, seguir instrucciones ni leer entradas largas" loading="lazy">

## Fuentes
{: id="references"}

1. {:#ref-1} Carlini, N. (2023). [Playing chess with large language models](https://nicholas.carlini.com/writing/2023/chess-llm.html). <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Ruoss, A., Delétang, G., Medapati, S., Grau-Moya, J., Wenliang, L. K., Catt, E., Reid, J., Lewis, C. A., Veness, J., & Genewein, T. (2024). [Amortized planning with large-scale transformers: a case study on chess](https://arxiv.org/abs/2402.04494). *NeurIPS 2024*. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Dynomight (2024). [Something weird is happening with LLMs and chess](https://dynomight.net/chess/). <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Burns, C., Izmailov, P., Kirchner, J. H., Baker, B., Gao, L., Aschenbrenner, L., Chen, Y., Ecoffet, A., Joglekar, M., Leike, J., Sutskever, I., & Wu, J. (2023). [Weak-to-strong generalization: eliciting strong capabilities with weak supervision](https://arxiv.org/abs/2312.09390). arXiv:2312.09390. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Radford, A., Narasimhan, K., Salimans, T., & Sutskever, I. (2018). [Improving language understanding by generative pre-training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf). OpenAI. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} OpenAI, 2019. [openai.com](https://openai.com/index/better-language-models/). <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). OpenAI. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Brown, T. B., Mann, B., Ryder, N., Subbiah, M., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). *NeurIPS 2020*. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Xiong, R., Yang, Y., He, D., Zheng, K., Zheng, S., Xing, C., Zhang, H., Lan, Y., Wang, L., & Liu, T.-Y. (2020). [On layer normalization in the Transformer architecture](https://arxiv.org/abs/2002.04745). *ICML 2020*. <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Press, O., & Wolf, L. (2017). [Using the output embedding to improve language models](https://arxiv.org/abs/1608.05859). *EACL 2017*. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} nostalgebraist (2020). [interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens). LessWrong. <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Belrose, N., Ostrovsky, I., McKinney, L., Furman, Z., Smith, L., Halawi, D., Biderman, S., & Steinhardt, J. (2023). [Eliciting latent predictions from transformers with the tuned lens](https://arxiv.org/abs/2303.08112). arXiv:2303.08112. <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Lichess (2026). [Lichess open database](https://database.lichess.org/). CC0. <a class="ref-back" href="#cite-13" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Karvonen, A. (2024). [Emergent world models and latent variable estimation in chess-playing language models](https://arxiv.org/abs/2403.15498). *COLM 2024*. <a class="ref-back" href="#cite-14" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Li, K., Hopkins, A. K., Bau, D., Viégas, F., Pfister, H., & Wattenberg, M. (2023). [Emergent world representations: exploring a sequence model trained on a synthetic task](https://arxiv.org/abs/2210.13382). *ICLR 2023*. <a class="ref-back" href="#cite-15" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Nanda, N., Lee, A., & Wattenberg, M. (2023). [Emergent linear representations in world models of self-supervised sequence models](https://arxiv.org/abs/2309.00941). *BlackboxNLP 2023*. <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Alain, G., & Bengio, Y. (2016). [Understanding intermediate layers using linear classifier probes](https://arxiv.org/abs/1610.01644). arXiv:1610.01644. <a class="ref-back" href="#cite-18" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Google, 2025. [blog.google](https://blog.google/technology/ai/kaggle-game-arena/). <a class="ref-back" href="#cite-20" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} Toshniwal, S., Wiseman, S., Livescu, K., & Gimpel, K. (2022). [Chess as a testbed for language model state tracking](https://arxiv.org/abs/2102.13249). *AAAI 2022*.
20. {:#ref-20} Shannon, C. E. (1950). Programming a computer for playing chess. *Philosophical Magazine*, 41(314).
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformer-architectures-03-search/">← Lección 3. Búsqueda semántica, de Sentence-BERT a ColBERT</a> <a href="/blog/2026/transformer-architectures-05-t5/">Lección 5. T5 y BART desde cero, y un T5 que escribe SQL →</a></p>

{% endraw %}
