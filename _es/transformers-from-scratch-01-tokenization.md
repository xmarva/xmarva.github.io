---
layout: post
lang: es
permalink: /es/blog/2026/transformers-from-scratch-01-tokenization/
title: "Tokenización y BPE desde cero"
date: 2025-06-19 10:00:00
last_updated: 2026-11-02
description: "Qué recibe en realidad GPT-4o cuando le escribimos, por qué el ruso gasta más tokens que el inglés y cómo se programa el algoritmo BPE línea a línea."
tags: [transformers-from-scratch, tokenization, bpe, nlp, llm]
categories: machine-learning
thumbnail: /assets/posts/tfs/01/es/cover.png
og_image: https://modelsofmind.com/assets/posts/tfs/01/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Transformers desde cero hasta producción</strong> · lección 1 de 10 · <a href="/teaching/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformers-from-scratch-01-tokenization">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformers-from-scratch/blob/main/notebooks/colab/01_tokenization.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformers-from-scratch">código en GitHub</a></p>

Durante un tiempo los chatbots fueron famosos por equivocarse con una pregunta: *¿cuántas erres hay en «strawberry»?* Parece una prueba de atención.

Pero la pregunta pone a prueba, sobre todo, algo que el modelo no puede ver. Esto es lo que recibe GPT-4o cuando se lo preguntamos en inglés:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/01/es/hero-light.png" width="760" alt="Lo que recibe GPT-4o. La pregunta «How many r&#x27;s are in strawberry?» llega como ocho tokens, cada uno con su número; la palabra strawberry, con el espacio que lleva delante, es uno solo, el 101830" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/01/es/hero-dark.png" width="760" alt="Lo que recibe GPT-4o. La pregunta «How many r&#x27;s are in strawberry?» llega como ocho tokens, cada uno con su número; la palabra strawberry, con el espacio que lleva delante, es uno solo, el 101830" loading="lazy">

Ocho números enteros. La palabra <code markdown="0">&nbsp;strawberry</code>, con su espacio delante, es uno de ellos, y de sus letras no queda ni rastro.

Si el modelo sabe algo de cómo se escribe la palabra que hay detrás de ese número, lo ha aprendido de forma indirecta, en los pocos pasajes de sus textos de entrenamiento en los que alguien la deletreó.

El programa que convierte el texto en números se llama **tokenizador**. Se construye antes que el modelo, a partir de una montaña de texto, y después se congela. Todos los modelos de los que haya oído hablar leen el mundo a través de una lista fija de trozos elegidos de ese modo.

De esos trozos depende cuánto cuesta una solicitud, qué idiomas maneja bien el modelo y, como acaba de ver, qué es capaz de contar.

En este curso construimos un Transformer que traduce del inglés al ruso, y en esta lección, el tokenizador con el que va a leer y escribir. El ruso es un buen idioma para aprender a hacerlo, porque los tokenizadores entrenados sobre todo con inglés lo tratan mal, como verá enseguida, y las razones enseñan mucho.

**Qué vamos a hacer**

1. Desmontar los tokenizadores de GPT-2, GPT-4, Llama 3, DeepSeek-V3 y GPT-4o.
2. Preparar un corpus inglés-ruso repartido en entrenamiento, validación y prueba, sin que nada se filtre de una parte a otra.
3. Escribir desde cero la codificación por pares de bytes (BPE), el algoritmo que hay detrás de todos esos tokenizadores.
4. Entrenar el tokenizador del curso con la biblioteca `tokenizers` de Hugging Face y compararlo con el de GPT-4o.

**Qué hace falta**: Python y algo de pandas. Es la primera lección, así que no hay nada que estudiar antes. El notebook se ejecuta en unos diez minutos en un entorno gratuito, sin GPU.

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
import collections
import csv
import json
import os
import re
import time
import unicodedata

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import load_dataset
from tokenizers import Regex, Tokenizer, decoders, models, normalizers
from tokenizers import pre_tokenizers, trainers
```

## 1. Qué hay dentro de los tokenizadores reales
{: id="1-inside-the-tokenizers-of-real-models"}

OpenAI publica sus tokenizadores en la biblioteca `tiktoken`. En este curso usaremos otra, `tokenizers`, y para ella existe una adaptación del tokenizador de GPT-4o, `Xenova/gpt-4o`, que está en el Hub de Hugging Face y da los mismos tokens. Al cargarla se descarga un solo archivo JSON de unos 10 MB, y ahí dentro está el tokenizador entero, con sus reglas y su vocabulario.

```python
gpt4o = Tokenizer.from_pretrained("Xenova/gpt-4o")

question = "How many r's are in strawberry?"
print(gpt4o.encode(question).ids)
```

<pre class="tfs-printed" markdown="0"><code>[5299, 1991, 428, 885, 553, 306, 101830, 30]</code></pre>

Son los mismos ocho números del dibujo. Cada uno es una posición en el vocabulario de GPT-4o, y `decode` convierte las posiciones otra vez en texto.

Si decodificamos los identificadores por separado, veremos qué trozo hay detrás de cada uno. Esta función lo hace con varios textos y dibuja cada trozo en un recuadro de color, con el identificador debajo:

```python
def show_tokens(tokenizer, texts):
    rows, row_ids = [], []
    for text in texts:
        # add_special_tokens=False: some tokenizers (Llama's) add a "start of text" token
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        rows.append([tokenizer.decode([token_id]) for token_id in ids])
        row_ids.append(ids)
    token_chips(rows, ids=row_ids, labels=[repr(text) for text in texts])
    plt.show()


spellings = ["strawberry", " strawberry", " Strawberry", " STRAWBERRY", " strawberries"]
show_tokens(gpt4o, spellings)
```

<img class="tfs-output" src="/assets/posts/tfs/01/output-01.png" alt="Cinco maneras de escribir la misma palabra. Sin espacio delante, strawberry son tres tokens, st, raw y berry; con el espacio, uno solo, el 101830; con mayúscula inicial, otro, el 138322; toda en mayúsculas, cuatro; el plural es un token distinto, el 106502" loading="lazy">

Una palabra escrita de cinco maneras, y cinco secuencias de números que no se parecen en nada (`␣` marca un espacio dentro del token). En medio de una frase, la palabra lleva un espacio delante y es un solo token.

Al comienzo de un mensaje ese espacio no está, y la misma palabra pasa a ser tres tokens, `st`, `raw` y `berry`. Con mayúscula inicial tiene un token propio, escrita entera en mayúsculas se deshace en cuatro trozos, y el plural es otro token más.

Viendo esos números nadie diría que se trata de la misma palabra. El modelo lo deduce de cómo se usan los tokens, y por el mismo camino indirecto aprende cómo se escribe cada uno.

Los tokenizadores pegan el espacio a la palabra siguiente porque así se ahorran un token por palabra. A cambio, una palabra no se escribe con los mismos tokens al principio del texto que en medio.

### La misma frase en dos idiomas
{: id="the-same-sentence-in-two-languages"}

El precio de las API, la ventana de contexto y la velocidad de generación se miden en tokens. ¿Cuesta entonces lo mismo una frase en cualquier idioma? Tomemos «La investigadora dijo que estaba agotada», en inglés y en ruso,

> The researcher said she was exhausted.
>
> Исследовательница сказала, что вымоталась.

y contemos sus tokens con los tokenizadores de cinco modelos publicados entre 2019 y 2024. Todos están en el Hub de Hugging Face. Los repositorios de Llama de la propia Meta exigen registrarse, así que el tokenizador de Llama 3 sale de una copia pública de Llama 3.2, que usa el mismo.

```python
LLM_TOKENIZERS = {
    "GPT-2 (2019)": "openai-community/gpt2",
    "GPT-4 (2023)": "Xenova/gpt-4",
    "Llama 3 (2024)": "unsloth/Llama-3.2-1B",
    "DeepSeek-V3 (2024)": "deepseek-ai/DeepSeek-V3",
    "GPT-4o (2024)": "Xenova/gpt-4o",
}

llm_tokenizers = {}
for name, repo in LLM_TOKENIZERS.items():
    llm_tokenizers[name] = Tokenizer.from_pretrained(repo)

EN_EXAMPLE = "The researcher said she was exhausted."
RU_EXAMPLE = "Исследовательница сказала, что вымоталась."


def count_tokens(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


rows = []
for name, tokenizer in llm_tokenizers.items():
    rows.append(
        {
            "model": name,
            "vocabulary": tokenizer.get_vocab_size(),
            "English": count_tokens(tokenizer, EN_EXAMPLE),
            "Russian": count_tokens(tokenizer, RU_EXAMPLE),
        }
    )
example_counts = pd.DataFrame(rows)
table(example_counts)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">vocabulary</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Russian</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">GPT-2 (2019)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50,257</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">46</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">GPT-4 (2023)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100,263</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Llama 3 (2024)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128,256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DeepSeek-V3 (2024)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128,815</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">GPT-4o (2024)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">200,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td></tr></tbody></table></div>

Estos son los mismos números en un gráfico. Al final de la lección lo dibujaremos otra vez, con un tokenizador más, y por eso el código va en una función.

El inglés va en verde azulado y el ruso en rosa, aquí y en todos los gráficos del curso. Son los colores del codificador, que lee inglés, y del decodificador, que escribe ruso.

```python
def plot_token_counts(counts, title):
    fig, ax = plt.subplots(figsize=(6.4, 0.9 + 0.6 * len(counts)))
    rows = np.arange(len(counts))
    bar = 0.38
    english = ax.barh(rows - 0.2, counts.English, bar, color=COLORS["enc"], label="English")
    russian = ax.barh(rows + 0.2, counts.Russian, bar, color=COLORS["dec"], label="Russian")
    ax.bar_label(english, fmt="{:.3g}", padding=4, fontsize=9, color=COLORS["muted"])
    ax.bar_label(russian, fmt="{:.3g}", padding=4, fontsize=9, color=COLORS["muted"])

    labels = []
    for model, vocabulary in zip(counts.model, counts.vocabulary):
        labels.append(f"{model} · {vocabulary // 1000}k")
    ax.set_yticks(rows, labels)
    ax.invert_yaxis()  # the first model on top

    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("tokens")
    ax.set_title(title)
    ax.legend(loc="lower right")
    plt.show()


plot_token_counts(example_counts, "One sentence, two languages, five tokenizers")
```

<img class="tfs-output" src="/assets/posts/tfs/01/es/output-02.png" alt="Una frase, dos idiomas y cinco tokenizadores. La frase inglesa ocupa 7 tokens en todos; la rusa, 46 en GPT-2, 19 en GPT-4, 14 en Llama 3 y en DeepSeek-V3 y 11 en GPT-4o" loading="lazy">

<p class="takeaway" markdown="1">Todos los tokenizadores gastan 7 tokens en la frase inglesa; la rusa cuesta 46 en GPT-2 y 11 en GPT-4o.</p>

Fíjese en el tamaño de cada vocabulario, junto al nombre del modelo. Los vocabularios crecieron de unos cincuenta mil trozos a doscientos mil, espacio suficiente para los trozos frecuentes de muchos idiomas, y la distancia entre el ruso y el inglés se fue reduciendo. Aun así, hasta en GPT-4o la frase rusa sale más cara que la inglesa.

El sobrecosto tiene nombre, **impuesto de tokens** (*token tax*). [Petrov et al. (2023)](https://arxiv.org/abs/2305.15425) lo midieron en cientos de idiomas y encontraron que un mismo texto puede gastar en alguno de ellos hasta 15 veces más tokens que en inglés.

¿De dónde sale la factura de GPT-2? Mire en qué trozos corta la primera palabra rusa:

```python
show_tokens(llm_tokenizers["GPT-2 (2019)"], ["Исследовательница"])
```

<img class="tfs-output" src="/assets/posts/tfs/01/output-03.png" alt="La palabra Исследовательница en los trozos de GPT-2. Son diecinueve tokens, casi todos de una sola letra; seis llevan el signo �, que ocupa el lugar de una letra partida" loading="lazy">

La mayoría de las letras son un token por sí solas, y algunas, como la primera, están partidas por la mitad. Cada `�` es un fragmento de letra que, sin el resto, no forma un texto válido, así que no se trata de un fallo de la pantalla.

GPT-2 trabaja con **bytes**. Escribe el texto en UTF-8, donde cada letra cirílica ocupa dos bytes, y su alfabeto inicial son los 256 bytes posibles.

Lo entrenaron con WebText, una colección de páginas web de la que OpenAI, según cuenta el propio artículo de GPT-2, quitó a propósito las que no estaban en inglés. Con ese entrenamiento, rara vez junta los bytes rusos en algo más largo que una letra.

GPT-4o también trabaja con bytes, pero entre sus 200 000 trozos hay muchas letras, sílabas y palabras rusas. Así corta una palabra de nuestra frase y otra más:

```python
show_tokens(gpt4o, [" вымоталась", " недопонимание"])
```

<img class="tfs-output" src="/assets/posts/tfs/01/output-04.png" alt="Dos palabras rusas en los tokens de GPT-4o. вымоталась se parte en ␣вы, мот y алась; недопонимание, en ␣нед, оп, они, м y ание" loading="lazy">

Salen menos tokens, pero mire dónde caen los cortes en la segunda palabra, *недопонимание*, «malentendido». Se compone de `недо` (un prefijo que indica insuficiencia), `понима` (la raíz de *понимать*, «entender») y `ние` (que convierte un verbo en sustantivo), y GPT-4o la corta sin respetar ninguna de las tres partes.

No es un error. Un tokenizador aprende la estadística del texto con el que se construyó y no sabe nada de gramática.

Al terminar la lección tendrá un tokenizador propio, de dieciséis mil trozos en lugar de doscientos mil, entrenado en menos de un minuto con frases inglesas y rusas. En las frases rusas de nuestros datos gastará menos tokens que el de GPT-4o.

Todos los tokenizadores que hemos visto, y también el nuestro, convierten el texto en números en las mismas cuatro etapas:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/01/es/pipeline-light.png" width="760" alt="Del texto a los números. El texto llega en bruto, se normaliza y se parte en palabras; BPE las convierte en tokens, y cada token pasa a ser un número entero, que es lo que lee el modelo" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/01/es/pipeline-dark.png" width="760" alt="Del texto a los números. El texto llega en bruto, se normaliza y se parte en palabras; BPE las convierte en tokens, y cada token pasa a ser un número entero, que es lo que lee el modelo" loading="lazy">

Las construiremos en ese orden, pero antes el tokenizador necesita un texto del que aprender.

## 2. Los datos
{: id="2-the-data"}

[Tatoeba](https://tatoeba.org) («por ejemplo», en japonés) es una colección de frases de ejemplo con sus traducciones. La empezó Trang Ho en 2006, y desde entonces la alimentan voluntarios. Son frases cortas y cotidianas, de las que puede aprender un traductor pequeño, y tienen licencia CC BY 2.0 FR. Vamos a usar dos partes:

- **los datos de entrenamiento**, los pares inglés-ruso que preparó el proyecto sentence-transformers;
- **los datos de prueba**, el conjunto inglés-ruso del [Tatoeba Translation Challenge](https://arxiv.org/abs/2010.06354) (Tiedemann, 2020), un benchmark público con el que en la lección 4 mediremos nuestro modelo frente a los sistemas publicados.

Las dos descargas están fijadas a una revisión exacta, y así los números de este notebook no cambian aunque cambien las fuentes.

```python
TRAIN_REVISION = "cec1343ab5a7a8befe99af4a2d0ca847b6c84743"

dataset = load_dataset(
    "sentence-transformers/parallel-sentences-tatoeba",
    "en-ru",
    split="train",
    revision=TRAIN_REVISION,
)
train_raw = dataset.to_pandas()
train_raw = train_raw.rename(columns={"english": "en", "non_english": "ru"})
```

El conjunto de prueba es un archivo de texto corriente. Cada línea tiene cuatro campos separados por tabuladores: los códigos de los dos idiomas, la frase inglesa y su traducción al ruso.

```python
TEST_URL = (
    "https://raw.githubusercontent.com/Helsinki-NLP/Tatoeba-Challenge/"
    "5509af44a74016748c26f41ab164b64f48445f3f/data/test/eng-rus/test.txt"
)

test_raw = pd.read_csv(
    TEST_URL,
    sep="\t",
    names=["src_lang", "tgt_lang", "en", "ru"],
    quoting=csv.QUOTE_NONE,  # quote marks belong to the sentences, not to the file format
    dtype=str,
    keep_default_na=False,  # a sentence like "NA" must stay a sentence
)
test_raw = test_raw[["en", "ru"]]

print("training pairs:", len(train_raw))
print("test pairs:", len(test_raw))
table(train_raw.sample(6, random_state=SEED))
```

<pre class="tfs-printed" markdown="0"><code>training pairs: 541666
test pairs: 36385</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">en</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ru</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom says that he knows you.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том говорит, что знает тебя.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Do you want us to help?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хотите, мы поможем?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Mary said that she&#x27;d come.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мэри сказала, что придёт.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Do you think Cookie would be a good name for a dog?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Как ты думаешь, Куки - хорошая кличка для собаки?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A lot of people think Buenos Aires is located in Brazil.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Многие думают, что Буэнос-Айрес находится в Бразилии.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">What you&#x27;re saying now has nothing to do with the question.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">То, что ты сейчас говоришь, не имеет отношения к вопросу.</td></tr></tbody></table></div>

Antes de limpiar nada, lea un poco los datos, porque cada corpus tiene sus manías. La más famosa de Tatoeba es un señor llamado Tom.

Los colaboradores más prolíficos lo ponen (a él y a Mary) en cualquier frase de ejemplo que necesite un nombre, hasta el punto de que en 2019 el proyecto [discutió si prohibirlos](https://blog.tatoeba.org/2019/08/should-we-stop-sentences-with-tom-and.html) y decidió que no. Tom está por todas partes:

```python
for name in ["Tom", "Mary"]:
    share = train_raw.en.str.contains(rf"\b{name}\b").mean()
    print(f"{name} appears in {share:.1%} of the English sentences")
```

<pre class="tfs-printed" markdown="0"><code>Tom appears in 22.8% of the English sentences
Mary appears in 4.5% of the English sentences</code></pre>

Esto importa más de lo que parece. El ruso declina los nombres, y Tom aparece como *Том*, *Тома*, *Тому*, *Томом*, *о Томе*, según su función en la frase, así que nuestro traductor va a practicar mucho los casos rusos con un solo nombre.

También traducirá mucho mejor las frases sobre Tom que las frases sobre cualquier otra persona. Un modelo aprende la distribución de sus datos, manías incluidas.

### Una frase, muchas traducciones
{: id="one-sentence-many-translations"}

Los datos tienen otra particularidad que influye en todo lo que sigue. Una frase inglesa viene a menudo con varias traducciones rusas, y una rusa puede traducir varias inglesas. Contemos cuántas traducciones tiene cada frase inglesa:

```python
translations_per_sentence = train_raw.groupby("en").size()

print("distinct English sentences:", len(translations_per_sentence))
print("translations per sentence, on average:", round(translations_per_sentence.mean(), 2))
```

<pre class="tfs-printed" markdown="0"><code>distinct English sentences: 378850
translations per sentence, on average: 1.43</code></pre>

Y esta es la que más traducciones tiene:

```python
champion = translations_per_sentence.idxmax()
its_translations = list(train_raw[train_raw.en == champion].ru)
print(repr(champion), "has", len(its_translations), "translations")

rows = []
for start in range(0, len(its_translations), 5):
    rows.append(its_translations[start : start + 5])
token_chips(rows, role="dec", mark_spaces=False)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>&quot;He&#x27;s stupid.&quot; has 25 translations</code></pre>

<img class="tfs-output" src="/assets/posts/tfs/01/output-05.png" alt="Veinticinco maneras de decir en ruso «He&#x27;s stupid.». Entre ellas están Он глупый («es tonto»), Он олень («es un ciervo»), Он баран («es un carnero») y Он тупой, как пробка («tonto como un corcho»)" loading="lazy">

A los voluntarios no les ha faltado imaginación. Ninguna de estas traducciones está mal; cambian el registro, la imagen y el grado de grosería. Téngalo presente para la lección 4, porque una métrica que compara la salida del modelo con una sola traducción de referencia castiga respuestas impecables.

De momento, tantas traducciones complican el reparto de los datos, y a eso volveremos después de limpiarlos.

### Normalización
{: id="normalization"}

Un mismo texto se puede teclear de maneras distintas. Contemos las comillas y las rayas del corpus:

```python
char_counts = collections.Counter("".join(train_raw.en) + "".join(train_raw.ru))

rows = []
for char in "\"«»„“”'‘’-–—…":
    if char_counts[char] > 0:
        name = unicodedata.name(char)
        rows.append({"character": char, "Unicode name": name, "count": char_counts[char]})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">character</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Unicode name</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">count</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">&quot;</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">QUOTATION MARK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17,843</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">«</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">LEFT-POINTING DOUBLE ANGLE QUOTATION MARK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,211</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">»</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">RIGHT-POINTING DOUBLE ANGLE QUOTATION MARK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,210</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">„</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DOUBLE LOW-9 QUOTATION MARK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">“</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">LEFT DOUBLE QUOTATION MARK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">83</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">”</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">RIGHT DOUBLE QUOTATION MARK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">78</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">&#x27;</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">APOSTROPHE</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">191,728</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">‘</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">LEFT SINGLE QUOTATION MARK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">33</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">’</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">RIGHT SINGLE QUOTATION MARK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">292</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">-</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">HYPHEN-MINUS</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32,740</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">–</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">EN DASH</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">383</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">EM DASH</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5,224</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">HORIZONTAL ELLIPSIS</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26</td></tr></tbody></table></div>

Algunas variantes son cuestión de estilo, como las comillas angulares (`«ёлочки»`) o las rectas (`"straight quotes"`). Otras no se ven. La letra `й` puede guardarse como un solo punto de código de Unicode, o bien como `и` seguida de una breve combinable, un signo que se dibuja encima de la letra anterior.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/01/es/normalization-light.png" width="760" alt="Una letra guardada de dos maneras. La й como un solo punto de código, U+0439, o como и, U+0438, seguida de la breve combinable, U+0306; NFKC convierte la segunda en la primera" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/01/es/normalization-dark.png" width="760" alt="Una letra guardada de dos maneras. La й como un solo punto de código, U+0439, o como и, U+0438, seguida de la breve combinable, U+0306; NFKC convierte la segunda en la primera" loading="lazy">

Cualquier lector ve la misma letra. Python ve dos cadenas distintas:

```python
one_code_point = "\u0439"
two_code_points = "\u0438\u0306"

print(one_code_point, two_code_points)
print(one_code_point == two_code_points)
print(len(one_code_point), len(two_code_points))
```

<pre class="tfs-printed" markdown="0"><code>й й
False
1 2</code></pre>

Un tokenizador que no lo supiera acabaría con dos tokens para una sola letra, y el modelo tendría que descubrir por su cuenta que significan lo mismo. Para estos casos Unicode define las **formas normales**. Una de ellas, **NFKC**, une las letras con sus acentos y además sustituye por caracteres corrientes los llamados «de compatibilidad», como las cifras en subíndice, los espacios duros o los puntos suspensivos de un solo carácter, `…`.

```python
print(unicodedata.normalize("NFKC", two_code_points) == one_code_point)
print(unicodedata.normalize("NFKC", "H₂O"))
nbsp = "\u00a0"  # a non-breaking space
print(repr(unicodedata.normalize("NFKC", "two" + nbsp + "words")))
```

<pre class="tfs-printed" markdown="0"><code>True
H2O
&#x27;two words&#x27;</code></pre>

A NFKC le añadimos cuatro decisiones propias. Las dejamos por escrito porque el modelo las va a heredar, y nunca podrá leer ni escribir lo que borremos aquí.

1. Quitar los signos combinables que sobreviven a NFKC. Algunas frases rusas de Tatoeba llevan un acento en la sílaba tónica (`То́му`), que ayuda a pronunciar, pero no pertenece a la ortografía rusa.
2. Usar comillas y apóstrofos rectos y una sola raya, `—`.
3. Tratar como raya cualquier guion rodeado de espacios.
4. Reducir cualquier serie de espacios en blanco a un solo espacio.

```python
QUOTES = {"«": '"', "»": '"', "„": '"', "“": '"', "”": '"', "‘": "'", "’": "'", "–": "—"}


def normalize(text):
    text = unicodedata.normalize("NFKC", text)

    # Unicode category "Mn" is a combining mark, such as a stress accent
    kept = [char for char in text if unicodedata.category(char) != "Mn"]
    text = "".join(kept)

    for fancy, plain in QUOTES.items():
        text = text.replace(fancy, plain)

    text = re.sub(r"\s+-\s+", " — ", text)  # " - " is a dash
    text = re.sub(r"\s+", " ", text)  # one space between words
    return text.strip()
```

Probemos la función con unas pocas frases antes de confiarle medio millón:

```python
examples = [
    "Он сказал: «Я не знаю».",
    "То́му было нечего пить.",
    "Wait a second - what?",
    "It’s 5 o’clock…",
]

rows = []
for before in examples:
    rows.append({"before": before, "after": normalize(before)})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">before</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">after</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Он сказал: «Я не знаю».</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Он сказал: &quot;Я не знаю&quot;.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">То́му было нечего пить.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Тому было нечего пить.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Wait a second - what?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Wait a second — what?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">It’s 5 o’clock…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">It&#x27;s 5 o&#x27;clock...</td></tr></tbody></table></div>

Ahora normalizamos los dos lados de los dos conjuntos y contamos cuántas frases de entrenamiento han cambiado de verdad:

```python
train = train_raw.copy()
train["en"] = train_raw.en.map(normalize)
train["ru"] = train_raw.ru.map(normalize)

test = test_raw.copy()
test["en"] = test_raw.en.map(normalize)
test["ru"] = test_raw.ru.map(normalize)

changed = (train.en != train_raw.en).sum() + (train.ru != train_raw.ru).sum()
print("changed:", changed, "of", 2 * len(train), "training sentences")
```

<pre class="tfs-printed" markdown="0"><code>changed: 10225 of 1083332 training sentences</code></pre>

### Los filtros, y uno que no aplicamos
{: id="filters-and-one-we-dont-apply"}

Descartamos los pares claramente defectuosos. Son de tres tipos: los que tienen letras cirílicas en el lado inglés, los que no tienen ninguna en el lado ruso y los que pasan de 40 palabras, porque en Tatoeba eso significa que entre las frases se coló un párrafo. Cada comprobación da una columna de `True`/`False`, con un valor por par:

```python
CYRILLIC = r"[а-яё]"


def word_count(sentences):
    return sentences.str.split().str.len()


cyrillic_in_english = train.en.str.contains(CYRILLIC, case=False)
no_cyrillic_in_russian = ~train.ru.str.contains(CYRILLIC, case=False)
too_long = (word_count(train.en) > 40) | (word_count(train.ru) > 40)

print("Cyrillic on the English side:", cyrillic_in_english.sum())
print("no Cyrillic on the Russian side:", no_cyrillic_in_russian.sum())
print("longer than 40 words:", too_long.sum())
```

<pre class="tfs-printed" markdown="0"><code>Cyrillic on the English side: 22
no Cyrillic on the Russian side: 0
longer than 40 words: 243</code></pre>

¿Qué pares tienen letras cirílicas en el lado inglés? Estos son dos:

```python
table(train[cyrillic_in_english].head(2))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">en</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ru</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">You have added a comment, not a translation. To add a translation, click on the &quot;あ→а&quot; icon above the sentence.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Вы добавили комментарий, а не перевод. Чтобы добавить перевод, щёлкните по значку &quot;あ→а&quot; над предложением.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I sent her birthday present bу post.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я послал ей подарок ко дню рождения по почте.</td></tr></tbody></table></div>

El primer par es un texto de la propia interfaz de Tatoeba que acabó entre los datos; el icono `あ→а` termina en una `а` cirílica. El segundo tiene una errata que nadie puede ver, porque la `у` de `bу post` es cirílica y se ve exactamente igual que la `y` latina.

Un modelo aprendería estas letras gemelas como símbolos distintos, y por eso descartamos todos los pares defectuosos. Además, al normalizar, algunos pares han quedado idénticos, así que eliminamos también los repetidos.

```python
broken = cyrillic_in_english | no_cyrillic_in_russian | too_long
train = train[~broken]

size_before = len(train)
train = train.drop_duplicates()
print("duplicates removed:", size_before - len(train))
```

<pre class="tfs-printed" markdown="0"><code>duplicates removed: 66</code></pre>

Al preparar datos de traducción se suelen quitar también los pares de longitudes muy dispares, porque se supone que una traducción tres veces más larga que el original está mal emparejada. Antes de aplicar una receta conviene mirar qué eliminaría:

```python
length_ratio = train.en.str.len() / train.ru.str.len()
flagged = train[(length_ratio > 3) | (length_ratio < 1 / 3)]

print("the length-ratio filter would remove", len(flagged), "pairs, for example:")
table(flagged.sample(min(6, len(flagged)), random_state=SEED))
```

<pre class="tfs-printed" markdown="0"><code>the length-ratio filter would remove 73 pairs, for example:</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">en</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ru</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">At ease.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Чувствуйте себя непринуждённо.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The volume is over there.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том там.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Is she sleeping?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Спит?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">You took the words right out of my mouth.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">С языка снял.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Is it too small?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мал?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I&#x27;m the one who&#x27;s right.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Прав я.</td></tr></tbody></table></div>

La mayoría son buenas traducciones, con los modismos y las respuestas lacónicas de la lengua hablada, justo lo que hace que un traductor suene humano. El filtro se pensó para corpus ruidosos, recogidos de la web por un programa. Las frases de Tatoeba las escriben personas, y por eso conservamos estos pares.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

Cada paso de limpieza es una hipótesis sobre los datos. Póngala a prueba leyendo lo que elimina.
</div>

### El modelo no debe ver los datos de prueba
{: id="the-test-set-must-stay-unseen"}

El conjunto de prueba de Tatoeba salió de la misma colección de frases que nuestros datos de entrenamiento. Si una frase de prueba aparece también en el entrenamiento, el modelo puede recitar la respuesta, y la puntuación deja de medir cómo traduce.

El problema se llama **contaminación**, y los autores de los modelos grandes se lo toman en serio. El informe técnico de GPT-4 dedica un apéndice entero a buscarla en sus benchmarks.

Comparar las cadenas exactas no basta, porque `Хватит!` y `хватит.` («basta») son para nosotros la misma frase. Compararemos **huellas**, es decir, el texto en minúsculas, sin puntuación ni espacios y con la `ё` leída como `е` (los textos rusos usan las dos letras indistintamente).

```python
def fingerprint(text):
    text = text.casefold()  # lowercase that also handles special cases like ß
    text = text.replace("ё", "е")
    return re.sub(r"[\W_]+", "", text)  # drop everything that is not a letter or a digit


print(fingerprint("Хватит!"), fingerprint("хватит."), fingerprint("Ты безнадёжна!"))
```

<pre class="tfs-printed" markdown="0"><code>хватит хватит тыбезнадежна</code></pre>

Hay fuga cuando la frase inglesa o la rusa de un par de entrenamiento tiene la misma huella que una frase de prueba. Contemos cuántas fugas descubre cada manera de comparar:

```python
test_en_prints = set(test.en.map(fingerprint))
test_ru_prints = set(test.ru.map(fingerprint))

exact_en = train.en.isin(set(test.en))
exact_ru = train.ru.isin(set(test.ru))
print("pairs that share a sentence with the test set")
print("  exact strings:", (exact_en | exact_ru).sum())

printed_en = train.en.map(fingerprint).isin(test_en_prints)
printed_ru = train.ru.map(fingerprint).isin(test_ru_prints)
leaks = printed_en | printed_ru
print("  fingerprints:", leaks.sum())

train = train[~leaks]
print("training pairs left:", len(train))
```

<pre class="tfs-printed" markdown="0"><code>pairs that share a sentence with the test set
  exact strings: 21990
  fingerprints: 22873
training pairs left: 518463</code></pre>

### Una validación sin fugas
{: id="a-validation-split-that-doesnt-leak"}

También hace falta un conjunto de validación, con datos que nunca se usan para entrenar el modelo y que sirven para elegir la configuración y detener el entrenamiento a tiempo. Lo habitual es apartar un 2% de los pares, elegidos al azar. Aquí sería un error, y el dibujo muestra por qué.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/01/es/leakage-light.png" width="760" alt="El reparto aleatorio y el reparto por componentes conexas. A la izquierda, el par Cut it out! / Прекрати! cae en validación mientras sus dos frases siguen en pares de entrenamiento; a la derecha, los ocho pares del grupo van juntos a validación" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/01/es/leakage-dark.png" width="760" alt="El reparto aleatorio y el reparto por componentes conexas. A la izquierda, el par Cut it out! / Прекрати! cae en validación mientras sus dos frases siguen en pares de entrenamiento; a la derecha, los ocho pares del grupo van juntos a validación" loading="lazy">

Son pares reales de nuestros datos. Imagine cada frase como un nodo y cada par como una arista que la une con su traducción.

El reparto aleatorio decide arista por arista. Aunque un par como `Cut it out!` → `Прекрати!` vaya a validación, sus dos frases siguen en otros pares de entrenamiento. El modelo ya ha visto el original y ya ha aprendido a escribir la traducción, de modo que la validación premiaría la memoria.

La solución es repartir enteras las **componentes conexas**, los grupos de frases que se enlazan por traducciones, directamente o por medio de otras. Para encontrarlas hay una estructura de datos clásica, **union–find** (o conjuntos disjuntos). Al principio cada frase es un grupo de un solo miembro.

Cada par dice «estas dos frases van juntas», y entonces unimos sus grupos. Para saber si dos frases ya están juntas, cada grupo tiene un representante, su *raíz*. Todas las frases guardan un enlace a una frase «padre», y de padre en padre se llega a la raíz.

```python
class UnionFind:
    def __init__(self):
        self.parent = {}  # sentence -> its parent; a root is its own parent

    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x  # a sentence seen for the first time is a group of one

        root = x
        while self.parent[root] != root:
            root = self.parent[root]

        # path compression: point everything on the way straight at the root
        while self.parent[x] != root:
            next_x = self.parent[x]
            self.parent[x] = root
            x = next_x
        return root

    def union(self, a, b):
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a != root_b:
            self.parent[root_a] = root_b  # the two groups become one
```

La rapidez depende del segundo bucle de `find`. Sin él, las cadenas de padres pueden alargarse mucho, y cada búsqueda las recorre enteras. Con él, cada búsqueda acorta el camino de las siguientes:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/01/es/union-find-light.png" width="820" alt="La compresión de caminos en union–find. Antes, la búsqueda que empieza en Cut it out! pasa por Перестань! y Прекрати! hasta llegar a la raíz, Прекрати это!; después, todo ese camino apunta directamente a la raíz" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/01/es/union-find-dark.png" width="820" alt="La compresión de caminos en union–find. Antes, la búsqueda que empieza en Cut it out! pasa por Перестань! y Прекрати! hasta llegar a la raíz, Прекрати это!; después, todo ese camino apunta directamente a la raíz" loading="lazy">

El dibujo muestra el estado real de la estructura a mitad del ejemplo siguiente. Cada frase se guarda junto con su idioma, `("en", "Stop it.")`, porque una misma cadena puede aparecer en los dos lados (nombres, números). Usamos los pares de los dibujos y uno más, que no tiene relación con ellos:

```python
example_pairs = [
    ("Cut it out!", "Перестань!"),
    ("Stop it.", "Перестань!"),
    ("Cut it out!", "Прекрати!"),
    ("Stop that!", "Прекрати!"),
    ("Stop it.", "Прекрати это!"),
    ("Stop that!", "Прекрати это!"),
    ("Cut it out!", "Хватит!"),
    ("Enough!", "Хватит!"),
    ("I'm hungry.", "Я голоден."),
]

groups = UnionFind()
for en, ru in example_pairs:
    groups.union(("en", en), ("ru", ru))

rows = []
for en, ru in example_pairs:
    root_language, root_sentence = groups.find(("en", en))
    rows.append({"English": en, "Russian": ru, "group (its root)": root_sentence})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Russian</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">group (its root)</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Cut it out!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Перестань!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хватит!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Stop it.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Перестань!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хватит!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Cut it out!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Прекрати!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хватит!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Stop that!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Прекрати!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хватит!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Stop it.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Прекрати это!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хватит!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Stop that!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Прекрати это!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хватит!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Cut it out!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хватит!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хватит!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Enough!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хватит!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хватит!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I&#x27;m hungry.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я голоден.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я голоден.</td></tr></tbody></table></div>

Los ocho pares del dibujo acaban en un solo grupo, y el par ajeno forma el suyo.

Solo con la compresión de caminos, $$m$$ operaciones sobre $$n$$ frases cuestan $$O(m \log n)$$ en el peor de los casos. Si además se cuelga siempre el grupo menor del mayor (unión por tamaño), se llega a la famosa cota casi lineal $$O(m\,\alpha(n))$$, donde $$\alpha$$ es la inversa de la función de Ackermann, que se queda por debajo de 5 para cualquier $$n$$ que quepa en nuestro universo<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Tarjan, R. E. (1975). Efficiency of a good but not linear set union algorithm. Journal of the ACM, 22(2).">1</a>]</sup>. Para nuestros datos basta y sobra con la compresión. Ahora, el caso real, con todos los pares de entrenamiento y una etiqueta de grupo para cada uno.

```python
start = time.perf_counter()

groups = UnionFind()
for en, ru in zip(train.en, train.ru):
    groups.union(("en", en), ("ru", ru))

labels = []
for en in train.en:
    root = groups.find(("en", en))
    labels.append(str(root))  # a pair is labeled with the root of its group
train = train.assign(group=labels)
print("done in", round(time.perf_counter() - start, 1), "s")

group_sizes = train.groupby("group").size()
print("groups:", len(group_sizes))
print("groups with more than one pair:", (group_sizes > 1).sum())
print("pairs in the largest group:", group_sizes.max())
```

<pre class="tfs-printed" markdown="0"><code>done in 1.7 s
groups: 324245
groups with more than one pair: 106467
pairs in the largest group: 84</code></pre>

El grupo más grande es toda una familia de maneras de decirle a alguien que pare o que se largue. Estas son algunas de sus frases inglesas y rusas:

```python
largest = train[train.group == group_sizes.idxmax()]
some_english = sorted(set(largest.en))[:12]
some_russian = sorted(set(largest.ru))[:12]

token_chips([some_english], role="enc", mark_spaces=False)
token_chips([some_russian], role="dec", mark_spaces=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/01/output-06.png" alt="Doce frases inglesas del grupo más grande. Entre ellas, Beat it., Buzz off., Cut it out!, Enough!, Get lost., Get out. y Go away!" loading="lazy">

<img class="tfs-output" src="/assets/posts/tfs/01/output-07.png" alt="Doce frases rusas del mismo grupo. Entre ellas, Брось («déjalo»), Вон («fuera»), Довольно («basta»), Иди отсюда («vete de aquí») y Остановите это («paren esto»)" loading="lazy">

Ahora comparemos las dos maneras de repartir. `leak_rate` calcula qué proporción de los pares de validación tiene su frase inglesa o su frase rusa también en el entrenamiento:

```python
def leak_rate(train_part, valid_part):
    seen_english = set(train_part.en)
    seen_russian = set(train_part.ru)
    leaked = valid_part.en.isin(seen_english) | valid_part.ru.isin(seen_russian)
    return leaked.mean()
```

Primero, el reparto aleatorio, en el que cada par va a validación con una probabilidad del 2%.

```python
VAL_SHARE = 0.02
rng = np.random.default_rng(SEED)

random_valid = rng.random(len(train)) < VAL_SHARE
random_leak = leak_rate(train[~random_valid], train[random_valid])
print(f"random split: {random_leak:.1%} of validation pairs leak")
```

<pre class="tfs-printed" markdown="0"><code>random split: 57.2% of validation pairs leak</code></pre>

Después, el reparto por grupos. Elegimos el 2% de los grupos, y todos sus pares van a validación.

```python
all_groups = train.group.unique()
n_valid_groups = int(VAL_SHARE * len(all_groups))
valid_groups = rng.choice(all_groups, size=n_valid_groups, replace=False)
in_valid = train.group.isin(set(valid_groups))

valid = train[in_valid].drop(columns="group")
train = train[~in_valid].drop(columns="group")

group_leak = leak_rate(train, valid)
print(f"split by groups: {group_leak:.1%} of validation pairs leak")
assert group_leak == 0  # stops the notebook if a single pair leaks

print("train:", len(train), "validation:", len(valid), "test:", len(test))
```

<pre class="tfs-printed" markdown="0"><code>split by groups: 0.0% of validation pairs leak
train: 508093 validation: 10370 test: 36385</code></pre>

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

Antes de repartir, piense qué es lo que no puede estar en dos partes a la vez. Aquí son las frases, y por eso repartimos grupos de frases enlazadas; con imágenes médicas serían los pacientes, y con código, los repositorios.
</div>

A partir de aquí el reparto ya no cambia. Lo guardamos, y al final lo publicaremos para que la lección 2 empiece con estas mismas frases.

```python
DATA_DIR = WORK_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

splits = {"train": train, "validation": valid, "test": test}
for name, frame in splits.items():
    frame.reset_index(drop=True).to_parquet(DATA_DIR / f"{name}.parquet")

print(sorted(path.name for path in DATA_DIR.iterdir()))
```

<pre class="tfs-printed" markdown="0"><code>[&#x27;test.parquet&#x27;, &#x27;train.parquet&#x27;, &#x27;validation.parquet&#x27;]</code></pre>

## 3. Por qué ni palabras ni caracteres
{: id="3-why-not-words-and-why-not-characters"}

Antes que BPE vienen a la cabeza otras dos soluciones, un token por palabra o un token por carácter. Las dos se han usado, y las dos fallan de manera instructiva.

Un tokenizador por palabras asigna un identificador a cada palabra distinta. El problema es que el número de palabras distintas no deja de crecer. Veamos cómo aumenta mientras leemos los datos de entrenamiento; cada mil palabras anotamos cuántas distintas llevamos:

```python
WORD = re.compile(r"\w+")  # a run of letters or digits


def vocabulary_growth(sentences, every=1_000):
    seen = set()
    words_read = 0
    n_points, v_points = [], []
    for sentence in sentences:
        for word in WORD.findall(sentence.lower()):
            seen.add(word)
            words_read += 1
            if words_read % every == 0:
                n_points.append(words_read)
                v_points.append(len(seen))
    return np.array(n_points), np.array(v_points)


shuffled = train.sample(frac=1, random_state=SEED)
growth = {"en": vocabulary_growth(shuffled.en), "ru": vocabulary_growth(shuffled.ru)}
```

Se ha observado que el vocabulario crece según la **ley de Heaps**:

$$V(N) = K N^{\beta}, \qquad 0 < \beta < 1,$$

donde $$N$$ es el número de palabras leídas, $$V(N)$$ el de palabras distintas entre ellas, y $$K$$ y $$\beta$$ son constantes del idioma y del texto. La que más nos interesa es $$\beta$$, porque dice a qué ritmo siguen apareciendo formas nuevas. Con $$\beta = 0{,}5$$ hay que leer cuatro veces más texto para que el vocabulario se duplique.

Con logaritmos la ley se convierte en una recta, $$\log V = \log K + \beta \log N$$, y entonces $$\beta$$ se puede estimar como la pendiente de la recta de mínimos cuadrados en coordenadas log-log; `np.polyfit(x, y, 1)` devuelve la pendiente y la ordenada en el origen.

```python
fig, ax = plt.subplots()

for lang, color in [("en", COLORS["enc"]), ("ru", COLORS["dec"])]:
    n, v = growth[lang]
    beta, log_k = np.polyfit(np.log(n), np.log(v), 1)
    label = f"{lang}: β = {beta:.2f}, {v[-1]:,} distinct words"
    ax.loglog(n, v, color=color, label=label)
    fitted = np.exp(log_k) * n**beta  # the fitted law, dashed
    ax.loglog(n, fitted, color=color, linestyle=(0, (2, 3)), linewidth=1.2)

ax.set_xlabel("words read, N")
ax.set_ylabel("distinct words, V(N)")
ax.set_title("Russian keeps producing new word forms")
ax.legend(loc="upper left")
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/01/es/output-08.png" alt="El ruso no deja de producir formas nuevas. Palabras distintas según las palabras leídas, en escala logarítmica, con la ley de Heaps en línea discontinua: en inglés, β = 0,43 y 26 154 palabras distintas; en ruso, β = 0,53 y 77 953" loading="lazy">

El vocabulario ruso crece más deprisa y acaba con casi el triple de palabras distintas, aunque en total el lado ruso tiene menos palabras. La razón es la morfología. Para un tokenizador por palabras, `понимать, понимаю, понимаешь, понимание, недопонимание, понимания, …` son cadenas distintas. En español pasa lo mismo con *entiendo*, *entiendes* o *entenderían*; al inglés le basta casi siempre con `understand`.

La otra cara de ese crecimiento es la cola larga, las palabras que apenas se usan. Contemos cuántas aparecen una sola vez en todos los datos de entrenamiento (los lingüistas las llaman *hapax legomena*, «dichas una vez»):

```python
word_freqs = {}
for lang in ["en", "ru"]:
    counts = collections.Counter()
    for sentence in train[lang]:
        counts.update(WORD.findall(sentence.lower()))
    word_freqs[lang] = counts

    seen_once = 0
    for count in counts.values():
        if count == 1:
            seen_once += 1
    print(f"{lang}: {seen_once / len(counts):.0%} of distinct words occur once")
```

<pre class="tfs-printed" markdown="0"><code>en: 33% of distinct words occur once
ru: 42% of distinct words occur once</code></pre>

Una buena parte del vocabulario son palabras que el modelo vería una vez en todo el entrenamiento, demasiado poco para aprender algo de ellas. De todos modos, un vocabulario real necesita un límite. Quedémonos con las 30 000 palabras más frecuentes del entrenamiento y contemos qué proporción de las palabras de validación queda **fuera del vocabulario (OOV)**:

```python
def oov_rate(counts, valid_sentences, size=30_000):
    vocabulary = set()
    for word, _ in counts.most_common(size):
        vocabulary.add(word)

    total, unknown = 0, 0
    for sentence in valid_sentences:
        for word in WORD.findall(sentence.lower()):
            total += 1
            if word not in vocabulary:
                unknown += 1
    return unknown / total


for lang in ["en", "ru"]:
    rate = oov_rate(word_freqs[lang], valid[lang])
    print(f"{lang}: {rate:.2%} of validation words are unknown")
```

<pre class="tfs-printed" markdown="0"><code>en: 0.35% of validation words are unknown
ru: 3.33% of validation words are unknown</code></pre>

<p class="takeaway" markdown="1">En ruso queda fuera del vocabulario el 3,33% de las palabras; en inglés, el 0,35%, casi diez veces menos.</p>

Todas las palabras desconocidas se convierten en una misma marca, y el modelo no puede leerlas ni escribirlas. En ruso son las formas menos frecuentes de declinaciones y conjugaciones, justo las que un traductor tiene que saber escribir.

En el extremo contrario, con un token por carácter, no hay palabras desconocidas, pero las secuencias se alargan:

```python
for lang in ["en", "ru"]:
    chars = valid[lang].str.len().mean()
    words = word_count(valid[lang]).mean()
    print(f"{lang}: {chars:.1f} characters, {words:.1f} words per sentence;")
    print(f"    {chars / words:.1f} times longer in characters")
```

<pre class="tfs-printed" markdown="0"><code>en: 31.0 characters, 6.2 words per sentence;
    5.0 times longer in characters
ru: 31.0 characters, 5.4 words per sentence;
    5.7 times longer in characters</code></pre>

La longitud sale cara. En la lección 2 veremos que la autoatención compara cada posición con todas las demás, y por eso su costo crece con el cuadrado de la longitud de la secuencia, $$T$$:

$$\text{costo} \propto T^2 \quad\Rightarrow\quad \frac{\text{costo}_{\text{caracteres}}}{\text{costo}_{\text{palabras}}} =
\left(\frac{T_{\text{caracteres}}}{T_{\text{palabras}}}\right)^2.$$

Con secuencias $$k$$ veces más largas, la atención cuesta $$k^2$$ veces más. Con las proporciones que acabamos de medir, un modelo de caracteres paga por la atención decenas de veces más que uno de palabras, y encima tiene que aprender a deletrear antes de aprender qué significan las palabras.

El término medio es la tokenización en **subpalabras**. Las palabras frecuentes se quedan enteras, las raras se parten en trozos frecuentes, y con el alfabeto básico se puede seguir escribiendo cualquier cadena. La manera más usada de encontrar esos trozos es la codificación por pares de bytes.

## 4. BPE desde cero
{: id="4-bpe-from-scratch"}

BPE lo inventó Philip Gage en 1994 para comprimir archivos. El algoritmo busca el par de bytes contiguos más común, lo sustituye en todas partes por un byte que el archivo no use y vuelve a empezar.

En 2016, [Sennrich, Haddow y Birch](https://arxiv.org/abs/1508.07909) se dieron cuenta de que el mismo procedimiento, aplicado a las letras de las palabras, encuentra buenas subpalabras para traducir. Con él se construyen hoy los tokenizadores de GPT-2, GPT-4o, Llama 3 y DeepSeek-V3, los mismos que desmontamos en la sección 1.

La idea cabe en un dibujo:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/01/es/bpe-loop-light.png" width="560" alt="El bucle de entrenamiento de BPE. Contar los pares contiguos, tomar el más frecuente, fusionarlo en todas partes, añadirlo al vocabulario y repetir hasta que el vocabulario esté lleno" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/01/es/bpe-loop-dark.png" width="560" alt="El bucle de entrenamiento de BPE. Contar los pares contiguos, tomar el más frecuente, fusionarlo en todas partes, añadirlo al vocabulario y repetir hasta que el vocabulario esté lleno" loading="lazy">

Al principio todas las palabras están escritas carácter a carácter. En cada vuelta se busca el par de símbolos contiguos que más aparece en el corpus, se fusiona en todas partes en un símbolo nuevo y ese símbolo se añade al vocabulario.

Las palabras frecuentes acaban en un solo símbolo, porque una y otra vez compensa fusionar sus trozos; las raras se quedan partidas en trozos que comparten con otras.

En fórmulas, sea $$f(w)$$ la frecuencia de la palabra $$w$$ en el corpus y $$n_{ab}(w)$$ el número de veces que el símbolo $$b$$ va justo detrás del símbolo $$a$$ en la grafía actual de $$w$$. La frecuencia del par es

$$c(a, b) = \sum_{w} f(w)\, n_{ab}(w),$$

y en cada paso se fusiona

$$(a^*, b^*) = \operatorname*{arg\,max}_{(a, b)} c(a, b).$$

Si dos pares empatan, tomamos el que resulte mayor al compararlos como pares de cadenas de Python, o sea, por sus puntos de código en Unicode.

Sirve cualquier regla con tal de que sea determinista, para que un mismo corpus dé siempre el mismo tokenizador. Después de $$M$$ fusiones, el vocabulario contiene el alfabeto inicial, $$\Sigma$$, y un símbolo más por cada fusión: $$\lvert\mathcal{V}\rvert = \lvert\Sigma\rvert + M$$.

### Pretokenización
{: id="pre-tokenization"}

Las fusiones nunca cruzan la frontera entre dos palabras, así que antes partimos el texto en palabras y signos de puntuación. Cada palabra conserva el espacio que lleva delante, escrito `▁` (la convención de SentencePiece, [Kudo y Richardson, 2018](https://arxiv.org/abs/1808.06226)).

Es el truco que ya vimos en el `␣strawberry` de GPT-4o. Con los espacios dentro de los tokens, para decodificar basta con pegar uno detrás de otro, y el modelo distingue si un trozo empieza una palabra o va en medio.

La expresión regular tiene dos alternativas. <code markdown="0">&nbsp;?\w+</code> es un espacio opcional seguido de letras o cifras, y <code markdown="0">&nbsp;?[^\w\s]+</code>, un espacio opcional seguido de puntuación (todo lo que no sea carácter de palabra ni espacio en blanco).

```python
PRE_TOKEN = re.compile(r" ?\w+| ?[^\w\s]+")


def pretokenize(text):
    pieces = PRE_TOKEN.findall(" " + text)  # the leading space marks the first word too
    return [piece.replace(" ", "▁") for piece in pieces]


print(pretokenize(RU_EXAMPLE))
print(pretokenize("Let's go — now!"))
```

<pre class="tfs-printed" markdown="0"><code>[&#x27;▁Исследовательница&#x27;, &#x27;▁сказала&#x27;, &#x27;,&#x27;, &#x27;▁что&#x27;, &#x27;▁вымоталась&#x27;, &#x27;.&#x27;]
[&#x27;▁Let&#x27;, &quot;&#x27;&quot;, &#x27;s&#x27;, &#x27;▁go&#x27;, &#x27;▁—&#x27;, &#x27;▁now&#x27;, &#x27;!&#x27;]</code></pre>

### Contar pares en un corpus de juguete
{: id="counting-pairs-on-a-toy-corpus"}

Antes de tocar medio millón de frases, ensayamos cada paso con tres palabras rusas («comprensión», «malentendido» y «entender») cuyas cuentas se pueden comprobar a mano. Cada palabra se guarda como una tupla de símbolos, con su frecuencia:

```python
toy = {
    tuple("▁понимание"): 5,
    tuple("▁недопонимание"): 3,
    tuple("▁понимать"): 4,
}


def pair_counts(words):
    counts = collections.Counter()
    for word, freq in words.items():
        for left, right in zip(word, word[1:]):  # every adjacent pair in the word
            counts[left, right] += freq
    return counts


pair_counts(toy).most_common(5)
```

<pre class="tfs-printed" markdown="0"><code>[((&#x27;н&#x27;, &#x27;и&#x27;), 20),
 ((&#x27;п&#x27;, &#x27;о&#x27;), 12),
 ((&#x27;о&#x27;, &#x27;н&#x27;), 12),
 ((&#x27;и&#x27;, &#x27;м&#x27;), 12),
 ((&#x27;м&#x27;, &#x27;а&#x27;), 12)]</code></pre>

Gana el par `н` + `и`. Aparece dos veces en `понимание` (que tiene frecuencia cinco), dos en `недопонимание` (frecuencia tres) y una en `понимать` (frecuencia cuatro), lo que da $$2 \cdot 5 + 2 \cdot 3 + 1 \cdot 4 = 20$$, tal como dice la fórmula de $$c(a, b)$$.

Así se elige al ganador, con nuestra regla para los empates:

```python
def most_frequent_pair(counts):
    best_pair, best_count = None, 0
    for pair, count in counts.items():
        if count > best_count or (count == best_count and pair > best_pair):
            best_pair, best_count = pair, count
    return best_pair


most_frequent_pair(pair_counts(toy))
```

<pre class="tfs-printed" markdown="0"><code>(&#x27;н&#x27;, &#x27;и&#x27;)</code></pre>

Para fusionar un par, la palabra se recorre de izquierda a derecha y se vuelve a escribir:

```python
def merge_word(word, pair):
    merged = []
    i = 0
    while i < len(word):
        if i + 1 < len(word) and (word[i], word[i + 1]) == pair:
            merged.append(word[i] + word[i + 1])  # two symbols become one
            i += 2
        else:
            merged.append(word[i])
            i += 1
    return tuple(merged)


before = tuple("▁недопонимание")
after = merge_word(before, ("н", "и"))
token_chips([before, after], labels=["before", "after"])
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/01/es/output-09.png" alt="La palabra недопонимание antes y después de fusionar н + и. De catorce símbolos pasa a doce, porque el par aparece dos veces" loading="lazy">

### El entrenador más sencillo
{: id="the-straightforward-trainer"}

Entrenar es repetir estos tres pasos en un bucle:

```python
def train_bpe_simple(words, n_merges):
    merges = []
    for _ in range(n_merges):
        counts = pair_counts(words)
        if not counts:  # every word is a single symbol, nothing left to merge
            break
        pair = most_frequent_pair(counts)
        merges.append(pair)

        merged_words = {}
        for word, freq in words.items():
            merged_words[merge_word(word, pair)] = freq
        words = merged_words
    return merges


train_bpe_simple(toy, 6)
```

<pre class="tfs-printed" markdown="0"><code>[(&#x27;н&#x27;, &#x27;и&#x27;),
 (&#x27;п&#x27;, &#x27;о&#x27;),
 (&#x27;по&#x27;, &#x27;ни&#x27;),
 (&#x27;пони&#x27;, &#x27;м&#x27;),
 (&#x27;поним&#x27;, &#x27;а&#x27;),
 (&#x27;▁&#x27;, &#x27;понима&#x27;)]</code></pre>

En el corpus de juguete han salido seis fusiones, y unas se apoyan en otras. Primero `ни`, luego `по`, después `по` + `ни` = `пони`, y así hasta la raíz entera, `▁понима`. Ahora, una muestra de verdad. Contamos las palabras de 40 000 frases, inglesas y rusas juntas, y hacemos 300 fusiones.

```python
def word_counts(sentences):
    counts = collections.Counter()
    for sentence in sentences:
        counts.update(pretokenize(sentence))

    words = {}
    for word, freq in counts.items():
        words[tuple(word)] = freq
    return words


SAMPLE_SENTENCES = 40_000
SAMPLE_MERGES = 300

sample = pd.concat([train.en, train.ru]).sample(SAMPLE_SENTENCES, random_state=SEED)
sample_words = word_counts(sample)
print("distinct words in the sample:", len(sample_words))

start = time.perf_counter()
simple_merges = train_bpe_simple(sample_words, SAMPLE_MERGES)
simple_seconds = time.perf_counter() - start
print(len(simple_merges), "merges in", round(simple_seconds, 1), "s")
```

<pre class="tfs-printed" markdown="0"><code>distinct words in the sample: 23926
300 merges in 12.0 s</code></pre>

Las primeras fusiones dan los trozos más frecuentes de los dos idiomas, entremezclados:

```python
first_30 = ["".join(pair) for pair in simple_merges[:30]]
token_chips(
    [first_30[0:10], first_30[10:20], first_30[20:30]],
    labels=["merges 1–10", "11–20", "21–30"],
)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/01/es/output-10.png" alt="Las treinta primeras fusiones, de diez en diez. Hay comienzos de palabra como ▁t, ▁н y ▁п, pares como he, то y ou y palabras enteras como ▁to, ▁не, ▁you y ▁Том" loading="lazy">

Primero salen comienzos de palabra como `▁t`, `▁н` y `▁п`, y después, sílabas frecuentes y palabras cortas enteras. En la segunda fila `▁T` parece repetirse. Una es la `T` latina y la otra, la `Т` cirílica con la que empieza `Том`. Se ven idénticas, pero son caracteres distintos, y por eso nunca comparamos textos por su aspecto.

El entrenador hace bien su trabajo, pero es lento. En cada fusión vuelve a contar todos los pares de todas las palabras, con un costo de $$O(M \cdot L)$$, donde $$L$$ es el total de símbolos de las palabras distintas. Con los datos completos crecen los dos factores, porque hay varias veces más palabras distintas que en esta muestra y las fusiones serán miles en lugar de cientos.

### El entrenador incremental
{: id="the-incremental-trainer"}

La mayor parte de ese recuento es trabajo perdido, porque una fusión cambia muy poco. Tomemos una palabra del corpus de juguete y comparemos sus pares antes y después de fusionar `н` + `и`:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/01/es/bpe-update-light.png" width="760" alt="Qué cuentas cambian con una fusión. Al fusionar н + и en ▁понимать, que aparece 4 veces, los pares (о, н), (н, и) y (и, м) pierden 4 cada uno, los nuevos (о, ни) y (ни, м) ganan 4 cada uno y los demás se quedan como estaban" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/01/es/bpe-update-dark.png" width="760" alt="Qué cuentas cambian con una fusión. Al fusionar н + и en ▁понимать, que aparece 4 veces, los pares (о, н), (н, и) y (и, м) pierden 4 cada uno, los nuevos (о, ни) y (ни, м) ganan 4 cada uno y los demás se quedan como estaban" loading="lazy">

Solo cambian los pares que tocan la fusión, y solo en las palabras que contienen el par fusionado. Así que, en vez de contarlo todo otra vez, guardamos dos tablas de un paso al siguiente:

- `pair_freq`: cuántas veces aparece cada par en el corpus, $$c(a, b)$$;
- `words_with_pair`: qué palabras contienen cada par.

Después de una fusión visitamos solo las palabras afectadas. En cada una, `remove_pairs` saca de las tablas todos sus pares, la palabra se reescribe y `add_pairs` mete los pares nuevos.

Sacar y volver a meter la palabra entera es más sencillo que calcular la diferencia exacta, y el resultado es el mismo, porque los pares que no cambian salen y vuelven con la misma cuenta.

```python
def train_bpe(word_freqs, n_merges):
    words = [list(word) for word in word_freqs]  # current spelling of every word
    freqs = list(word_freqs.values())
    pair_freq = collections.Counter()
    words_with_pair = collections.defaultdict(set)  # pair -> indices of words with it

    def add_pairs(i):
        for pair in zip(words[i], words[i][1:]):
            pair_freq[pair] += freqs[i]
            words_with_pair[pair].add(i)

    def remove_pairs(i):
        for pair in zip(words[i], words[i][1:]):
            pair_freq[pair] -= freqs[i]
            if pair_freq[pair] == 0:
                del pair_freq[pair]
            words_with_pair[pair].discard(i)

    for i in range(len(words)):
        add_pairs(i)

    merges = []
    for _ in range(n_merges):
        if not pair_freq:
            break
        pair = most_frequent_pair(pair_freq)
        merges.append(pair)
        for i in list(words_with_pair[pair]):  # only the words that contain the pair change
            remove_pairs(i)
            words[i] = list(merge_word(words[i], pair))
            add_pairs(i)

    final_spelling = {}
    for word, spelling in zip(word_freqs, words):
        final_spelling[word] = tuple(spelling)
    return merges, final_spelling
```

Un algoritmo más rápido solo sirve si calcula lo mismo. Le damos la misma entrada y le pedimos el mismo número de fusiones:

```python
start = time.perf_counter()
fast_merges, _ = train_bpe(sample_words, SAMPLE_MERGES)
fast_seconds = time.perf_counter() - start

assert fast_merges == simple_merges
print("identical merges")
print("simple:", round(simple_seconds, 1), "s, incremental:", round(fast_seconds, 2), "s")
print(round(simple_seconds / fast_seconds), "times faster")
```

<pre class="tfs-printed" markdown="0"><code>identical merges
simple: 12.0 s, incremental: 0.46 s
26 times faster</code></pre>

Ahora, el conjunto de entrenamiento completo, con los dos idiomas juntos y 8000 fusiones. Si el inglés y el ruso comparten vocabulario, más adelante el codificador y el decodificador podrán compartir la tabla de embeddings. Además, los dos idiomas tienen en común más de lo que hacen pensar sus alfabetos: cifras, puntuación, nombres, préstamos.

```python
N_MERGES = 8_000
all_words = word_counts(pd.concat([train.en, train.ru]))

start = time.perf_counter()
merges, segmentation = train_bpe(all_words, N_MERGES)
seconds = round(time.perf_counter() - start)
print(len(merges), "merges over", len(all_words), "distinct words in", seconds, "s")

alphabet = set()
for word in all_words:
    alphabet.update(word)
vocabulary_size = len(alphabet) + len(merges)
print("vocabulary:", len(alphabet), "characters +", len(merges), "merges")
print("          =", vocabulary_size, "symbols")
```

<pre class="tfs-printed" markdown="0"><code>8000 merges over 119567 distinct words in 15 s
vocabulary: 242 characters + 8000 merges
          = 8242 symbols</code></pre>

### Codificar repitiendo las fusiones en orden
{: id="encoding-replay-the-merges-in-order"}

Para tokenizar un texto nuevo ya no hay que contar nada; basta con aplicar las fusiones en el orden en que se aprendieron. En cada palabra se busca, entre los pares contiguos, el que primero se fusionó en el entrenamiento (su puesto en ese orden es el **rango**), se fusiona y se repite la búsqueda hasta que ningún par contiguo esté en la tabla de fusiones.

El rango importa porque las fusiones se apoyan unas en otras. `▁недо` existe solo porque antes se fusionaron `▁н`, `▁не` y `до`.

```python
ranks = {}
for rank, pair in enumerate(merges):
    ranks[pair] = rank  # pair -> when it was merged: 0, 1, 2, ...


def encode_word(word, ranks, steps=None):
    symbols = list(word)
    while True:
        # find the adjacent pair with the lowest rank
        best_i, best_rank = None, None
        for i in range(len(symbols) - 1):
            rank = ranks.get((symbols[i], symbols[i + 1]))
            if rank is not None and (best_rank is None or rank < best_rank):
                best_i, best_rank = i, rank

        if best_i is None:  # no pair left that training ever merged
            return symbols

        symbols[best_i : best_i + 2] = [symbols[best_i] + symbols[best_i + 1]]
        if steps is not None:
            steps.append((list(symbols), best_i))  # remember every step, to draw it below


steps = []
encode_word("▁недопонимание", ranks, steps)
rows = [symbols for symbols, _ in steps]
token_chips(rows, strong=lambda row, col, _: col == steps[row][1], size=11)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/01/output-11.png" alt="La palabra недопонимание, codificada fusión a fusión. En cada una de las diez filas va en color intenso el símbolo recién creado; en la última quedan ▁недо, по, нима y ние" loading="lazy">

Cada fila es una fusión, y el símbolo resaltado es el que se acaba de crear. Si repetimos las fusiones por rango, debería salir exactamente la misma partición a la que llegó el entrenamiento. En vez de darlo por hecho, lo comprobamos con todas las palabras de los datos de entrenamiento:

```python
mismatches = []
for word, trained in segmentation.items():
    if encode_word("".join(word), ranks) != list(trained):
        mismatches.append(word)

assert not mismatches, mismatches[:5]
print("encoding reproduces the training segmentation for all", len(segmentation), "words")
```

<pre class="tfs-printed" markdown="0"><code>encoding reproduces the training segmentation for all 119567 words</code></pre>

Codificar una frase es pretokenizarla y pasar cada palabra por `encode_word`; decodificarla es pegar los tokens y convertir los `▁` otra vez en espacios. Por el camino no se pierde nada, y para confirmarlo codificamos y decodificamos todo el conjunto de validación:

```python
def encode(text):
    tokens = []
    for word in pretokenize(text):
        tokens.extend(encode_word(word, ranks))
    return tokens


def decode(tokens):
    text = "".join(tokens).replace("▁", " ")
    return text[1:]  # drop the space we added in front of the first word


for sentence in pd.concat([valid.en, valid.ru]):
    assert decode(encode(sentence)) == sentence

print(encode(RU_EXAMPLE))
```

<pre class="tfs-printed" markdown="0"><code>[&#x27;▁И&#x27;, &#x27;сс&#x27;, &#x27;ледо&#x27;, &#x27;ва&#x27;, &#x27;тель&#x27;, &#x27;ница&#x27;, &#x27;▁сказала&#x27;, &#x27;,&#x27;, &#x27;▁что&#x27;, &#x27;▁вы&#x27;, &#x27;мо&#x27;, &#x27;т&#x27;, &#x27;алась&#x27;, &#x27;.&#x27;]</code></pre>

### Qué aprendieron las fusiones
{: id="what-the-merges-learned"}

Nadie le ha hablado a BPE de prefijos ni de sufijos, y sin embargo algunos aparecen solos, porque un morfema frecuente es una cadena frecuente:

```python
words = [
    "▁misunderstanding",
    "▁недопонимание",
    "▁исследовательница",
    "▁вымоталась",
    "▁researcher",
    "▁untranslatable",
]
segmented = [encode_word(word, ranks) for word in words]
token_chips(segmented, labels=[word[1:] for word in words], size=11)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/01/output-12.png" alt="Seis palabras partidas por nuestro BPE. misunderstanding queda en ▁mis, under, st, and, ing; недопонимание, en ▁недо, по, нима, ние; исследовательница, en ▁ис, следо, ва, тель, ница; вымоталась, en ▁вы, мо, т, алась; researcher, en ▁re, se, ar, c, her; untranslatable, en ▁unt, r, ans, l, at, able" loading="lazy">

Algunos cortes parecen de lingüista, como `недо` o el sufijo femenino `ница`, que convierte a un *исследователь* («investigador») en investigadora. A ningún lingüista, en cambio, se le ocurriría `st` + `and`.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

BPE optimiza la frecuencia, sin mirar el significado. El modelo aprenderá por el contexto qué quieren decir los trozos. El tokenizador se encarga de que lo frecuente sea corto y de que todo lo raro se pueda deletrear.
</div>

## 5. El tokenizador de producción
{: id="5-the-production-tokenizer"}

Nuestra versión es correcta y se lee bien. En un servidor, en cambio, sería lenta, y además fácil de romper, porque la normalización está en una función y la pretokenización en otra, y nada obliga al servidor a llamarlas igual que en el entrenamiento.

La biblioteca [`tokenizers`](https://huggingface.co/docs/tokenizers) de Hugging Face, escrita en Rust, reúne todo el proceso en un solo objeto que se guarda en un solo archivo:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/01/es/hf-tokenizer-light.png" width="760" alt="Un tokenizador de Hugging Face es un solo objeto y un solo archivo. Para codificar, el texto pasa por el normalizador, el pretokenizador y el modelo BPE; para decodificar, los identificadores pasan por el decodificador. Debajo de cada etapa está la función de la lección a la que sustituye, y todo se guarda en tokenizer.json" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/01/es/hf-tokenizer-dark.png" width="760" alt="Un tokenizador de Hugging Face es un solo objeto y un solo archivo. Para codificar, el texto pasa por el normalizador, el pretokenizador y el modelo BPE; para decodificar, los identificadores pasan por el decodificador. Debajo de cada etapa está la función de la lección a la que sustituye, y todo se guarda en tokenizer.json" loading="lazy">

Los tokenizadores de la sección 1 son archivos así, y ya ha descargado cinco. La regla que seguimos es esta:

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

La normalización es asunto del tokenizador. Así el entrenamiento, la evaluación y el servicio ya desplegado no pueden normalizar cada uno a su manera, porque no hay ningún paso aparte que se pueda olvidar.
</div>

Primero, el normalizador, rehecho paso a paso con las mismas decisiones que `normalize`:

```python
hf_normalizer = normalizers.Sequence(
    [
        normalizers.NFKC(),
        normalizers.Replace(Regex(r"\p{Mn}"), ""),  # combining marks
        *[normalizers.Replace(fancy, plain) for fancy, plain in QUOTES.items()],
        normalizers.Replace(Regex(r"\s+-\s+"), " — "),
        normalizers.Replace(Regex(r"\s+"), " "),
        normalizers.Strip(),
    ]
)

print(hf_normalizer.normalize_str("Он сказал:   «Я не знаю» - и ушёл…"))
```

<pre class="tfs-printed" markdown="0"><code>Он сказал: &quot;Я не знаю&quot; — и ушёл...</code></pre>

No basta con decir que son «las mismas decisiones», así que lo comprobamos con todas las frases en bruto que tenemos:

```python
raw_sentences = pd.concat([train_raw.en, train_raw.ru, test_raw.en, test_raw.ru])

different = []
for sentence in raw_sentences:
    if hf_normalizer.normalize_str(sentence) != normalize(sentence):
        different.append(sentence)

assert not different, different[:5]
print("identical normalization on all", len(raw_sentences), "raw sentences")
```

<pre class="tfs-printed" markdown="0"><code>identical normalization on all 1156102 raw sentences</code></pre>

Después, el pretokenizador. La misma expresión regular separa las palabras y la puntuación, y `Metaspace` convierte los espacios en `▁`. Los motores de expresiones regulares no siempre coinciden en qué es un «carácter de palabra» (el de Python y el de la biblioteca de Rust discrepan en los signos combinables y en las cifras en subíndice), una razón más para que el normalizador los haya eliminado antes. También esto lo comprobamos:

```python
hf_pre_tokenizer = pre_tokenizers.Sequence(
    [
        pre_tokenizers.Split(Regex(r" ?\w+| ?[^\w\s]+"), behavior="isolated"),
        pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="never", split=False),
    ]
)


def hf_pretokenize(text):
    pieces = hf_pre_tokenizer.pre_tokenize_str(" " + text)  # (piece, position) pairs
    return [piece for piece, _ in pieces]


normalized_sentences = pd.concat([train.en, train.ru, valid.en, valid.ru, test.en, test.ru])
for sentence in normalized_sentences:
    assert hf_pretokenize(sentence) == pretokenize(sentence), sentence
print("identical pre-tokenization on all", len(normalized_sentences), "sentences")
```

<pre class="tfs-printed" markdown="0"><code>identical pre-tokenization on all 1109696 sentences</code></pre>

El tokenizador necesita cuatro tokens especiales, que el modelo usará desde la lección 2. `<pad>` rellena las frases más cortas de un lote, `<unk>` ocupa el lugar de un carácter que nunca se vio en el entrenamiento, y `<bos>` y `<eos>` marcan el principio y el final de la frase. Les tocan los identificadores del 0 al 3.

`<unk>` es el precio de usar caracteres como alfabeto inicial; GPT-2, que usa bytes, se lo ahorra. Un carácter que no salió en el entrenamiento (un emoji, un nombre chino) no tiene símbolo. Para un traductor entre dos idiomas es un trato razonable, porque los tokens se pueden leer y ninguna letra queda cortada por la mitad.

```python
SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]


def build_tokenizer(vocab_size):
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.normalizer = normalizers.Sequence([hf_normalizer, normalizers.Prepend(" ")])
    tokenizer.pre_tokenizer = hf_pre_tokenizer
    tokenizer.decoder = decoders.Metaspace(
        replacement="▁", prepend_scheme="always", split=False
    )

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,  # ignore pairs seen only once
        show_progress=False,
    )
    tokenizer.train_from_iterator(list(train.en) + list(train.ru), trainer)
    return tokenizer


VOCAB_SIZE = 16_000

start = time.perf_counter()
tokenizer = build_tokenizer(VOCAB_SIZE)
seconds = round(time.perf_counter() - start, 1)
print("vocabulary of", tokenizer.get_vocab_size(), "trained in", seconds, "s")
print(tokenizer.encode(RU_EXAMPLE).tokens)
```

<pre class="tfs-printed" markdown="0"><code>vocabulary of 16000 trained in 19.3 s
[&#x27;▁И&#x27;, &#x27;сс&#x27;, &#x27;ледо&#x27;, &#x27;ватель&#x27;, &#x27;ница&#x27;, &#x27;▁сказала&#x27;, &#x27;,&#x27;, &#x27;▁что&#x27;, &#x27;▁вы&#x27;, &#x27;мот&#x27;, &#x27;алась&#x27;, &#x27;.&#x27;]</code></pre>

Compare los tiempos. El entrenador de Rust ha construido el doble de símbolos en 19,3 segundos, y de paso ha normalizado los textos, los ha separado en palabras y las ha contado. El nuestro, en Python, tardó 15 segundos solo en las 8000 fusiones, con las palabras ya contadas.

Los dos ven exactamente las mismas palabras, como hemos comprobado, así que sus fusiones deberían coincidir salvo donde las reglas son distintas. Hugging Face resuelve a su modo los empates entre pares igual de frecuentes y se salta los pares vistos una sola vez (`min_frequency=2`). El tokenizador guardado lleva sus fusiones en orden; comparemos las mil primeras con las nuestras:

```python
saved = json.loads(tokenizer.to_str())

hf_merges = []
for merge in saved["model"]["merges"]:
    if isinstance(merge, str):  # older versions of tokenizers store a merge as "a b"
        merge = merge.split(" ")
    hf_merges.append(tuple(merge))

shared = set(hf_merges[:1000]) & set(merges[:1000])
print(len(shared), "of the first 1000 merges are the same in both")

first_difference = 0
while hf_merges[first_difference] == merges[first_difference]:
    first_difference += 1
print("the lists first differ at merge", first_difference + 1)
print("Hugging Face merged", hf_merges[first_difference])
print("and we merged", merges[first_difference])
```

<pre class="tfs-printed" markdown="0"><code>998 of the first 1000 merges are the same in both
the lists first differ at merge 339
Hugging Face merged (&#x27;р&#x27;, &#x27;ы&#x27;)
and we merged (&#x27;▁го&#x27;, &#x27;вори&#x27;)</code></pre>

Casi todas coinciden. ¿De dónde sale la primera diferencia? Reconstruyamos el corpus tal como lo veían los dos entrenadores en ese momento. Si repetimos con `encode_word` las fusiones anteriores, tendremos la grafía de cada palabra en ese paso, y `pair_counts` nos dará las frecuencias:

```python
earlier_ranks = {}
for rank, pair in enumerate(merges[:first_difference]):
    earlier_ranks[pair] = rank

corpus_at_that_step = {}
for word, freq in all_words.items():
    spelling = tuple(encode_word("".join(word), earlier_ranks))
    corpus_at_that_step[spelling] = freq

counts_then = pair_counts(corpus_at_that_step)
theirs, ours = hf_merges[first_difference], merges[first_difference]
print("Hugging Face's pair:", theirs, "occurred", counts_then[theirs], "times")
print("our pair:", ours, "occurred", counts_then[ours], "times")
```

<pre class="tfs-printed" markdown="0"><code>Hugging Face&#x27;s pair: (&#x27;р&#x27;, &#x27;ы&#x27;) occurred 11268 times
our pair: (&#x27;▁го&#x27;, &#x27;вори&#x27;) occurred 11268 times</code></pre>

Es un empate. Los dos pares aparecen exactamente las mismas veces, y con el mismo algoritmo y los mismos datos cada programa desempata a su manera.

El tokenizador ya es autosuficiente. Si le damos un texto en bruto, sin normalizar, y decodificamos el resultado, obtenemos la frase normalizada:

```python
messy = "  Он сказал:   «Я не  знаю» - и ушёл…"
ids = tokenizer.encode(messy).ids

print(ids)
print(repr(tokenizer.decode(ids)))
assert tokenizer.decode(ids) == normalize(messy)
assert [tokenizer.token_to_id(token) for token in SPECIAL_TOKENS] == [0, 1, 2, 3]
```

<pre class="tfs-printed" markdown="0"><code>[466, 534, 29, 619, 185, 269, 664, 5, 557, 318, 2916, 4093]
&#x27;Он сказал: &quot;Я не знаю&quot; — и ушёл...&#x27;</code></pre>

## 6. ¿Cuántos tokens?
{: id="6-how-many-tokens"}

¿Por qué 16 000 símbolos, y no 8000 o los 200 000 de GPT-4o? Con un vocabulario más grande las secuencias se acortan, pero eso tiene un costo. La primera capa del modelo es una **tabla de embeddings**, con un vector aprendido por cada token:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/01/es/embedding-light.png" width="760" alt="Cada token cuesta una fila en la tabla de embeddings. La tabla tiene |V| filas, una por token, y d_model columnas; el identificador de ▁недо elige su fila, un vector de d_model números aprendidos" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/01/es/embedding-dark.png" width="760" alt="Cada token cuesta una fila en la tabla de embeddings. La tabla tiene |V| filas, una por token, y d_model columnas; el identificador de ▁недо elige su fila, un vector de d_model números aprendidos" loading="lazy">

$$\text{parámetros del embedding} = \lvert\mathcal{V}\rvert \cdot d_{\text{model}},$$

y la última capa es igual de grande, porque en cada posición de salida el modelo puntúa todos los tokens del vocabulario. Peor aún, los tokens raros aparecen en pocos ejemplos del entrenamiento, y sus filas se aprenden mal.

El caso más famoso es <code markdown="0">&nbsp;SolidGoldMagikarp</code>, un nombre de usuario de Reddit. Salía tanto en el texto con el que se construyó el tokenizador de GPT-2 que se ganó un token propio, pero, según parece, casi no aparecía en el texto con el que después se entrenaron los modelos.

En 2023, [Rumbelow y Watkins](https://www.lesswrong.com/posts/aPeJE8bSo6rAFoLqg/solidgoldmagikarp-plus-prompt-generation) descubrieron que los modelos GPT-3, que comparten ese tokenizador, no eran capaces ni de repetir la palabra y contestaban con otras que no venían al caso. El token sigue ahí:

```python
show_tokens(llm_tokenizers["GPT-2 (2019)"], [" SolidGoldMagikarp"])
```

<img class="tfs-output" src="/assets/posts/tfs/01/output-13.png" alt="SolidGoldMagikarp, con su espacio delante, es un solo token de GPT-2. Lleva el identificador 43453" loading="lazy">

Midamos las dos cosas, la ganancia y el costo. La ganancia se ve en el número de tokens que ocupa en promedio una frase de validación con vocabularios de varios tamaños; el costo, en el tamaño de la tabla de embeddings del modelo de la lección 2, cuyos vectores tienen $$d_{\text{model}} = 256$$ números.

```python
def tokens_per_sentence(tokenizer, sentences):
    encodings = tokenizer.encode_batch(list(sentences), add_special_tokens=False)
    lengths = [len(encoding.ids) for encoding in encodings]
    return np.mean(lengths)


D_MODEL = 256
VOCAB_SIZES = [2_000, 4_000, 8_000, 16_000, 32_000]

rows = []
for size in VOCAB_SIZES:
    candidate = build_tokenizer(size)
    rows.append(
        {
            "vocabulary": size,
            "embedding parameters": size * D_MODEL,
            "English tokens": tokens_per_sentence(candidate, valid.en),
            "Russian tokens": tokens_per_sentence(candidate, valid.ru),
        }
    )

sweep = pd.DataFrame(rows)
table(sweep)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">vocabulary</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">embedding parameters</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">English tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Russian tokens</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10.93</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11.89</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10.11</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.80</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.97</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8,192,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.43</td></tr></tbody></table></div>

```python
fig, ax = plt.subplots()
sizes = sweep.vocabulary
ax.plot(sizes, sweep["English tokens"], marker="o", color=COLORS["enc"], label="English")
ax.plot(sizes, sweep["Russian tokens"], marker="o", color=COLORS["dec"], label="Russian")
ax.axvline(VOCAB_SIZE, color=COLORS["muted"], linestyle=(0, (3, 3)), linewidth=1)

ax.set_xscale("log", base=2)
tick_labels = [f"{size // 1000}k" for size in sweep.vocabulary]
ax.set_xticks(sweep.vocabulary, tick_labels)
ax.set_xlabel("vocabulary size")
ax.set_ylabel("tokens per sentence")
ax.set_title("Diminishing returns of a bigger vocabulary")
ax.legend()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/01/es/output-14.png" alt="Cada ampliación del vocabulario rinde menos que la anterior. Tokens por frase con vocabularios de 2k a 32k: el inglés baja de unos 10,9 a 8,3, y el ruso, de unos 11,9 a 7,4; una línea discontinua marca 16k" loading="lazy">

Cada vez que se duplica el vocabulario se ahorran menos tokens que la vez anterior, mientras que la tabla de embeddings se duplica siempre. Nos quedamos con 16 000 símbolos.

<p class="takeaway" markdown="1">Pasar de 16 000 a 32 000 símbolos ahorraría menos de un token por frase en cualquiera de los dos idiomas y duplicaría una tabla de embeddings que ya tiene millones de parámetros, una parte considerable de un modelo de traducción pequeño.</p>

Los modelos de miles de millones de parámetros pueden permitirse 200 000 tokens, porque al lado de todo lo demás hasta una tabla de embeddings enorme resulta pequeña. El nuestro no puede.

### Otra vez el impuesto de tokens
{: id="the-token-tax-revisited"}

Volvamos al principio, ahora con nuestro tokenizador junto a los cinco de la sección 1. Esta vez contamos los tokens de todo el conjunto de validación en lugar de los de una sola frase:

```python
contenders = dict(llm_tokenizers)
contenders["Ours (this lesson)"] = tokenizer

rows = []
for name, candidate in contenders.items():
    rows.append(
        {
            "model": name,
            "vocabulary": candidate.get_vocab_size(),
            "English": tokens_per_sentence(candidate, valid.en),
            "Russian": tokens_per_sentence(candidate, valid.ru),
        }
    )
validation_counts = pd.DataFrame(rows)
plot_token_counts(validation_counts, "Average tokens per validation sentence")
```

<img class="tfs-output" src="/assets/posts/tfs/01/es/output-15.png" alt="Tokens por frase de validación, en promedio. En inglés todos están entre 7,47 y 8,52; en ruso, GPT-2 gasta 34,5, GPT-4 15,7, DeepSeek-V3 11,3, Llama 3 10,9, GPT-4o 9,62 y el nuestro 7,97" loading="lazy">

<p class="takeaway" markdown="1">En ruso, nuestro tokenizador gasta menos tokens que cualquier otro del gráfico, 7,97 por frase frente a los 9,62 de GPT-4o, con un vocabulario mucho más pequeño.</p>

No quiere decir que seamos mejores ingenieros que los de OpenAI. Nuestro tokenizador se entrenó con este mismo tipo de texto y solo en estos dos idiomas; el suyo tiene que servir a la vez para código, matemáticas y decenas de idiomas.

En inglés quedamos un poco por detrás de los demás; es el precio de repartir 16 000 símbolos entre dos idiomas. Construir un tokenizador es decidir en qué queremos que sea bueno, y para un traductor que lee inglés y escribe ruso esta decisión es la acertada.

Y esta es la palabra de la sección 1, cortada por GPT-4o y por nuestro tokenizador:

```python
gpt4o_ids = gpt4o.encode(" недопонимание").ids
gpt4o_pieces = [gpt4o.decode([token_id]) for token_id in gpt4o_ids]
our_pieces = tokenizer.encode("недопонимание").tokens

token_chips([gpt4o_pieces, our_pieces], labels=["GPT-4o", "ours"])
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/01/es/output-16.png" alt="La palabra недопонимание, cortada por los dos tokenizadores. GPT-4o la parte en ␣нед, оп, они, м y ание; el nuestro, en ▁недо, по, нима y ние" loading="lazy">

### Guardar y publicar
{: id="save-and-publish"}

El tokenizador es un solo archivo JSON. Al guardarlo y volver a cargarlo tiene que dar los mismos tokens:

```python
TOKENIZER_PATH = WORK_DIR / "tokenizer.json"
tokenizer.save(str(TOKENIZER_PATH))

reloaded = Tokenizer.from_file(str(TOKENIZER_PATH))
assert reloaded.encode(RU_EXAMPLE).ids == tokenizer.encode(RU_EXAMPLE).ids
```

Las lecciones siguientes descargan del Hub de Hugging Face el tokenizador y los tres conjuntos de datos, así que se puede empezar por cualquiera de ellas. Las copias del curso se publican desde este notebook.

Para publicar sus propias copias, ponga su nombre de usuario de Hugging Face en la variable de entorno `TFS_HUB_USER` y guarde un token de acceso con permiso de escritura como secreto `HF_TOKEN` (en Kaggle, *Add-ons → Secrets*; en Colab, el icono de la llave de la barra lateral).

Todo repositorio del Hub necesita una tarjeta que diga qué contiene, de dónde viene y cómo se hizo. Esta es la del conjunto de datos:

```python
DATASET_CARD = f"""---
license: cc-by-2.0
language: [en, ru]
task_categories: [translation]
---
# Tatoeba English–Russian, cleaned and split without leaks

Built in lesson 1 of the course "Transformers: from scratch to production":
https://github.com/mlsamurai/transformers-from-scratch

- train and validation: sentence-transformers/parallel-sentences-tatoeba (en-ru),
  revision `{TRAIN_REVISION[:7]}`
- test: Tatoeba Translation Challenge eng-rus test set (Tiedemann, 2020)
- NFKC normalization, combining marks removed, straight quotes, one dash
- training pairs sharing a sentence fingerprint with the test set removed
- validation split by connected components of the translation graph,
  so no sentence occurs in both

Sentences from [Tatoeba](https://tatoeba.org), CC BY 2.0 FR.

| split | pairs |
|---|---|
| train | {len(train)} |
| validation | {len(valid)} |
| test | {len(test)} |
"""
```

Y esta, la del tokenizador, con las cuatro líneas de código que hacen falta para usarlo:

````python
TOKENIZER_CARD = f"""---
license: cc-by-2.0
language: [en, ru]
tags: [tokenizer, bpe]
datasets: [xmarva/tfs-tatoeba-en-ru]
---
# BPE tokenizer for English and Russian, {tokenizer.get_vocab_size()} tokens

Built in lesson 1 of the course "Transformers: from scratch to production":
https://github.com/mlsamurai/transformers-from-scratch

- byte-pair encoding over characters, trained with Hugging Face `tokenizers` on the training
  split of xmarva/tfs-tatoeba-en-ru, both languages together
- owns its normalization: NFKC, combining marks removed, straight quotes, one dash
- words keep the space in front of them as `▁`
- special tokens `<pad>`, `<unk>`, `<bos>`, `<eos>` with ids 0 to 3

```python
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

path = hf_hub_download("xmarva/tfs-bpe-en-ru-16k", "tokenizer.json")
tokenizer = Tokenizer.from_file(path)
```

Trained on sentences from [Tatoeba](https://tatoeba.org), CC BY 2.0 FR.
"""
````

```python
HUB_USER = os.environ.get("TFS_HUB_USER")
hf_token = env.secret("HF_TOKEN")

if HUB_USER and hf_token:
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    data_repo = f"{HUB_USER}/tfs-tatoeba-en-ru"
    tokenizer_repo = f"{HUB_USER}/tfs-bpe-en-ru-16k"

    api.create_repo(data_repo, repo_type="dataset", exist_ok=True)
    for name in splits:
        api.upload_file(
            path_or_fileobj=str(DATA_DIR / f"{name}.parquet"),
            path_in_repo=f"data/{name}.parquet",
            repo_id=data_repo,
            repo_type="dataset",
        )
    api.upload_file(
        path_or_fileobj=DATASET_CARD.encode(),
        path_in_repo="README.md",
        repo_id=data_repo,
        repo_type="dataset",
    )

    api.create_repo(tokenizer_repo, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(TOKENIZER_PATH),
        path_in_repo="tokenizer.json",
        repo_id=tokenizer_repo,
    )
    api.upload_file(
        path_or_fileobj=TOKENIZER_CARD.encode(),
        path_in_repo="README.md",
        repo_id=tokenizer_repo,
    )
    print("published", data_repo, "and", tokenizer_repo)
else:
    print("not publishing; lesson 2 downloads the course's copies:")
    print("xmarva/tfs-tatoeba-en-ru and xmarva/tfs-bpe-en-ru-16k")
```

<pre class="tfs-printed" markdown="0"><code>not publishing; lesson 2 downloads the course&#x27;s copies:
xmarva/tfs-tatoeba-en-ru and xmarva/tfs-bpe-en-ru-16k</code></pre>

## Fuentes
{: id="references"}

1. {:#ref-1} Tarjan, R. E. (1975). [Efficiency of a good but not linear set union algorithm](https://doi.org/10.1145/321879.321884). *Journal of the ACM*, 22(2). <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Gage, P. (1994). A new algorithm for data compression. *The C Users Journal*, 12(2).
3. {:#ref-3} Sennrich, R., Haddow, B., Birch, A. (2016). [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909). ACL.
4. {:#ref-4} Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., Sutskever, I. (2019). [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). OpenAI. *GPT-2 y su BPE por bytes.*
5. {:#ref-5} Kudo, T., Richardson, J. (2018). [SentencePiece: A simple and language independent subword tokenizer and detokenizer](https://arxiv.org/abs/1808.06226). EMNLP.
6. {:#ref-6} Petrov, A., La Malfa, E., Torr, P., Bibi, A. (2023). [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425). NeurIPS.
7. {:#ref-7} Rumbelow, J., Watkins, M. (2023). [SolidGoldMagikarp (plus, prompt generation)](https://www.lesswrong.com/posts/aPeJE8bSo6rAFoLqg/solidgoldmagikarp-plus-prompt-generation). LessWrong.
8. {:#ref-8} OpenAI (2023). [GPT-4 Technical Report](https://arxiv.org/abs/2303.08774). *El apéndice C trata de la contaminación.*
9. {:#ref-9} Tiedemann, J. (2020). [The Tatoeba Translation Challenge](https://arxiv.org/abs/2010.06354). WMT.
10. {:#ref-10} Heaps, H. S. (1978). *Information Retrieval: Computational and Theoretical Aspects*. Academic Press.
11. {:#ref-11} [Unicode Standard Annex #15: Unicode Normalization Forms](https://unicode.org/reports/tr15/).
12. {:#ref-12} [tiktoken](https://github.com/openai/tiktoken), los tokenizadores de OpenAI, y la [documentación de Hugging Face Tokenizers](https://huggingface.co/docs/tokenizers).
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformers-from-scratch-02-transformer/">Lección 2. Un Transformer desde cero en PyTorch →</a></p>

{% endraw %}
